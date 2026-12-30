// ---------------------------------------------------------------------------
// Compute passes that build the atmosphere lookup tables:
//	cs_transmittance: 256 x 64 transmittance LUT (optical depth to the top of the atmosphere)
//	cs_multiscatter:  32 x 32 multiple-scattering LUT (Hillaire 2020), reads the transmittance LUT
//	cs_irradiance:    sky irradiance at two heights, used for ground lighting and auto exposure
// The LUTs only change when the haze setting changes. Irradiance is rebuilt every frame
// (it depends on the sun direction) and is very cheap.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var transmittance_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 2 ) var multiscatter_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 3 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var lut_sampler : sampler;
@group( 0 ) @binding( 6 ) var<storage, read_write> irradiance_out : array<vec4f, 2>;

// Transmittance LUT: for each ( height, view angle ), how much light survives to the top of the atmosphere.
@compute @workgroup_size( 8, 8 )
fn cs_transmittance( @builtin( global_invocation_id ) id : vec3u ) {
	if ( f32( id.x ) >= TRANSMITTANCE_LUT_SIZE.x || f32( id.y ) >= TRANSMITTANCE_LUT_SIZE.y ) {
		return;
	}
	let uv = ( vec2f( id.xy ) + 0.5 ) / TRANSMITTANCE_LUT_SIZE;
	let r_mu = transmittance_uv_inverse( uv );
	let r = r_mu.x;
	let mu = r_mu.y;
	let ro = vec3f( 0.0, r, 0.0 );
	let rd = vec3f( sqrt( max( 0.0, 1.0 - mu * mu ) ), mu, 0.0 );
	let t_max = max( ray_sphere( ro, rd, ATMO_RT ), 0.0 );
	// march to the top of the atmosphere, accumulating optical depth
	let steps = 60;
	var optical_depth = vec3f( 0.0 );
	var t_prev = 0.0;
	for ( var i = 0; i < steps; i++ ) {
		let s = f32( i + 1 ) / f32( steps );
		let t_next = t_max * s * s;
		let dt = t_next - t_prev;
		let t = t_prev + dt * 0.5;
		t_prev = t_next;
		let m = atmo_medium( length( ro + rd * t ) - ATMO_RG, frame.haze );
		optical_depth += m.extinction * dt;
	}
	textureStore( transmittance_out, vec2i( id.xy ), vec4f( exp( -optical_depth ), 1.0 ) );
}

// Multiple-scattering LUT: light that has scattered more than once, for each ( sun angle, height ).
// Integrates over a sphere of directions and sums the infinite series of bounces in closed form.
@compute @workgroup_size( 8, 8 )
fn cs_multiscatter( @builtin( global_invocation_id ) id : vec3u ) {
	if ( f32( id.x ) >= MULTISCATTER_LUT_SIZE.x || f32( id.y ) >= MULTISCATTER_LUT_SIZE.y ) {
		return;
	}
	let uv = ( vec2f( id.xy ) + 0.5 ) / MULTISCATTER_LUT_SIZE;
	let cos_sun = uv.x * 2.0 - 1.0;
	let height = max( uv.y * uv.y * ( ATMO_RT - ATMO_RG ), 0.01 );
	let ro = vec3f( 0.0, ATMO_RG + height, 0.0 );
	let sun_dir = vec3f( sqrt( max( 0.0, 1.0 - cos_sun * cos_sun ) ), cos_sun, 0.0 );
	let dirs_per_side = 8;
	let steps = 20;
	var luminance = vec3f( 0.0 );
	var transfer = vec3f( 0.0 );
	for ( var i = 0; i < dirs_per_side; i++ ) {
		for ( var j = 0; j < dirs_per_side; j++ ) {
			// evenly spread direction on the sphere
			let theta = 2.0 * PI * ( f32( i ) + 0.5 ) / f32( dirs_per_side );
			let phi = acos( 1.0 - 2.0 * ( f32( j ) + 0.5 ) / f32( dirs_per_side ) );
			let rd = vec3f( sin( phi ) * cos( theta ), cos( phi ), sin( phi ) * sin( theta ) );
			let t_ground = ray_sphere( ro, rd, ATMO_RG );
			let t_top = ray_sphere( ro, rd, ATMO_RT );
			var t_max = t_top;
			if ( t_ground > 0.0 ) {
				t_max = t_ground;
			}
			let dt = t_max / f32( steps );
			var path_t = vec3f( 1.0 );
			var path_l = vec3f( 0.0 );
			var path_f = vec3f( 0.0 );
			for ( var s = 0; s < steps; s++ ) {
				let t = ( f32( s ) + 0.3 ) * dt;
				let pos = ro + rd * t;
				let m = atmo_medium( length( pos ) - ATMO_RG, frame.haze );
				let segment_t = exp( -m.extinction * dt );
				let scatter = m.rayleigh + vec3f( m.mie );
				let sun_light = scatter * atmo_transmittance_to_sun( pos, sun_dir, transmittance_lut, lut_sampler ) / ( 4.0 * PI );
				let inv_ext = 1.0 / max( m.extinction, vec3f( 1e-8 ) );
				path_l += path_t * ( sun_light - sun_light * segment_t ) * inv_ext;
				path_f += path_t * ( scatter - scatter * segment_t ) * inv_ext;
				path_t *= segment_t;
			}
			// light bounced off the ground (albedo 0.3)
			if ( t_ground > 0.0 ) {
				let pos = ro + rd * t_ground;
				let n = normalize( pos );
				path_l += path_t * atmo_transmittance_to_sun( pos, sun_dir, transmittance_lut, lut_sampler ) * max( dot( n, sun_dir ), 0.0 ) * 0.3 / PI;
			}
			luminance += path_l;
			transfer += path_f;
		}
	}
	let count = f32( dirs_per_side * dirs_per_side );
	luminance /= count;
	transfer /= count;
	// sum of the geometric series of bounces: L * ( 1 + f + f^2 + ... ) = L / ( 1 - f )
	textureStore( multiscatter_out, vec2i( id.xy ), vec4f( luminance / ( 1.0 - min( transfer, vec3f( 0.99 ) ) ), 1.0 ) );
}

// Sky irradiance on a flat upward-facing surface, at 10 m (index 0) and 3 km (index 1).
// Stored divided by PI, so multiplying by an albedo gives the reflected radiance directly.
@compute @workgroup_size( 2 )
fn cs_irradiance( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= 2u ) {
		return;
	}
	var height = 0.01;
	if ( id.x == 1u ) {
		height = 3.0;
	}
	let P = vec3f( 0.0, ATMO_RG + height, 0.0 );
	let direction_count = 48;
	var irradiance = vec3f( 0.0 );
	for ( var i = 0; i < direction_count; i++ ) {
		// Fibonacci spiral over the upper hemisphere, cosine-weighted below
		let z = ( f32( i ) + 0.5 ) / f32( direction_count );
		let phi = f32( i ) * 2.39996323;
		let sr = sqrt( 1.0 - z * z );
		let rd = vec3f( sr * cos( phi ), z, sr * sin( phi ) );
		let t_ground = ray_sphere( P, rd, ATMO_RG );
		var t_max = max( ray_sphere( P, rd, ATMO_RT ), 0.0 );
		if ( t_ground > 0.0 ) {
			t_max = t_ground;
		}
		let sky = atmo_integrate( P, rd, t_max, frame.sun_dir, frame.sun_illum, frame.haze, 16, transmittance_lut, multiscatter_lut, lut_sampler );
		irradiance += sky.radiance * z;
	}
	irradiance *= 2.0 * PI / f32( direction_count );
	// faint night-sky floor so the scene never goes fully black
	irradiance_out[ id.x ] = vec4f( irradiance / PI + vec3f( 0.0002, 0.0004, 0.0009 ), 1.0 );
}
