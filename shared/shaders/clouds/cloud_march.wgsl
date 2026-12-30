// ---------------------------------------------------------------------------
// Volumetric clouds (ported from Cloudscape), driven by island/clouds.js. Units: kilometres
// (the world's metres * 0.001). Three passes per frame:
//	cs_shadow    the cloud shadow map: for each point of a fixed square of sea level around the
//	             island, how much sunlight gets through the clouds above it (read by the terrain,
//	             rocks, water and spray through lib/cloud_shadow.wgsl)
//	cs_march     the clouds seen from the camera, at a reduced resolution: a raymarch through the
//	             cloud layer that stops at the scene (so land and water in front hide the clouds),
//	             lit by the sun (self shadowed, multiple scattering approximation) and the sky,
//	             with the air between the camera and the clouds on top (aerial perspective)
//	cs_temporal  blends this frame's march with the reprojected history (the march is jittered
//	             each frame, so the history averages the noise away)
// The result is upsampled and blended over the scene by clouds/cloud_composite.wgsl.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include clouds/cloud_model.wgsl
// #include lib/cloud_shadow.wgsl
// #include ocean/water_level.wgsl

const CLOUD_SHADOW_EXTENT : f32 = 25.0;   // km: the shadow map covers this far from the island's centre each way (lib/cloud_shadow.wgsl)
const SKY_DISTANCE : f32 = 6.0e4;         // km: stored as the distance of the sky

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> clouds : CloudParams;
@group( 0 ) @binding( 2 ) var shape_noise : texture_3d<f32>;
@group( 0 ) @binding( 3 ) var detail_noise : texture_3d<f32>;
@group( 0 ) @binding( 4 ) var weather_map : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var curl_map : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var noise_sampler : sampler;
@group( 0 ) @binding( 7 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var lut_sampler : sampler;
@group( 0 ) @binding( 10 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 11 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 12 ) var shadow_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 13 ) var march_out : texture_storage_2d<rgba16float, write>;         // rgb = cloud light, a = transmittance
@group( 0 ) @binding( 14 ) var march_depth_out : texture_storage_2d<rgba16float, write>;   // x = cloud distance, y = scene distance (km)
@group( 0 ) @binding( 15 ) var march_in : texture_2d<f32>;
@group( 0 ) @binding( 16 ) var march_depth_in : texture_2d<f32>;
@group( 0 ) @binding( 17 ) var history_in : texture_2d<f32>;
@group( 0 ) @binding( 18 ) var history_depth_in : texture_2d<f32>;
@group( 0 ) @binding( 19 ) var history_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 20 ) var history_depth_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 21 ) var cloud_shadow_map : texture_2d<f32>;                        // what cs_shadow wrote (read by cs_march and cs_cover)
@group( 0 ) @binding( 22 ) var<storage, read_write> irradiance_rw : array<vec4f, 2>;     // the sky irradiance, dimmed in place by cs_cover
@group( 0 ) @binding( 24 ) var<storage, read> water_level : array<vec4f, 2>;             // the water surface at the camera (ocean/water_level.wgsl)

// The view ray through a point of the screen (full-resolution pixel coordinates).
fn screen_ray( pixel : vec2f ) -> vec3f {
	return view_ray( pixel, clouds.full_size, frame.inv_view_proj );
}

// Interleaved gradient noise: a per-pixel jitter that changes every frame.
const SHAFT_FAR : f32 = 30.0;    // km: sun shafts are marched this far at most (the cloud shadow map covers 25 km each way)
const SHAFT_STEPS : i32 = 24;

// How the sun shafts change the light along a ray (km, from P0 = camera position on the planet,
// out to t_max). Two parts, both following the cloud shadows in the air:
//	- removed: sunlight the real air would scatter toward the camera, but does not because a cloud
//	  shadows that bit of air. The scene and sky already include the fully lit version, so this is
//	  subtracted. strength scales it, but never past all of the sunlight that air scattered
//	  (taking out more than is there would go negative: black and false-colour blotches).
//	- added: extra haze that only the shafts see (clouds.shaft_haze), lit only where the sun gets
//	  through. Always positive, so it can be pushed hard to make the shafts read.
fn sun_shafts( P0 : vec3f, rd : vec3f, t_max : f32, offset : f32 ) -> vec3f {
	let cos_theta = dot( rd, frame.sun_dir );
	let phase_r = phase_rayleigh( cos_theta );
	let phase_m = phase_mie( cos_theta, 0.8 );
	var removed = vec3f( 0.0 );
	var lit = vec3f( 0.0 );   // the same air fully lit: the most that can be taken out
	var added = vec3f( 0.0 );
	var transmittance = vec3f( 1.0 );
	var t_prev = 0.0;
	for ( var i = 0; i < SHAFT_STEPS; i++ ) {
		// steps grow with distance (more detail near the camera); the jitter hides the banding
		let s = ( f32( i ) + 1.0 ) / f32( SHAFT_STEPS );
		let t_next = t_max * s * s;
		let dt = t_next - t_prev;
		let t = t_prev + dt * offset;
		t_prev = t_next;
		let pos = P0 + rd * t;
		let height = length( pos ) - ATMO_RG;
		let m = atmo_medium( height, frame.haze );
		let world = frame.cam_pos + rd * ( t * 1000.0 );
		let sun_through = cloud_shadow( world, frame.sun_dir );
		let shade = 1.0 - sun_through;
		let sun_t = atmo_transmittance_to_sun( pos, frame.sun_dir, transmittance_lut, lut_sampler );
		let scatter = frame.sun_illum * ( m.rayleigh * phase_r + m.mie * phase_m ) * sun_t;
		let segment_t = exp( -m.extinction * dt );
		let segment_light = transmittance * ( scatter - scatter * segment_t ) / max( m.extinction, vec3f( 1e-8 ) );
		lit += segment_light;
		removed += segment_light * shade;
		// shaft haze: same height falloff as the scene's haze, no extinction (it only adds light)
		let shaft_mie = 0.012 * exp( -max( height, 0.0 ) / 0.8 ) * clouds.shaft_haze;
		added += transmittance * frame.sun_illum * shaft_mie * phase_m * sun_t * sun_through * dt;
		transmittance *= segment_t;
	}
	return added - min( removed * clouds.shaft_strength, lit );
}

fn jitter( pixel : vec2f ) -> f32 {
	let p = pixel + 5.588238 * f32( u32( clouds.frame_index ) % 64u );
	return fract( 52.9829189 * fract( dot( p, vec2f( 0.06711056, 0.00583715 ) ) ) );
}

// ---- cloud shadow map ----
@compute @workgroup_size( 8, 8 )
fn cs_shadow( @builtin( global_invocation_id ) id : vec3u ) {
	let size = textureDimensions( shadow_out );
	if ( any( id.xy >= size ) ) {
		return;
	}
	// the sea-level point this texel covers, and the sun ray up through the cloud layer from it
	let uv = ( vec2f( id.xy ) + 0.5 ) / vec2f( size );
	let ground = vec3f( ( uv.x * 2.0 - 1.0 ) * CLOUD_SHADOW_EXTENT, 0.0, ( uv.y * 2.0 - 1.0 ) * CLOUD_SHADOW_EXTENT );
	let sun = frame.sun_dir;
	var light = 1.0;
	if ( sun.y > 0.0 ) {
		let P = ground + vec3f( 0.0, ATMO_RG, 0.0 );
		let into_layer = ray_sphere2( P, sun, ATMO_RG + clouds.bottom );
		let out_layer = ray_sphere2( P, sun, ATMO_RG + clouds.top );
		let t0 = max( into_layer.y, 0.0 );
		let t1 = out_layer.y;
		var optical_depth = 0.0;
		let steps = 20;
		let dt = max( t1 - t0, 0.0 ) / f32( steps );
		for ( var i = 0; i < steps; i++ ) {
			let W = ground + sun * ( t0 + ( f32( i ) + 0.5 ) * dt );
			let h = cloud_height_fraction( W );
			optical_depth += cloud_base( W, h, cloud_weather( W ), 2.0 ) * dt;
		}
		light = exp( -optical_depth * 45.0 * clouds.density * 0.35 );
	}
	light = mix( 1.0, light, clouds.shadow_strength );
	textureStore( shadow_out, id.xy, vec4f( light, 0.0, 0.0, 1.0 ) );
}

// ---- the clouds seen from the camera ----

@compute @workgroup_size( 8, 8 )
fn cs_march( @builtin( global_invocation_id ) id : vec3u ) {
	let low_size = vec2u( clouds.low_size );
	if ( any( id.xy >= low_size ) ) {
		return;
	}
	// this pixel's ray (through the matching point of the full screen)
	let scale = clouds.full_size / clouds.low_size;
	let pixel = ( vec2f( id.xy ) + 0.5 ) * scale;
	let rd = screen_ray( pixel );
	let cam = frame.cam_pos * 0.001;
	let P0 = cam + vec3f( 0.0, ATMO_RG, 0.0 );

	// how far the scene is along this ray (land or water in front of the clouds stops the march)
	let full_pixel = clamp( vec2i( pixel ), vec2i( 0 ), vec2i( clouds.full_size ) - 1 );
	let depth = textureLoad( scene_depth, full_pixel, 0 );
	var scene_distance = SKY_DISTANCE;
	if ( depth > 0.0 ) {
		let ndc = vec2f( pixel.x / clouds.full_size.x * 2.0 - 1.0, 1.0 - pixel.y / clouds.full_size.y * 2.0 );
		let q = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		scene_distance = length( q.xyz / q.w ) * 0.001;
	}

	// rays that start under the water never reach the sky: no clouds, no shafts (the underwater fog
	// already decided what they see; the clouds' sky and air light over it showed as a bright band
	// where nothing was drawn under the water)
	if ( pixel_under_water( pixel ) > 0.0 ) {
		textureStore( march_out, id.xy, vec4f( 0.0, 0.0, 0.0, 1.0 ) );
		textureStore( march_depth_out, id.xy, vec4f( min( scene_distance, SKY_DISTANCE ), min( scene_distance, SKY_DISTANCE ), 0.0, 1.0 ) );
		return;
	}

	// the part of the ray inside the cloud layer
	var colour = vec3f( 0.0 );
	var T = 1.0;
	var cloud_distance = SKY_DISTANCE;
	let r0 = length( P0 );
	let rb = ATMO_RG + clouds.bottom;
	let rt = ATMO_RG + clouds.top;
	let inner = ray_sphere2( P0, rd, rb );
	let outer = ray_sphere2( P0, rd, rt );
	let hit_inner = inner.x > 0.0 && inner.x < 1e8;
	var t0 = 0.0;
	var t1 = -1.0;
	if ( r0 < rb ) {
		t0 = inner.y;
		t1 = outer.y;
	} else if ( r0 < rt ) {
		t0 = 0.0;
		t1 = select( outer.y, inner.x, hit_inner );
	} else if ( outer.y >= 0.0 ) {
		t0 = max( outer.x, 0.0 );
		t1 = select( outer.y, inner.x, hit_inner );
	}
	t1 = min( t1, min( scene_distance, clouds.cloud_far ) );

	if ( t1 > t0 && clouds.coverage > 0.0 ) {
		let segment = t1 - t0;
		let steps = mix( clouds.steps * 0.4, clouds.steps, saturate( segment / 12.0 ) );
		let dt = segment / steps;
		var t = t0 + dt * jitter( vec2f( id.xy ) );
		let cos_theta = dot( rd, frame.sun_dir );
		let phases = cloud_octave_phases( cos_theta );
		let ambient_top = irradiance[ 1 ].rgb * clouds.ambient;
		let ambient_bottom = irradiance[ 0 ].rgb * clouds.ambient * 0.55;
		let sigma = 45.0 * clouds.density;
		let powder_weight = 0.3 * saturate( 0.5 - 0.5 * cos_theta ) + 0.2;
		// mip selection from the pixel footprint (km per pixel at distance t)
		let pixel_angle = length( screen_ray( pixel + vec2f( 0.0, scale.y ) ) - rd );
		let lod_bias_shape = log2( pixel_angle * SHAPE_RES / clouds.shape_scale );
		let log_pixel = log2( pixel_angle );
		var weight_sum = 0.0;
		var distance_sum = 0.0;
		for ( var i = 0; i < 512; i++ ) {
			if ( t >= t1 || T < 0.01 ) {
				break;
			}
			let W = cam + rd * t;
			let h = cloud_height_fraction( W );
			let log_t = log2( max( t, 1e-3 ) );
			let lod_shape = clamp( log_t + lod_bias_shape - clouds.sharpness, 0.0, 5.0 );
			let fp = log_t + log_pixel - clouds.sharpness;
			let weather = cloud_weather( W );
			let base = cloud_base( W, h, weather, lod_shape );
			if ( base > 0.0 ) {
				let dens0 = cloud_detail( W, h, base, fp );
				// sharpness: cut the faint outer fringe and reach full opacity faster at the edge
				let ramp = mix( 1.0, 0.03, pow( clouds.sharpness, 0.6 ) );
				var dens = saturate( ( dens0 - clouds.sharpness * 0.05 ) / ramp );
				dens *= 1.0 - smoothstep( clouds.cloud_far * 0.6, clouds.cloud_far, t );
				if ( dens > 0.002 ) {
					let extinction = dens * sigma;
					let od = light_optical_depth( W, weather, sigma );
					let sun_light = frame.sun_illum * clouds.sun_brightness * atmo_transmittance_to_sun( W + vec3f( 0.0, ATMO_RG, 0.0 ), frame.sun_dir, transmittance_lut, lut_sampler );
					// multiple scattering approximation (octaves, see cloud_scatter)
					let beer = cloud_scatter( phases, od );
					let powder = mix( 1.0, 1.0 - exp( -extinction * 0.15 ), powder_weight );
					// in-scatter probability (Nubis 2017): thin outer density and the cloud bases receive less
					// in-scattered light: dark creases between billows, bright rounded rims
					let depth_p = 0.05 + pow( saturate( dens0 * 1.5 ), clamp( remap( h, 0.3, 0.85, 0.5, 2.0 ), 0.5, 2.0 ) );
					let vertical_p = pow( clamp( remap( h, 0.07, 0.14, 0.1, 1.0 ), 0.1, 1.0 ), 0.8 );
					let in_scatter = mix( 1.0, saturate( depth_p * vertical_p * 1.6 ), clouds.crease );
					let ambient = mix( ambient_bottom, ambient_top, saturate( h ) ) * mix( 1.0, in_scatter, 0.6 );
					let S = sun_light * beer * powder * in_scatter + ambient;
					let a = 1.0 - exp( -extinction * dt );
					colour += T * S * a;
					distance_sum += T * a * t;
					weight_sum += T * a;
					T *= 1.0 - a;
				}
				t += dt;
			} else {
				t += dt * 2.0;
			}
		}
		if ( weight_sum > 0.0 ) {
			cloud_distance = distance_sum / weight_sum;
		}
		// the early exit leaves up to 1 % transmittance, which leaks the (very bright) sun disk through
		// opaque cloud: treat it as fully opaque and renormalise the light
		if ( T < 0.01 ) {
			colour /= max( 1.0 - T, 1e-4 );
			T = 0.0;
		}
		// the air between the camera and the clouds (aerial perspective)
		if ( T < 1.0 ) {
			let air = atmo_integrate( P0, rd, cloud_distance, frame.sun_dir, frame.sun_illum, frame.haze, 8, transmittance_lut, multiscatter_lut, lut_sampler );
			colour = colour * air.transmittance + air.radiance * ( 1.0 - T );
		}
	}
	// sun shafts: the air between the camera and the cloud base (or the scene) is lit only where
	// the clouds let the sun through; take out the light the shadowed parts should not scatter
	if ( ( clouds.shaft_strength > 0.0 || clouds.shaft_haze > 0.0 ) && r0 < rb ) {
		let shaft_end = min( min( scene_distance, inner.y ), SHAFT_FAR );
		colour += sun_shafts( P0, rd, shaft_end, jitter( vec2f( id.yx ) ) );
	}
	textureStore( march_out, id.xy, vec4f( colour, T ) );
	textureStore( march_depth_out, id.xy, vec4f( min( cloud_distance, SKY_DISTANCE ), min( scene_distance, SKY_DISTANCE ), 0.0, 1.0 ) );
}

// ---- temporal accumulation ----
@compute @workgroup_size( 8, 8 )
fn cs_temporal( @builtin( global_invocation_id ) id : vec3u ) {
	let low_size = vec2i( clouds.low_size );
	let ip = vec2i( id.xy );
	if ( any( ip >= low_size ) ) {
		return;
	}
	let current = textureLoad( march_in, ip, 0 );
	let current_depth = textureLoad( march_depth_in, ip, 0 );
	textureStore( history_depth_out, ip, current_depth );
	if ( clouds.reset > 0.5 ) {
		textureStore( history_out, ip, current );
		return;
	}
	// where this pixel's clouds (or scene) were on the screen last frame
	let scale = clouds.full_size / clouds.low_size;
	let rd = screen_ray( ( vec2f( id.xy ) + 0.5 ) * scale );
	var d = current_depth.y;
	if ( current.a < 0.98 ) {
		d = current_depth.x;
	}
	var previous_clip : vec4f;
	if ( d > SKY_DISTANCE * 0.8 ) {
		previous_clip = clouds.prev_view_proj * vec4f( rd, 0.0 );   // the sky: direction only
	} else {
		let world = frame.cam_pos + rd * d * 1000.0;
		previous_clip = clouds.prev_view_proj * vec4f( world - clouds.prev_cam_pos * 1000.0, 1.0 );
	}
	let previous_uv = vec2f( previous_clip.x / previous_clip.w * 0.5 + 0.5, 0.5 - previous_clip.y / previous_clip.w * 0.5 );
	if ( previous_clip.w <= 0.0 || any( previous_uv < vec2f( 0.0 ) ) || any( previous_uv > vec2f( 1.0 ) ) ) {
		textureStore( history_out, ip, current );
		return;
	}
	// bilinear history, each tap weighted by how well its scene distance matches (so sky history
	// does not bleed onto the land at silhouettes, and the other way round, while the camera moves)
	let expected = log( max( length( frame.cam_pos * 0.001 + rd * current_depth.y - clouds.prev_cam_pos ), 1e-3 ) );
	let pos = previous_uv * clouds.low_size - 0.5;
	let base = vec2i( floor( pos ) );
	let f = pos - floor( pos );
	var history = vec4f( 0.0 );
	var weight_sum = 0.0;
	var bilinear_sum = 0.0;
	for ( var k = 0; k < 4; k++ ) {
		let o = vec2i( k & 1, k >> 1 );
		let q = clamp( base + o, vec2i( 0 ), low_size - 1 );
		let bilinear = select( 1.0 - f.x, f.x, o.x == 1 ) * select( 1.0 - f.y, f.y, o.y == 1 );
		let past = textureLoad( history_depth_in, q, 0 ).y;
		let difference = abs( log( max( past, 1e-3 ) ) - expected );
		let w = bilinear * saturate( 1.0 - ( difference - 0.06 ) * 10.0 );
		history += textureLoad( history_in, q, 0 ) * w;
		weight_sum += w;
		bilinear_sum += bilinear;
	}
	if ( weight_sum < 1e-3 ) {
		textureStore( history_out, ip, current );   // newly uncovered: no matching history
		return;
	}
	history /= weight_sum;
	// clamp the history to this frame's 3 x 3 neighbourhood (stops ghosting)
	var low = current;
	var high = current;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let q = clamp( ip + vec2i( x, y ), vec2i( 0 ), low_size - 1 );
			let c = textureLoad( march_in, q, 0 );
			low = min( low, c );
			high = max( high, c );
		}
	}
	history = clamp( history, low, high );
	let confidence = saturate( weight_sum / max( bilinear_sum, 1e-4 ) );
	textureStore( history_out, ip, mix( history, current, mix( 0.5, 0.12, confidence ) ) );
}

// Sky dimming: the average light under the clouds (the whole cloud shadow map, 64 x 64 samples)
// darkens the sky irradiance the ground, rocks and water are lit by. Runs right after cs_shadow,
// and after the sky irradiance was rebuilt for this frame, so it never dims twice.
var<workgroup> light_sum : array<f32, 256>;

@compute @workgroup_size( 256 )
fn cs_cover( @builtin( local_invocation_index ) i : u32 ) {
	let size = textureDimensions( cloud_shadow_map );
	let cell = vec2u( i % 16u, i / 16u ) * 4u;
	var light = 0.0;
	for ( var y = 0u; y < 4u; y++ ) {
		for ( var x = 0u; x < 4u; x++ ) {
			let coord = ( cell + vec2u( x, y ) ) * size / 64u + size / 128u;
			light += textureLoad( cloud_shadow_map, coord, 0 ).r;
		}
	}
	light_sum[ i ] = light / 16.0;
	workgroupBarrier();
	for ( var stride = 128u; stride > 0u; stride = stride / 2u ) {
		if ( i < stride ) {
			light_sum[ i ] += light_sum[ i + stride ];
		}
		workgroupBarrier();
	}
	if ( i == 0u ) {
		let average = light_sum[ 0 ] / 256.0;
		let dim = 1.0 - clouds.sky_dimming * ( 1.0 - average );
		irradiance_rw[ 0 ] = vec4f( irradiance_rw[ 0 ].rgb * dim, irradiance_rw[ 0 ].a );
	}
}
