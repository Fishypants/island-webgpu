// ---------------------------------------------------------------------------
// Background for the early phases: the physically based sky with the sun disk,
// and the placeholder sea (sky/placeholder_water.wgsl) wherever no terrain was
// drawn, with aerial perspective. Drawn after the terrain as a fullscreen
// triangle at the far plane, so the depth test keeps it behind the terrain.
// Renders HDR radiance; tone mapping happens in post/tonemap.wgsl.
//
// Replaced piece by piece as the ocean and clouds arrive.
// ---------------------------------------------------------------------------

// #include sky/placeholder_water.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 2 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var lut_sampler : sampler;
@group( 0 ) @binding( 4 ) var<storage, read> irradiance : array<vec4f, 2>;

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

@fragment
fn fs_main( @builtin( position ) frag : vec4f ) -> @location( 0 ) vec4f {
	// view ray and camera position on the planet (km, planet-centred, for the atmosphere)
	let rd = view_ray( frag.xy, frame.resolution, frame.inv_view_proj );
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, cam_km.y + ATMO_RG, cam_km.z );

	// sea hit against the flat sea-level plane, in camera-relative metres.
	// (Intersecting the planet sphere in km is too imprecise here: at 6360 km from the
	// planet centre a 32-bit float only resolves about half a metre.)
	var t_sea_m = -1.0;
	if ( rd.y < 0.0 && frame.cam_pos.y > 0.0 ) {
		t_sea_m = -frame.cam_pos.y / rd.y;
	}

	var color = vec3f( 0.0 );
	if ( t_sea_m > 0.0 ) {
		// open sea beyond the terrain: deep water under the surface, seen through the atmosphere
		let sea = water_surface( rd, P0, vec3f( 0.0 ), 1e4, frame.sun_dir, frame.sun_illum, frame.haze, irradiance[ 0 ].rgb, transmittance_lut, multiscatter_lut, lut_sampler );
		let sky = atmo_integrate( P0, rd, t_sea_m * 0.001, frame.sun_dir, frame.sun_illum, frame.haze, 32, transmittance_lut, multiscatter_lut, lut_sampler );
		color = sky.radiance + sky.transmittance * sea;
	} else {
		// sky, plus the sun disk with limb darkening
		let t_top = max( ray_sphere( P0, rd, ATMO_RT ), 0.0 );
		let sky = atmo_integrate( P0, rd, t_top, frame.sun_dir, frame.sun_illum, frame.haze, 32, transmittance_lut, multiscatter_lut, lut_sampler );
		color = sky.radiance;
		let angle = acos( clamp( dot( rd, frame.sun_dir ), -1.0, 1.0 ) );
		if ( angle < frame.sun_radius * 1.3 ) {
			let x = saturate( angle / frame.sun_radius );
			let limb = 1.0 - 0.6 * ( 1.0 - sqrt( max( 0.0, 1.0 - x * x ) ) );
			let edge = 1.0 - smoothstep( 0.92, 1.08, angle / frame.sun_radius );
			color += frame.sun_illum * atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, lut_sampler ) * 1500.0 * limb * edge;
		}
	}
	return vec4f( min( color, vec3f( 6e4 ) ), 1.0 );
}
