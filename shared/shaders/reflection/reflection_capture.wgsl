// ---------------------------------------------------------------------------
// Reflection cubemap capture: one face of a low resolution cube around the camera,
// holding the sky and the terrain (no rocks or other objects). The water reflects
// it wherever screen-space reflections find nothing (ocean/ocean_render.wgsl).
//
// Drawn as a fullscreen triangle per face. Each pixel follows its view ray:
//	1. the terrain: marched over the heightfield (steps grow with the height above the
//	   ground, then refined), shaded simply: every terrain material weighted by its rules
//	   (terrain/terrain_rules.wgsl) and read from a small mip (its average colour), lit by the
//	   sun with the heightfield shadow and by the sky
//	2. the sea, where the ray reaches sea level first: deep water with the sky reflected
//	   (sky/placeholder_water.wgsl)
//	3. otherwise the sky (no sun disk: the water draws its own sun glint), with the clouds in it
//	   (a cheap march: clouds/cloud_model.wgsl cloud_sky)
//	then the atmosphere between the capture point and what was hit.
//
// Cube face directions follow the WebGPU cube convention (same as D3D / OpenGL):
// face 0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z; texel row 0 is the top.
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl
// #include lib/noise.wgsl
// #include sky/placeholder_water.wgsl
// #include terrain/terrain_rules.wgsl
// #include clouds/cloud_model.wgsl
// #include lib/cloud_shadow.wgsl

struct Capture {
	position : vec3f,     // capture point (world metres)
	face : f32,           // cube face 0..5
	size : f32,           // face size in pixels
	shadows : f32,        // 1 = heightfield sun shadows
	pad0 : f32,
	pad1 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 2 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var mask_a : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var mask_b : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 7 ) var lut_sampler : sampler;
@group( 0 ) @binding( 8 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 9 ) var<uniform> materials : TerrainMaterials;
@group( 0 ) @binding( 10 ) var albedo_array : texture_2d_array<f32>;
@group( 0 ) @binding( 11 ) var material_sampler : sampler;
@group( 0 ) @binding( 12 ) var<uniform> capture : Capture;
// the clouds (island/clouds.js): in the sky of the cube, and their shadows on the terrain
@group( 0 ) @binding( 15 ) var<uniform> clouds : CloudParams;
@group( 0 ) @binding( 16 ) var shape_noise : texture_3d<f32>;
@group( 0 ) @binding( 17 ) var detail_noise : texture_3d<f32>;
@group( 0 ) @binding( 18 ) var weather_map : texture_2d<f32>;
@group( 0 ) @binding( 19 ) var curl_map : texture_2d<f32>;   // declared for cloud_model.wgsl; unused here (no curl in the cheap march), so not bound
@group( 0 ) @binding( 20 ) var noise_sampler : sampler;
@group( 0 ) @binding( 21 ) var cloud_shadow_map : texture_2d<f32>;

const MARCH_STEPS : i32 = 160;
const REFINE_STEPS : i32 = 6;
const AVERAGE_MIP : f32 = 7.0;    // a 1024 material at mip 7 is 8 x 8: close to its average colour

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

// View direction of a pixel of a cube face.
fn face_direction( pixel : vec2f, face : u32, size : f32 ) -> vec3f {
	let s = pixel.x / size * 2.0 - 1.0;
	let t = pixel.y / size * 2.0 - 1.0;
	var d = vec3f( 0.0 );
	switch face {
		case 0u: { d = vec3f( 1.0, -t, -s ); }
		case 1u: { d = vec3f( -1.0, -t, s ); }
		case 2u: { d = vec3f( s, 1.0, t ); }
		case 3u: { d = vec3f( s, -1.0, -t ); }
		case 4u: { d = vec3f( s, -t, 1.0 ); }
		default: { d = vec3f( -s, -t, -1.0 ); }
	}
	return normalize( d );
}

// Distance along the ray to the terrain, or -1 when it misses (leaves the terrain square or rises above it).
fn march_terrain( origin : vec3f, rd : vec3f ) -> f32 {
	let half_size = info.terrain_size * 0.5;
	var t = 0.0;
	var previous_t = 0.0;
	for ( var i = 0; i < MARCH_STEPS; i++ ) {
		let p = origin + rd * t;
		if ( abs( p.x ) > half_size || abs( p.z ) > half_size || ( p.y > 400.0 && rd.y > 0.0 ) || p.y < -200.0 ) {
			return -1.0;
		}
		let above = p.y - terrain_height( height_map, info, p.xz );
		if ( above < 0.0 ) {
			// went under: refine between the last point above and this one
			var lo = previous_t;
			var hi = t;
			for ( var k = 0; k < REFINE_STEPS; k++ ) {
				let mid = ( lo + hi ) * 0.5;
				let q = origin + rd * mid;
				if ( q.y - terrain_height( height_map, info, q.xz ) < 0.0 ) {
					hi = mid;
				} else {
					lo = mid;
				}
			}
			return hi;
		}
		previous_t = t;
		t += clamp( above * 0.5, 0.5 + t * 0.004, 40.0 );
	}
	return -1.0;
}

// Average colour of the terrain materials covering a point, by their rules.
fn terrain_colour( world : vec3f ) -> vec3f {
	let uv = terrain_uv( info, world.xz );
	let masks_a = textureSampleLevel( mask_a, lut_sampler, uv, 0.0 );
	let masks_b = textureSampleLevel( mask_b, lut_sampler, uv, 0.0 );
	let slope_degrees = overgrown_slope( world, masks_a.x * 90.0 );
	let shore_metres = shore_mask_decode( masks_b.w );
	var colour = vec3f( 0.0 );
	var total = 0.0;
	for ( var i = 0u; i < materials.count; i++ ) {
		var w = material_weight( i, world, slope_degrees, shore_metres, masks_b.x, masks_a.z, masks_a.y, 0.0 );   // no reef mask here (the reef is under water)
		if ( i == 0u ) {
			w += 1e-3;
		}
		if ( w > 0.01 ) {
			let tile = max( materials.rules[ i ].extra.w, 0.05 );
			colour += textureSampleLevel( albedo_array, material_sampler, world.xz / tile, i32( i ), AVERAGE_MIP ).rgb * w;
			total += w;
		}
	}
	return colour / max( total, 1e-5 );
}

@fragment
fn fs_main( @builtin( position ) frag : vec4f ) -> @location( 0 ) vec4f {
	let rd = face_direction( frag.xy, u32( capture.face ), capture.size );
	let origin = capture.position;
	let origin_km = origin * 0.001;
	let P0 = vec3f( origin_km.x, origin_km.y + ATMO_RG, origin_km.z );
	let sky_irradiance = irradiance[ 0 ].rgb;

	// what the ray meets first: terrain, the sea or the sky
	var t_sea = -1.0;
	if ( rd.y < 0.0 && origin.y > 0.0 ) {
		t_sea = -origin.y / rd.y;
	}
	var t_ground = march_terrain( origin, rd );
	if ( t_ground > 0.0 && origin.y + rd.y * t_ground < 0.0 && t_sea > 0.0 ) {
		t_ground = -1.0;   // the terrain is under the sea there: the sea surface comes first
	}

	var colour = vec3f( 0.0 );
	var distance = 0.0;
	if ( t_ground > 0.0 ) {
		let world = origin + rd * t_ground;
		distance = t_ground;
		let n = terrain_normal( height_map, info, world.xz );
		let albedo = terrain_colour( world );
		let P = vec3f( world.x * 0.001, world.y * 0.001 + ATMO_RG, world.z * 0.001 );
		let sun_t = atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler );
		var shadow = 1.0;
		if ( capture.shadows > 0.5 && frame.sun_dir.y > 0.0 ) {
			shadow = terrain_shadow( height_map, info, world + n * 0.2, frame.sun_dir );
		}
		shadow *= cloud_shadow( world, frame.sun_dir );
		let sun = frame.sun_illum * sun_t * shadow * saturate( dot( n, frame.sun_dir ) );
		colour = albedo / PI * ( sun + sky_irradiance * PI * ( 0.6 + 0.4 * n.y ) );
	} else if ( t_sea > 0.0 ) {
		distance = t_sea;
		colour = water_surface( rd, P0, vec3f( 0.0 ), 1e4, frame.sun_dir, frame.sun_illum, frame.haze, sky_irradiance, transmittance_lut, multiscatter_lut, lut_sampler );
	} else {
		let t_top = max( ray_sphere( P0, rd, ATMO_RT ), 0.0 );
		let sky = atmo_integrate( P0, rd, t_top, frame.sun_dir, frame.sun_illum, frame.haze, 24, transmittance_lut, multiscatter_lut, lut_sampler );
		let cloud = cloud_sky( origin_km, rd, 32 );
		return vec4f( min( sky.radiance * cloud.a + cloud.rgb, vec3f( 6e4 ) ), 1.0 );
	}
	// atmosphere between the capture point and what was hit
	let air = atmo_integrate( P0, rd, distance * 0.001, frame.sun_dir, frame.sun_illum, frame.haze, 12, transmittance_lut, multiscatter_lut, lut_sampler );
	colour = air.radiance + air.transmittance * colour;
	return vec4f( min( colour, vec3f( 6e4 ) ), 1.0 );
}

// ---- blur levels: each mip is a 2 x 2 average of the one above (rough water reads the blurrier ones) ----

@group( 0 ) @binding( 13 ) var mip_in : texture_2d_array<f32>;
@group( 0 ) @binding( 14 ) var mip_out : texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size( 8, 8, 1 )
fn cs_downsample( @builtin( global_invocation_id ) id : vec3u ) {
	let size = textureDimensions( mip_out );
	if ( id.x >= size.x || id.y >= size.y ) {
		return;
	}
	let source = id.xy * 2u;
	var sum = vec4f( 0.0 );
	for ( var j = 0u; j < 2u; j++ ) {
		for ( var i = 0u; i < 2u; i++ ) {
			sum += textureLoad( mip_in, source + vec2u( i, j ), id.z, 0 );
		}
	}
	textureStore( mip_out, id.xy, id.z, sum * 0.25 );
}
