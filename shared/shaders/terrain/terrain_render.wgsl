// ---------------------------------------------------------------------------
// Terrain rendering (CDLOD). Each instance is one square patch of the quadtree
// chosen on the CPU (island/terrain.js, selectTerrainNodes). The vertex shader
// builds the patch grid from the vertex index, morphs vertices toward the next
// coarser grid as they approach the edge of their LOD range (so neighbouring
// levels meet without cracks or popping), and reads heights from the texture. On the reef it then
// pushes vertices in or out along the ground's normal by a 3D noise (plus a little sideways), so
// the rock swells and caves in: lips and undercuts on the sides, bumps on top. The reef mask scales
// it, so it fades out where the reef meets the seabed. Shading keeps using the undisplaced ground
// (so the displacement stays subtle and every LOD agrees).
//
// Shading (fragment shader), per pixel:
//	1. every terrain material gets a weight from its rules (height, slope, shoreline
//	   distance, wetness, flow, curvature, reef) times breakup noise
//	2. the four strongest are sampled: two copies, one of them moved, and a noise mask
//	   that shows either (so the tile repeat is hard to see), triplanar on steep slopes,
//	   and a larger-scale copy blended in with distance
//	3. they are mixed by height blending (each material's height map decides which shows)
//	   and the beach fades up into the foot of the cliffs (sand_cover)
//	4. macro colour variation, wetness at the shore (lib/wetness.wgsl), then PBR lighting: sun (the darker of the heightfield shadow and
//	   the object shadow cascades), sky, AO bake
//	5. aerial perspective on top (the sea is drawn over the scene afterwards: island/ocean.js)
// A debug mode colours the terrain by any generated mask, or by the dominant material.
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl
// #include lib/noise.wgsl
// #include lib/noise3d.wgsl
// #include lib/reef_displace.wgsl
// #include lib/pbr.wgsl
// #include lib/material_sampling.wgsl
// #include lib/wetness.wgsl
// #include lib/shadows.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl
// #include lib/sky_voxels.wgsl
// #include sky/placeholder_water.wgsl
// #include terrain/terrain_rules.wgsl

const SAMPLED_MATERIALS : u32 = 4u;

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 2 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var mask_a : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var mask_b : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var ao_map : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var<storage, read> nodes : array<vec4f>;   // x, z = patch corner, z = size, w = LOD level
@group( 0 ) @binding( 7 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var lut_sampler : sampler;
@group( 0 ) @binding( 10 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 11 ) var<uniform> materials : TerrainMaterials;
@group( 0 ) @binding( 12 ) var albedo_array : texture_2d_array<f32>;
@group( 0 ) @binding( 13 ) var normal_array : texture_2d_array<f32>;
@group( 0 ) @binding( 14 ) var orm_array : texture_2d_array<f32>;
@group( 0 ) @binding( 15 ) var height_array : texture_2d_array<f32>;
@group( 0 ) @binding( 16 ) var material_sampler : sampler;
@group( 0 ) @binding( 17 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 18 ) var shadow_map : texture_depth_2d_array;
@group( 0 ) @binding( 19 ) var shadow_sampler : sampler_comparison;
@group( 0 ) @binding( 20 ) var cloud_shadow_map : texture_2d<f32>;   // island/clouds.js (lib/cloud_shadow.wgsl)
@group( 0 ) @binding( 21 ) var<uniform> caustics : CausticsParams;   // lib/caustics.wgsl
@group( 0 ) @binding( 22 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 23 ) var caustics_sampler : sampler;
@group( 0 ) @binding( 24 ) var<uniform> sky_voxels : SkyVoxels;         // lib/sky_voxels.wgsl
@group( 0 ) @binding( 25 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 26 ) var sky_ground_map : texture_2d<f32>;

struct VertexOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) world : vec3f,   // the undisplaced ground (shading reads masks and normals there)
	@location( 1 ) displaced_slope : vec2f,   // slope of the material displacement (rise per metre along x, z)
}

// Material displacement: near the camera, each material's height map pushes the ground along its
// normal by its rule's displacement (metres), the pattern displacement_scale times the material's
// tile size (1 = exactly the texture that is drawn).
// Flat ground is pushed up, with the height map laid from above. Walls (from 30 to 45 degrees) are
// pushed both ways around where they are, so cracks go in as far as slabs come out, with the height
// map laid from the sides like their texture (sample_material_world).
// Each fades out over its own distances: the mesh has 0.1 m quads within 19 m, 0.2 m within 38 m and
// so on, and a cliff's slabs are large enough to show on much coarser ones.
const DISPLACE_FADE_FLAT : vec2f = vec2f( 22.0, 34.0 );
const DISPLACE_FADE_WALL : vec2f = vec2f( 60.0, 90.0 );
const WALL_EDGE : f32 = 0.7;             // metres: the pushes grow from nothing at the edge of a wall over this
const MATERIAL_TEXELS : f32 = 1024.0;    // MATERIAL_SIZE in island/terrain_materials.js

// How much triplanar mapping the ground gets: 0 = laid from above .. 1 = full (cliffs).
fn triplanar_amount( n : vec3f ) -> f32 {
	return smoothstep( cos( radians( materials.triplanar_slope - 6.0 ) ), cos( radians( materials.triplanar_slope + 6.0 ) ), n.y );
}

// The displacement at a point of the ground (x = metres along its normal n) and, on flat ground, its
// slope (y, z = rise per metre along x and z), from every material by its rule weight. Walls get no
// slope: their texture has the same bumps in its normal map. spacing (metres) picks the height map's
// mip so detail finer than the mesh fades away instead of crawling.
fn material_displacement( world : vec3f, n : vec3f, distance : f32, spacing : f32 ) -> vec3f {
	let uv = terrain_uv( info, world.xz );
	let masks_a = textureSampleLevel( mask_a, lut_sampler, uv, 0.0 );
	let slope_degrees = masks_a.x * 90.0;
	let wall = smoothstep( 30.0, 45.0, slope_degrees );
	let flat_reach = 1.0 - smoothstep( DISPLACE_FADE_FLAT.x, DISPLACE_FADE_FLAT.y, distance );
	let wall_reach = 1.0 - smoothstep( DISPLACE_FADE_WALL.x, DISPLACE_FADE_WALL.y, distance );
	// the part of the points around that are wall: 0 out on flat ground, about half at the foot and top
	// edge of a wall, 1 well inside it. Both pushes come down to nothing at the edge, where one
	// would otherwise jump to the other and leave a row of teeth
	var around = 0.0;
	if ( flat_reach > 0.0 || ( wall > 0.0 && wall_reach > 0.0 ) ) {
		let e = WALL_EDGE / info.terrain_size;
		let points = array<vec2f, 8>( vec2f( e, 0.0 ), vec2f( -e, 0.0 ), vec2f( 0.0, e ), vec2f( 0.0, -e ), vec2f( e, e ) * 0.7, vec2f( -e, e ) * 0.7, vec2f( e, -e ) * 0.7, vec2f( -e, -e ) * 0.7 );
		for ( var k = 0; k < 8; k++ ) {
			around += smoothstep( 30.0, 45.0, textureSampleLevel( mask_a, lut_sampler, uv + points[ k ], 0.0 ).x * 90.0 ) / 8.0;
		}
	}
	let flat_part = ( 1.0 - wall ) * flat_reach * ( 1.0 - smoothstep( 0.0, 0.4, around ) );
	let wall_part = wall * wall_reach * smoothstep( 0.45, 0.95, around );
	if ( flat_part + wall_part <= 0.0 ) {
		return vec3f( 0.0 );
	}
	let masks_b = textureSampleLevel( mask_b, lut_sampler, uv, 0.0 );
	let ao_reef = textureSampleLevel( ao_map, lut_sampler, uv, 0.0 );
	let reef = ao_reef.y;
	let shore_metres = shore_mask_decode( masks_b.w );
	// the rock's push grows over the blend from the beach into a cliff
	let buried = select( 0.0, 1.0 - smoothstep( 0.05, 0.4 + materials.sand_blend, world.y - beach_decode( ao_reef.z ) ), ao_reef.z > 0.0 && materials.sand_material >= 0.0 );
	var weights = array<f32, 8>( 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 );
	var total = 0.0;
	let rule_slope = overgrown_slope( world, slope_degrees );
	for ( var i = 0u; i < materials.count; i++ ) {
		var w = max( material_weight( i, world, rule_slope, shore_metres, masks_b.x, masks_a.z, masks_a.y, reef ), 0.0 );
		if ( i == 0u ) {
			w += 1e-3;
		}
		w = mix( w, select( 0.0, 1.0, i == u32( max( materials.sand_material, 0.0 ) ) ), buried );
		weights[ i ] = w;
		total += w;
	}
	// the same two copies and the same projections as the shading (lib/material_sampling.wgsl), so
	// bumps and colour match
	let second = second_copy_amount( world, info.breakup );
	let steep = triplanar_amount( n );
	var axis = pow( abs( n ), vec3f( 4.0 ) );
	axis /= max( axis.x + axis.y + axis.z, 1e-5 );
	let sides = vec3f( axis.x * steep, mix( 1.0, axis.y, steep ), axis.z * steep );   // from x, from above, from z
	var result = vec3f( 0.0 );
	for ( var i = 0u; i < materials.count; i++ ) {
		let rule = materials.rules[ i ];
		let amount = rule.extra2.y * weights[ i ] / max( total, 1e-5 );
		if ( amount < 0.002 ) {
			continue;
		}
		let size = rule.extra.w * rule.extra2.z;
		let lod = log2( max( spacing * MATERIAL_TEXELS / size, 1.0 ) );
		let layer = i32( i );
		for ( var k = 0; k < 2; k++ ) {
			let share = amount * select( 1.0 - second, second, k == 1 );
			if ( share <= 0.0 ) {
				continue;
			}
			let moved = SECOND_COPY * f32( k );
			if ( flat_part > 0.0 ) {
				let uv_k = world.xz / size + moved;
				let h = textureSampleLevel( height_array, material_sampler, uv_k, layer, lod ).r;
				let hx = textureSampleLevel( height_array, material_sampler, uv_k + vec2f( spacing / size, 0.0 ), layer, lod ).r;
				let hz = textureSampleLevel( height_array, material_sampler, uv_k + vec2f( 0.0, spacing / size ), layer, lod ).r;
				result += share * flat_part * vec3f( h, ( hx - h ) / spacing, ( hz - h ) / spacing );
			}
			if ( wall_part > 0.0 ) {
				let h_x = textureSampleLevel( height_array, material_sampler, world.zy / size + moved, layer, lod ).r;
				let h_top = textureSampleLevel( height_array, material_sampler, world.xz / size + moved, layer, lod ).r;
				let h_z = textureSampleLevel( height_array, material_sampler, world.xy / size + moved, layer, lod ).r;
				let h = dot( vec3f( h_x, h_top, h_z ), sides ) / max( sides.x + sides.y + sides.z, 1e-5 );
				result.x += share * wall_part * ( h - 0.5 );
			}
		}
	}
	return result;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> VertexOut {
	let node = nodes[ instance_index ];
	let quads = u32( info.patch_quads );
	// which quad of the patch, and which corner of its two triangles
	let quad = vertex_index / 6u;
	let corner = vertex_index % 6u;
	let corners = array<vec2f, 6>( vec2f( 0.0, 0.0 ), vec2f( 1.0, 0.0 ), vec2f( 0.0, 1.0 ), vec2f( 1.0, 0.0 ), vec2f( 1.0, 1.0 ), vec2f( 0.0, 1.0 ) );
	let grid = vec2f( f32( quad % quads ), f32( quad / quads ) ) + corners[ corner ];
	let quad_size = node.z / info.patch_quads;
	var xz = node.xy + grid * quad_size;

	// morph toward the coarser grid near the far end of this level's range:
	// odd vertices slide onto their even neighbours, so the edge matches the next level exactly
	let range = terrain_lod_range( info, u32( node.w ) );
	let first_height = terrain_height( height_map, info, xz );
	let distance = length( vec3f( xz.x, first_height, xz.y ) - frame.cam_pos );
	let morph = saturate( ( distance - range * info.morph_start ) / ( range * ( 1.0 - info.morph_start ) ) );
	let morphed_grid = grid - fract( grid * 0.5 ) * 2.0 * morph;
	xz = node.xy + morphed_grid * quad_size;

	let world = vec3f( xz.x, terrain_height( height_map, info, xz ), xz.y );
	// reef displacement (lib/reef_displace.wgsl; the scatter places objects with the same function)
	var shown = world;
	if ( info.reef.x > 0.0 ) {
		let reef = textureSampleLevel( ao_map, lut_sampler, terrain_uv( info, xz ), 0.0 ).y;
		if ( reef > 0.0 ) {
			shown += reef_offset( world, terrain_normal( height_map, info, xz ), reef, info );
		}
	}
	// material displacement, close to the camera only. Everything here depends only on where the
	// vertex ends up (never on its patch's level), so neighbouring patches of different levels
	// displace their shared edge exactly alike: no cracks. The mip follows the mesh spacing
	// expected at that distance (0.1 m quads within the finest level's range, doubling beyond).
	var displaced_slope = vec2f( 0.0 );
	let final_distance = length( world - frame.cam_pos );
	if ( final_distance < DISPLACE_FADE_WALL.y ) {
		let spacing = info.finest_quad * max( final_distance / ( terrain_lod_range( info, 0u ) * info.morph_start ), 1.0 );
		let n = terrain_normal( height_map, info, xz );
		let d = material_displacement( world, n, final_distance, spacing );
		shown += n * d.x;
		displaced_slope = d.yz;
	}
	var out : VertexOut;
	out.position = frame.view_proj * vec4f( shown - frame.cam_pos, 1.0 );
	out.world = world;
	out.displaced_slope = displaced_slope;
	return out;
}

// Ramp for showing a 0..1 mask: dark blue, teal, green, yellow.
fn mask_ramp( v : f32 ) -> vec3f {
	let c0 = vec3f( 0.05, 0.05, 0.25 );
	let c1 = vec3f( 0.05, 0.45, 0.55 );
	let c2 = vec3f( 0.35, 0.75, 0.25 );
	let c3 = vec3f( 1.0, 0.9, 0.2 );
	let t = saturate( v ) * 3.0;
	if ( t < 1.0 ) {
		return mix( c0, c1, t );
	}
	if ( t < 2.0 ) {
		return mix( c1, c2, t - 1.0 );
	}
	return mix( c2, c3, t - 2.0 );
}

// Diverging ramp for masks centred on 0.5 (curvature, shoreline): blue, white, red.
fn mask_diverging( v : f32 ) -> vec3f {
	if ( v < 0.5 ) {
		return mix( vec3f( 0.1, 0.25, 0.8 ), vec3f( 0.9 ), v * 2.0 );
	}
	return mix( vec3f( 0.9 ), vec3f( 0.85, 0.15, 0.1 ), ( v - 0.5 ) * 2.0 );
}

// One terrain material at a world position: planar from above, blended into triplanar on steep slopes.
fn sample_material( index : u32, world : vec3f, n : vec3f, dpx : vec3f, dpy : vec3f, far_mix : f32, second : f32 ) -> WorldSample {
	let rule = materials.rules[ index ];
	return sample_material_world( i32( index ), rule.extra.w, triplanar_amount( n ), second, world, n, dpx, dpy, far_mix );
}

// The blend from the beach into the cliffs: how much sand covers a point, 1 at the beach's height, fading
// to 0 sand_blend metres above it. climb = metres above the beach.
fn sand_cover( world : vec3f, climb : f32 ) -> f32 {
	// noise moves the fade up and down a little, so it is no level line
	let wander = noise_fractal( world.xz / 1.2, vec2f( 0.0 ), 613u, NOISE_PERLIN, FRACTAL_FBM, 2, 2.0, 0.5 ) * 0.25;
	return 1.0 - smoothstep( 0.0, 1.0, climb / max( materials.sand_blend, 0.05 ) + wander );
}

// A distinct colour per material index, for the "Materials" debug view.
fn material_colour( index : u32 ) -> vec3f {
	let t = f32( index ) * 0.137;
	return 0.5 + 0.45 * cos( 2.0 * PI * ( t + vec3f( 0.0, 0.33, 0.67 ) ) );
}

@fragment
fn fs_main( in : VertexOut ) -> @location( 0 ) vec4f {
	let world = in.world;
	let to_point = world - frame.cam_pos;
	let distance = length( to_point );
	let rd = to_point / distance;
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, cam_km.y + ATMO_RG, cam_km.z );
	let P = vec3f( world.x * 0.001, world.y * 0.001 + ATMO_RG, world.z * 0.001 );
	// screen-space derivatives of the world position, taken here in uniform control flow
	// (texture lookups below use explicit gradients, so they can sit inside loops and branches)
	let dpx = dpdx( world ) * frame.texture_scale;
	let dpy = dpdy( world ) * frame.texture_scale;

	// surface data
	// the ground's normal, tilted by the material displacement's slope (if any)
	var n = terrain_normal( height_map, info, world.xz );
	if ( any( in.displaced_slope != vec2f( 0.0 ) ) ) {
		n = normalize( n / max( n.y, 0.2 ) - vec3f( in.displaced_slope.x, 0.0, in.displaced_slope.y ) );
	}
	let uv = terrain_uv( info, world.xz );
	let masks_a = textureSampleLevel( mask_a, lut_sampler, uv, 0.0 );
	let masks_b = textureSampleLevel( mask_b, lut_sampler, uv, 0.0 );
	let ao_reef = textureSampleLevel( ao_map, lut_sampler, uv, 0.0 );
	let ao = ao_reef.x;
	let slope_degrees = masks_a.x * 90.0;
	let shore_metres = shore_mask_decode( masks_b.w );

	// 1. rule weights for every material, keeping the strongest SAMPLED_MATERIALS
	var top_index = array<u32, 4>( 0u, 0u, 0u, 0u );
	var top_weight = array<f32, 4>( -1.0, -1.0, -1.0, -1.0 );
	let rule_slope = overgrown_slope( world, slope_degrees );
	for ( var i = 0u; i < materials.count; i++ ) {
		var w = material_weight( i, world, rule_slope, shore_metres, masks_b.x, masks_a.z, masks_a.y, ao_reef.y );
		if ( i == 0u ) {
			w += 1e-3;   // the first material shows if no rule matches at all
		}
		// insert into the sorted top list
		var slot = 4u;
		for ( var k = 0u; k < SAMPLED_MATERIALS; k++ ) {
			if ( slot == 4u && w > top_weight[ k ] ) {
				slot = k;
			}
		}
		if ( slot < 4u ) {
			for ( var k = 3u; k > slot; k-- ) {
				top_weight[ k ] = top_weight[ k - 1u ];
				top_index[ k ] = top_index[ k - 1u ];
			}
			top_weight[ slot ] = w;
			top_index[ slot ] = i;
		}
	}

	// 2. sample the strongest materials, 3. height blend them
	let far_mix = smoothstep( 16.0, 120.0, distance ) * materials.distance_blend;
	let second = second_copy_amount( world, info.breakup );   // one mask for every material
	var samples : array<WorldSample, 4>;
	var blend_height = array<f32, 4>( -1e9, -1e9, -1e9, -1e9 );
	var highest = -1e9;
	var total_weight = 0.0;
	for ( var k = 0u; k < SAMPLED_MATERIALS; k++ ) {
		total_weight += max( top_weight[ k ], 0.0 );
	}
	for ( var k = 0u; k < SAMPLED_MATERIALS; k++ ) {
		let w = max( top_weight[ k ], 0.0 ) / max( total_weight, 1e-5 );
		if ( w < 0.02 ) {
			continue;
		}
		samples[ k ] = sample_material( top_index[ k ], world, n, dpx, dpy, far_mix, second );
		blend_height[ k ] = samples[ k ].height + w;
	}
	// soil and grass gather where the rock's own bumps face up, and leave its undersides bare. Rock is a
	// material that goes on walls (its rule reaches 90 degrees), ground cover one that does not
	let gather = materials.ledges * overgrown( world.y );
	if ( gather > 0.0 ) {
		var facing = 0.0;
		for ( var k = 3; k >= 0; k-- ) {
			if ( blend_height[ k ] > -1e8 && materials.rules[ top_index[ k ] ].slope.y >= 89.0 ) {
				let bump = samples[ k ].normal;
				facing = bump.y / max( length( bump ), 1e-5 ) - n.y;
			}
		}
		for ( var k = 0u; k < SAMPLED_MATERIALS; k++ ) {
			if ( blend_height[ k ] > -1e8 && materials.rules[ top_index[ k ] ].slope.y < 89.0 ) {
				blend_height[ k ] += gather * clamp( facing * 2.0, -0.6, 0.6 );
			}
		}
	}
	for ( var k = 0u; k < SAMPLED_MATERIALS; k++ ) {
		highest = max( highest, blend_height[ k ] );
	}
	var albedo = vec3f( 0.0 );
	var orm = vec3f( 0.0 );
	var detail_normal = vec3f( 0.0 );
	var mix_sum = 0.0;
	let depth = max( materials.height_blend_depth, 0.01 );
	for ( var k = 0u; k < SAMPLED_MATERIALS; k++ ) {
		let m = max( blend_height[ k ] - highest + depth, 0.0 );
		if ( m <= 0.0 ) {
			continue;
		}
		albedo += samples[ k ].albedo * m;
		orm += samples[ k ].orm * m;
		detail_normal += samples[ k ].normal * m;
		mix_sum += m;
	}
	albedo /= max( mix_sum, 1e-5 );
	orm /= max( mix_sum, 1e-5 );
	detail_normal /= max( mix_sum, 1e-5 );
	// the beach blends up into the cliffs (flat ground keeps the material its rules give it)
	var wet_point = world;
	if ( ao_reef.z > 0.0 && materials.sand_material >= 0.0 ) {
		let climb = max( world.y - beach_decode( ao_reef.z ), 0.0 );
		let sand = sand_cover( world, climb ) * smoothstep( 12.0, 22.0, slope_degrees );
		if ( sand > 0.0 ) {
			let s = sample_material( u32( materials.sand_material ), world, n, dpx, dpy, far_mix, second );
			albedo = mix( albedo, s.albedo, sand );
			orm = mix( orm, s.orm, sand );
			detail_normal = mix( detail_normal, s.normal, sand );
			// this sand is as wet as the beach it comes from, not as dry as its height would make it
			wet_point.y -= climb * sand;
		}
	}
	var shading_normal = normalize( detail_normal + n * 1e-4 );

	// 4. large-scale colour variation so wide areas do not look uniform
	let macro_noise = noise_fractal( world.xz / 56.0, vec2f( 0.0 ), 77u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.5 );
	albedo *= 1.0 + macro_noise * materials.macro_variation * vec3f( 1.0, 0.9, 0.75 );

	// wet at the shore
	let wet = wet_surface( albedo, shading_normal, orm.g, n, wet_point, info );
	albedo = wet.albedo;
	shading_normal = wet.normal;
	orm.g = wet.roughness;

	// debug views replace the material colour (and use the plain terrain normal)
	let view = u32( info.mask_view );
	if ( view != 0u ) {
		shading_normal = n;
		orm = vec3f( 1.0, 0.8, 0.0 );
		switch view {
			case 1u: { albedo = mask_ramp( masks_a.x ); }
			case 2u: { albedo = mask_diverging( masks_a.y ); }
			case 3u: { albedo = mask_ramp( masks_a.z ); }
			case 4u: { albedo = mask_ramp( masks_a.w ); }
			case 5u: { albedo = mask_ramp( masks_b.x ); }
			case 6u: { albedo = mask_ramp( masks_b.y ); }
			case 7u: { albedo = mask_ramp( masks_b.z ); }
			case 8u: { albedo = mask_diverging( masks_b.w ); }
			case 9u: { albedo = mask_ramp( saturate( ( world.y + 60.0 ) / 200.0 ) ); }
			case 10u: { albedo = vec3f( ao ); }
			case 11u: { albedo = material_colour( top_index[ 0 ] ); }
			case 12u: { albedo = mask_ramp( ao_reef.y ); }
			default: { albedo = vec3f( 0.3 ); }
		}
	}

	// lighting: sun (with heightfield shadow) + sky, PBR
	let sun_t = atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler );
	var shadow = 1.0;
	if ( info.shadows > 0.5 && frame.sun_dir.y > 0.0 ) {
		// start from the true height at this point, not the mesh: far away the mesh is coarse and
		// cuts below the heightmap in hollows, which would start the march underground (black blobs).
		// The lift grows a little with distance to cover the coarser detail there.
		let true_height = terrain_height( height_map, info, world.xz );
		let start = vec3f( world.x, max( world.y, true_height ), world.z ) + n * ( 0.12 + distance * 0.002 );
		shadow = terrain_shadow( height_map, info, start, frame.sun_dir );
		// objects (rocks) on the ground: the shadow cascades
		shadow = min( shadow, cascade_shadow( world - frame.cam_pos, n, distance ) );
	}
	// and the clouds
	let clouds = cloud_shadow( world, frame.sun_dir );
	shadow *= clouds;
	var surface : Surface;
	surface.albedo = albedo;
	surface.normal = shading_normal;
	surface.roughness = clamp( orm.g, 0.03, 1.0 );
	surface.metallic = saturate( orm.b );
	// the darker of the ground's own AO and the plants around (both know about the hills)
	surface.ao = min( ao, sky_visibility( world, n ) ) * mix( 1.0, orm.r, 0.8 );
	let view_dir = -rd;
	// under the water: the waves' light net (caustics) on the direct sunlight
	var colour = pbr_direct( surface, view_dir, frame.sun_dir, frame.sun_illum * sun_t * shadow * caustics_light( world ) ) + pbr_ambient( surface, view_dir, irradiance[ 0 ].rgb * PI );
	// sunlight thrown back by the leaves and ground around
	colour += albedo * bounced_sun( world, n ) * frame.sun_illum * sun_t * clouds * ao;
	if ( view == 10u ) {
		colour = albedo * irradiance[ 0 ].rgb * PI;   // AO view: unlit
	}

	// aerial perspective: the atmosphere between the camera and the point
	let sky = atmo_integrate( P0, rd, distance * 0.001, frame.sun_dir, frame.sun_illum, frame.haze, 12, transmittance_lut, multiscatter_lut, lut_sampler );
	colour = sky.radiance + sky.transmittance * colour;
	return vec4f( min( colour, vec3f( 6e4 ) ), 1.0 );
}
