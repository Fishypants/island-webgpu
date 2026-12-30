// ---------------------------------------------------------------------------
// Terrain data shared by every shader that reads the terrain: the TerrainInfo
// uniform layout (packed in island/terrain.js, writeTerrainInfo) and height
// lookups from the r32float height texture.
//
// The height texture is read with textureLoad and filtered by hand, because
// 32-bit float textures are not filterable without an optional GPU feature.
// Texel (i, j) covers world xz = ( i, j ) * cell_size - terrain_size / 2 to the next texel;
// its centre is at + cell_size / 2.
// ---------------------------------------------------------------------------

struct TerrainInfo {
	terrain_size : f32,     // metres per side
	resolution : f32,       // texels per side
	cell_size : f32,        // metres per texel
	mask_view : f32,        // debug mask to display (0 = normal shading)
	patch_quads : f32,      // quads per side of one terrain patch
	morph_start : f32,      // morphing starts at this fraction of a LOD range
	shadows : f32,          // 1 = heightfield sun shadows on
	finest_quad : f32,      // metres: quad size at the finest LOD level
	lod_ranges : array<vec4f, 2>,   // distance range of each LOD level (8 levels), metres
	reef : vec4f,           // reef displacement: amount (metres), size (metres), -, -
	wet_heights : vec4f,    // wet ground (lib/wetness.wgsl), metres: start, fully wet, end, edge variation
	wet_look : vec4f,       // darkening (0 .. 1), roughness, -, -
	breakup : vec4f,        // material repeat (lib/material_sampling.wgsl): patch size (metres), blend width, -, -
}

// The shore distance mask (mask b alpha, 8 bits): metres from the coast (+ inland, - at sea),
// 0.5 at the coast, covering +- SHORE_MASK_RANGE / 2 (about 1.6 m per step). Written by the
// terrain generator, read by the terrain, scatter, reflection and shore map shaders.
const SHORE_MASK_RANGE : f32 = 400.0;

fn shore_mask_encode( metres : f32 ) -> f32 {
	return saturate( 0.5 + metres / SHORE_MASK_RANGE );
}

fn shore_mask_decode( value : f32 ) -> f32 {
	return ( value - 0.5 ) * SHORE_MASK_RANGE;
}

// The height of the beach at the foot of the cliffs (terrain_gen.wgsl cs_beach_height), in 8 bits:
// -2 .. 6 metres, 0 = none there.
const NO_BEACH : f32 = -2.0;

fn beach_encode( metres : f32 ) -> f32 {
	return saturate( ( metres + 2.0 ) / 8.0 );
}

fn beach_decode( value : f32 ) -> f32 {
	return value * 8.0 - 2.0;
}

// Range of LOD level `level` (0 = finest).
fn terrain_lod_range( info : TerrainInfo, level : u32 ) -> f32 {
	return info.lod_ranges[ level / 4u ][ level % 4u ];
}

// Height at a world xz position (metres), bilinear between texel centres, clamped at the edges.
fn terrain_height( height_map : texture_2d<f32>, info : TerrainInfo, xz : vec2f ) -> f32 {
	let texel = ( xz + info.terrain_size * 0.5 ) / info.cell_size - 0.5;
	let base = floor( texel );
	let f = texel - base;
	let last = i32( info.resolution ) - 1;
	let x0 = clamp( i32( base.x ), 0, last );
	let y0 = clamp( i32( base.y ), 0, last );
	let x1 = clamp( i32( base.x ) + 1, 0, last );
	let y1 = clamp( i32( base.y ) + 1, 0, last );
	let h00 = textureLoad( height_map, vec2i( x0, y0 ), 0 ).x;
	let h10 = textureLoad( height_map, vec2i( x1, y0 ), 0 ).x;
	let h01 = textureLoad( height_map, vec2i( x0, y1 ), 0 ).x;
	let h11 = textureLoad( height_map, vec2i( x1, y1 ), 0 ).x;
	return mix( mix( h00, h10, f.x ), mix( h01, h11, f.x ), f.y );
}

// Surface normal from height differences one texel apart.
fn terrain_normal( height_map : texture_2d<f32>, info : TerrainInfo, xz : vec2f ) -> vec3f {
	let e = info.cell_size;
	let left = terrain_height( height_map, info, xz - vec2f( e, 0.0 ) );
	let right = terrain_height( height_map, info, xz + vec2f( e, 0.0 ) );
	let back = terrain_height( height_map, info, xz - vec2f( 0.0, e ) );
	let front = terrain_height( height_map, info, xz + vec2f( 0.0, e ) );
	return normalize( vec3f( left - right, 2.0 * e, back - front ) );
}

// Texture coordinates (0..1) of a world xz position, for sampling the mask textures.
fn terrain_uv( info : TerrainInfo, xz : vec2f ) -> vec2f {
	return ( xz + info.terrain_size * 0.5 ) / info.terrain_size;
}

// Soft sun shadow from the heightfield: march toward the sun and see how close the ray passes
// over the ground. Returns 1 in full light, 0 in full shadow.
fn terrain_shadow( height_map : texture_2d<f32>, info : TerrainInfo, start : vec3f, sun_dir : vec3f ) -> f32 {
	var light = 1.0;
	var t = 0.2;
	for ( var i = 0; i < 32; i++ ) {
		let p = start + sun_dir * t;
		if ( p.y > 104.0 ) {
			break;
		}
		let clearance = p.y - terrain_height( height_map, info, p.xz );
		light = min( light, saturate( clearance / ( t * 0.04 ) ) );
		if ( light <= 0.0 ) {
			break;
		}
		t *= 1.22;
	}
	return light;
}
