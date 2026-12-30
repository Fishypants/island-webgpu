// ---------------------------------------------------------------------------
// Light from the leaf voxels: how much of the sky each place on the island sees past the plants,
// rocks and hills around it (sky_visibility), and the sunlight thrown back by the leaves and the
// ground around it (bounced_sun). Made by island/sky_voxels.js, used by the terrain, the rocks and
// the plants.
//
// The grid is SKY_VOXEL_CELLS x SKY_VOXEL_CELLS columns over the island. Its layers follow the
// ground: layer 0 is the first SKY_VOXEL_SIZE metres above it, and so on.
//
// The map holds SKY_VOXEL_BLOCKS blocks of layers, one above the other. Spherical harmonics, 2 bands:
//	0  the sky: w = how much is visible on average over all directions (0.5 on open ground, as the
//	   lower half is the ground), xyz = toward which side
//	1  the bounced sunlight: rgb = average over all directions; w = how much sun gets here
//	2  xyz = the side the bounced light comes from, compared with its average
//
// The including shader must declare:
//	sky_voxels     : uniform SkyVoxels
//	sky_voxel_map  : texture_3d<f32>   the blocks
//	sky_ground_map : texture_2d<f32>   x = height of the ground under each column (metres)
// ---------------------------------------------------------------------------

const SKY_VOXEL_CELLS : f32 = 256.0;    // as shared/renderer.js
const SKY_VOXEL_LAYERS : f32 = 16.0;
const SKY_VOXEL_BLOCKS : f32 = 3.0;
const SKY_VOXEL_SIZE : f32 = 1.5;       // metres

struct SkyVoxels {
	strength : f32,       // 0 = off, 1 = as worked out, more = darker
	view : f32,           // debug view: 0 off, 1 leaf voxels, 2 sky visibility, 3 sunlight, 4 bounced light
	leaf_density : f32,   // x how much light the leaves stop
	instances : f32,      // how many objects are stamped into the grid
	darkest : f32,        // what is left of the sky light in the deepest shade
	bounce : f32,         // x the bounced sunlight, 0 = off
	light_layer : f32,    // the layer cs_bounce works on this frame
	pad0 : f32,
}

// Texture coordinates of a world position: xy across the island, z up from the ground.
fn sky_voxel_uvw( world : vec3f, ground_map : texture_2d<f32>, linear : sampler ) -> vec3f {
	let uv = world.xz / ( SKY_VOXEL_CELLS * SKY_VOXEL_SIZE ) + 0.5;
	let ground = textureSampleLevel( ground_map, linear, uv, 0.0 ).x;
	return vec3f( uv, ( world.y - ground ) / ( SKY_VOXEL_LAYERS * SKY_VOXEL_SIZE ) );
}

// How much sky light reaches a surface facing n, compared with the same surface on open ground.
fn sky_seen( cell : vec4f, n : vec3f ) -> f32 {
	// the harmonics, spread over the half of the sky the surface faces
	let seen = max( cell.w + dot( cell.xyz, n ) * 2.0 / 3.0, 0.0 );
	let open = 0.5 + 0.5 * n.y;
	// some light also comes from everywhere around (0.25): surfaces that face down get only that
	return saturate( ( seen + 0.5 * cell.w ) / ( open + 0.25 ) );
}

// One of the map's blocks of layers at a place in the grid: 0 the sky, 1 the bounce's colour, 2 its side.
fn sky_voxel_block( uvw : vec3f, block : f32 ) -> vec4f {
	let layer = clamp( uvw.z * SKY_VOXEL_LAYERS, 0.5, SKY_VOXEL_LAYERS - 0.5 );
	return textureSampleLevel( sky_voxel_map, lut_sampler, vec3f( uvw.xy, ( layer + block * SKY_VOXEL_LAYERS ) / ( SKY_VOXEL_BLOCKS * SKY_VOXEL_LAYERS ) ), 0.0 );
}

// 1 inside the grid; 0 at its edges, above its top and under the sea.
fn sky_voxel_inside( uvw : vec3f, world : vec3f ) -> f32 {
	let border = min( min( uvw.x, 1.0 - uvw.x ), min( uvw.y, 1.0 - uvw.y ) );
	return smoothstep( 0.0, 0.04, border ) * ( 1.0 - smoothstep( 0.9, 1.1, uvw.z ) ) * smoothstep( -0.3, 0.3, world.y );
}

// The factor for the light of the sky at a point: 1 in the open, toward 0 deep inside the plants.
fn sky_visibility( world : vec3f, n : vec3f ) -> f32 {
	if ( sky_voxels.strength <= 0.0 ) {
		return 1.0;
	}
	// a little way out from the surface, so a plant does not count as standing in its own shade
	let uvw = sky_voxel_uvw( world + n * SKY_VOXEL_SIZE * 0.6, sky_ground_map, lut_sampler );
	let seen = sky_seen( sky_voxel_block( uvw, 0.0 ), n );
	let shade = mix( sky_voxels.darkest, 1.0, pow( max( seen, 0.001 ), sky_voxels.strength ) );
	return mix( 1.0, shade, sky_voxel_inside( uvw, world ) );
}

// The sunlight that leaves and ground around a point throw onto a surface facing n, for a sun of
// strength 1: multiply by the sun's colour (with the clouds' shadow) and the surface's albedo.
fn bounced_sun( world : vec3f, n : vec3f ) -> vec3f {
	if ( sky_voxels.bounce <= 0.0 || world.y < -0.3 ) {
		return vec3f( 0.0 );
	}
	let uvw = sky_voxel_uvw( world + n * SKY_VOXEL_SIZE * 0.6, sky_ground_map, lut_sampler );
	let colour = sky_voxel_block( uvw, 1.0 ).rgb;
	let side = sky_voxel_block( uvw, 2.0 ).xyz;
	return colour * max( 1.0 + dot( side, n ) * 2.0 / 3.0, 0.0 ) * sky_voxels.bounce * sky_voxel_inside( uvw, world );
}
