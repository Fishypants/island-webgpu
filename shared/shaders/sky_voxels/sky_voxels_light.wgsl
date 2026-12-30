// ---------------------------------------------------------------------------
// Sunlight in the leaf voxels, and its first bounce: green light under the leaves, warm light off
// the sand. island/sky_voxels.js runs these in order whenever the sun moved or the plants changed:
//	cs_sun           per cell: how much sun gets there past the leaves, rocks and hills
//	cs_ground_light  per column: the light the ground there throws back (its material's colour)
//	cs_bounce        per cell: rays all around collect what the lit leaves and ground throw back.
//	                 One layer of the grid per frame, so moving the sun stays smooth
// Everything is for a white sun of strength 1: the shaders that read it multiply the sun's real
// colour in, so the clouds and the time of day need no new pass.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl
// #include lib/noise.wgsl
// #include lib/sky_voxels.wgsl
// #include sky_voxels/sky_voxels_grid.wgsl
// #include terrain/terrain_rules.wgsl

@group( 0 ) @binding( 0 ) var<uniform> sky_voxels : SkyVoxels;
@group( 0 ) @binding( 1 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 2 ) var<storage, read> density : array<u32>;   // leaf area per cell x AREA_UNITS (rocks too)
@group( 0 ) @binding( 3 ) var<storage, read> solid : array<u32>;     // the part of it that is rock
@group( 0 ) @binding( 4 ) var<storage, read> ground : array<f32>;    // height of the ground per column
@group( 0 ) @binding( 5 ) var<storage, read_write> sunlight : array<f32>;       // per cell, 0 .. 1
@group( 0 ) @binding( 6 ) var<storage, read_write> ground_light : array<vec4f>;   // per column, rgb
@group( 0 ) @binding( 7 ) var light_out : texture_storage_3d<rgba16float, write>;
@group( 0 ) @binding( 8 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 9 ) var mask_a : texture_2d<f32>;
@group( 0 ) @binding( 10 ) var mask_b : texture_2d<f32>;
@group( 0 ) @binding( 11 ) var ao_map : texture_2d<f32>;
@group( 0 ) @binding( 12 ) var albedo_array : texture_2d_array<f32>;
@group( 0 ) @binding( 13 ) var<uniform> materials : TerrainMaterials;
@group( 0 ) @binding( 14 ) var lut_sampler : sampler;
// what lib/sky_voxels.wgsl reads; not used here
@group( 0 ) @binding( 20 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 21 ) var sky_ground_map : texture_2d<f32>;

const SUN_STEPS : u32 = 40u;
const BOUNCE_RAYS : u32 = 24u;
const BOUNCE_STEPS : u32 = 14u;
// the light a leaf sends on, reflected and let through together, and what a rock reflects
const LEAF_COLOUR : vec3f = vec3f( 0.13, 0.29, 0.05 );
const ROCK_COLOUR : vec3f = vec3f( 0.3, 0.28, 0.25 );
// how quickly the water over the seabed swallows light, per metre
const WATER_ABSORBS : vec3f = vec3f( 0.35, 0.07, 0.05 );

fn brightness( colour : vec3f ) -> f32 {
	return dot( colour, vec3f( 0.2126, 0.7152, 0.0722 ) );
}

fn cell_middle( column : vec2i, layer : i32 ) -> vec3f {
	let xz = column_xz( column );
	return vec3f( xz.x, ground[ column_index( column ) ] + ( f32( layer ) + 0.5 ) * SKY_VOXEL_SIZE, xz.y );
}

@compute @workgroup_size( 8, 8, 1 )
fn cs_sun( @builtin( global_invocation_id ) id : vec3u ) {
	let cell = vec3i( id );
	let own = cell_index( cell.xy, cell.z );
	if ( frame.sun_dir.y <= 0.0 ) {
		sunlight[ own ] = 0.0;
		return;
	}
	let start = cell_middle( cell.xy, cell.z );
	let dimming = dimming_per_unit();
	// half of the cell's own leaves are in the way of its middle
	var dimmed = f32( density[ own ] ) * dimming * SKY_VOXEL_SIZE * 0.5;
	var step = SKY_VOXEL_SIZE * 0.7;
	var t = step;
	for ( var i = 0u; i < SUN_STEPS; i++ ) {
		let p = start + frame.sun_dir * t;
		let column = column_at( p.xz );
		if ( outside_grid( column ) || dimmed > 6.0 ) {
			break;
		}
		let height = p.y - ground[ column_index( column ) ];
		if ( height < -0.3 ) {
			dimmed = 100.0;   // a hill
			break;
		}
		let layer = i32( height / SKY_VOXEL_SIZE );
		if ( layer < LAYERS ) {
			dimmed += f32( density[ cell_index( column, layer ) ] ) * dimming * step;
		}
		t += step;
		step *= 1.1;
	}
	sunlight[ own ] = exp( -dimmed );
}

@compute @workgroup_size( 8, 8 )
fn cs_ground_light( @builtin( global_invocation_id ) id : vec3u ) {
	let column = vec2i( id.xy );
	let index = column_index( column );
	let xz = column_xz( column );
	let height = ground[ index ];
	// the average colour of the terrain materials here, by the same rules the terrain is drawn with
	let uv = terrain_uv( info, xz );
	let masks_a = textureSampleLevel( mask_a, lut_sampler, uv, 0.0 );
	let masks_b = textureSampleLevel( mask_b, lut_sampler, uv, 0.0 );
	let reef = textureSampleLevel( ao_map, lut_sampler, uv, 0.0 ).y;
	let shore_metres = shore_mask_decode( masks_b.w );
	let smallest_mip = i32( textureNumLevels( albedo_array ) ) - 1;
	var albedo = vec3f( 0.0 );
	var total = 0.0;
	let rule_slope = overgrown_slope( vec3f( xz.x, height, xz.y ), masks_a.x * 90.0 );
	for ( var i = 0u; i < materials.count; i++ ) {
		var w = max( material_weight( i, vec3f( xz.x, height, xz.y ), rule_slope, shore_metres, masks_b.x, masks_a.z, masks_a.y, reef ), 0.0 );
		if ( i == 0u ) {
			w += 1e-3;   // as in terrain_render.wgsl
		}
		// the strongest material wins most of the ground there too (height blending)
		w = w * w;
		albedo += textureLoad( albedo_array, vec2i( 0 ), i32( i ), smallest_mip ).rgb * w;
		total += w;
	}
	albedo /= max( total, 1e-6 );
	// the seabed: through the water down and up again
	albedo *= exp( -2.0 * max( -height, 0.0 ) * WATER_ABSORBS );
	// how the ground faces the sun
	let across = ground[ column_index( column + vec2i( 1, 0 ) ) ] - ground[ column_index( column - vec2i( 1, 0 ) ) ];
	let along = ground[ column_index( column + vec2i( 0, 1 ) ) ] - ground[ column_index( column - vec2i( 0, 1 ) ) ];
	let n = normalize( vec3f( -across, 2.0 * SKY_VOXEL_SIZE, -along ) );
	let lit = max( dot( n, frame.sun_dir ), 0.0 ) * sunlight[ cell_index( column, 0 ) ];
	ground_light[ index ] = vec4f( albedo * lit / PI, 1.0 );
}

@compute @workgroup_size( 8, 8 )
fn cs_bounce( @builtin( global_invocation_id ) id : vec3u ) {
	let column = vec2i( id.xy );
	let own_layer = i32( sky_voxels.light_layer );
	let start = cell_middle( column, own_layer );
	let dimming = dimming_per_unit();
	var average = vec3f( 0.0 );
	var side = vec3f( 0.0 );
	for ( var ray = 0u; ray < BOUNCE_RAYS; ray++ ) {
		// directions spread evenly all around (a Fibonacci spiral)
		let y = 1.0 - ( 2.0 * f32( ray ) + 1.0 ) / f32( BOUNCE_RAYS );
		let turn = f32( ray ) * 2.39996323;
		let flat_length = sqrt( 1.0 - y * y );
		let direction = vec3f( cos( turn ) * flat_length, y, sin( turn ) * flat_length );
		var colour = vec3f( 0.0 );
		var through = 1.0;
		var step = SKY_VOXEL_SIZE * 0.7;
		var t = step;
		for ( var i = 0u; i < BOUNCE_STEPS; i++ ) {
			let p = start + direction * t;
			let there = column_at( p.xz );
			if ( outside_grid( there ) || through < 0.02 ) {
				break;
			}
			let height = p.y - ground[ column_index( there ) ];
			if ( height < 0.0 ) {
				colour += through * ground_light[ column_index( there ) ].rgb;
				break;
			}
			let layer = i32( height / SKY_VOXEL_SIZE );
			if ( layer < LAYERS ) {
				let index = cell_index( there, layer );
				let area = f32( density[ index ] );
				if ( area > 0.0 ) {
					// the leaves met in this step, each sending its share of the sun every way
					let met = 1.0 - exp( -area * dimming * step );
					let leaf = mix( LEAF_COLOUR, ROCK_COLOUR, saturate( f32( solid[ index ] ) / area ) );
					colour += through * met * leaf * sunlight[ index ] / ( 4.0 * PI );
					through *= 1.0 - met;
				}
			}
			t += step;
			step *= 1.2;
		}
		average += colour;
		side += brightness( colour ) * direction;
	}
	average /= f32( BOUNCE_RAYS );
	// the side the light comes from, compared with the average: harmonics as for the sky
	side *= 3.0 / f32( BOUNCE_RAYS ) / max( brightness( average ), 1e-6 );
	let cell = vec3i( column, own_layer );
	textureStore( light_out, cell + vec3i( 0, 0, LAYERS ), vec4f( average, sunlight[ cell_index( column, own_layer ) ] ) );
	textureStore( light_out, cell + vec3i( 0, 0, LAYERS * 2 ), vec4f( side, 1.0 ) );
}
