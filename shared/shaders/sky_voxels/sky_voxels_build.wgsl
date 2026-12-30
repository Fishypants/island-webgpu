// ---------------------------------------------------------------------------
// Builds the leaf voxels and works out the sky visibility in them (lib/sky_voxels.wgsl reads it,
// island/sky_voxels.js runs these in order, after every placement):
//	cs_ground      the height of the ground under each column
//	cs_clear       empties the density
//	cs_stamp       per placed object: adds the area of its leaves to the cells they are in. An
//	               object's leaves are a short list of points (its mesh, gathered into lumps)
//	cs_visibility  per cell: rays over the half of the sky above it. Leaves dim a ray little by
//	               little (Beer-Lambert), the ground stops it. What gets through becomes harmonics
// The sun and its bounce come after this: sky_voxels_light.wgsl
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl
// #include lib/sky_voxels.wgsl
// #include sky_voxels/sky_voxels_grid.wgsl

struct Instance {
	position_scale : vec4f,
	rotation : vec4f,      // quaternion
	tint_radius : vec4f,
	info : vec4u,          // x = mesh
}

@group( 0 ) @binding( 0 ) var<uniform> sky_voxels : SkyVoxels;
@group( 0 ) @binding( 1 ) var<storage, read> instances : array<Instance>;
@group( 0 ) @binding( 2 ) var<storage, read> mesh_points : array<vec4u>;   // per mesh: first point, how many, 1 = solid (a rock)
@group( 0 ) @binding( 3 ) var<storage, read> points : array<vec4f>;        // position in the object, leaf area (m2)
@group( 0 ) @binding( 4 ) var<storage, read_write> density : array<atomic<u32>>;   // leaf area per cell x AREA_UNITS
@group( 0 ) @binding( 5 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 6 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 7 ) var<storage, read_write> ground : array<f32>;
@group( 0 ) @binding( 8 ) var ground_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 9 ) var visibility_out : texture_storage_3d<rgba16float, write>;
@group( 0 ) @binding( 10 ) var<storage, read_write> solid : array<atomic<u32>>;   // the part of density that is rock
// what lib/sky_voxels.wgsl reads; not used here
@group( 0 ) @binding( 20 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 21 ) var sky_ground_map : texture_2d<f32>;
@group( 0 ) @binding( 22 ) var lut_sampler : sampler;

const RAYS : u32 = 32u;
const RAY_STEPS : u32 = 20u;

@compute @workgroup_size( 8, 8 )
fn cs_ground( @builtin( global_invocation_id ) id : vec3u ) {
	let cell = vec2i( id.xy );
	let xz = column_xz( cell );
	// the average of four places in the column
	let step = SKY_VOXEL_SIZE * 0.25;
	var height = 0.0;
	height += terrain_height( height_map, info, xz + vec2f( -step, -step ) );
	height += terrain_height( height_map, info, xz + vec2f( step, -step ) );
	height += terrain_height( height_map, info, xz + vec2f( -step, step ) );
	height += terrain_height( height_map, info, xz + vec2f( step, step ) );
	height *= 0.25;
	ground[ column_index( cell ) ] = height;
	textureStore( ground_out, cell, vec4f( height, 0.0, 0.0, 1.0 ) );
}

@compute @workgroup_size( 256 )
fn cs_clear( @builtin( global_invocation_id ) id : vec3u, @builtin( num_workgroups ) groups : vec3u ) {
	let i = id.y * groups.x * 256u + id.x;
	if ( i < arrayLength( &density ) ) {
		atomicStore( &density[ i ], 0u );
		atomicStore( &solid[ i ], 0u );
	}
}

@compute @workgroup_size( 64 )
fn cs_stamp( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= u32( sky_voxels.instances ) ) {
		return;
	}
	let instance = instances[ id.x ];
	let scale = instance.position_scale.w;
	// what stands in the sea does not count
	if ( instance.position_scale.y < 0.3 ) {
		return;
	}
	let range = mesh_points[ instance.info.x ];
	for ( var i = 0u; i < range.y; i++ ) {
		let point = points[ range.x + i ];
		let q = instance.rotation;
		let local = point.xyz * scale;
		let turn = 2.0 * cross( q.xyz, local );
		let world = instance.position_scale.xyz + local + q.w * turn + cross( q.xyz, turn );
		// shared between the 8 cells around it, so nothing jumps from cell to cell
		let across = world.xz / SKY_VOXEL_SIZE + 0.5 * SKY_VOXEL_CELLS - 0.5;
		let column = vec2i( floor( across ) );
		if ( any( column < vec2i( 0 ) ) || any( column >= vec2i( CELLS - 1 ) ) ) {
			continue;
		}
		let height = world.y - ground[ column_index( vec2i( round( across ) ) ) ];
		let up = max( height / SKY_VOXEL_SIZE - 0.5, 0.0 );
		let layer = i32( floor( up ) );
		let f = vec3f( across - vec2f( column ), up - f32( layer ) );
		let area = point.w * scale * scale * AREA_UNITS;
		for ( var corner = 0; corner < 8; corner++ ) {
			let o = vec3i( corner & 1, ( corner >> 1u ) & 1, corner >> 2u );
			if ( layer + o.z >= LAYERS ) {
				continue;
			}
			let weights = mix( 1.0 - f, f, vec3f( o ) );
			let share = u32( area * weights.x * weights.y * weights.z );
			let index = cell_index( column + o.xy, layer + o.z );
			atomicAdd( &density[ index ], share );
			if ( range.z == 1u ) {
				atomicAdd( &solid[ index ], share );
			}
		}
	}
}

@compute @workgroup_size( 8, 8, 1 )
fn cs_visibility( @builtin( global_invocation_id ) id : vec3u ) {
	let cell = vec3i( id );
	let xz = column_xz( cell.xy );
	let start = vec3f( xz.x, ground[ column_index( cell.xy ) ] + ( f32( cell.z ) + 0.5 ) * SKY_VOXEL_SIZE, xz.y );
	let dimming = dimming_per_unit();
	var average = 0.0;
	var side = vec3f( 0.0 );
	for ( var ray = 0u; ray < RAYS; ray++ ) {
		// directions spread evenly over the upper half (a Fibonacci spiral)
		let y = ( f32( ray ) + 0.5 ) / f32( RAYS );
		let turn = f32( ray ) * 2.39996323;
		let flat_length = sqrt( 1.0 - y * y );
		let direction = vec3f( cos( turn ) * flat_length, y, sin( turn ) * flat_length );
		var dimmed = 0.0;
		var step = SKY_VOXEL_SIZE * 0.7;
		var t = step;
		for ( var i = 0u; i < RAY_STEPS; i++ ) {
			let p = start + direction * t;
			let column = column_at( p.xz );
			if ( outside_grid( column ) ) {
				break;
			}
			let height = p.y - ground[ column_index( column ) ];
			if ( height < -0.3 ) {
				dimmed = 100.0;   // the ground
				break;
			}
			let layer = i32( height / SKY_VOXEL_SIZE );
			if ( layer < LAYERS ) {
				dimmed += f32( atomicLoad( &density[ cell_index( column, layer ) ] ) ) * dimming * step;
			}
			if ( dimmed > 5.0 ) {
				break;
			}
			t += step;
			step *= 1.12;
		}
		let through = exp( -dimmed );
		average += through;
		side += through * direction;
	}
	average *= 0.5 / f32( RAYS );
	side *= 1.5 / f32( RAYS );
	textureStore( visibility_out, cell, vec4f( side, average ) );
}
