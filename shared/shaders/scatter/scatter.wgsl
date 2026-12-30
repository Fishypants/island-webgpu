// ---------------------------------------------------------------------------
// Scatter: places generator objects over the terrain, and each frame picks which
// placed objects to draw and at which level of detail. Used by island/scatter.js.
//
// Placement (once per generator, in list order, after the terrain is built):
//	cs_clear        clears the occupancy grid and the instance count (once, before the first generator)
//	cs_place_fixed  one thread per placed object (the arch, landmarks): appended to the instance list
//	                first, standing on the terrain if asked, marking its clear radius in the occupancy
//	                grid with bit PLACED_BIT (which every generator keeps away from)
//	cs_clear_cells  per generator: empties its cell grid and resets the round counter
//	cs_place        one candidate point per cell, jittered inside it. The grid is sized so one object
//	                per cell gives the generator's highest possible density (JS works it out, volumes
//	                included). The candidate's controls are the generator's, changed by the influence
//	                volumes around it. It is kept with probability (local density / highest density)
//	                times clumping and the masks (height, slope, shore distance, noise, wetness, flow,
//	                curvature), then rejected if an excluded generator's object is too close, or if an
//	                object of its own generator is closer than min spacing + a share of both sizes.
//	                Kept candidates pick an object from the pool (by weight), a size, rotation,
//	                sinking and tint, are appended to the instance list, written into their cell, and
//	                mark the occupancy grid with their generator's bit.
//	                Rounds: cells are split into stride x stride interleaved sets, one dispatch each
//	                (cs_advance between them moves to the next set). Cells in one set are at least
//	                the largest spacing check apart, so candidates deciding at the same time never
//	                miss each other.
// Drawing (every frame):
//	cs_reset      per draw bucket (one mesh at one LOD): indirect args = ( index count, 0, 0, 0 ),
//	              for the view and for each shadow cascade
//	cs_cull       per instance: skipped past its draw distance; if in the view, appended to the
//	              bucket of its mesh at the LOD for its distance; and for every shadow cascade whose
//	              box it touches, appended to that cascade's bucket two LODs coarser
//	cs_clamp      per bucket: instance count limited to the bucket's capacity
// Picking: cs_pick marches a ray against the terrain (for placing volumes with the mouse).
//
// Requires: lib/terrain_common.wgsl, lib/noise.wgsl
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl
// #include lib/noise.wgsl
// #include lib/rotation.wgsl
// #include lib/noise3d.wgsl
// #include lib/reef_displace.wgsl
// #include lib/shadow_info.wgsl

const MAX_POOL : u32 = 8u;
const PARAM_COUNT : u32 = 64u;
const OCC_RES : u32 = 1024u;   // occupancy grid cells per side, over the whole terrain
const NO_INSTANCE : u32 = 0xffffffffu;
const SIZE_GAP : f32 = 0.7;    // share of both objects' bounding radii added to min spacing
const LOD_COUNT : u32 = 6u;   // must match ROCK_LOD_COUNT in rock_mesh.js
const SHADOW_CAPACITY : u32 = 8192u;   // instances per shadow bucket, must match scatter.js
const SHADOW_LOD_OFFSET : u32 = 2u;    // shadow casters use a coarser LOD
// bushes and trees: distance / size where each LOD ends (one that ends where the LOD before it
// does is skipped; LOD 5 is the impostor), the LOD that casts each one's shadow, and the share of a
// LOD's range over which it dissolves. Only near bushes cast shadows
const SIZE_BUSH : f32 = 1.0;       // mesh_size.y, as scatter.js
const SIZE_TREE : f32 = 2.0;
const BUSH_SWITCHES = array<f32, 5>( 6.0, 12.0, 22.0, 22.0, 22.0 );
const BUSH_SHADOW_LODS = array<u32, 6>( 2u, 2u, 2u, NO_SHADOW, NO_SHADOW, NO_SHADOW );
const NO_SHADOW : u32 = 99u;
const TREE_SWITCHES = array<f32, 5>( 2.0, 4.0, 7.0, 11.0, 11.0 );
const TREE_SHADOW_LODS = array<u32, 6>( 2u, 2u, 3u, 5u, 5u, 5u );
const TREE_FADE : f32 = 0.15;

// Slots of the generator controls (GENERATOR_PARAMS order in scatter_generators.js).
const P_DENSITY : u32 = 0u;
const P_MIN_SPACING : u32 = 1u;
const P_CLUMPING : u32 = 2u;
const P_CLUMP_SIZE : u32 = 3u;
const P_SCALE_MIN : u32 = 4u;
const P_SCALE_MAX : u32 = 5u;
const P_SCALE_BIAS : u32 = 6u;
const P_TILT : u32 = 7u;
const P_ALIGN : u32 = 8u;
const P_SINK_MIN : u32 = 9u;
const P_SINK_MAX : u32 = 10u;
const P_BRIGHTNESS : u32 = 11u;
const P_TINT_R : u32 = 12u;
const P_TINT_AMOUNT : u32 = 15u;
const P_HEIGHT_MIN : u32 = 16u;
const P_SLOPE_MIN : u32 = 19u;
const P_SHORE_MIN : u32 = 22u;
const P_NOISE_AMOUNT : u32 = 25u;
const P_NOISE_SCALE : u32 = 26u;
const P_NOISE_THRESHOLD : u32 = 27u;
const P_WETNESS : u32 = 28u;
const P_FLOW : u32 = 29u;
const P_CURVATURE : u32 = 30u;
const P_CLEARANCE : u32 = 31u;
const P_DRAW_DISTANCE : u32 = 32u;
const P_FACE_DOWNSLOPE : u32 = 33u;
const P_REEF : u32 = 34u;
const P_SURFACE_CLEARANCE : u32 = 35u;
const P_FACE_WATER : u32 = 36u;
const P_HUE : u32 = 37u;
const P_SATURATION : u32 = 38u;
const P_SATURATION_ALL : u32 = 39u;
const P_NOISE_SOFTNESS : u32 = 40u;
const P_CLIFF_REACH : u32 = 41u;
const P_CLIFF_HUG : u32 = 42u;
const P_WEIGHT : u32 = 43u;
const CLIFF_SLOPE : f32 = 42.0;    // degrees: ground steeper than this is a cliff wall
const CLIFF_RISE : f32 = 1.2;      // metres: and it must climb at least this far above the object's ground
const PLACED_BIT : u32 = 0x80000000u;   // occupancy bit of placed objects
const PLACED_GENERATOR : u32 = 31u;     // generator index written into placed objects' instances
const SEA_LEVEL : f32 = 0.0;           // as plant/plant.wgsl

struct GenInfo {
	head : vec4u,          // generator index, seed, pool count, volume count
	grid : vec4u,          // cells per side, exclude mask, max instances, round stride
	grid_f : vec4f,        // cell size (m), terrain size, highest density, largest spacing check (m)
	pool : array<vec4f, 8>,     // per pool entry: first mesh index, variant count, radius (m), lowest point y (m)
	params : array<vec4f, 16>,  // the controls, PARAM_COUNT floats
}

struct Volume {
	head : vec4u,          // shape (0 sphere, 1 box), override count, affects mask, unused
	position : vec4f,      // xyz, falloff
	size : vec4f,          // half size xyz (sphere: x = radius), rotation around y (radians)
	overrides : array<vec4f, 8>,   // param slot, mode (0 multiply, 1 set), value, unused
}

struct PlacedObject {
	position : vec4f,      // xyz, on ground (1 = stand on the terrain under xz)
	rotation : vec4f,      // turn, tilt x, tilt z (radians), scale
	mesh : vec4f,          // mesh index, bounding radius, lowest point y, clear radius
	extra : vec4f,         // sink (m), unused...
}

struct Instance {
	position_scale : vec4f,
	rotation : vec4f,      // quaternion
	tint_radius : vec4f,   // tint rgb, bounding radius in metres
	info : vec4u,          // mesh index, generator index, draw distance (f32 bits), unused
}

struct DrawInfo {
	view_proj : mat4x4f,   // camera-relative, as in Frame
	cam_pos : vec3f,
	bucket_count : u32,
	ray_origin : vec3f,
	capacity : u32,        // instances per bucket
	ray_dir : vec3f,
	lod_scale : f32,       // multiplies the LOD switch distances
}

@group( 0 ) @binding( 0 ) var<uniform> gen : GenInfo;
@group( 0 ) @binding( 1 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 2 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var mask_a : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var mask_b : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var<storage, read> volumes : array<Volume>;
@group( 0 ) @binding( 6 ) var<storage, read_write> instances : array<Instance>;
@group( 0 ) @binding( 7 ) var<storage, read_write> counters : array<atomic<u32>, 4>;   // [ 0 ] instance count, [ 1 ] round
@group( 0 ) @binding( 8 ) var<storage, read_write> occupancy : array<atomic<u32>>;
@group( 0 ) @binding( 9 ) var<uniform> draw : DrawInfo;
@group( 0 ) @binding( 10 ) var<storage, read_write> draw_args : array<atomic<u32>>;   // 4 per bucket
@group( 0 ) @binding( 11 ) var<storage, read_write> visible : array<u32>;
@group( 0 ) @binding( 12 ) var<storage, read> mesh_counts : array<u32>;   // index count per bucket
@group( 0 ) @binding( 13 ) var<storage, read_write> pick : array<f32, 4>;
@group( 0 ) @binding( 14 ) var<storage, read_write> cell_instance : array<u32>;   // per placement cell: instance or NO_INSTANCE
@group( 0 ) @binding( 15 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 16 ) var<storage, read_write> shadow_args : array<atomic<u32>>;   // 4 per bucket, per cascade
@group( 0 ) @binding( 17 ) var<storage, read_write> shadow_visible : array<u32>;
@group( 0 ) @binding( 18 ) var<storage, read> placed : array<PlacedObject>;   // count in gen.head.x (cs_place_fixed)
@group( 0 ) @binding( 19 ) var<storage, read> mesh_size : array<vec2f>;   // per mesh: culling size (plants; 0 = the instance's radius), size class (SIZE_BUSH, SIZE_TREE, 0: others)
@group( 0 ) @binding( 20 ) var ao_map : texture_2d<f32>;   // terrain AO; y = the reef mask (terrain_gen.wgsl cs_reef)

// ---- helpers ----

// 1 inside [ lo, hi ], fading to 0 over `fade` outside it.
fn in_range( v : f32, lo : f32, hi : f32, fade : f32 ) -> f32 {
	let f = max( fade, 1e-3 );
	return smoothstep( lo - f, lo, v ) * ( 1.0 - smoothstep( hi, hi + f, v ) );
}

// Three random numbers in [ 0, 1 ] for a cell, a seed and a purpose (so each use is independent).
fn random3( cell : vec2u, seed : u32, purpose : u32 ) -> vec3f {
	return hash_to_unit( pcg3d( vec3u( cell.x, cell.y, seed * 977u + purpose ) ) );
}

// How strongly a volume covers point p: 1 inside, fading to 0 over the falloff outside.
fn volume_weight( volume : Volume, p : vec3f ) -> f32 {
	let local = p - volume.position.xyz;
	var outside = 0.0;
	if ( volume.head.x == 0u ) {
		outside = length( local ) - volume.size.x;
	} else {
		// box: turn the point into the box's frame (rotated around y), then the box distance
		let c = cos( volume.size.w );
		let s = sin( volume.size.w );
		let q = vec3f( c * local.x - s * local.z, local.y, s * local.x + c * local.z );
		let d = abs( q ) - volume.size.xyz;
		outside = length( max( d, vec3f( 0.0 ) ) ) + min( max( d.x, max( d.y, d.z ) ), 0.0 );
	}
	return 1.0 - smoothstep( 0.0, max( volume.position.w, 1e-3 ), outside );
}

// Occupancy grid cell of a world xz position.
fn occupancy_cell( xz : vec2f ) -> vec2i {
	let uv = terrain_uv( info, xz );
	return clamp( vec2i( uv * f32( OCC_RES ) ), vec2i( 0 ), vec2i( i32( OCC_RES ) - 1 ) );
}

// Distance to the foot of the nearest cliff, looking up to `reach` metres around, in eight rings of
// twelve points. Only walls that rise above this point count, so the top edge of a cliff does not.
// Returns `reach` when there is none.
fn cliff_distance( xz : vec2f, height : f32, reach : f32 ) -> f32 {
	for ( var ring = 0; ring < 8; ring++ ) {
		let r = reach * f32( ring + 1 ) / 8.0;
		for ( var k = 0; k < 12; k++ ) {
			let angle = f32( k ) / 12.0 * 6.2832;
			let direction = vec2f( cos( angle ), sin( angle ) );
			let texel = vec2i( terrain_uv( info, xz + direction * r ) * info.resolution );
			if ( textureLoad( mask_a, texel, 0 ).x * 90.0 < CLIFF_SLOPE ) {
				continue;
			}
			if ( terrain_height( height_map, info, xz + direction * ( r + 1.5 ) ) > height + CLIFF_RISE ) {
				return reach * f32( ring ) / 8.0;
			}
		}
	}
	return reach;
}

// ---- placement ----

@compute @workgroup_size( 256 )
fn cs_clear( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x == 0u ) {
		atomicStore( &counters[ 0 ], 0u );
	}
	if ( id.x < OCC_RES * OCC_RES ) {
		atomicStore( &occupancy[ id.x ], 0u );
	}
}

@compute @workgroup_size( 64 )
fn cs_place_fixed( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= gen.head.x ) {
		return;
	}
	let item = placed[ id.x ];
	let scale = item.rotation.w;
	let radius = item.mesh.y * scale;
	// rotation: tilts in the object's own frame, then the turn around up
	let q_tilt = quat_multiply( quat_axis_angle( vec3f( 1.0, 0.0, 0.0 ), item.rotation.y ), quat_axis_angle( vec3f( 0.0, 0.0, 1.0 ), item.rotation.z ) );
	let rotation = quat_multiply( quat_axis_angle( vec3f( 0.0, 1.0, 0.0 ), item.rotation.x ), q_tilt );
	var position = item.position.xyz;
	if ( item.position.w > 0.5 ) {
		// stand on its lowest point on the terrain, then sink
		position.y = terrain_height( height_map, info, position.xz ) - item.mesh.z * scale - item.extra.x;
	}
	let index = atomicAdd( &counters[ 0 ], 1u );
	if ( index >= gen.grid.z ) {
		return;
	}
	var instance : Instance;
	instance.position_scale = vec4f( position, scale );
	instance.rotation = rotation;
	instance.tint_radius = vec4f( 1.0, 1.0, 1.0, radius );
	instance.info = vec4u( u32( item.mesh.x ), PLACED_GENERATOR, bitcast<u32>( 5000.0 ), 0u );
	instances[ index ] = instance;
	// keep every generator out of its clear radius
	let cell_metres = info.terrain_size / f32( OCC_RES );
	let reach = min( i32( ceil( item.mesh.w / cell_metres ) ), 64 );
	let centre = occupancy_cell( position.xz );
	for ( var dy = -reach; dy <= reach; dy++ ) {
		for ( var dx = -reach; dx <= reach; dx++ ) {
			if ( dx * dx + dy * dy > reach * reach ) {
				continue;
			}
			let cell = clamp( centre + vec2i( dx, dy ), vec2i( 0 ), vec2i( i32( OCC_RES ) - 1 ) );
			atomicOr( &occupancy[ u32( cell.y ) * OCC_RES + u32( cell.x ) ], PLACED_BIT );
		}
	}
}

@compute @workgroup_size( 256 )
fn cs_clear_cells( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x == 0u ) {
		atomicStore( &counters[ 1 ], 0u );
	}
	if ( id.x < gen.grid.x * gen.grid.x ) {
		cell_instance[ id.x ] = NO_INSTANCE;
	}
}

@compute @workgroup_size( 1 )
fn cs_advance() {
	atomicAdd( &counters[ 1 ], 1u );
}

@compute @workgroup_size( 8, 8 )
fn cs_place( @builtin( global_invocation_id ) id : vec3u ) {
	// this round's cells: every stride-th cell, starting at the round's offset
	let cells = gen.grid.x;
	let stride = gen.grid.w;
	let round_index = atomicLoad( &counters[ 1 ] );
	let cell_id = id.xy * stride + vec2u( round_index % stride, round_index / stride );
	if ( cell_id.x >= cells || cell_id.y >= cells ) {
		return;
	}
	let gen_index = gen.head.x;
	let seed = gen.head.y;
	let cell_size = gen.grid_f.x;
	let half_size = gen.grid_f.y * 0.5;

	// 1. the candidate: one point anywhere inside this grid cell, on the terrain
	let r_place = random3( cell_id, seed, 1u );
	let xz = vec2f( cell_id ) * cell_size - half_size + r_place.xy * cell_size;
	if ( any( abs( xz ) > vec2f( half_size - 2.0 ) ) ) {
		return;
	}
	let height = terrain_height( height_map, info, xz );
	let point = vec3f( xz.x, height, xz.y );
	let texel = vec2i( terrain_uv( info, xz ) * info.resolution );
	let masks_a = textureLoad( mask_a, texel, 0 );
	let masks_b = textureLoad( mask_b, texel, 0 );

	// 2. the controls here: the generator's, changed by every volume that covers this point
	var p : array<f32, 64>;
	for ( var i = 0u; i < PARAM_COUNT; i++ ) {
		p[ i ] = gen.params[ i / 4u ][ i % 4u ];
	}
	for ( var v = 0u; v < gen.head.w; v++ ) {
		let volume = volumes[ v ];
		if ( ( volume.head.z & ( 1u << gen_index ) ) == 0u ) {
			continue;
		}
		let w = volume_weight( volume, point );
		if ( w <= 0.0 ) {
			continue;
		}
		for ( var o = 0u; o < volume.head.y; o++ ) {
			let item = volume.overrides[ o ];
			let slot = u32( item.x );
			if ( item.y < 0.5 ) {
				p[ slot ] = p[ slot ] * mix( 1.0, item.z, w );   // multiply
			} else {
				p[ slot ] = mix( p[ slot ], item.z, w );          // set
			}
		}
	}

	// 3. keep it? probability from density (compared with the highest, which fills every cell),
	// clumping and the masks
	var chance = p[ P_DENSITY ] / max( gen.grid_f.z, 1e-6 );
	if ( p[ P_CLUMPING ] > 0.0 ) {
		let clump = noise_fractal( xz / max( p[ P_CLUMP_SIZE ], 1.0 ), vec2f( 0.0 ), seed + 11u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 ) * 0.5 + 0.5;
		chance *= mix( 1.0, smoothstep( 0.35, 0.65, clump ) * 2.0, p[ P_CLUMPING ] );
	}
	let slope_degrees = masks_a.x * 90.0;
	let shore_metres = shore_mask_decode( masks_b.w );
	chance *= in_range( height, p[ P_HEIGHT_MIN ], p[ P_HEIGHT_MIN + 1u ], p[ P_HEIGHT_MIN + 2u ] );
	chance *= in_range( slope_degrees, p[ P_SLOPE_MIN ], p[ P_SLOPE_MIN + 1u ], p[ P_SLOPE_MIN + 2u ] );
	chance *= in_range( shore_metres, p[ P_SHORE_MIN ], p[ P_SHORE_MIN + 1u ], p[ P_SHORE_MIN + 2u ] );
	if ( p[ P_NOISE_AMOUNT ] > 0.0 ) {
		let n = noise_fractal( xz / max( p[ P_NOISE_SCALE ], 0.4 ), vec2f( 0.0 ), seed + 23u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.5 ) * 0.5 + 0.5;
		let t = p[ P_NOISE_THRESHOLD ];
		chance *= mix( 1.0, smoothstep( t - p[ P_NOISE_SOFTNESS ] - 0.001, t + p[ P_NOISE_SOFTNESS ], n ), p[ P_NOISE_AMOUNT ] );
	}
	// terrain masks: positive prefers high values, negative prefers low ones
	chance *= max( 0.0, 1.0 + p[ P_WETNESS ] * ( masks_b.x * 2.0 - 1.0 ) );
	chance *= max( 0.0, 1.0 + p[ P_FLOW ] * ( saturate( masks_a.z * 3.0 ) * 2.0 - 1.0 ) );
	// (the curvature mask is above 0.5 in hollows, below on ridges; + prefers ridges)
	chance *= max( 0.0, 1.0 + p[ P_CURVATURE ] * ( 1.0 - masks_a.y * 2.0 ) * 4.0 );
	// the reef mask: + only on the reef, - only off it
	let reef = textureLoad( ao_map, texel, 0 ).y;
	chance *= max( 0.0, 1.0 + p[ P_REEF ] * ( reef * 2.0 - 1.0 ) );
	// near cliffs: only within reach of a cliff's foot, thinning out away from it (hug = how fast)
	if ( p[ P_CLIFF_REACH ] > 0.0 && r_place.z < chance ) {
		let away = cliff_distance( xz, height, p[ P_CLIFF_REACH ] ) / p[ P_CLIFF_REACH ];
		chance *= pow( max( 1.0 - away, 0.0 ), 1.0 + p[ P_CLIFF_HUG ] * 8.0 );
	}
	if ( r_place.z >= chance ) {
		return;
	}

	// 4. which object, how big
	let r_pick = random3( cell_id, seed, 2u );
	let pool_count = gen.head.z;
	var total = 0.0;
	for ( var i = 0u; i < pool_count; i++ ) {
		total += max( p[ P_WEIGHT + i ], 0.0 );
	}
	if ( total <= 0.0 ) {
		return;
	}
	var entry = 0u;
	var running = r_pick.x * total;
	for ( var i = 0u; i < pool_count; i++ ) {
		running -= max( p[ P_WEIGHT + i ], 0.0 );
		if ( running <= 0.0 ) {
			entry = i;
			break;
		}
	}
	let pool = gen.pool[ entry ];
	let variant = min( u32( r_pick.y * pool.y ), u32( pool.y ) - 1u );
	var scale = mix( p[ P_SCALE_MIN ], p[ P_SCALE_MAX ], pow( r_pick.z, max( p[ P_SCALE_BIAS ], 0.01 ) ) );
	// a plant growing under the water stays under it: no taller than the water above it, less the
	// generator's clearance for the wave troughs (too shallow for even a small one: none here)
	let reach = mesh_size[ u32( pool.x ) + variant ].x;
	if ( reach > 0.0 && point.y < SEA_LEVEL ) {
		let largest = ( SEA_LEVEL - p[ P_SURFACE_CLEARANCE ] - point.y ) / reach;
		if ( largest < 0.25 ) {
			return;
		}
		scale = min( scale, largest );
	}
	let radius = pool.z * scale;

	// 5. too close to an excluded generator's object? (centre and eight points around it)
	let exclude = gen.grid.y;
	if ( exclude != 0u ) {
		let reach = radius * 0.7 + p[ P_CLEARANCE ];
		for ( var k = 0; k < 9; k++ ) {
			var offset = vec2f( 0.0 );
			if ( k > 0 ) {
				let angle = f32( k ) * 0.785398;
				offset = vec2f( cos( angle ), sin( angle ) ) * reach;
			}
			let cell = occupancy_cell( xz + offset );
			if ( ( atomicLoad( &occupancy[ u32( cell.y ) * OCC_RES + u32( cell.x ) ] ) & exclude ) != 0u ) {
				return;
			}
		}
	}

	// 6. too close to an object of this generator? (the cells within the largest possible check;
	// objects placed in earlier rounds are in their cells already)
	let reach_cells = i32( ceil( gen.grid_f.w / cell_size ) );
	for ( var dy = -reach_cells; dy <= reach_cells; dy++ ) {
		for ( var dx = -reach_cells; dx <= reach_cells; dx++ ) {
			let other_cell = vec2i( cell_id ) + vec2i( dx, dy );
			if ( any( other_cell < vec2i( 0 ) ) || any( other_cell >= vec2i( i32( cells ) ) ) ) {
				continue;
			}
			let other_index = cell_instance[ u32( other_cell.y ) * cells + u32( other_cell.x ) ];
			if ( other_index == NO_INSTANCE ) {
				continue;
			}
			let other = instances[ other_index ];
			let need = p[ P_MIN_SPACING ] + SIZE_GAP * ( radius + other.tint_radius.w );
			if ( distance( other.position_scale.xz, xz ) < need ) {
				return;
			}
		}
	}

	// 7. orientation: random turn around up, random tilt, then leaned onto the ground by `align`
	let r_turn = random3( cell_id, seed, 3u );
	let n = terrain_normal( height_map, info, xz );
	let up = normalize( mix( vec3f( 0.0, 1.0, 0.0 ), n, saturate( p[ P_ALIGN ] ) ) );
	let tilt_axis = vec3f( cos( r_turn.y * 6.2832 ), 0.0, sin( r_turn.y * 6.2832 ) );
	// face downslope: turn the object's +z toward the way the ground falls away (blended with the
	// random turn by how much is asked; on flat ground there is no downslope, so it stays random)
	// face the water: the same toward the nearest shore, from the shore distance either side
	var turn = r_turn.x * 6.2832;
	let downhill = vec2f( n.x, n.z );
	if ( p[ P_FACE_DOWNSLOPE ] > 0.0 && length( downhill ) > 0.05 ) {
		let toward = atan2( downhill.x, downhill.y );
		var delta = toward - turn;
		delta = delta - 6.2832 * round( delta / 6.2832 );   // shortest way round
		turn += delta * saturate( p[ P_FACE_DOWNSLOPE ] );
	}
	if ( p[ P_FACE_WATER ] > 0.0 ) {
		let reach = i32( ceil( 6.0 / info.terrain_size * info.resolution ) );
		let left = shore_mask_decode( textureLoad( mask_b, texel - vec2i( reach, 0 ), 0 ).w );
		let right = shore_mask_decode( textureLoad( mask_b, texel + vec2i( reach, 0 ), 0 ).w );
		let back = shore_mask_decode( textureLoad( mask_b, texel - vec2i( 0, reach ), 0 ).w );
		let front = shore_mask_decode( textureLoad( mask_b, texel + vec2i( 0, reach ), 0 ).w );
		let to_water = vec2f( left - right, back - front );   // the distance is higher inland
		if ( length( to_water ) > 0.5 ) {
			var delta = atan2( to_water.x, to_water.y ) - turn;
			delta = delta - 6.2832 * round( delta / 6.2832 );
			turn += delta * saturate( p[ P_FACE_WATER ] );
		}
	}
	let q_turn = quat_axis_angle( vec3f( 0.0, 1.0, 0.0 ), turn );
	let q_tilt = quat_axis_angle( tilt_axis, radians( p[ P_TILT ] ) * r_turn.z );
	let rotation = quat_multiply( quat_from_up( up ), quat_multiply( q_tilt, q_turn ) );

	// 8. stand it on its lowest point, then sink it by a fraction of its size; and tint
	let r_look = random3( cell_id, seed, 4u );
	let lift = -pool.w * scale;
	let sink = mix( p[ P_SINK_MIN ], p[ P_SINK_MAX ], r_look.x ) * radius;
	let brightness = 1.0 + ( r_look.y * 2.0 - 1.0 ) * p[ P_BRIGHTNESS ];
	let tint_colour = vec3f( p[ P_TINT_R ], p[ P_TINT_R + 1u ], p[ P_TINT_R + 2u ] );
	let tint = brightness * mix( vec3f( 1.0 ), tint_colour, saturate( p[ P_TINT_AMOUNT ] ) );

	// its own hue and saturation: the generator's, plus or minus the variation (lib/colour_vary.wgsl)
	let r_colour = random3( cell_id, seed, 5u ).xy * 2.0 - 1.0;
	let saturation = max( p[ P_SATURATION_ALL ] * ( 1.0 + r_colour.y * p[ P_SATURATION ] ), 0.0 );
	let colour_change = pack2x16snorm( vec2f( r_colour.x * p[ P_HUE ] / 180.0, saturation - 1.0 ) );

	// 9. append it
	let index = atomicAdd( &counters[ 0 ], 1u );
	if ( index >= gen.grid.z ) {
		return;
	}
	var instance : Instance;
	// on the reef, onto the displaced surface the terrain draws (lib/reef_displace.wgsl)
	let surface = point + reef_offset( point, n, reef, info );
	instance.position_scale = vec4f( surface + up * ( lift - sink ), scale );
	instance.rotation = rotation;
	instance.tint_radius = vec4f( tint, radius );
	instance.info = vec4u( u32( pool.x ) + variant, gen_index, bitcast<u32>( p[ P_DRAW_DISTANCE ] ), colour_change );
	instances[ index ] = instance;
	cell_instance[ cell_id.y * cells + cell_id.x ] = index;

	// 10. mark the ground it covers with this generator's bit
	let mark = 1u << gen_index;
	let footprint = i32( ceil( radius * 0.8 / ( info.terrain_size / f32( OCC_RES ) ) ) );
	let centre = occupancy_cell( xz );
	let mark_cells = min( footprint, 24 );
	for ( var dy = -mark_cells; dy <= mark_cells; dy++ ) {
		for ( var dx = -mark_cells; dx <= mark_cells; dx++ ) {
			if ( dx * dx + dy * dy > mark_cells * mark_cells ) {
				continue;
			}
			let cell = clamp( centre + vec2i( dx, dy ), vec2i( 0 ), vec2i( i32( OCC_RES ) - 1 ) );
			atomicOr( &occupancy[ u32( cell.y ) * OCC_RES + u32( cell.x ) ], mark );
		}
	}
}

// ---- drawing ----

@compute @workgroup_size( 64 )
fn cs_reset( @builtin( global_invocation_id ) id : vec3u ) {
	let b = id.x;
	if ( b >= draw.bucket_count ) {
		return;
	}
	atomicStore( &draw_args[ b * 4u + 0u ], mesh_counts[ b ] );
	atomicStore( &draw_args[ b * 4u + 1u ], 0u );
	atomicStore( &draw_args[ b * 4u + 2u ], 0u );
	atomicStore( &draw_args[ b * 4u + 3u ], 0u );
	for ( var k = 0u; k < SHADOW_CASCADES; k++ ) {
		let s = ( k * draw.bucket_count + b ) * 4u;
		atomicStore( &shadow_args[ s + 0u ], mesh_counts[ b ] );
		atomicStore( &shadow_args[ s + 1u ], 0u );
		atomicStore( &shadow_args[ s + 2u ], 0u );
		atomicStore( &shadow_args[ s + 3u ], 0u );
	}
}

// Row r of the view-projection matrix (for the frustum planes).
fn matrix_row( r : u32 ) -> vec4f {
	let m = draw.view_proj;
	return vec4f( m[ 0 ][ r ], m[ 1 ][ r ], m[ 2 ][ r ], m[ 3 ][ r ] );
}

// Signed distance from camera-relative point p to a frustum plane (positive = inside).
fn plane_distance( plane : vec4f, p : vec3f ) -> f32 {
	return ( dot( plane.xyz, p ) + plane.w ) / length( plane.xyz );
}

@compute @workgroup_size( 64 )
fn cs_cull( @builtin( global_invocation_id ) id : vec3u ) {
	let i = id.x;
	if ( i >= min( atomicLoad( &counters[ 0 ] ), arrayLength( &instances ) ) ) {
		return;
	}
	let instance = instances[ i ];
	let p = instance.position_scale.xyz - draw.cam_pos;
	// how far the object reaches: its radius, or for a plant (whose radius is its footprint, for
	// spacing) its mesh's reach from the base, scaled
	let radius = max( instance.tint_radius.w, mesh_size[ instance.info.x ].x * instance.position_scale.w );
	let distance = length( p );
	if ( distance - radius > bitcast<f32>( instance.info.z ) ) {
		return;
	}
	// LOD by distance compared with size (the same rule as the Rock Editor's auto LOD):
	// the next LOD each time the distance doubles past 12 sizes
	let ratio = distance / max( radius, 0.02 ) / max( draw.lod_scale, 0.01 );
	let size_class = mesh_size[ instance.info.x ].y;
	var lod = 0u;
	var shadow_lod = LOD_COUNT - 1u;
	var next = LOD_COUNT - 1u;
	var next_share = 0.0;   // bushes and trees: how far along the switch to the next LOD
	if ( size_class > 0.5 ) {
		// they are heavy (or many), so they have their own distances, and the last LOD (the
		// impostor) comes early; each switch dissolves from one LOD into the next
		var switches = BUSH_SWITCHES;
		var shadow_lods = BUSH_SHADOW_LODS;
		if ( size_class >= SIZE_TREE ) {
			switches = TREE_SWITCHES;
			shadow_lods = TREE_SHADOW_LODS;
		}
		while ( lod < LOD_COUNT - 1u && ratio > switches[ lod ] ) {
			lod++;
		}
		shadow_lod = shadow_lods[ lod ];
		if ( lod < LOD_COUNT - 1u ) {
			next_share = saturate( ( ratio / switches[ lod ] - 1.0 ) / TREE_FADE + 1.0 );
			next = lod + 1u;
			while ( next < LOD_COUNT - 1u && switches[ next ] <= switches[ lod ] ) {
				next++;
			}
		}
	} else {
		var switch_ratio = 12.0;
		while ( lod < LOD_COUNT - 1u && ratio > switch_ratio ) {
			lod++;
			switch_ratio *= 2.0;
		}
		shadow_lod = min( lod + SHADOW_LOD_OFFSET, LOD_COUNT - 1u );
	}
	// shadow casters: every cascade whose box (around the sun's view of it) the object touches
	if ( shadow_info.params.x > 0.5 && shadow_lod != NO_SHADOW ) {
		let shadow_bucket = instance.info.x * LOD_COUNT + shadow_lod;
		for ( var k = 0u; k < SHADOW_CASCADES; k++ ) {
			let q = p - shadow_info.centre_radius[ k ].xyz;
			let reach = shadow_info.centre_radius[ k ].w + radius;
			if ( abs( dot( q, shadow_info.axis_x.xyz ) ) > reach || abs( dot( q, shadow_info.axis_y.xyz ) ) > reach ||
				abs( dot( q, shadow_info.axis_d.xyz ) ) > reach + shadow_info.axis_d.w ) {
				continue;
			}
			let s = k * draw.bucket_count + shadow_bucket;
			let shadow_slot = atomicAdd( &shadow_args[ s * 4u + 1u ], 1u );
			if ( shadow_slot < SHADOW_CAPACITY ) {
				shadow_visible[ s * SHADOW_CAPACITY + shadow_slot ] = i;
			}
		}
	}
	// outside the view? (left, right, bottom, top and near planes; the far plane is at infinity)
	let r0 = matrix_row( 0u );
	let r1 = matrix_row( 1u );
	let r2 = matrix_row( 2u );
	let r3 = matrix_row( 3u );
	if ( plane_distance( r3 + r0, p ) < -radius || plane_distance( r3 - r0, p ) < -radius ||
		plane_distance( r3 + r1, p ) < -radius || plane_distance( r3 - r1, p ) < -radius ||
		plane_distance( r3 - r2, p ) < -radius ) {
		return;
	}
	if ( next_share <= 0.0 ) {
		add_visible( instance.info.x * LOD_COUNT + lod, i );
		return;
	}
	// during a switch both LODs draw, each leaving out the other's pixels; the list entry carries
	// how far along it is (see visible_fade in plant/plant_types.wgsl)
	let share = clamp( u32( next_share * 255.0 ), 1u, 255u );
	add_visible( instance.info.x * LOD_COUNT + lod, i | ( share << 22u ) );
	add_visible( instance.info.x * LOD_COUNT + next, i | ( share << 22u ) | ( 1u << 30u ) );
}

fn add_visible( bucket : u32, entry : u32 ) {
	let slot = atomicAdd( &draw_args[ bucket * 4u + 1u ], 1u );
	if ( slot < draw.capacity ) {
		visible[ bucket * draw.capacity + slot ] = entry;
	}
}

@compute @workgroup_size( 64 )
fn cs_clamp( @builtin( global_invocation_id ) id : vec3u ) {
	let b = id.x;
	if ( b >= draw.bucket_count ) {
		return;
	}
	atomicMin( &draw_args[ b * 4u + 1u ], draw.capacity );
	for ( var k = 0u; k < SHADOW_CASCADES; k++ ) {
		atomicMin( &shadow_args[ ( k * draw.bucket_count + b ) * 4u + 1u ], SHADOW_CAPACITY );
	}
}

// ---- picking ----

@compute @workgroup_size( 1 )
fn cs_pick() {
	// march along the ray in growing steps until it goes under the ground, then refine
	var t = 0.0;
	var stride = 0.2;
	var previous = 0.0;
	var hit = false;
	for ( var i = 0; i < 400; i++ ) {
		let q = draw.ray_origin + draw.ray_dir * t;
		if ( q.y < terrain_height( height_map, info, q.xz ) ) {
			hit = true;
			break;
		}
		previous = t;
		t += stride;
		stride *= 1.03;
		if ( t > 6000.0 ) {
			break;
		}
	}
	if ( !hit ) {
		pick[ 3 ] = 0.0;
		return;
	}
	var lo = previous;
	var hi = t;
	for ( var i = 0; i < 24; i++ ) {
		let mid = ( lo + hi ) * 0.5;
		let q = draw.ray_origin + draw.ray_dir * mid;
		if ( q.y < terrain_height( height_map, info, q.xz ) ) {
			hi = mid;
		} else {
			lo = mid;
		}
	}
	let q = draw.ray_origin + draw.ray_dir * hi;
	pick[ 0 ] = q.x;
	pick[ 1 ] = q.y;
	pick[ 2 ] = q.z;
	pick[ 3 ] = 1.0;
}
