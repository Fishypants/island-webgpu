// ---------------------------------------------------------------------------
// Fish simulation (island/fish.js): fish only live near the camera, and swim as boids. A fixed
// pool of fish slots is split into school blocks of BLOCK_SIZE; every frame, in order:
//	cs_clear   - zero the live fish per species, the fish per grid cell and this frame's
//	             count of schools per spawner
//	cs_schools - one thread per school block: a school past the despawn distance is freed; a
//	             free block tries a random point in the spawn shell around the camera (anywhere
//	             inside it at the start or after the camera jumps). Each fish spawner
//	             (shared/generators/fish_spawners.js) has a density there: its noise, where the
//	             water depth, distance from the coast and seabed slope suit it, and none when it
//	             already has its cap of the schools (counted last frame). The point is accepted by
//	             the total, the spawner picked weighted by its density, then a species from its
//	             pool by weight; the school spawns if that species' depth band fits there.
//	             A live school's centre is the middle of its fish, and its heading turns toward a
//	             wandering goal; it counts itself for its spawner
//	cs_count   - each live fish counts itself into its grid cell (a hashed 3D grid of CELL_SIZE)
//	cs_offsets - where each cell's fish start in the sorted list (a running total of the counts)
//	cs_sort    - each live fish copies its position, velocity and species into the sorted list
//	cs_fish    - one thread per fish slot: new fish are placed round their school; live fish
//	             look at their neighbours in the cells around them and steer (see below), then
//	             are added to their species' draw list
//	cs_args    - the draw arguments per species (how many fish to draw)
//
// Steering (each fish, by its species' settings):
//	separation - away from any fish closer than its personal space
//	alignment  - toward the average heading of the same species it can see
//	cohesion   - toward the middle of the same species it can see
//	goal       - along its school's heading (so schools roam); schools of one species that meet
//	             merge, as they follow each other
//	world      - up and toward deeper water when the seabed ahead rises, back inside its depth
//	             band near its edges, down from the surface
//	flee       - away from the camera when it comes inside the species' flee distance, swimming
//	             faster the closer it is; the school regroups once the camera has gone
// The turn is eased and limited by the species' turn rate, the speed change by its acceleration; now and
// then a fish puts on a short burst. It leans into its turns (the bank, used when drawing).
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl
// #include fish/fish_common.wgsl

struct SimParams {
	camera : vec3f,         // camera position (m)
	dt : f32,               // seconds since the last frame
	blocks : f32,           // school blocks in use (Max fish / BLOCK_SIZE)
	spawn_inner : f32,      // metres from the camera: the spawn shell
	spawn_outer : f32,
	despawn : f32,          // metres from the camera past which a school is freed
	species : f32,          // number of species
	frame : f32,            // frame number (for the spawn randoms)
	time : f32,             // seconds
	fill : f32,             // 1: spawn anywhere inside the outer distance (at the start, or after the camera jumps)
	spawners : f32,         // number of fish spawners
	parity : f32,           // 0 / 1 by frame: which half of spawner_counts is this frame's
	pad0 : f32,
	pad1 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> sim : SimParams;
@group( 0 ) @binding( 1 ) var<storage, read> species : array<vec4f>;
@group( 0 ) @binding( 2 ) var<storage, read_write> fish : array<vec4f>;
@group( 0 ) @binding( 3 ) var<storage, read_write> schools : array<vec4f>;
@group( 0 ) @binding( 4 ) var<storage, read_write> counts : array<atomic<u32>>;
@group( 0 ) @binding( 5 ) var<storage, read_write> draw_list : array<u32>;
@group( 0 ) @binding( 6 ) var<storage, read_write> draw_args : array<u32>;
@group( 0 ) @binding( 7 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 8 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var<storage, read_write> cell_counts : array<atomic<u32>>;   // fish per grid cell
@group( 0 ) @binding( 10 ) var<storage, read_write> cell_starts : array<u32>;          // where each cell's fish start in the sorted list
@group( 0 ) @binding( 11 ) var<storage, read_write> sorted : array<vec4f>;             // 2 per fish: position + slot, velocity + species
@group( 0 ) @binding( 12 ) var<storage, read_write> fish_cells : array<u32>;           // 2 per slot: its cell, its place in the cell
@group( 0 ) @binding( 13 ) var<storage, read> spawners : array<vec4f>;                 // SPAWNER_STRIDE per spawner
@group( 0 ) @binding( 14 ) var<storage, read_write> spawner_counts : array<atomic<u32>>; // live schools per spawner, two halves (last frame, this frame)
@group( 0 ) @binding( 15 ) var mask_b : texture_2d<f32>;                               // terrain masks: alpha = distance from the coast

const SHALLOWEST_SWIM : f32 = 0.3;   // metres below the surface fish keep under
const ABOVE_SEABED : f32 = 0.5;      // metres above the seabed fish keep over
const MAX_CLIMB : f32 = 0.36;        // the most a fish climbs or dives per metre swum level (about 20 degrees)
const CELL_SIZE : f32 = 2.0;         // metres per grid cell (fish look at the 27 cells around theirs)
const GRID_CELLS : u32 = 16384u;     // grid cells (the 3D cells are hashed into these)
const MAX_NEIGHBOURS : u32 = 40u;    // most neighbours a fish looks at (keeps dense schools cheap)
const LOOK_AHEAD : f32 = 2.0;        // seconds ahead a fish checks the seabed
const TURN_EASE : f32 = 6.0;         // how quickly a fish follows its steering (1 / seconds)
const BURST_CHANCE : f32 = 0.04;     // share of fish putting on a burst at any time
const BURST_SPEED : f32 = 1.8;       // x the speed during a burst
const MAX_SPAWNERS : u32 = 16u;      // as shared/generators/fish_spawners.js
const SPAWNER_STRIDE : u32 = 7u;

fn species_value( s : u32, row : u32 ) -> vec4f {
	return species[ s * SPECIES_STRIDE + row ];
}

// Soft value noise 0..1 on a grid.
fn value_noise( p : vec2f, seed : u32 ) -> f32 {
	let cell = floor( p );
	let f = p - cell;
	let s = f * f * ( 3.0 - 2.0 * f );
	let base = bitcast<vec2u>( vec2i( cell ) );
	let a = hash_to_unit( pcg3d( vec3u( base, seed ) ) ).x;
	let b = hash_to_unit( pcg3d( vec3u( base + vec2u( 1u, 0u ), seed ) ) ).x;
	let c = hash_to_unit( pcg3d( vec3u( base + vec2u( 0u, 1u ), seed ) ) ).x;
	let d = hash_to_unit( pcg3d( vec3u( base + vec2u( 1u, 1u ), seed ) ) ).x;
	return mix( mix( a, b, s.x ), mix( c, d, s.x ), s.y );
}

// The heights a species can swim between over a spot (top, bottom; bottom >= top when it can't).
fn swim_band( s : u32, xz : vec2f ) -> vec2f {
	let band = species_value( s, 3u );
	let seabed = terrain_height( height_map, info, xz );
	let top = -max( band.z, SHALLOWEST_SWIM );
	let bottom = max( seabed + ABOVE_SEABED + 0.5, -band.w );
	return vec2f( top, bottom );
}

fn spawner_value( index : u32, row : u32 ) -> vec4f {
	return spawners[ index * SPAWNER_STRIDE + row ];
}

// How much a fish spawner wants a school at a spot: its density noise (two octaves, its own
// scale, seed and threshold) where the water depth, distance from the coast and seabed slope
// are inside its ranges; none when disabled or when it already has its cap of the schools.
fn spawner_density( index : u32, xz : vec2f ) -> f32 {
	let noise = spawner_value( index, 0u );
	let amount = spawner_value( index, 1u );
	let ranges = spawner_value( index, 2u );
	let floor_rules = spawner_value( index, 3u );
	if ( noise.x < 0.5 || amount.z < 0.5 ) {
		return 0.0;
	}
	// its cap: the share of the blocks in use it may have (counted last frame)
	let last = atomicLoad( &spawner_counts[ ( 1u - u32( sim.parity ) ) * MAX_SPAWNERS + index ] );
	if ( f32( last ) >= amount.y * sim.blocks ) {
		return 0.0;
	}
	// the water depth, the distance out from the coast and the seabed's slope there
	let seabed = terrain_height( height_map, info, xz );
	let depth = -seabed;
	let size = vec2i( textureDimensions( mask_b ) );
	let texel = clamp( vec2i( terrain_uv( info, xz ) * vec2f( size ) ), vec2i( 0 ), size - 1 );
	let out_to_sea = -shore_mask_decode( textureLoad( mask_b, texel, 0 ).a );
	let slope = acos( clamp( terrain_normal( height_map, info, xz ).y, -1.0, 1.0 ) ) * 57.2958;
	if ( depth < ranges.x || depth > ranges.y || out_to_sea < ranges.z || out_to_sea > ranges.w || slope > floor_rules.z ) {
		return 0.0;
	}
	let seed = u32( noise.y ) * 101u + 7u;
	let p = xz / max( noise.z, 1.0 );
	let n = value_noise( p, seed ) * 0.65 + value_noise( p * 2.7 + 13.1, seed + 1u ) * 0.35;
	return smoothstep( noise.w, noise.w + 0.2, n ) * amount.x;
}

// The grid cell of a cell position (3D cells hashed into GRID_CELLS).
fn cell_index( cell : vec3i ) -> u32 {
	let c = bitcast<vec3u>( cell );
	return ( ( c.x * 73856093u ) ^ ( c.y * 19349663u ) ^ ( c.z * 83492791u ) ) % GRID_CELLS;
}

fn cell_of( position : vec3f ) -> vec3i {
	return vec3i( floor( position / CELL_SIZE ) );
}

@compute @workgroup_size( 64 )
fn cs_clear( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x < MAX_SPECIES ) {
		atomicStore( &counts[ id.x ], 0u );
	}
	if ( id.x < GRID_CELLS ) {
		atomicStore( &cell_counts[ id.x ], 0u );
	}
	if ( id.x < MAX_SPAWNERS ) {
		atomicStore( &spawner_counts[ u32( sim.parity ) * MAX_SPAWNERS + id.x ], 0u );
	}
}

@compute @workgroup_size( 64 )
fn cs_schools( @builtin( global_invocation_id ) id : vec3u ) {
	let block = id.x;
	if ( block >= MAX_FISH / BLOCK_SIZE ) {
		return;
	}
	let base = block * 4u;
	var centre = schools[ base ];
	var goal = schools[ base + 1u ];
	var heading = schools[ base + 2u ];
	var extra = schools[ base + 3u ];
	extra.x = 0.0;

	// a live school's centre: the middle of its fish
	if ( centre.w > 0.5 ) {
		var middle = vec3f( 0.0 );
		var alive = 0.0;
		for ( var m = 0u; m < BLOCK_SIZE; m++ ) {
			let slot = block * BLOCK_SIZE + m;
			if ( fish[ slot * SLOT_STRIDE + 2u ].y > 0.5 ) {
				middle += fish[ slot * SLOT_STRIDE ].xyz;
				alive += 1.0;
			}
		}
		if ( alive > 0.0 ) {
			centre = vec4f( middle / alive, 1.0 );
		}
	}

	// blocks past the Max fish setting, and schools too far away, are freed
	if ( f32( block ) >= sim.blocks ) {
		centre.w = 0.0;
	}
	if ( centre.w > 0.5 && length( centre.xz - sim.camera.xz ) > sim.despawn ) {
		centre.w = 0.0;
	}

	if ( centre.w < 0.5 && f32( block ) < sim.blocks ) {
		// a free block: try a random point in the spawn shell around the camera
		let random = hash_to_unit( pcg3d( vec3u( block, u32( sim.frame ), 41u ) ) );
		let random2 = hash_to_unit( pcg3d( vec3u( u32( sim.frame ), block, 77u ) ) );
		let angle = random.x * 6.2832;
		let inner = select( sim.spawn_inner, 0.0, sim.fill > 0.5 );
		let outer = max( sim.spawn_outer, inner + 1.0 );
		let reach = sqrt( mix( inner * inner, outer * outer, random.y ) );
		let spot = sim.camera.xz + vec2f( cos( angle ), sin( angle ) ) * reach;
		// each spawner's density there: accepted by the total, the spawner picked weighted by its
		// density, then a species from its pool by weight
		let count = min( u32( sim.spawners ), MAX_SPAWNERS );
		var total = 0.0;
		for ( var k = 0u; k < count; k++ ) {
			total += spawner_density( k, spot );
		}
		if ( total > 0.0 && random.z < total ) {
			var pick = random2.x * total;
			var spawner = 0u;
			for ( var k = 0u; k < count; k++ ) {
				let d = spawner_density( k, spot );
				if ( pick < d ) {
					spawner = k;
					break;
				}
				pick -= d;
			}
			let numbers = spawner_value( spawner, 5u );
			let weights = spawner_value( spawner, 6u );
			let pool_count = u32( spawner_value( spawner, 1u ).z );
			let pool_random = hash_to_unit( pcg3d( vec3u( block, u32( sim.frame ), 123u ) ) );
			var weight_total = 0.0;
			for ( var k = 0u; k < pool_count; k++ ) {
				weight_total += weights[ k ];
			}
			var pick_weight = pool_random.x * weight_total;
			var chosen = u32( numbers.x );
			for ( var k = 0u; k < pool_count; k++ ) {
				if ( pick_weight < weights[ k ] ) {
					chosen = u32( numbers[ k ] );
					break;
				}
				pick_weight -= weights[ k ];
			}
			// the height: inside the species' depth band and the spawner's height above the seabed
			let band = swim_band( chosen, spot );
			let above = spawner_value( spawner, 3u );
			let seabed = terrain_height( height_map, info, spot );
			let top = min( band.x, seabed + above.y );
			let bottom = max( band.y, seabed + above.x );
			if ( bottom < top - 0.2 && weight_total > 0.0 ) {
				// school size: the spawner's when it sets one, otherwise the species'
				var school = species_value( chosen, 4u );
				let override_size = spawner_value( spawner, 4u );
				if ( override_size.y > 0.0 ) {
					school = vec4f( override_size.xy, school.zw );
				}
				let y = mix( bottom, top, 0.2 + 0.6 * random2.y );
				let heading_angle = random2.z * 6.2832;
				centre = vec4f( spot.x, y, spot.y, 1.0 );
				heading = vec4f( cos( heading_angle ), 0.0, sin( heading_angle ), min( floor( mix( school.x, school.y + 1.0, random2.y * random2.y ) ), f32( BLOCK_SIZE ) ) );
				goal = vec4f( centre.xyz + heading.xyz * 20.0, f32( chosen ) );
				extra = vec4f( 1.0, mix( school.z, school.w, fract( random.z * 7.31 + random.x ) ), f32( spawner ), 0.0 );
			}
		}
	} else if ( centre.w > 0.5 ) {
		// a live school: its heading turns toward its goal, which wanders; a new goal when it gets
		// there, or when the water ahead gets too shallow (then back the way it came)
		let s = u32( goal.w );
		let ahead = centre.xz + heading.xz * 6.0;
		let band_ahead = swim_band( s, ahead );
		let random = hash_to_unit( pcg3d( vec3u( block, u32( sim.frame ), 13u ) ) );
		let blocked = band_ahead.y > band_ahead.x - 0.5;
		if ( length( goal.xz - centre.xz ) < 4.0 || blocked ) {
			var angle = atan2( heading.z, heading.x ) + ( random.x - 0.5 ) * 2.0;
			if ( blocked ) {
				angle += 3.1416 * ( 0.6 + 0.4 * random.y );
			}
			goal = vec4f( centre.x + cos( angle ) * 25.0, 0.0, centre.z + sin( angle ) * 25.0, goal.w );
		}
		let to_goal = normalize( vec3f( goal.x - centre.x, 0.0, goal.z - centre.z ) + vec3f( 1e-5, 0.0, 0.0 ) );
		heading = vec4f( normalize( mix( heading.xyz, to_goal, saturate( sim.dt * 0.5 ) ) ), heading.w );
	}

	// counted for its spawner (for the spawners' caps next frame)
	if ( centre.w > 0.5 ) {
		atomicAdd( &spawner_counts[ u32( sim.parity ) * MAX_SPAWNERS + min( u32( extra.z ), MAX_SPAWNERS - 1u ) ], 1u );
	}

	schools[ base ] = centre;
	schools[ base + 1u ] = goal;
	schools[ base + 2u ] = heading;
	schools[ base + 3u ] = extra;
}

@compute @workgroup_size( 64 )
fn cs_count( @builtin( global_invocation_id ) id : vec3u ) {
	let slot = id.x;
	if ( slot >= MAX_FISH ) {
		return;
	}
	if ( fish[ slot * SLOT_STRIDE + 2u ].y < 0.5 ) {
		return;
	}
	let cell = cell_index( cell_of( fish[ slot * SLOT_STRIDE ].xyz ) );
	fish_cells[ slot * 2u ] = cell;
	fish_cells[ slot * 2u + 1u ] = atomicAdd( &cell_counts[ cell ], 1u );
}

// A running total of the cell counts, by one workgroup: each of its 256 threads adds up a run of
// cells, the runs' totals are added up in order, then each thread writes its cells' starts.
var<workgroup> run_totals : array<u32, 256>;

@compute @workgroup_size( 256 )
fn cs_offsets( @builtin( local_invocation_id ) local : vec3u ) {
	let run = GRID_CELLS / 256u;
	let first = local.x * run;
	var total = 0u;
	for ( var i = 0u; i < run; i++ ) {
		total += atomicLoad( &cell_counts[ first + i ] );
	}
	run_totals[ local.x ] = total;
	workgroupBarrier();
	var start = 0u;
	for ( var t = 0u; t < local.x; t++ ) {
		start += run_totals[ t ];
	}
	for ( var i = 0u; i < run; i++ ) {
		cell_starts[ first + i ] = start;
		start += atomicLoad( &cell_counts[ first + i ] );
	}
}

@compute @workgroup_size( 64 )
fn cs_sort( @builtin( global_invocation_id ) id : vec3u ) {
	let slot = id.x;
	if ( slot >= MAX_FISH ) {
		return;
	}
	let c = fish[ slot * SLOT_STRIDE + 2u ];
	if ( c.y < 0.5 ) {
		return;
	}
	let index = cell_starts[ fish_cells[ slot * 2u ] ] + fish_cells[ slot * 2u + 1u ];
	sorted[ index * 2u ] = vec4f( fish[ slot * SLOT_STRIDE ].xyz, f32( slot ) );
	sorted[ index * 2u + 1u ] = vec4f( fish[ slot * SLOT_STRIDE + 1u ].xyz, c.x );
}

// Turns unit vector `now` toward unit vector `wanted` by at most `angle` radians.
fn turn_toward( now : vec3f, wanted : vec3f, angle : f32 ) -> vec3f {
	let cos_between = clamp( dot( now, wanted ), -1.0, 1.0 );
	let between = acos( cos_between );
	if ( between <= angle || between < 1e-4 ) {
		return wanted;
	}
	// a direction at right angles to `now`, toward `wanted` (any one when they are opposite)
	var across = wanted - now * cos_between;
	if ( dot( across, across ) < 1e-8 ) {
		across = cross( now, vec3f( 0.0, 1.0, 0.0 ) );
	}
	across = normalize( across );
	return normalize( now * cos( angle ) + across * sin( angle ) );
}

@compute @workgroup_size( 64 )
fn cs_fish( @builtin( global_invocation_id ) id : vec3u ) {
	let slot = id.x;
	if ( slot >= MAX_FISH ) {
		return;
	}
	let block = slot / BLOCK_SIZE;
	let member = slot % BLOCK_SIZE;
	let centre = schools[ block * 4u ];
	let goal = schools[ block * 4u + 1u ];
	let heading = schools[ block * 4u + 2u ];
	let extra = schools[ block * 4u + 3u ];
	let base = slot * SLOT_STRIDE;
	var a = fish[ base ];
	var b = fish[ base + 1u ];
	var c = fish[ base + 2u ];
	var d = fish[ base + 3u ];

	// no fish here when the school is free or smaller than this place in it
	if ( centre.w < 0.5 || f32( member ) >= heading.w ) {
		fish[ base + 2u ] = vec4f( c.x, 0.0, 0.0, c.w );
		return;
	}
	let s = u32( goal.w );
	let size_speed = species_value( s, 2u );
	let senses = species_value( s, 7u );
	let steering = species_value( s, 8u );

	if ( extra.x > 0.5 || c.y < 0.5 ) {
		// a new fish: somewhere round its school, swimming its way
		let random = hash_to_unit( pcg3d( vec3u( slot, u32( sim.frame ), 5u ) ) );
		let random2 = hash_to_unit( pcg3d( vec3u( u32( sim.frame ), slot, 9u ) ) );
		let offset = ( random.xyz - 0.5 ) * vec3f( 2.0, 0.6, 2.0 ) * extra.y;
		a = vec4f( centre.xyz + offset, mix( size_speed.x, size_speed.y, random2.x ) );
		b = vec4f( heading.xyz * size_speed.z, random2.y );
		c = vec4f( f32( s ), 1.0, 0.0, random2.z );
		d = vec4f( 0.0 );
	} else {
		let position = a.xyz;
		var velocity = b.xyz;
		let speed_now = max( length( velocity ), 1e-3 );
		let direction = velocity / speed_now;

		// the neighbours in the 27 cells around this fish
		let sight = senses.x;
		let space = senses.y * a.w;
		var separation = vec3f( 0.0 );
		var heading_sum = vec3f( 0.0 );
		var middle_sum = vec3f( 0.0 );
		var same = 0.0;
		var looked = 0u;
		let home = cell_of( position );
		for ( var z = -1; z <= 1; z++ ) {
			for ( var y = -1; y <= 1; y++ ) {
				for ( var x = -1; x <= 1; x++ ) {
					let cell = cell_index( home + vec3i( x, y, z ) );
					let start = cell_starts[ cell ];
					let count = atomicLoad( &cell_counts[ cell ] );
					for ( var k = 0u; k < count && looked < MAX_NEIGHBOURS; k++ ) {
						let other_a = sorted[ ( start + k ) * 2u ];
						let other_b = sorted[ ( start + k ) * 2u + 1u ];
						if ( u32( other_a.w ) == slot ) {
							continue;
						}
						let offset = other_a.xyz - position;
						let distance = length( offset );
						if ( distance > sight || distance < 1e-4 ) {
							continue;
						}
						looked++;
						// away from any fish too close
						if ( distance < space ) {
							separation -= offset / distance * ( 1.0 - distance / space );
						}
						// along with, and toward, its own species
						if ( u32( other_b.w ) == s ) {
							heading_sum += other_b.xyz;
							middle_sum += other_a.xyz;
							same += 1.0;
						}
					}
				}
			}
		}

		// the steering: each wish is a direction, added up by the species' weights
		var wish = direction;
		wish += separation * steering.x;
		if ( same > 0.0 ) {
			let average_heading = heading_sum / same;
			if ( length( average_heading ) > 1e-4 ) {
				wish += ( normalize( average_heading ) - direction ) * senses.z;
			}
			wish += ( middle_sum / same - position ) / max( sight, 0.1 ) * senses.w;
		}
		wish += heading.xyz * steering.y;

		// the camera: away from it inside the flee distance, harder the closer it is (mostly
		// sideways, a little up or down), and faster
		let flee = species_value( s, 9u );
		let from_camera = position - sim.camera;
		let camera_distance = length( from_camera );
		var fright = 0.0;
		if ( camera_distance < flee.x && camera_distance > 1e-3 ) {
			fright = 1.0 - camera_distance / flee.x;
			let away = from_camera / camera_distance * vec3f( 1.0, 0.4, 1.0 );
			wish += away * fright * flee.y * 3.0;
		}

		// the world: rising seabed ahead (up, and toward the deeper side), the depth band, the surface
		let band = species_value( s, 3u );
		let ahead = position + direction * speed_now * LOOK_AHEAD;
		let seabed_ahead = terrain_height( height_map, info, ahead.xz );
		let clearance = ahead.y - ( seabed_ahead + ABOVE_SEABED + 0.5 );
		if ( clearance < 0.0 ) {
			let step = 1.0;
			let slope = vec2f(
				terrain_height( height_map, info, ahead.xz + vec2f( step, 0.0 ) ) - terrain_height( height_map, info, ahead.xz - vec2f( step, 0.0 ) ),
				terrain_height( height_map, info, ahead.xz + vec2f( 0.0, step ) ) - terrain_height( height_map, info, ahead.xz - vec2f( 0.0, step ) ) );
			let deeper = -normalize( slope + vec2f( 1e-5, 0.0 ) );
			wish += ( vec3f( deeper.x, 0.0, deeper.y ) * 2.0 + vec3f( 0.0, 1.0, 0.0 ) ) * saturate( -clearance );
		}
		let top = -max( band.z, SHALLOWEST_SWIM );
		let bottom = -band.w;
		wish.y -= smoothstep( top - 1.0, top, position.y ) * 2.0;
		wish.y += smoothstep( bottom + 1.0, bottom, position.y ) * 2.0;

		// turning no faster than the species can, speeding up and slowing down gently; now and then a burst
		var desired = direction;
		if ( length( wish ) > 1e-4 ) {
			desired = normalize( wish );
		}
		// a frightened fish turns and speeds up faster
		let quick = 1.0 + fright * 2.0;
		// the turn is eased, never taken in full in one frame: where the fish looks for the seabed
		// depends on its own pitch, so a full correction every frame makes a fast fish flip up and down
		let between = acos( clamp( dot( direction, desired ), -1.0, 1.0 ) );
		let eased = between * ( 1.0 - exp( -TURN_EASE * quick * sim.dt ) );
		let turned = turn_toward( direction, desired, min( steering.z * sim.dt * quick, eased ) );
		let burst_random = hash_to_unit( pcg3d( vec3u( slot, u32( sim.time / 3.0 ), 23u ) ) ).x;
		let burst = select( 1.0, BURST_SPEED, burst_random < BURST_CHANCE );
		let cruise = size_speed.z * ( 0.85 + 0.3 * c.w ) * max( burst, 1.0 + fright * flee.y );
		let speed = speed_now + clamp( cruise - speed_now, -steering.w * sim.dt * quick, steering.w * sim.dt * quick );
		velocity = turned * speed;

		// mostly level: climbing or diving at most about 20 degrees
		let level_speed = length( velocity.xz );
		velocity.y = clamp( velocity.y, -level_speed * MAX_CLIMB, level_speed * MAX_CLIMB );
		var moved = position + velocity * sim.dt;
		// kept between the seabed and the surface (no climbing or diving against either)
		let seabed = terrain_height( height_map, info, moved.xz );
		let held = clamp( moved.y, seabed + ABOVE_SEABED, -SHALLOWEST_SWIM );
		if ( held != moved.y ) {
			velocity.y *= exp( -TURN_EASE * sim.dt );   // levels out smoothly
		}
		moved.y = held;

		// leaning into the turn: by how fast it turns left or right, eased
		let turn_rate = dot( cross( direction, turned ), vec3f( 0.0, 1.0, 0.0 ) ) / max( sim.dt, 1e-4 );
		let lean = clamp( turn_rate * 0.25, -0.6, 0.6 );
		d.x = mix( d.x, lean, saturate( sim.dt * 4.0 ) );
		// the tail beat moves on by how far the fish swam this frame (in its own lengths), so the beat
		// speeds up and slows down smoothly with the fish; a gliding fish still beats gently
		let swim = species_value( s, 3u );
		let lengths_swum = max( length( velocity ), size_speed.z * 0.3 ) * sim.dt / max( a.w, 0.01 );
		d.y = fract( d.y + lengths_swum * swim.y );

		a = vec4f( moved, a.w );
		b = vec4f( velocity, b.w );
		c.z = saturate( c.z + sim.dt );   // fading in over a second
	}
	fish[ base ] = a;
	fish[ base + 1u ] = b;
	fish[ base + 2u ] = c;
	fish[ base + 3u ] = d;

	// on its species' draw list
	let index = atomicAdd( &counts[ s ], 1u );
	draw_list[ s * MAX_FISH + index ] = slot;
}

@compute @workgroup_size( 8 )
fn cs_args( @builtin( global_invocation_id ) id : vec3u ) {
	let s = id.x;
	if ( s >= MAX_SPECIES ) {
		return;
	}
	// drawIndirect: vertex count, instance count, first vertex, first instance
	var vertex_count = 0u;
	var first_vertex = 0u;
	if ( f32( s ) < sim.species ) {
		let mesh = species_value( s, 6u );
		vertex_count = u32( mesh.y );
		first_vertex = u32( mesh.x );
	}
	draw_args[ s * 4u ] = vertex_count;
	draw_args[ s * 4u + 1u ] = atomicLoad( &counts[ s ] );
	draw_args[ s * 4u + 2u ] = first_vertex;
	draw_args[ s * 4u + 3u ] = 0u;
}
