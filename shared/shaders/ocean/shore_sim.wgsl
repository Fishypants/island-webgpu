// ---------------------------------------------------------------------------
// Shore simulation: shallow water over the terrain square, for the white water after
// waves break, the swash up the sand and the backwash down it. Only a band along the coast is
// simulated, from the waterline out to the band width (about 20 m). Just outside it, the water
// follows the open sea itself (the FFT waves, plus an optional swell along the wind), so the sea
// you see is what runs up the beach. The water runs up wherever the real ground is low and drains
// back down the real slope.
//
// Method: the shallow water equations with momentum, after Chentanez and Muller, "Real-time
// Simulation of Large Bodies of Water with Small Scale Details" (2010). Water depth lives at the
// cell centres; velocity lives on the cell faces (x velocity on the left / right faces, z velocity
// on the back / front faces), which keeps the solver stable and simple. Per step:
//	cs_advect    the water carries its own velocity along: each face's velocity is looked up where
//	             that bit of water was a moment ago (semi-Lagrangian advection). This is what gives
//	             bores and run-up their momentum.
//	cs_height    each cell's depth changes by the water flowing through its four faces (face velocity
//	             x the depth of the cell the water comes from). Driven cells are set to the incoming
//	             water instead.
//	cs_velocity  the water speeds up down the slope of the water surface (gravity), loses speed to
//	             bottom friction (strongest in thin water), stops at dry faces and the map edge, and is
//	             capped so it never moves more than a quarter cell per step. Faces of driven cells follow
//	             the incoming water.
//	cs_foam      foam carried by the water like a dye (made where the water breaks, fading with time),
//	             and each cell's recent crest and trough level (where the water is on its wave).
// The state is ping-ponged between two copies (source -> target) each step. cs_output writes the map
// the water surface reads; cs_init (when the terrain changes) reads the ground and fills the sea.
//
// Output map (rgba16float over the terrain square):
//	x = water surface height (m, ground + depth), y, z = velocity x, z (m / s), w = depth (m)
// Foam map (rgba8unorm): r = foam amount, g = fresh foam (just made), b = place on the wave (0 trough .. 1 crest)
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl
// #include lib/noise.wgsl
// #include ocean/ocean_params.wgsl
// #include ocean/swell.wgsl

struct SimParams {
	size : u32,           // cells per side
	cell : f32,           // metres per cell
	dt : f32,             // seconds per step
	friction : f32,       // flow lost per second in thin water (0..)
	break_damping : f32,  // flow lost per second where a wave is breaking (0..)
	foam_emit : f32,      // foam made per second at breaking water (0..)
	foam_fade : f32,      // the foam has (almost) faded after this part of a swell period (0..1)
	backwash_life : f32,  // foam on thin, drained water lasts this times as long (1 = as long as on deep water)
	dissipate : f32,      // foam fades faster in fast water: life / ( 1 + this x speed in m / s )
	pad0 : f32,
	pad1 : f32,
	pad2 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> ocean : OceanRender;
@group( 0 ) @binding( 2 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 3 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var shore_map : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var lut_sampler : sampler;
@group( 0 ) @binding( 6 ) var<uniform> sim : SimParams;
@group( 0 ) @binding( 7 ) var<storage, read_write> ground : array<f32>;       // ground height per cell (m)
@group( 0 ) @binding( 8 ) var<storage, read_write> depth_src : array<f32>;    // water depth per cell (m)
@group( 0 ) @binding( 9 ) var<storage, read_write> depth_dst : array<f32>;
@group( 0 ) @binding( 10 ) var<storage, read_write> vel_x_src : array<f32>;   // x velocity on the left / right faces: ( size + 1 ) x size
@group( 0 ) @binding( 11 ) var<storage, read_write> vel_x_dst : array<f32>;
@group( 0 ) @binding( 12 ) var<storage, read_write> vel_z_src : array<f32>;   // z velocity on the back / front faces: size x ( size + 1 )
@group( 0 ) @binding( 13 ) var<storage, read_write> vel_z_dst : array<f32>;
@group( 0 ) @binding( 14 ) var output_map : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 15 ) var displacement_map : texture_2d_array<f32>;    // the open sea's waves (ocean/ocean_fft.wgsl)
@group( 0 ) @binding( 16 ) var ocean_sampler : sampler;
// foam per cell: x = amount, y = fresh (carried by the water), z = recent crest level, w = recent trough level (m).
// Full floats: the crest and trough relax by tiny steps, which half floats rounded away.
@group( 0 ) @binding( 17 ) var<storage, read_write> foam_src : array<vec4f>;
@group( 0 ) @binding( 18 ) var<storage, read_write> foam_dst : array<vec4f>;
@group( 0 ) @binding( 19 ) var foam_output : texture_storage_2d<rgba8unorm, write>;


const DRY : f32 = 0.001;          // metres: water thinner than this does not flow
const SEEP : f32 = 0.01;          // metres per second: water on land soaks away (sand drains, puddles on ledges dry up)
const FRESH_FADE : f32 = 0.12;    // fresh (solid) foam fades after this part of a swell period
const MIN_WAVE : f32 = 0.15;      // metres: smaller crest-to-trough ranges count as flat water (no place on a wave)

fn cell_index( x : i32, y : i32 ) -> u32 {
	let last = i32( sim.size ) - 1;
	return u32( clamp( y, 0, last ) ) * sim.size + u32( clamp( x, 0, last ) );
}

// x velocity face ( x = 0..size, the left edge of cell x ), z velocity face ( y = 0..size, the back edge of cell y )
fn x_face( x : i32, y : i32 ) -> u32 {
	let n = i32( sim.size );
	return u32( clamp( y, 0, n - 1 ) ) * ( sim.size + 1u ) + u32( clamp( x, 0, n ) );
}

fn z_face( x : i32, y : i32 ) -> u32 {
	let n = i32( sim.size );
	return u32( clamp( y, 0, n ) ) * sim.size + u32( clamp( x, 0, n - 1 ) );
}

fn cell_world( id : vec2u ) -> vec2f {
	return ( vec2f( id ) + 0.5 ) * sim.cell - info.terrain_size * 0.5;
}

// The face velocities read smoothly at any point in cell units (bilinear over the face grids).
fn read_vel_x( p : vec2f ) -> f32 {
	// x faces sit at ( x, y + 0.5 )
	let q = vec2f( p.x, p.y - 0.5 );
	let i = vec2i( floor( q ) );
	let f = q - floor( q );
	let a = vel_x_src[ x_face( i.x, i.y ) ];
	let b = vel_x_src[ x_face( i.x + 1, i.y ) ];
	let c = vel_x_src[ x_face( i.x, i.y + 1 ) ];
	let d = vel_x_src[ x_face( i.x + 1, i.y + 1 ) ];
	return mix( mix( a, b, f.x ), mix( c, d, f.x ), f.y );
}

fn read_vel_z( p : vec2f ) -> f32 {
	// z faces sit at ( x + 0.5, y )
	let q = vec2f( p.x - 0.5, p.y );
	let i = vec2i( floor( q ) );
	let f = q - floor( q );
	let a = vel_z_src[ z_face( i.x, i.y ) ];
	let b = vel_z_src[ z_face( i.x + 1, i.y ) ];
	let c = vel_z_src[ z_face( i.x, i.y + 1 ) ];
	let d = vel_z_src[ z_face( i.x + 1, i.y + 1 ) ];
	return mix( mix( a, b, f.x ), mix( c, d, f.x ), f.y );
}

// Distance from the real waterline (+ inland, - out at sea), metres.
fn waterline_distance( xz : vec2f ) -> f32 {
	return textureSampleLevel( shore_map, lut_sampler, terrain_uv( info, xz ), 0.0 ).w;
}

// The open sea's height at a point: the FFT waves (not calmed near the shore), times the drive strength.
fn sea_level( xz : vec2f ) -> f32 {
	var height = 0.0;
	for ( var c = 0u; c < 3u; c++ ) {
		height += textureSampleLevel( displacement_map, ocean_sampler, xz / ocean.patch_size[ c ], c, 0.0 ).y;
	}
	return height * ocean.shore2.w + swell_level( xz );
}

// How much this stretch of coast faces the oncoming waves: 1 where the waves travel straight in to
// the shore, falling to the lee side's share where they travel away from it. The driven ring is set
// by height alone, which carries no direction, so without this every side of the island got surf.
// Spread widens the exposed arc (0.5: the half of the coast facing the waves).
fn exposure( xz : vec2f ) -> f32 {
	let toward_shore = textureSampleLevel( shore_map, lut_sampler, terrain_uv( info, xz ), 0.0 ).yz;
	let waves = vec2f( cos( ocean.shore2.y ), sin( ocean.shore2.y ) );
	let facing = dot( toward_shore / max( length( toward_shore ), 1e-5 ), waves );
	let edge = 1.0 - 2.0 * ocean.shore6.w;
	return mix( ocean.shore7.x, 1.0, smoothstep( edge - 0.35, edge + 0.35, facing ) );
}

// The incoming water's level at a driven cell (0 = sea level), and the way it moves.
fn drive_level( xz : vec2f ) -> f32 {
	return sea_level( xz ) * exposure( xz );
}

fn drive_direction( xz : vec2f ) -> vec2f {
	return vec2f( cos( ocean.shore2.y ), sin( ocean.shore2.y ) );
}

// What a cell is: 0 = simulated, 1 = driven by the incoming water, 2 = far out (left at sea level).
fn cell_role( xz : vec2f, bed : f32 ) -> u32 {
	let distance = waterline_distance( xz );
	let band = ocean.shore2.z;
	if ( distance < -band * 2.5 ) {
		return 2u;
	}
	if ( distance < -band ) {
		return 1u;
	}
	return 0u;
}

@compute @workgroup_size( 8, 8 )
fn cs_init( @builtin( global_invocation_id ) id : vec3u ) {
	let n = sim.size;
	if ( id.x <= n && id.y <= n ) {
		// every face starts still (both copies)
		if ( id.y < n ) {
			vel_x_src[ id.y * ( n + 1u ) + id.x ] = 0.0;
			vel_x_dst[ id.y * ( n + 1u ) + id.x ] = 0.0;
		}
		if ( id.x < n ) {
			vel_z_src[ id.y * n + id.x ] = 0.0;
			vel_z_dst[ id.y * n + id.x ] = 0.0;
		}
	}
	if ( id.x >= n || id.y >= n ) {
		return;
	}
	let index = id.y * n + id.x;
	let bed = terrain_height( height_map, info, cell_world( id.xy ) );
	ground[ index ] = bed;
	depth_src[ index ] = max( -bed, 0.0 );
	depth_dst[ index ] = max( -bed, 0.0 );
	// (the foam is cleared by shore_sim.js: it would be one storage buffer too many here)
}

// Foam, carried by the water like a dye: traced back along the flow (semi-Lagrangian), made where
// the water breaks (tall for its depth, with a steep surface) or races as a bore, and fading with
// time. Two kinds, made together: fresh foam (the solid white of the lip) fades quickly, the foam
// amount (what lingers as web lace) fades over the foam fade part of a swell period, so the backwash
// has cleared just before the next wave. Also each cell's recent crest and trough level (relaxing
// toward the water level over about a swell period), which tells where the water is on its wave.
// Runs first in a step, on the state the last step left (the src copies).
@compute @workgroup_size( 8, 8 )
fn cs_foam( @builtin( global_invocation_id ) id : vec3u ) {
	let n = sim.size;
	if ( id.x >= n || id.y >= n ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let index = id.y * n + id.x;
	let bed = ground[ index ];
	if ( cell_role( cell_world( id.xy ), bed ) != 0u ) {
		foam_dst[ index ] = vec4f( 0.0 );   // driven or far out: the open sea's own foam shows there
		return;
	}
	// carried: read the foam where this cell's water was one step ago (bilinear over the cell centres)
	let p = vec2f( f32( x ) + 0.5, f32( y ) + 0.5 );
	let velocity = vec2f( read_vel_x( p ), read_vel_z( p ) );
	let back = p - velocity * sim.dt / sim.cell - 0.5;
	let i = vec2i( floor( back ) );
	let f = back - floor( back );
	let a = foam_src[ cell_index( i.x, i.y ) ].xy;
	let b = foam_src[ cell_index( i.x + 1, i.y ) ].xy;
	let c = foam_src[ cell_index( i.x, i.y + 1 ) ].xy;
	let d = foam_src[ cell_index( i.x + 1, i.y + 1 ) ].xy;
	var foam = mix( mix( a, b, f.x ), mix( c, d, f.x ), f.y );   // x = amount, y = fresh
	// made: the same breaking test as the damping in face_velocity, plus fast water with a steep face
	let water = depth_src[ index ];
	let surface = bed + water;
	let left = ground[ cell_index( x - 1, y ) ] + depth_src[ cell_index( x - 1, y ) ];
	let right = ground[ cell_index( x + 1, y ) ] + depth_src[ cell_index( x + 1, y ) ];
	let behind = ground[ cell_index( x, y - 1 ) ] + depth_src[ cell_index( x, y - 1 ) ];
	let ahead = ground[ cell_index( x, y + 1 ) ] + depth_src[ cell_index( x, y + 1 ) ];
	let steep = length( vec2f( right - left, ahead - behind ) ) / ( 2.0 * sim.cell );
	let still_depth = max( -bed, 0.1 );
	let breaking = smoothstep( 0.3, 0.6, max( surface, 0.0 ) / still_depth ) * smoothstep( 0.05, 0.25, steep );
	let bore = smoothstep( 1.5, 3.0, length( velocity ) ) * smoothstep( 0.05, 0.2, steep );
	let wet = smoothstep( DRY, 0.05, water );
	foam += vec2f( max( breaking, bore ) * wet * sim.foam_emit * sim.dt );
	// fading: each kind fades to about 5 % over its time (three time constants). Foam on drained, thin
	// water lasts the backwash life times as long, and fast water tears foam apart sooner (dissipate).
	let period = max( ocean.shore0.x, 0.5 );
	let drained = mix( max( sim.backwash_life, 0.05 ), 1.0, wet ) / ( 1.0 + sim.dissipate * length( velocity ) );
	let amount_life = max( sim.foam_fade * period / 3.0, 0.05 ) * drained;
	let fresh_life = max( FRESH_FADE * period / 3.0, 0.05 ) * drained;
	foam.x *= exp( -sim.dt / amount_life );
	foam.y *= exp( -sim.dt / fresh_life );
	foam = saturate( foam );
	// the recent crest and trough here: pushed out at once by the water level, and relaxing back
	// toward it over about a swell period (so they last from one wave to the next)
	var range = foam_src[ index ].zw;   // x = crest, y = trough
	let relax = 1.0 - exp( -sim.dt / period );
	range.x = max( surface, mix( range.x, surface, relax ) );
	range.y = min( surface, mix( range.y, surface, relax ) );
	foam_dst[ index ] = vec4f( foam, range );
}

@compute @workgroup_size( 8, 8 )
fn cs_advect( @builtin( global_invocation_id ) id : vec3u ) {
	let n = sim.size;
	let step = sim.dt / sim.cell;   // metres per second -> cells per step
	// x face ( x, y + 0.5 ): trace back along the velocity there, read the x velocity
	if ( id.x <= n && id.y < n ) {
		let p = vec2f( f32( id.x ), f32( id.y ) + 0.5 );
		let back = p - vec2f( vel_x_src[ id.y * ( n + 1u ) + id.x ], read_vel_z( p ) ) * step;
		vel_x_dst[ id.y * ( n + 1u ) + id.x ] = read_vel_x( back );
	}
	// z face ( x + 0.5, y )
	if ( id.x < n && id.y <= n ) {
		let p = vec2f( f32( id.x ) + 0.5, f32( id.y ) );
		let back = p - vec2f( read_vel_x( p ), vel_z_src[ id.y * n + id.x ] ) * step;
		vel_z_dst[ id.y * n + id.x ] = read_vel_z( back );
	}
}

@compute @workgroup_size( 8, 8 )
fn cs_height( @builtin( global_invocation_id ) id : vec3u ) {
	let n = sim.size;
	if ( id.x >= n || id.y >= n ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let index = id.y * n + id.x;
	let bed = ground[ index ];
	let xz = cell_world( id.xy );
	let role = cell_role( xz, bed );
	if ( role == 2u ) {
		depth_dst[ index ] = max( -bed, 0.0 );   // far out at sea: calm, at sea level
		return;
	}
	if ( role == 1u ) {
		depth_dst[ index ] = max( drive_level( xz ) - bed, 0.0 );   // driven: the incoming water
		return;
	}
	let here = depth_src[ index ];
	// water through each face: velocity x the depth on the side it comes from (upwind)
	let u_left = vel_x_dst[ x_face( x, y ) ];
	let u_right = vel_x_dst[ x_face( x + 1, y ) ];
	let w_back = vel_z_dst[ z_face( x, y ) ];
	let w_front = vel_z_dst[ z_face( x, y + 1 ) ];
	let h_left = select( here, depth_src[ cell_index( x - 1, y ) ], u_left > 0.0 );
	let h_right = select( depth_src[ cell_index( x + 1, y ) ], here, u_right > 0.0 );
	let h_back = select( here, depth_src[ cell_index( x, y - 1 ) ], w_back > 0.0 );
	let h_front = select( depth_src[ cell_index( x, y + 1 ) ], here, w_front > 0.0 );
	let net_out = ( u_right * h_right - u_left * h_left ) + ( w_front * h_front - w_back * h_back );
	var new_depth = max( here - net_out * sim.dt / sim.cell, 0.0 );
	// water left on land soaks into the ground, so nothing is stranded for good on cliff ledges or dunes
	if ( bed > 0.0 ) {
		new_depth = max( new_depth - SEEP * sim.dt, 0.0 );
	}
	depth_dst[ index ] = new_depth;
}

// One face's new velocity: gravity down the slope of the water surface between the two cells,
// bottom friction, dry faces stopped, capped speed; driven and far cells set it directly.
fn face_velocity( velocity : f32, a : u32, b : u32, xz_a : vec2f, xz_b : vec2f, along : vec2f ) -> f32 {
	let bed_a = ground[ a ];
	let bed_b = ground[ b ];
	let role_a = cell_role( xz_a, bed_a );
	let role_b = cell_role( xz_b, bed_b );
	if ( role_a == 2u || role_b == 2u ) {
		return 0.0;
	}
	if ( role_a == 1u || role_b == 1u ) {
		// the incoming water: moving forward under a crest, back under a trough
		let mid = ( xz_a + xz_b ) * 0.5;
		let level = drive_level( mid );
		let still_depth = max( -min( bed_a, bed_b ), 0.1 );
		return dot( drive_direction( mid ), along ) * level * sqrt( GRAVITY / still_depth );
	}
	let depth_a = depth_dst[ a ];
	let depth_b = depth_dst[ b ];
	let surface_a = bed_a + depth_a;
	let surface_b = bed_b + depth_b;
	// the water depth this face would carry (the higher side's)
	let carried = select( depth_b, depth_a, surface_a > surface_b );
	if ( carried < DRY ) {
		return 0.0;
	}
	var v = velocity - GRAVITY * sim.dt / sim.cell * ( surface_b - surface_a );
	let face_depth = max( ( depth_a + depth_b ) * 0.5, DRY );
	let bottom = clamp( 1.0 / max( face_depth, 0.1 ), 0.02, 4.0 );
	v /= 1.0 + sim.friction * bottom * sim.dt;
	// breaking: the equations have no breaking, so a wave reaching the beach kept its energy and
	// bounced back out to sea. Where the water stands tall for the depth under it and its surface
	// drops steeply, take the flow out quickly (the energy real surf loses to turbulence and foam).
	let still_depth = max( -min( bed_a, bed_b ), 0.1 );
	let crest = max( max( surface_a, surface_b ), 0.0 );
	let steep = abs( surface_b - surface_a ) / sim.cell;
	let breaking = smoothstep( 0.3, 0.6, crest / still_depth ) * smoothstep( 0.05, 0.25, steep );
	v /= 1.0 + sim.break_damping * breaking * sim.dt;
	let limit = 0.25 * sim.cell / sim.dt;   // a quarter cell per step at most, so a cell can never send out more than it holds
	return clamp( v, -limit, limit );
}

@compute @workgroup_size( 8, 8 )
fn cs_velocity( @builtin( global_invocation_id ) id : vec3u ) {
	let n = sim.size;
	let x = i32( id.x );
	let y = i32( id.y );
	// x face between cells ( x - 1, y ) and ( x, y ); the map edge is a wall
	if ( id.x <= n && id.y < n ) {
		let face = id.y * ( n + 1u ) + id.x;
		if ( id.x == 0u || id.x == n ) {
			vel_x_dst[ face ] = 0.0;
		} else {
			let a = cell_index( x - 1, y );
			let b = cell_index( x, y );
			vel_x_dst[ face ] = face_velocity( vel_x_dst[ face ], a, b, cell_world( vec2u( id.x - 1u, id.y ) ), cell_world( id.xy ), vec2f( 1.0, 0.0 ) );
		}
	}
	// z face between cells ( x, y - 1 ) and ( x, y )
	if ( id.x < n && id.y <= n ) {
		let face = id.y * n + id.x;
		if ( id.y == 0u || id.y == n ) {
			vel_z_dst[ face ] = 0.0;
		} else {
			let a = cell_index( x, y - 1 );
			let b = cell_index( x, y );
			vel_z_dst[ face ] = face_velocity( vel_z_dst[ face ], a, b, cell_world( vec2u( id.x, id.y - 1u ) ), cell_world( id.xy ), vec2f( 0.0, 1.0 ) );
		}
	}
}

@compute @workgroup_size( 8, 8 )
fn cs_output( @builtin( global_invocation_id ) id : vec3u ) {
	let n = sim.size;
	if ( id.x >= n || id.y >= n ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let index = id.y * n + id.x;
	let water = depth_dst[ index ];
	// velocity at the cell centre: the average of its two faces each way
	var velocity = vec2f( vel_x_dst[ x_face( x, y ) ] + vel_x_dst[ x_face( x + 1, y ) ], vel_z_dst[ z_face( x, y ) ] + vel_z_dst[ z_face( x, y + 1 ) ] ) * 0.5;
	velocity *= smoothstep( 0.0, 0.02, water );   // thin films report little speed
	// A dry cell's surface is NOT its ground height: the water surface reads this map smoothly, and
	// blending a wet cell at sea level with a dry cliff cell 10 m up drew a sheet of water climbing the
	// cliff. A dry cell next to water gets that water's level (or its ground, if lower); a dry cell with
	// no wet neighbour sits just under its ground, so the water surface never rises over dry land.
	let bed = ground[ index ];
	var level = bed + water;
	if ( water < 0.005 ) {
		var wet_level = -1e6;
		var neighbours = array<vec2i, 4>( vec2i( -1, 0 ), vec2i( 1, 0 ), vec2i( 0, -1 ), vec2i( 0, 1 ) );
		for ( var k = 0; k < 4; k++ ) {
			let offset = neighbours[ k ];
			let other = cell_index( x + offset.x, y + offset.y );
			if ( depth_dst[ other ] >= 0.005 ) {
				wet_level = max( wet_level, ground[ other ] + depth_dst[ other ] );
			}
		}
		level = select( bed - 0.05, min( bed, wet_level ), wet_level > -1e5 );
	}
	textureStore( output_map, id.xy, vec4f( level, velocity, water ) );
	// foam: amount, fresh, and where the water is between its recent trough (0) and crest (1)
	let foam = foam_dst[ index ].xy;
	let range = foam_dst[ index ].zw;
	let on_wave = saturate( ( bed + water - range.y ) / max( range.x - range.y, MIN_WAVE ) );
	textureStore( foam_output, id.xy, vec4f( foam, on_wave, 1.0 ) );
}
