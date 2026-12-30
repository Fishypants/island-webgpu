// ---------------------------------------------------------------------------
// Terrain generation (compute). Every pass of the terrain build lives here and
// shares one explicit bind group layout (see island/terrain.js):
//	cs_generate         base island shape and seabed, resets the simulation state
//	cs_rain .. cs_thermal  one iteration of erosion (run in that order, many times)
//	cs_shore_blur, cs_shore_blur_copy  smooth the terrain near sea level (after erosion)
//	cs_jfa_*            shoreline distance field (jump flooding)
//	cs_cliffs           carves cliff faces into high coast (writes terrain_b; cs_shore_blur_copy copies back)
//	cs_beach_height     finds the height of the beach at the foot of the cliffs (aux.w)
//	cs_reef             raises the reef's mounds in a ring out at sea and writes the reef mask (aux.z)
//	                    (writes terrain_b; cs_shore_blur_copy copies back)
//	cs_masks            global masks for texturing and scattering
//	cs_ao               sky visibility (AO / horizon) bake
//	cs_write_height     copies the eroded (or original) heights into the render texture
//
// Erosion is the "virtual pipe" model of Mei, Decaudin and Hu (2007): water flows
// between cells through pipes, dissolves terrain where it runs fast and steep, and
// drops sediment where it slows down. Thermal erosion slumps slopes steeper than the
// talus angle. The sea (height below 0) swallows water, and the sediment it carries
// is taken away by currents (dumping it at the waterline built an unnatural lip).
//
// Data is one value per cell, cell (x, y) at index y * resolution + x.
// World position of a cell centre: ( cell + 0.5 ) * cell_size - terrain_size / 2 (metres).
// ---------------------------------------------------------------------------

// #include lib/noise.wgsl
// #include lib/terrain_common.wgsl

struct TerrainParams {
	resolution : u32,         // cells per side
	seed : u32,
	iterations : f32,         // erosion iterations (used to normalise the wetness mask)
	cell_size : f32,          // metres per cell
	terrain_size : f32,       // metres per side
	island_radius : f32,      // metres
	peak_height : f32,        // metres
	hill_scale : f32,         // metres per noise cell for the hills
	ridge_amount : f32,       // 0 = rounded hills, 1 = ridged karst
	coast_roughness : f32,    // large-scale coastline warp strength
	coast_detail : f32,       // small-scale coastline detail (coves, points) and beach variation
	nearshore_depth : f32,    // metres: depth reached just off the beach, before the shelf levels out
	shelf_depth : f32,        // metres, depth at the outer edge of the shelf
	shelf_width : f32,        // metres
	deep_depth : f32,         // metres, depth beyond the drop-off
	dt : f32,                 // erosion time step
	gravity : f32,
	rain : f32,               // metres of water added per iteration
	capacity : f32,           // sediment capacity factor (erosion strength)
	dissolve : f32,           // how fast water picks up sediment
	deposit : f32,            // how fast water drops sediment
	evaporation : f32,        // fraction of water lost per iteration
	min_tilt : f32,           // minimum slope factor, so flat ground still erodes a little
	talus_tan : f32,          // tangent of the talus (slump) angle
	thermal_rate : f32,       // how fast steep slopes slump (0..0.5)
	show_eroded : f32,        // 1 = render eroded heights, 0 = original
	shore_blur_height : f32,  // metres above and below sea level that get smoothed (0 = off)
	shore_blur_radius : f32,  // metres: how far the smoothing reaches sideways
	cliff_coverage : f32,     // 0..1: how much of the high coast becomes cliff (0 = off)
	cliff_min_height : f32,   // metres: land must reach this height behind the face to get a cliff
	cliff_steepness : f32,    // 0..1: face width from about 10 m (0) to 0.6 m (1)
	cliff_distance : f32,     // metres inland from the waterline where the face stands
	cliff_ledges : f32,       // number of steps across the face (0 = a single face)
	cliff_variation : f32,    // 0..1: how much the face position wanders along the coast
	cliff_height : f32,       // metres: the cliff top is lifted to at least this (0 = only cut existing land)
	reef_coverage : f32,      // 0..1: how much of the reef ring becomes reef (0 = no reef)
	reef_patch : f32,         // metres: size of the reef patches
	reef_breakup : f32,       // 0..1: how much a finer noise breaks up their edges
	reef_height_min : f32,    // metres: mound height above the seabed, lowest patches
	reef_height_max : f32,    // metres: tallest patches
	reef_start : f32,         // metres out from the coast where the reef starts
	reef_end : f32,           // and where it ends
	reef_falloff : f32,       // metres over which the height rises after the start and dies down before the end
	reef_depth_min : f32,     // metres below sea level: only seabed deeper than this
	reef_depth_max : f32,     // and shallower than this
	reef_lumps : f32,         // metres: height of the lumps (coral heads) on the mounds
	reef_lump_size : f32,     // metres between lumps
	reef_roundness : f32,     // 0..1: 0 steep-sided mounds .. 1 broad rounded domes
	reef_blend : f32,         // 0..1: how gradually the reef rises out of the seabed (0 sharp edge, 0.5 as before)
	pad2 : f32,
	pad3 : f32,
	pad4 : f32,
}

struct JfaStep {
	step : i32,
	pad0 : i32,
	pad1 : i32,
	pad2 : i32,
}

@group( 0 ) @binding( 0 ) var<uniform> params : TerrainParams;
@group( 0 ) @binding( 1 ) var<storage, read_write> terrain_a : array<vec2f>;     // x = height, y = sediment
@group( 0 ) @binding( 2 ) var<storage, read_write> terrain_b : array<vec2f>;     // ping-pong copy of terrain_a
@group( 0 ) @binding( 3 ) var<storage, read_write> water : array<vec4f>;         // x = water depth, yz = velocity
@group( 0 ) @binding( 4 ) var<storage, read_write> flux : array<vec4f>;          // outflow to left, right, up (-y), down (+y)
@group( 0 ) @binding( 5 ) var<storage, read_write> accum : array<vec4f>;         // x = flow, y = deposited, z = water sum, w = slumped
@group( 0 ) @binding( 6 ) var<storage, read_write> aux : array<vec4f>;           // x = height before erosion, y = shoreline distance, z = reef mask, w = height of the beach below a cliff (metres, NO_BEACH: none)
@group( 0 ) @binding( 7 ) var<storage, read_write> seeds_a : array<vec2i>;       // jump flood: nearest coast cell
@group( 0 ) @binding( 8 ) var<storage, read_write> seeds_b : array<vec2i>;
@group( 0 ) @binding( 9 ) var<uniform> jfa : JfaStep;
@group( 0 ) @binding( 10 ) var height_out : texture_storage_2d<r32float, write>;
@group( 0 ) @binding( 11 ) var mask_a_out : texture_storage_2d<rgba8unorm, write>;  // slope, curvature, flow, sediment
@group( 0 ) @binding( 12 ) var mask_b_out : texture_storage_2d<rgba8unorm, write>;  // wetness, cavity, talus, shoreline
@group( 0 ) @binding( 13 ) var ao_out : texture_storage_2d<rgba8unorm, write>;      // x = sky visibility, y = reef mask, z = height of the beach below a cliff (lib/terrain_common.wgsl)

// ---- helpers ----

fn cell_index( x : i32, y : i32 ) -> u32 {
	let r = i32( params.resolution );
	let cx = clamp( x, 0, r - 1 );
	let cy = clamp( y, 0, r - 1 );
	return u32( cy * r + cx );
}

fn in_bounds( id : vec3u ) -> bool {
	return id.x < params.resolution && id.y < params.resolution;
}

fn cell_world( x : i32, y : i32 ) -> vec2f {
	return ( vec2f( f32( x ), f32( y ) ) + 0.5 ) * params.cell_size - params.terrain_size * 0.5;
}

// Bilinear lookup of the height in terrain_a at a fractional cell position.
fn height_a_bilinear( p : vec2f ) -> f32 {
	let base = floor( p - 0.5 );
	let f = p - 0.5 - base;
	let x = i32( base.x );
	let y = i32( base.y );
	let h00 = terrain_a[ cell_index( x, y ) ].x;
	let h10 = terrain_a[ cell_index( x + 1, y ) ].x;
	let h01 = terrain_a[ cell_index( x, y + 1 ) ].x;
	let h11 = terrain_a[ cell_index( x + 1, y + 1 ) ].x;
	return mix( mix( h00, h10, f.x ), mix( h01, h11, f.x ), f.y );
}

// Bilinear lookup of the sediment in terrain_b at a fractional cell position.
fn sediment_b_bilinear( p : vec2f ) -> f32 {
	let base = floor( p - 0.5 );
	let f = p - 0.5 - base;
	let x = i32( base.x );
	let y = i32( base.y );
	let s00 = terrain_b[ cell_index( x, y ) ].y;
	let s10 = terrain_b[ cell_index( x + 1, y ) ].y;
	let s01 = terrain_b[ cell_index( x, y + 1 ) ].y;
	let s11 = terrain_b[ cell_index( x + 1, y + 1 ) ].y;
	return mix( mix( s00, s10, f.x ), mix( s01, s11, f.x ), f.y );
}

// ---- base shape ----

// Builds the island: a warped coastline, beaches rising into hills and karst ridges,
// and a seabed that slopes to a shallow shelf, then drops to deep water.
// Also clears all erosion state.
@compute @workgroup_size( 8, 8 )
fn cs_generate( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let p = cell_world( x, y );
	let seed = params.seed;
	let no_tiling = vec2f( 0.0 );

	// coastline: distance from the centre, measured through two domain warps (a large one for the
	// overall shape, a finer one for bays and headlands), plus small noise for coves and points
	let warp_cell = 88.0;
	let fine_cell = 24.0;
	let warped = noise_domain_warp( p / warp_cell, no_tiling, seed, NOISE_PERLIN, params.coast_roughness, 4, 2.0, 0.5 ) * warp_cell;
	let warped_fine = noise_domain_warp( warped / fine_cell, no_tiling, seed + 3u, NOISE_PERLIN, params.coast_detail * 0.35, 3, 2.0, 0.5 ) * fine_cell;
	let coves = noise_fractal( p / 10.0, no_tiling, seed + 5u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 ) * 2.4 * params.coast_detail;
	let inside = params.island_radius - length( warped_fine ) + coves;   // metres inside the coast (negative at sea)

	// beach steepness varies along the coast: wide gentle beaches and short steep ones
	let beach_noise = noise_fractal( p / 48.0, no_tiling, seed + 41u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 ) * 0.5 + 0.5;
	let beach_slope = mix( 0.03, 0.03 + 0.12 * params.coast_detail, beach_noise );

	// one continuous coast profile, the same slope on both sides of the waterline:
	//	land: beach rising smoothly toward about 1.2 m, then hills growing toward the interior
	//	sea:  smooth drop to the near-shore depth, a gentle shelf, then the drop-off to deep water
	var height = 0.0;
	if ( inside >= 0.0 ) {
		let beach = 1.2 * ( 1.0 - exp( -inside * beach_slope / 1.2 ) );
		let hills = noise_fractal( p / params.hill_scale, no_tiling, seed + 11u, NOISE_PERLIN, FRACTAL_HYBRID, 6, 2.0, 0.5 ) * 0.5 + 0.5;
		let ridges = noise_fractal( p / ( params.hill_scale * 0.45 ), no_tiling, seed + 23u, NOISE_PERLIN, FRACTAL_RIDGED, 5, 2.0, 0.5 ) * 0.5 + 0.5;
		let relief = mix( hills, hills * 0.55 + ridges * 0.6, params.ridge_amount );
		let interior = smoothstep( 0.0, params.island_radius * 0.6, inside );
		height = beach + params.peak_height * interior * interior * relief;
	} else {
		let outside = -inside;
		let nearshore = params.nearshore_depth;
		height = -nearshore * ( 1.0 - exp( -outside * beach_slope / nearshore ) );
		height -= smoothstep( 0.0, params.shelf_width, outside ) * max( params.shelf_depth - nearshore, 0.0 );
		height -= smoothstep( params.shelf_width, params.shelf_width + 80.0, outside ) * ( params.deep_depth - params.shelf_depth );
		// gentle undulation of the sea floor, fading in away from the beach
		height += noise_fractal( p / 24.0, no_tiling, seed + 37u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.5 ) * 0.32 * smoothstep( 0.0, 16.0, outside );
	}

	let i = cell_index( x, y );
	terrain_a[ i ] = vec2f( height, 0.0 );
	terrain_b[ i ] = vec2f( height, 0.0 );
	water[ i ] = vec4f( 0.0 );
	flux[ i ] = vec4f( 0.0 );
	accum[ i ] = vec4f( 0.0 );
	aux[ i ] = vec4f( height, 0.0, 0.0, 0.0 );
}

// ---- erosion: one iteration = rain, flux, water, erode, transport, thermal ----

// 1. Rain falls on land; the sea swallows any water that reaches it.
@compute @workgroup_size( 8, 8 )
fn cs_rain( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let i = cell_index( i32( id.x ), i32( id.y ) );
	var cell_water = water[ i ];
	if ( terrain_a[ i ].x < 0.0 ) {
		cell_water.x = 0.0;
	} else {
		cell_water.x += params.rain;
	}
	water[ i ] = cell_water;
}

// 2. Outflow through the four virtual pipes, driven by the water surface height difference.
@compute @workgroup_size( 8, 8 )
fn cs_flux( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let r = i32( params.resolution );
	let i = cell_index( x, y );
	let depth = water[ i ].x;
	let surface = terrain_a[ i ].x + depth;
	// surface height of each neighbour (left, right, up, down)
	let surface_l = terrain_a[ cell_index( x - 1, y ) ].x + water[ cell_index( x - 1, y ) ].x;
	let surface_r = terrain_a[ cell_index( x + 1, y ) ].x + water[ cell_index( x + 1, y ) ].x;
	let surface_u = terrain_a[ cell_index( x, y - 1 ) ].x + water[ cell_index( x, y - 1 ) ].x;
	let surface_d = terrain_a[ cell_index( x, y + 1 ) ].x + water[ cell_index( x, y + 1 ) ].x;
	// pipe cross-section = cell_size^2, length = cell_size, so the factor is dt * g * cell_size
	let k = params.dt * params.gravity * params.cell_size;
	var f = flux[ i ];
	f.x = max( 0.0, f.x + k * ( surface - surface_l ) );
	f.y = max( 0.0, f.y + k * ( surface - surface_r ) );
	f.z = max( 0.0, f.z + k * ( surface - surface_u ) );
	f.w = max( 0.0, f.w + k * ( surface - surface_d ) );
	// no flow out of the map edges
	if ( x == 0 ) { f.x = 0.0; }
	if ( x == r - 1 ) { f.y = 0.0; }
	if ( y == 0 ) { f.z = 0.0; }
	if ( y == r - 1 ) { f.w = 0.0; }
	// never send out more water than the cell holds
	let total_out = ( f.x + f.y + f.z + f.w ) * params.dt;
	let volume = depth * params.cell_size * params.cell_size;
	if ( total_out > volume ) {
		f *= volume / max( total_out, 1e-8 );
	}
	flux[ i ] = f;
}

// 3. Moves the water: new depth from in/outflow, velocity from the flow through the cell.
@compute @workgroup_size( 8, 8 )
fn cs_water( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	let f = flux[ i ];
	let f_l = flux[ cell_index( x - 1, y ) ];
	let f_r = flux[ cell_index( x + 1, y ) ];
	let f_u = flux[ cell_index( x, y - 1 ) ];
	let f_d = flux[ cell_index( x, y + 1 ) ];
	// inflow comes from the neighbours' pipes that point at this cell
	let inflow = f_l.y + f_r.x + f_u.w + f_d.z;
	let outflow = f.x + f.y + f.z + f.w;
	let area = params.cell_size * params.cell_size;
	let old_depth = water[ i ].x;
	var depth = max( 0.0, old_depth + params.dt * ( inflow - outflow ) / area );
	// velocity = average flow through the cell / ( width * average depth )
	let mean_depth = max( ( old_depth + depth ) * 0.5, 1e-3 );
	let flow_x = ( f_l.y - f.x + f.y - f_r.x ) * 0.5;
	let flow_y = ( f_u.w - f.z + f.w - f_d.z ) * 0.5;
	var velocity = vec2f( flow_x, flow_y ) / ( params.cell_size * mean_depth );
	let speed = length( velocity );
	if ( speed > 6.3 ) {
		velocity *= 6.3 / speed;
	}
	depth *= 1.0 - params.evaporation;
	if ( terrain_a[ i ].x < 0.0 ) {
		depth = 0.0;
	}
	water[ i ] = vec4f( depth, velocity, 0.0 );
	// record how much water flowed here (for the flow and wetness masks)
	var a = accum[ i ];
	a.x += length( velocity ) * depth;
	a.z += depth;
	accum[ i ] = a;
}

// 4. Fast water on steep ground picks up sediment; slow water drops it. Reads terrain_a, writes terrain_b.
@compute @workgroup_size( 8, 8 )
fn cs_erode( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	var height = terrain_a[ i ].x;
	var sediment = terrain_a[ i ].y;
	let cell_water = water[ i ];
	// slope from central differences
	let dx = ( terrain_a[ cell_index( x + 1, y ) ].x - terrain_a[ cell_index( x - 1, y ) ].x ) / ( 2.0 * params.cell_size );
	let dy = ( terrain_a[ cell_index( x, y + 1 ) ].x - terrain_a[ cell_index( x, y - 1 ) ].x ) / ( 2.0 * params.cell_size );
	let gradient = length( vec2f( dx, dy ) );
	let sin_tilt = max( gradient / sqrt( 1.0 + gradient * gradient ), params.min_tilt );
	// how much sediment this water could carry (very shallow water carries less)
	let speed = length( cell_water.yz );
	let capacity = params.capacity * sin_tilt * speed * saturate( cell_water.x / 0.02 );
	var a = accum[ i ];
	if ( height < 0.0 ) {
		// reached the sea: currents carry the sediment away
		sediment = 0.0;
	} else if ( capacity > sediment ) {
		let amount = min( params.dissolve * ( capacity - sediment ), 0.02 );
		height -= amount;
		sediment += amount;
	} else {
		let amount = params.deposit * ( sediment - capacity );
		height += amount;
		sediment -= amount;
		a.y += amount;
	}
	accum[ i ] = a;
	terrain_b[ i ] = vec2f( height, sediment );
}

// 5. Carries sediment along with the water (looks upstream for where it came from). terrain_b -> terrain_a.
@compute @workgroup_size( 8, 8 )
fn cs_transport( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let i = cell_index( i32( id.x ), i32( id.y ) );
	let velocity = water[ i ].yz;
	let upstream = vec2f( id.xy ) + 0.5 - velocity * params.dt / params.cell_size;
	terrain_a[ i ].y = sediment_b_bilinear( upstream );
}

// 6. Slopes steeper than the talus angle slump toward their lower neighbours. terrain_b -> terrain_a.
// Every pair of cells exchanges the same amount in opposite directions, so no material is lost.
@compute @workgroup_size( 8, 8 )
fn cs_thermal( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	let height = terrain_b[ i ].x;
	var change = 0.0;
	for ( var oy = -1; oy <= 1; oy++ ) {
		for ( var ox = -1; ox <= 1; ox++ ) {
			if ( ox == 0 && oy == 0 ) {
				continue;
			}
			let neighbour = terrain_b[ cell_index( x + ox, y + oy ) ].x;
			let distance = params.cell_size * length( vec2f( f32( ox ), f32( oy ) ) );
			let limit = params.talus_tan * distance;
			// material leaving this cell, and material arriving from the neighbour
			change -= max( 0.0, ( height - neighbour ) - limit ) * params.thermal_rate / 8.0;
			change += max( 0.0, ( neighbour - height ) - limit ) * params.thermal_rate / 8.0;
		}
	}
	terrain_a[ i ].x = height + change;
	accum[ i ].w += max( change, 0.0 );
}

// ---- shoreline smoothing ----

// Blends the terrain near sea level toward a blurred copy of itself, removing small erosion
// ripples at the waterline. Full strength at sea level, fading to none at +- shore_blur_height.
// Reads terrain_a, writes heights to terrain_b (cs_shore_blur_copy then copies them back).
@compute @workgroup_size( 8, 8 )
fn cs_shore_blur( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let i = cell_index( i32( id.x ), i32( id.y ) );
	let height = terrain_a[ i ].x;
	let strength = 1.0 - saturate( abs( height ) / max( params.shore_blur_height, 1e-3 ) );
	var result = height;
	if ( params.shore_blur_height > 0.0 && strength > 0.0 ) {
		// gaussian-weighted average over a disk (32 taps on a spiral)
		let radius = params.shore_blur_radius / params.cell_size;
		let centre = vec2f( id.xy ) + 0.5;
		var total = 0.0;
		var weight_sum = 0.0;
		for ( var k = 0; k < 32; k++ ) {
			let t = ( f32( k ) + 0.5 ) / 32.0;
			let angle = f32( k ) * 2.39996;
			let offset = vec2f( cos( angle ), sin( angle ) ) * sqrt( t ) * radius;
			let w = exp( -t * 2.0 );
			total += height_a_bilinear( centre + offset ) * w;
			weight_sum += w;
		}
		// smoothstep makes the fade-out soft at the edges of the band
		result = mix( height, total / weight_sum, smoothstep( 0.0, 1.0, strength ) );
	}
	terrain_b[ i ] = vec2f( result, terrain_a[ i ].y );
}

@compute @workgroup_size( 8, 8 )
fn cs_shore_blur_copy( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let i = cell_index( i32( id.x ), i32( id.y ) );
	terrain_a[ i ] = terrain_b[ i ];
}

// ---- shoreline distance (jump flooding) ----

// Seeds: every cell on the coastline (a sea / land sign change with a neighbour) points at itself.
@compute @workgroup_size( 8, 8 )
fn cs_jfa_init( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let land = terrain_a[ cell_index( x, y ) ].x >= 0.0;
	var coast = false;
	coast = coast || ( ( terrain_a[ cell_index( x - 1, y ) ].x >= 0.0 ) != land );
	coast = coast || ( ( terrain_a[ cell_index( x + 1, y ) ].x >= 0.0 ) != land );
	coast = coast || ( ( terrain_a[ cell_index( x, y - 1 ) ].x >= 0.0 ) != land );
	coast = coast || ( ( terrain_a[ cell_index( x, y + 1 ) ].x >= 0.0 ) != land );
	var seed = vec2i( -1 );
	if ( coast ) {
		seed = vec2i( x, y );
	}
	seeds_a[ cell_index( x, y ) ] = seed;
}

// One jump-flood step: look jfa.step cells away in 8 directions and keep the nearest coast cell found.
fn jfa_best( x : i32, y : i32, from_a : bool ) -> vec2i {
	var best = vec2i( -1 );
	var best_distance = 1e20;
	for ( var oy = -1; oy <= 1; oy++ ) {
		for ( var ox = -1; ox <= 1; ox++ ) {
			let nx = x + ox * jfa.step;
			let ny = y + oy * jfa.step;
			if ( nx < 0 || ny < 0 || nx >= i32( params.resolution ) || ny >= i32( params.resolution ) ) {
				continue;
			}
			var candidate = vec2i( -1 );
			if ( from_a ) {
				candidate = seeds_a[ cell_index( nx, ny ) ];
			} else {
				candidate = seeds_b[ cell_index( nx, ny ) ];
			}
			if ( candidate.x < 0 ) {
				continue;
			}
			let offset = vec2f( candidate - vec2i( x, y ) );
			let distance = dot( offset, offset );
			if ( distance < best_distance ) {
				best_distance = distance;
				best = candidate;
			}
		}
	}
	return best;
}

@compute @workgroup_size( 8, 8 )
fn cs_jfa_step_ab( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	seeds_b[ cell_index( i32( id.x ), i32( id.y ) ) ] = jfa_best( i32( id.x ), i32( id.y ), true );
}

@compute @workgroup_size( 8, 8 )
fn cs_jfa_step_ba( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	seeds_a[ cell_index( i32( id.x ), i32( id.y ) ) ] = jfa_best( i32( id.x ), i32( id.y ), false );
}

// Signed distance to the coast in metres (positive on land, negative at sea), from the final seeds in seeds_a.
@compute @workgroup_size( 8, 8 )
fn cs_jfa_resolve( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let i = cell_index( i32( id.x ), i32( id.y ) );
	let seed = seeds_a[ i ];
	var distance = 1e4;
	if ( seed.x >= 0 ) {
		distance = length( vec2f( seed - vec2i( id.xy ) ) ) * params.cell_size;
	}
	if ( terrain_a[ i ].x < 0.0 ) {
		distance = -distance;
	}
	aux[ i ].y = distance;
}

// ---- cliffs ----

// Turns coast into cliffs: seaward of the face the land is cut down to a low rock platform,
// the face rises steeply, and behind it the ground is lifted to the cliff top: the height of the
// land a little further inland, or cliff_height if that is higher (so low coast gets cliffs too).
// Further inland the lift fades back into the original ground over a distance that grows with
// the lift, so a raised cliff top slopes gently down into the hills behind it.
// Noise decides which stretches of coast get cliffs (coverage), moves the face in and out along
// the coast and varies the cliff height (variation). Ledges turn the face into steps.
// Runs after the shoreline distance (it needs each cell's distance and direction to the coast)
// and before the masks (so slope and the rest see the cliffs). The sea floor is left alone.
@compute @workgroup_size( 8, 8 )
fn cs_cliffs( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	let height = terrain_a[ i ].x;
	let shore = aux[ i ].y;   // metres from the coast, + inland
	var result = height;
	let seed_cell = seeds_a[ i ];
	if ( params.cliff_coverage > 0.0 && shore > 0.0 && seed_cell.x >= 0 ) {
		let p = cell_world( x, y );
		let no_tiling = vec2f( 0.0 );
		// where the face stands, wandering in and out along the coast
		let wander = noise_fractal( p / 36.0, no_tiling, params.seed + 73u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 );
		let face = max( params.cliff_distance * ( 1.0 + wander * params.cliff_variation * 0.8 ), 0.4 );
		let width = mix( 10.0, 0.6, saturate( params.cliff_steepness ) );
		let reach = face + width * 0.5 + 4.8;   // how far inland the cliff top is levelled
		let fade = 8.0 + params.cliff_height * 3.0;   // then the lift fades back to the ground over this
		if ( shore < reach + fade ) {
			// the height of the land behind the face: look inland (away from the nearest coast cell)
			let away = vec2f( vec2i( x, y ) - seed_cell );
			let inland = away / max( length( away ), 1e-3 );
			let behind = max( reach - shore, 0.0 ) / params.cell_size;
			let land_top = max( height, height_a_bilinear( vec2f( f32( x ), f32( y ) ) + 0.5 + inland * behind ) );
			// the lift: cliff_height, varied along the coast
			let height_noise = noise_fractal( p / 48.0, no_tiling, params.seed + 79u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 );
			let lift = params.cliff_height * max( 1.0 + height_noise * params.cliff_variation * 0.6, 0.2 );
			let top = max( land_top, lift );
			// which stretches of coast get cliffs: noise against coverage, and only where the land is high
			let pick = noise_fractal( p / 64.0, no_tiling, params.seed + 71u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 ) * 0.5 + 0.5;
			let threshold = 1.0 - params.cliff_coverage;
			var strength = smoothstep( threshold - 0.06, threshold + 0.06, pick );
			// min height asks for land that is already this high (so low beaches can stay beaches)
			strength *= smoothstep( params.cliff_min_height, params.cliff_min_height + 1.2, land_top );
			// the profile: 0 on the platform, 1 on the top, steep across the face
			var wall = smoothstep( face - width * 0.5, face + width * 0.5, shore );
			let ledges = floor( params.cliff_ledges );
			if ( ledges > 0.0 ) {
				let t = wall * ( ledges + 1.0 );
				let stepped = ( floor( t ) + smoothstep( 0.3, 0.7, fract( t ) ) ) / ( ledges + 1.0 );
				wall = mix( wall, stepped, 0.85 );
			}
			// platform: a little above the sea (or lower land stays as it is)
			let platform = min( height, 0.16 );
			var cliff = mix( platform, top, wall );
			// behind the cliff top, fade back to the original ground
			cliff = mix( cliff, height, smoothstep( reach, reach + fade, shore ) );
			result = mix( height, cliff, strength );
		}
	}
	terrain_b[ i ] = vec2f( result, terrain_a[ i ].y );
}

// ---- beach below the cliffs ----

// How steep a cell is (rise per metre).
fn cell_steepness( x : i32, y : i32 ) -> f32 {
	let dx = ( terrain_a[ cell_index( x + 1, y ) ].x - terrain_a[ cell_index( x - 1, y ) ].x ) / ( 2.0 * params.cell_size );
	let dy = ( terrain_a[ cell_index( x, y + 1 ) ].x - terrain_a[ cell_index( x, y - 1 ) ].x ) / ( 2.0 * params.cell_size );
	return length( vec2f( dx, dy ) );
}

const BEACH_STEEP : vec2f = vec2f( 0.3, 0.5 );     // 17 to 27 degrees: stops being beach
const WALL_STEEP : f32 = 0.7;                      // 35 degrees: a wall
const BEACH_REACH : f32 = 3.0;                     // metres from the beach that its height is known

// The height of the beach at the foot of the cliffs, for the cells within BEACH_REACH of both (aux.w).
// The terrain shader fades from sand at that height to rock above it. On the beach itself it is the
// cell's own height, on the wall the average of the beach below, the nearest cells counting most.
// Only by the sea, where the ground at the foot is low. Does not change the ground.
@compute @workgroup_size( 8, 8 )
fn cs_beach_height( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	let height = terrain_a[ i ].x;
	let shore = aux[ i ].y;
	aux[ i ].w = NO_BEACH;
	if ( shore < -4.0 || shore > 30.0 || height < -1.5 || height > 9.0 ) {
		return;
	}
	let reach = i32( ceil( BEACH_REACH / params.cell_size ) );
	// the lowest nearly flat cell in reach is beach (a ledge up on the wall is higher), and is there a wall?
	var lowest = 1e6;
	var steepest = 0.0;
	for ( var oy = -reach; oy <= reach; oy++ ) {
		for ( var ox = -reach; ox <= reach; ox++ ) {
			let steepness = cell_steepness( x + ox, y + oy );
			steepest = max( steepest, steepness );
			if ( steepness < BEACH_STEEP.x ) {
				lowest = min( lowest, terrain_a[ cell_index( x + ox, y + oy ) ].x );
			}
		}
	}
	// the average height of the beach
	var sum = 0.0;
	var weight = 0.0;
	for ( var oy = -reach; oy <= reach; oy++ ) {
		for ( var ox = -reach; ox <= reach; ox++ ) {
			let near = max( 1.0 - length( vec2f( f32( ox ), f32( oy ) ) ) * params.cell_size / BEACH_REACH, 0.0 );
			let other = terrain_a[ cell_index( x + ox, y + oy ) ].x;
			let is_beach = ( 1.0 - smoothstep( BEACH_STEEP.x, BEACH_STEEP.y, cell_steepness( x + ox, y + oy ) ) ) * ( 1.0 - smoothstep( 0.4, 0.9, other - lowest ) );
			sum += other * near * near * is_beach;
			weight += near * near * is_beach;
		}
	}
	if ( steepest < WALL_STEEP || weight < 0.001 ) {
		return;
	}
	let off_beach = max( smoothstep( BEACH_STEEP.x, BEACH_STEEP.y, cell_steepness( x, y ) ), smoothstep( 0.4, 0.9, height - lowest ) );
	let beach = mix( height, sum / weight, off_beach );
	// by the sea: elsewhere it sinks away, and the sand with it
	let by_sea = smoothstep( -1.2, -0.4, beach ) * ( 1.0 - smoothstep( 1.8, 2.8, beach ) ) * ( 1.0 - smoothstep( 18.0, 26.0, shore ) );
	aux[ i ].w = max( beach - ( 1.0 - by_sea ) * 4.0, NO_BEACH );
}

// ---- reef ----

// The reef's mounds (DESIGN.md 4.7, "Reef"): a sparse noise footprint inside the reef ring (a
// range of distances out from the coast and of depths), rounded mounds on it whose height varies
// patch to patch and rises over the falloff after the reef's start and dies down before its end,
// and lumps (cellular noise: the coral heads' scale) on top. Sand channels are left between.
// The reef mask (how much reef covers a cell, 0..1) goes into aux.z for the masks and AO passes.
// Runs after the cliffs (it needs the shoreline distance); the reef never reaches the surface.
@compute @workgroup_size( 8, 8 )
fn cs_reef( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	let height = terrain_a[ i ].x;
	let out = -aux[ i ].y;   // metres out from the coast (+ at sea)
	var result = height;
	var cover = 0.0;
	if ( params.reef_coverage > 0.0 && height < 0.0 ) {
		let p = cell_world( x, y );
		let no_tiling = vec2f( 0.0 );
		// where: depth and distance out from the coast, with soft edges
		let depth = -height;
		let inside = smoothstep( params.reef_depth_min - 2.0, params.reef_depth_min, depth ) * ( 1.0 - smoothstep( params.reef_depth_max, params.reef_depth_max + 2.0, depth ) )
			* smoothstep( params.reef_start - 3.0, params.reef_start, out ) * ( 1.0 - smoothstep( params.reef_end, params.reef_end + 3.0, out ) );
		if ( inside > 0.0 ) {
			let falloff = max( params.reef_falloff, 0.1 );
			let rise = smoothstep( params.reef_start, params.reef_start + falloff, out ) * ( 1.0 - smoothstep( params.reef_end - falloff, params.reef_end, out ) );
			// the footprint: patches from low-frequency noise, edges broken up by a finer one
			let patch_size = max( params.reef_patch, 1.0 );
			var n = noise_fractal( p / patch_size, no_tiling, params.seed + 101u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.5 ) * 0.5 + 0.5;
			n += noise_fractal( p / ( patch_size * 0.25 ), no_tiling, params.seed + 103u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 ) * 0.25 * params.reef_breakup;
			let threshold = 1.0 - params.reef_coverage;
			// roundness widens the edge, so the mound rises gradually into a dome; blend scales that
			// width (0: a sharp edge where the reef meets the seabed)
			let edge = ( 0.03 + params.reef_roundness * 0.3 ) * params.reef_blend * 2.0;
			cover = smoothstep( threshold, threshold + max( edge, 0.004 ), n ) * inside;
			// mound height: varies patch to patch, rounded on top
			let tall = noise_fractal( p / ( patch_size * 1.6 ), no_tiling, params.seed + 107u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 ) * 0.5 + 0.5;
			let mound_height = mix( params.reef_height_min, params.reef_height_max, smoothstep( 0.25, 0.75, tall ) ) * rise;
			let dome = sin( cover * PI * 0.5 );
			// lumps: rounded bumps around cellular noise points, bigger and smaller ones mixed
			let lump_size = max( params.reef_lump_size, 0.2 );
			let cells_a = noise_worley( p / lump_size, no_tiling, params.seed + 109u, 1.0 );
			let cells_b = noise_worley( p / ( lump_size * 0.45 ), no_tiling, params.seed + 113u, 1.0 );
			let bump = pow( saturate( 1.0 - cells_a.x / 0.75 ), 1.5 ) * ( 0.6 + 0.8 * cells_a.z ) + pow( saturate( 1.0 - cells_b.x / 0.75 ), 1.5 ) * 0.35;
			let lumps = bump * params.reef_lumps * smoothstep( 0.0, 0.5, cover );
			// never up to the surface: a metre of water over the reef (or the seabed, if higher)
			result = min( height + mound_height * dome + lumps, max( height, -1.0 ) );
		}
	}
	terrain_b[ i ] = vec2f( result, terrain_a[ i ].y );
	aux[ i ].z = cover;
}

// ---- masks ----

// Global masks, all 0..1:
//	mask_a: slope (0 = flat, 1 = vertical), curvature (0.5 = flat, above = concave / valley,
//	        below = convex / ridge), water flow, sediment deposited
//	mask_b: wetness, cavity, talus (slumped material), shoreline distance (0.5 = coast, lib/terrain_common.wgsl)
@compute @workgroup_size( 8, 8 )
fn cs_masks( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let i = cell_index( x, y );
	let height = terrain_a[ i ].x;
	let a = accum[ i ];

	// slope angle
	let dx = ( terrain_a[ cell_index( x + 1, y ) ].x - terrain_a[ cell_index( x - 1, y ) ].x ) / ( 2.0 * params.cell_size );
	let dy = ( terrain_a[ cell_index( x, y + 1 ) ].x - terrain_a[ cell_index( x, y - 1 ) ].x ) / ( 2.0 * params.cell_size );
	let slope = atan( length( vec2f( dx, dy ) ) ) / ( PI * 0.5 );

	// curvature over a few metres (Laplacian), positive in hollows
	let r = 3;
	let ring = terrain_a[ cell_index( x - r, y ) ].x + terrain_a[ cell_index( x + r, y ) ].x
		+ terrain_a[ cell_index( x, y - r ) ].x + terrain_a[ cell_index( x, y + r ) ].x;
	let spacing = f32( r ) * params.cell_size;
	let laplacian = ( ring - 4.0 * height ) / ( spacing * spacing );
	let curvature = saturate( 0.5 + laplacian * 0.8 );

	// cavity: how far below the average of a wider ring of samples (about 8 cells away)
	var ring_sum = 0.0;
	for ( var k = 0; k < 16; k++ ) {
		let angle = f32( k ) / 16.0 * 2.0 * PI;
		let offset = vec2i( round( vec2f( cos( angle ), sin( angle ) ) * 8.0 ) );
		ring_sum += terrain_a[ cell_index( x + offset.x, y + offset.y ) ].x;
	}
	let cavity = saturate( ( ring_sum / 16.0 - height ) / 0.8 );

	let flow = saturate( log2( 1.0 + a.x * 2.0 ) / 8.0 );
	let sediment = saturate( a.y * 5.0 );
	let wetness = saturate( a.z / max( params.iterations, 1.0 ) * 20.0 );
	let talus = saturate( a.w * 5.0 );
	let shore = shore_mask_encode( aux[ i ].y );

	textureStore( mask_a_out, vec2i( x, y ), vec4f( slope, curvature, flow, sediment ) );
	textureStore( mask_b_out, vec2i( x, y ), vec4f( wetness, cavity, talus, shore ) );
}

// Sky visibility: for 16 directions, find the highest horizon angle within about 120 m,
// then average the visible part of the sky (cosine weighted: visible = cos^2( horizon angle )).
@compute @workgroup_size( 8, 8 )
fn cs_ao( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let x = i32( id.x );
	let y = i32( id.y );
	let height = terrain_a[ cell_index( x, y ) ].x;
	let centre = vec2f( id.xy ) + 0.5;
	let directions = 16;
	var visibility = 0.0;
	for ( var k = 0; k < directions; k++ ) {
		let angle = ( f32( k ) + 0.5 ) / f32( directions ) * 2.0 * PI;
		let direction = vec2f( cos( angle ), sin( angle ) );
		var max_slope = 0.0;
		var distance = 1.5;   // cells
		for ( var s = 0; s < 20; s++ ) {
			let sample_height = height_a_bilinear( centre + direction * distance );
			max_slope = max( max_slope, ( sample_height - height ) / ( distance * params.cell_size ) );
			distance *= 1.32;
		}
		let sin_horizon = max_slope / sqrt( 1.0 + max_slope * max_slope );
		visibility += 1.0 - sin_horizon * sin_horizon;
	}
	// y: the reef mask (cs_reef), for the terrain's materials and displacement and the scatter
	// z: the height of the beach at the foot of the cliffs (cs_beach_height), for the terrain's materials
	textureStore( ao_out, vec2i( x, y ), vec4f( visibility / f32( directions ), aux[ cell_index( x, y ) ].z, beach_encode( aux[ cell_index( x, y ) ].w ), 1.0 ) );
}

// Copies heights into the render texture: eroded (terrain_a) or original (aux.x).
@compute @workgroup_size( 8, 8 )
fn cs_write_height( @builtin( global_invocation_id ) id : vec3u ) {
	if ( !in_bounds( id ) ) {
		return;
	}
	let i = cell_index( i32( id.x ), i32( id.y ) );
	var height = terrain_a[ i ].x;
	if ( params.show_eroded < 0.5 ) {
		height = aux[ i ].x;
	}
	textureStore( height_out, vec2i( id.xy ), vec4f( height, 0.0, 0.0, 1.0 ) );
}
