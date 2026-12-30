// ---------------------------------------------------------------------------
// Water on the lens for a few seconds after the camera comes up out of the sea (used by
// post/tonemap.wgsl). Nothing is simulated or stored: every pixel works out what lies on the glass
// there from the time since surfacing.
//	1. a sheet of water, over the whole picture at first, running off downward within a second
//	2. drops left behind, large and small, shrinking as they dry
//	3. runners: drops sliding down in fits and starts along wavering paths, wiping the glass
//	   clear behind them and leaving a trail of beads
// Water bends the view: a drop shows a wide piece of the scene, small and upside down. So the
// result is mostly an offset, from the pixel to the place in the picture it shows.
//
// Places are in screen heights, 0 in the middle of the picture, y down.
// Requires: lib/common.wgsl
// ---------------------------------------------------------------------------

const DROP_VIEW : f32 = 7.0;      // how wide a piece of the scene a drop shows, x its own size
const RUN_LENGTH : f32 = 1.6;     // screen heights a runner slides before the next one starts above the picture
const TRAIL_LENGTH : f32 = 0.45;  // screen heights
const BEAD_SPACING : f32 = 0.035; // between the beads of a trail

struct LensWater {
	offset : vec2f,   // where the view goes from here
	cover : f32,      // 0 = bare glass .. 1 = in a drop
	shade : f32,      // x the light that gets through (drops are darker at the rim)
	blur : f32,       // 0 = sharp .. 1 = through a film of water
}

// What a drop does at a place d away from its middle.
fn water_drop( d : vec2f, radius : f32 ) -> LensWater {
	var drop : LensWater;
	drop.shade = 1.0;
	let r = length( d ) / max( radius, 1e-5 );
	if ( r < 1.0 ) {
		drop.cover = 1.0 - smoothstep( 0.85, 1.0, r );
		drop.offset = -d * DROP_VIEW * drop.cover;
		// darker at the rim, most at the top, with a soft light along the bottom
		let height = d.y / max( radius, 1e-5 );
		drop.shade = 1.0 + ( 0.25 * height - 0.35 ) * smoothstep( 0.5, 1.0, r ) * drop.cover;
	}
	return drop;
}

// The one of two that covers more.
fn wetter( a : LensWater, b : LensWater ) -> LensWater {
	if ( b.cover > a.cover ) {
		return b;
	}
	return a;
}

// One size of still drops: at most one in every cell of a grid. share: how many cells have one;
// dried: 0 .. 1 over the time the water stays.
fn still_drops( place : vec2f, cells : f32, share : f32, dried : f32, seed : u32 ) -> LensWater {
	let p = place * cells;
	let cell = vec2u( vec2i( floor( p ) ) + 4096 );
	let random = hash_to_unit( pcg3d( vec3u( cell, seed ) ) );
	let random2 = hash_to_unit( pcg3d( vec3u( seed, cell ) ) );
	if ( random.x > share ) {
		return water_drop( vec2f( 1.0 ), 0.0 );
	}
	// each dries at its own time, small ones first
	let dry_at = mix( 0.25, 1.0, random2.x * 0.5 + random.y * 0.5 );
	let left = saturate( ( dry_at - dried ) / 0.25 );
	let radius = mix( 0.09, 0.3, random.y * random.y ) * sqrt( left );
	var d = fract( p ) - 0.5 - ( vec2f( random.z, random2.y ) - 0.5 ) * 0.34;
	// not quite round, and hanging down a little
	d += 0.3 * radius * sin( d.yx * 7.0 + random2.yz * 6.2832 );
	d.y *= 0.88;
	return water_drop( d / cells, radius / cells );
}

// One set of runners, a lane each. .blur of the result: how far the glass has been wiped here (0 .. 1).
fn running_drops( place : vec2f, lanes : f32, time : f32, dried : f32, seed : u32 ) -> LensWater {
	let lane = floor( place.x * lanes );
	let lane_id = u32( i32( lane ) + 4096 );
	let random = hash_to_unit( pcg3d( vec3u( lane_id, seed, 5u ) ) );
	let random2 = hash_to_unit( pcg3d( vec3u( seed, 9u, lane_id ) ) );
	// how far it has slid: always down, but slowing almost to a stop now and then
	let slid = mix( 0.2, 0.5, random.x ) * ( time + 0.4 * sin( time * 2.1 + random.y * 6.2832 ) ) + random.z * RUN_LENGTH;
	let run = floor( slid / RUN_LENGTH );
	let run_random = hash_to_unit( pcg3d( vec3u( lane_id, u32( run + 8.0 ), seed ) ) );
	var wiped = 0.0;
	var water = water_drop( vec2f( 1.0 ), 0.0 );
	// fewer as the glass dries
	if ( run_random.x < 0.75 * ( 1.0 - dried ) ) {
		let down = place.y + 0.5;                             // 0 at the top of the picture, 1 at the bottom
		let head = slid - run * RUN_LENGTH - 0.15;
		let behind = head - down;                             // + above the drop, where it came from
		// the wavering path (across the lane; the same for the drop and its trail)
		let path = 0.16 * sin( down * 8.0 + random2.x * 6.2832 ) + 0.07 * sin( down * 21.0 + random2.y * 6.2832 );
		let across = ( place.x * lanes - lane - 0.5 - path ) / lanes;
		let radius = mix( 0.13, 0.22, run_random.y ) / lanes * ( 1.0 - 0.5 * dried );
		// the drop: drawn out upward
		water = water_drop( vec2f( across, -behind * select( 1.0, 0.55, behind > 0.0 ) ), radius );
		if ( behind > 0.0 && behind < TRAIL_LENGTH ) {
			let fresh = 1.0 - behind / TRAIL_LENGTH;
			wiped = ( 1.0 - smoothstep( radius * 0.6, radius * 1.1, abs( across ) ) ) * smoothstep( 0.0, 0.2, fresh );
			// the beads it leaves, shrinking
			let bead = floor( down / BEAD_SPACING );
			let bead_random = hash_to_unit( pcg3d( vec3u( lane_id, u32( bead + 64.0 ), seed + 3u ) ) );
			let bead_at = vec2f( ( bead_random.x - 0.5 ) * radius * 0.7, ( bead + 0.35 + 0.3 * bead_random.y ) * BEAD_SPACING );
			let bead_radius = min( radius * mix( 0.15, 0.5, bead_random.z ), BEAD_SPACING * 0.3 ) * sqrt( fresh );
			water = wetter( water, water_drop( vec2f( across, down ) - bead_at, bead_radius ) );
		}
	}
	water.blur = wiped;
	return water;
}

// All the water at a place. time: seconds since surfacing; duration: seconds until the glass is dry;
// amount: 0 .. 2, how much water; seed: another pattern every time.
fn lens_water( place : vec2f, time : f32, duration : f32, amount : f32, seed : u32 ) -> LensWater {
	let dried = saturate( time / duration );
	let phase = f32( seed % 628u ) * 0.01;

	// the runners first: they wipe the still drops out of their way
	let run_a = running_drops( place, 6.0, time, dried, seed );
	let run_b = running_drops( place + vec2f( 0.37, 0.0 ), 11.0, time * 0.8, dried, seed + 101u );
	let wiped = max( run_a.blur, run_b.blur );
	let share = min( amount, 2.0 ) * 0.5;
	var water = still_drops( place, 7.0, 0.55 * share, dried, seed + 11u );
	water = wetter( water, still_drops( place + 0.31, 16.0, 0.7 * share, dried, seed + 23u ) );
	water = wetter( water, still_drops( place + 0.73, 36.0, 0.8 * share, dried, seed + 37u ) );
	water.cover *= 1.0 - wiped;
	water.offset *= 1.0 - wiped;
	water.shade = mix( water.shade, 1.0, wiped );
	if ( amount > 0.0 ) {
		water = wetter( wetter( water, run_a ), run_b );
	}
	// a thin film between the drops, gone in the first few seconds
	// (and a little softness in the drops: they squeeze a lot of picture into a small place)
	water.blur = mix( 0.5 * exp( -time * 1.3 ) * min( amount, 1.0 ), 0.25, water.cover );

	// the sheet: its upper edge comes down over the picture, ragged; everything below it is still
	// under a wavy layer of running water
	let down = place.y + 0.5;
	let ragged = 0.13 * sin( place.x * 4.0 + phase ) + 0.06 * sin( place.x * 11.0 + phase * 3.0 ) + 0.02 * sin( place.x * 29.0 + phase * 5.0 );
	let edge = time * 1.0 + time * time * 0.9 - 0.3 + ragged * ( 0.3 + time );
	let sheet = smoothstep( edge, edge + 0.1, down ) * min( amount, 1.0 );
	if ( sheet > 0.0 ) {
		let q = vec2f( place.x * 7.0, place.y * 2.6 - time * 4.0 ) + 0.8 * sin( vec2f( place.y * 5.0 - time * 6.0, place.x * 6.0 ) + phase );
		let waves = vec2f( sin( q.x + phase ) + 0.5 * sin( q.x * 2.3 + q.y * 1.7 ), sin( q.y ) + 0.5 * sin( q.y * 2.1 - q.x * 1.3 ) );
		// thicker along its edge
		let lip = exp( -pow( ( down - edge - 0.06 ) / 0.05, 2.0 ) );
		water.offset = mix( water.offset, waves * 0.035 + vec2f( 0.0, 0.16 * lip ), sheet );
		water.shade = mix( water.shade, 1.0 - 0.15 * lip, sheet );
		water.blur = mix( water.blur, 0.8, sheet );
	}
	return water;
}
