// ---------------------------------------------------------------------------
// Breaking waves at the shore. Waves roll in toward the nearest beach (the shore
// map's direction, not a real swell direction: it reads best), and their shape
// changes through their life with the water depth:
//	swell  ->  peak (the front steepens)  ->  curl / plunge (the top is pushed forward
//	past the face: vector displacement)  ->  bore (a low rolling step of white water)
//	->  swash (a thin sheet runs up the sand and slides back)
// Stage 0..1 along that life: 0 swell, 0.5 breaking point, 0.75 bore, 1 swash.
//
//	- Shoaling: the waves bunch up toward the shore (the distance is stretched near it, so
//	  crests get closer together), and grow a little as the water gets shallow.
//	- They break where wave height / depth passes the break ratio (real waves: about 0.8).
//	- Peeling: slow noise along the coast shifts each wave's timing, so the break runs
//	  along the beach instead of happening all at once.
//	- Sets: wave height rises and falls over a few waves (bigger waves come together).
//	- Curl: plunging breakers on steeper seabeds, spilling ones (no curl) on gentle ones.
//
// The including shader must declare: frame (Frame), ocean (OceanRender), info (TerrainInfo),
// height_map, shore_map (texture_2d, from ocean/shore_map.wgsl), lut_sampler (linear clamp),
// and include lib/terrain_common.wgsl and lib/noise.wgsl.
// ---------------------------------------------------------------------------

const SHOAL_WIDTH : f32 = 40.0;    // metres: how far out the crests start bunching up
const SWASH_MAX_HEIGHT : f32 = 1.5; // metres above sea level the swash can climb

struct ShoreWave {
	offset : vec3f,     // displacement to add to the flat sea point (metres; on the sand: the water's height)
	stage : f32,        // 0 swell .. 0.5 breaking .. 0.75 bore .. 1 swash; -1 = no shore waves here
	weight : f32,       // how much the shore waves count here (0 out at sea)
	lip : f32,          // 0..1: how thin and forward-leaning the water is (the curling lip)
	foam : f32,         // 0..1 solid foam (breaking crest, lip, bore face, swash edge): the main foam pattern
	web : f32,          // 0..1 lingering foam (behind breaking waves, the swash's body): the web foam pattern
	drift : vec2f,      // metres the lingering foam has slid (toward the shore on the run-up, back out on the backwash)
	flow : vec2f,       // water velocity (m / s) from the shore simulation: the lingering foam is carried along it
	churn : f32,        // 0..1 how stirred up the water is (bubbles in it make it milky white)
	dry : bool,         // on the sand beyond the swash's reach this frame: the water pixel is not drawn
}

// Smooth 0..1 between edges a and b, in either direction.
fn shore_ramp( a : f32, b : f32, x : f32 ) -> f32 {
	return saturate( ( x - a ) / ( b - a ) );
}

// Keeps an offset finite and within what the waves can really do (a bad value, such as a NaN
// from the shore map, would otherwise stretch a triangle into a spike).
fn shore_safe( offset : vec3f, height : f32 ) -> vec3f {
	let limit = 3.0 * height + SWASH_MAX_HEIGHT + 1.0;
	let finite = select( vec3f( 0.0 ), offset, abs( offset ) < vec3f( 1e6 ) );   // false for NaN and infinity
	return clamp( finite, vec3f( -limit ), vec3f( limit ) );
}

fn shore_wave( xz : vec2f ) -> ShoreWave {
	var result : ShoreWave;
	result.offset = vec3f( 0.0 );
	result.stage = -1.0;
	result.weight = 0.0;
	result.lip = 0.0;
	result.foam = 0.0;
	result.web = 0.0;
	result.drift = vec2f( 0.0 );
	result.flow = vec2f( 0.0 );
	result.churn = 0.0;
	result.dry = false;
	let uv = terrain_uv( info, xz );
	if ( ocean.shore3.y < 0.5 || any( uv < vec2f( 0.0 ) ) || any( uv > vec2f( 1.0 ) ) ) {
		return result;
	}
	let map = textureSampleLevel( shore_map, lut_sampler, uv, 0.0 );
	let shore_distance = map.x;                       // + inland (blurred: smooth wave fronts)
	let waterline_distance = map.w;                   // + inland, unblurred: the real waterline
	let toward_shore = map.yz / max( length( map.yz ), 1e-5 );
	let ground = terrain_height( height_map, info, xz );
	let depth = -ground;
	let zone_depth = ocean.shore0.w;
	let runup = ocean.shore2.z;
	if ( depth > zone_depth || shore_distance > runup * 1.5 ) {
		return result;
	}

	// ---- which wave, and where on it this point is ----
	let wavelength = ocean.shore0.y;
	let k = 2.0 * PI / wavelength;
	let omega = 2.0 * PI / max( ocean.shore0.z, 0.5 );
	// Distance out to sea for the wave timing: the blurred distance out where the waves are smooth
	// curves, blending into the real (unblurred) waterline distance over the last 40 m, so a crest
	// reaches the actual beach exactly when the swash starts running up it (the blurred zero line can
	// lie metres off or on the real beach, which started the swash before the wave arrived).
	// The coast map and the true depth do not agree exactly at the waterline (the map is about
	// 4 m per texel), so the distance is NOT clamped at zero: it carries on (negative) past the
	// mapped waterline and the waves keep moving through that strip instead of all of it sharing
	// one timing (which froze a band of water until the next wave swept it away).
	let blurred_seaward = -shore_distance;
	let signed_seaward = mix( -waterline_distance, blurred_seaward, smoothstep( 0.0, 40.0, blurred_seaward ) );
	let seaward = max( signed_seaward, 0.0 );
	let squeeze = ocean.shore2.w * SHOAL_WIDTH;
	// shoaling squeeze out at sea; past the waterline, carry on at the waterline's spacing
	var phase_space = k * ( seaward + squeeze * ( 1.0 - exp( -seaward / SHOAL_WIDTH ) ) );
	if ( signed_seaward < 0.0 ) {
		phase_space = k * signed_seaward * ( 1.0 + ocean.shore2.w );
	}
	let peel = noise_perlin( xz / max( ocean.shore1.w, 1.0 ), vec2f( 0.0 ), 41u ) * ocean.shore1.z * 2.0 * PI;
	// crests move toward the shore: a crest keeps its phase as time grows, so its distance shrinks
	let cycle = ( omega * frame.time + phase_space + peel ) / ( 2.0 * PI );
	let wave_index = floor( cycle );
	let p = fract( cycle ) - 0.5;                     // -0.5..0.5 across one wave: 0 = crest, < 0 = its shore side

	// ---- this wave's height: sets, and a little growth in shallow water ----
	let set_waves = max( ocean.shore2.x, 1.0 );
	// (the wave index already follows the peeling, so each wave keeps one height all along its crest)
	let set_shape = sin( PI * wave_index / set_waves );
	let set_factor = mix( 1.0, 0.3 + 0.7 * set_shape * set_shape, ocean.shore2.y );
	let shoaling = 1.0 + 0.5 * shore_ramp( zone_depth, 0.0, depth );
	let base_height = ocean.shore0.x * shoaling;      // without the set: decides the life stage, so neighbouring waves line up
	let height = base_height * set_factor;

	// ---- swash timing at this stretch of shore: time since the last crest reached the waterline,
	// 0..1 of a wave period. The water runs up until 0.375, slides back out until 0.75, then rests.
	let since = fract( ( omega * frame.time + peel ) / ( 2.0 * PI ) - 0.5 );
	let run = sin( PI * min( since / 0.75, 1.0 ) );           // 0 -> 1 (furthest up) -> 0
	let backwash = smoothstep( 0.3, 0.75, since );            // 0 while it runs up, 1 once it has slid back
	// lingering foam slides in and out with it: most at the waterline, none out where the waves break
	let near_shore = 1.0 - smoothstep( 0.0, 25.0, seaward );
	result.drift = toward_shore * ocean.shore4.w * run * near_shore;
	let web_fade = 1.0 - ocean.shore5.x * backwash * near_shore;

	// ---- the swash: on the sand, a thin sheet runs up and slides back ----
	if ( depth < 0.0 ) {
		let reach = runup * set_factor * run;
		result.weight = 1.0;
		result.stage = 1.0;
		// The sheet lies over the whole run-up band (from the real waterline, the unblurred distance,
		// up to the full run-up, on low ground only: the blurred distance can call a sand bar or a cliff
		// top "at the waterline"). How far it reaches this moment is decided per pixel (dry = not
		// drawn), so its edge is a smooth line instead of following the mesh's triangles.
		// (sand the coast map still calls sea, just above the true waterline, counts as the start of
		// the band: leaving it out left a thin dry strip between the sea and the sheet)
		let up_beach = max( waterline_distance, 0.0 );
		let in_band = up_beach < runup && ground < SWASH_MAX_HEIGHT;
		if ( in_band ) {
			let film = 0.03 + 0.08 * ( 1.0 - saturate( up_beach / max( reach, 0.01 ) ) );
			result.offset = shore_safe( vec3f( 0.0, ground + film, 0.0 ), height );
			// solid foam along the leading edge, lingering web foam behind it
			result.foam = 1.0 - saturate( ( reach - up_beach ) / max( ocean.shore5.y, 0.05 ) );
			result.web = 0.5 * web_fade;
		} else {
			// outside the band: keep the water under the sand, and never above sea level
			result.offset = vec3f( 0.0, min( ground - 0.3, 0.0 ), 0.0 );
		}
		result.dry = !in_band || ( up_beach > reach && up_beach > 0.0 );
		return result;
	}

	// ---- life stage from depth / breaking depth ----
	let break_depth = base_height / max( ocean.shore1.x, 0.1 );
	let x = depth / max( break_depth, 0.05 );       // 1 = breaking now
	var stage = 0.0;
	if ( x >= 1.0 ) {
		stage = 0.5 * ( 1.0 - saturate( x - 1.0 ) );
	} else if ( x >= 0.6 ) {
		stage = 0.5 + 0.25 * ( 1.0 - x ) / 0.4;
	} else {
		stage = 0.75 + 0.25 * ( 1.0 - x / 0.6 );
	}

	// ---- shape ----
	// a bump at the crest, its front (shore side) narrowing as it steepens, then a step of white water.
	// Both shapes reach zero before the ends of the wave (p = -0.5 and 0.5), and the trough level
	// does not depend on the set, so one wave joins the next without a seam.
	let steep = smoothstep( 0.0, 0.5, stage );
	let width_front = mix( 0.2, 0.06, steep );
	let width_back = mix( 0.2, 0.22, steep );
	let across = select( p / width_back, p / width_front, p < 0.0 );
	let window = 1.0 - smoothstep( 0.35, 0.5, abs( p ) );   // exactly zero at the ends of the wave
	let bump = exp( -across * across ) * window;
	var lift = height * bump - 0.25 * base_height;
	let bore_mix = smoothstep( 0.75, 0.85, stage );
	let bore_base = min( base_height * 0.6, depth * 0.5 + 0.05 );
	let bore_height = bore_base * set_factor;
	let bore_shape = select( exp( -p * 6.0 ) * ( 1.0 - smoothstep( 0.3, 0.5, p ) ), smoothstep( -0.04, 0.0, p ) * smoothstep( -0.5, -0.4, p ), p < 0.0 );
	lift = mix( lift, bore_height * bore_shape - 0.2 * bore_base, bore_mix );

	// curl: plunging on steeper seabeds, rising into the breaking point then collapsing into the bore
	let seabed = terrain_normal( height_map, info, xz );
	let seabed_slope = sqrt( max( 1.0 - seabed.y * seabed.y, 0.0 ) ) / max( seabed.y, 0.05 );
	let plunging = smoothstep( 0.02, 0.1, seabed_slope );
	let curl = ocean.shore1.y * plunging * smoothstep( 0.42, 0.6, stage ) * ( 1.0 - smoothstep( 0.62, 0.78, stage ) );
	let top = pow( saturate( bump ), 4.0 );
	let forward = curl * height * 1.2 * top;
	lift -= curl * height * 0.25 * pow( saturate( bump ), 8.0 );   // the lip droops as it throws forward

	// fade in from the outer edge of the zone
	let weight = 1.0 - smoothstep( zone_depth * 0.6, zone_depth, depth );
	result.offset = shore_safe( vec3f( toward_shore.x * forward, lift, toward_shore.y * forward ) * weight, height );
	result.stage = stage;
	result.weight = weight;
	result.lip = curl * top;
	// foam, two kinds, each through its own pattern (high coverage = the whole pattern, low = only
	// its peaks):
	//	solid: the crest as it breaks, the curling lip, the bore's face
	//	web: the lingering foam left behind the breaking crest and the bore, thinning out with distance
	//	behind it, sliding in and out with the swash and thinning as it slides back out
	// The crest foam is thickest right at the crest and thins out going back from it (away from the
	// island), with a crisp edge in front; the web carries on further behind. Both are gone well
	// before the next wave (by 0.45 of the gap), whatever the lengths are set to.
	let breaking = smoothstep( 0.4, 0.55, stage );
	let front_edge = smoothstep( -0.03, 0.0, p );
	let gone_by_next = 1.0 - smoothstep( 0.25, 0.45, p );
	let crest_length = 0.06 + 0.06 * bore_mix;                  // wavelengths: the solid foam's tail
	let crest_tail = select( 1.0, exp( -p / crest_length ), p > 0.0 );
	let solid = saturate( ( breaking * front_edge * crest_tail + result.lip ) * gone_by_next );
	let trail = ocean.shore4.z / max( ocean.shore0.y, 1.0 );   // residual length in wavelengths
	let behind = select( 0.0, exp( -p / max( trail, 0.01 ) ), p > 0.0 ) * gone_by_next;
	result.foam = solid * weight;
	result.web = 0.6 * behind * smoothstep( 0.5, 0.65, stage ) * web_fade * weight;
	return result;
}
