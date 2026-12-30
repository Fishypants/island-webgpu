// ---------------------------------------------------------------------------
// The swell: long wave trains arriving from far away along the wind, in sets (groups of bigger
// waves with smaller ones between). One function for the whole sea: the water surface shows it
// out at sea (ocean/ocean_render.wgsl, water_displacement), and the shore simulation is driven by
// it at the edge of its band (ocean/shore_sim.wgsl, sea_level), so the water level matches across
// the band's edge at every moment.
//
// Shape: crest shape sets how peaked the waves are (1 = rounded, like a sine; higher = short
// sharp crests with long flat troughs between them). The level is shifted so its average over a
// wave is sea level.
//
// A shader that includes this file must declare:
//	frame : Frame
//	ocean : OceanRender   (ocean/ocean_params.wgsl: shore0 period, set, height; shore2 wind
//	                       direction and band width; swell crest shape and its average)
// ---------------------------------------------------------------------------

// #include lib/noise.wgsl

const GRAVITY : f32 = 9.81;

// Height of the swell at a world point (metres, around sea level).
fn swell_level( xz : vec2f ) -> f32 {
	let omega = 2.0 * PI / max( ocean.shore0.x, 0.5 );
	// wavelength for this period in water a tenth of the band width deep (k tanh( k h ) = w^2 / g)
	let h = max( ocean.shore2.z * 0.1, 0.4 );
	var k = omega * omega / GRAVITY;
	for ( var i = 0; i < 6; i++ ) {
		k = omega * omega / ( GRAVITY * tanh( k * h ) );
	}
	let direction = vec2f( cos( ocean.shore2.y ), sin( ocean.shore2.y ) );
	let theta = k * dot( direction, xz ) - omega * frame.time;
	// sets: each wave's height follows a slow rise and fall over the waves of a set
	let wave_index = floor( theta / ( 2.0 * PI ) + 0.5 );
	let set_waves = max( ocean.shore0.y, 1.0 );
	let set_shape = sin( PI * wave_index / set_waves );
	let set_factor = mix( 1.0, 0.3 + 0.7 * set_shape * set_shape, ocean.shore0.z );
	// a little variation along the crests
	let along = noise_perlin( xz / 72.0, vec2f( 0.0 ), 57u ) * 0.25;
	let peaked = pow( 0.5 + 0.5 * cos( theta ), max( ocean.swell.x, 1.0 ) );
	return ocean.shore0.w * ( peaked * set_factor * ( 1.0 + along ) - ocean.swell.y );
}
