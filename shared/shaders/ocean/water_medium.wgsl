// ---------------------------------------------------------------------------
// The water itself, as a medium light travels through: how much light it absorbs per metre
// (red goes first, then green) and the light it scatters toward the eye at a given depth.
// One place for both sides of the surface: the sea seen from above (ocean/ocean_render.wgsl,
// the water body under the surface) and the fog seen from below (ocean/underwater.wgsl, and the
// surface's mirror seen from below), so they always match.
//
// The light in the water fades with depth (the sun's slanted path faster than the sky's), so the
// fog is lighter toward the surface and darker toward the bottom. Along a view ray the depth
// changes steadily, so the fog's glow is integrated exactly (no march): looking up collects the
// brighter water near the surface, looking down the darker water below. The sun's part is also
// brighter looking toward the sun (light in water scatters mostly forward).
//
// A shader that includes this file must declare:
//	frame : Frame
//	ocean : OceanRender   (ocean/ocean_params.wgsl: absorb, scatter, clarity, underwater settings)
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl

const WATER_FORWARD_SCATTER : f32 = 0.6;   // how strongly the water scatters light onward (Henyey-Greenstein g)

// Light lost per metre of water (rgb).
fn water_extinction() -> vec3f {
	return ocean.absorb.rgb * ocean.look.x;
}

// The water's glow at a depth, in two parts (the sun's and the sky's), and how fast each fades
// per metre deeper.
struct WaterLight {
	from_sun : vec3f,
	from_sky : vec3f,
	sun_decay : vec3f,
	sky_decay : vec3f,
}

// Light the water scatters toward the eye at `depth` metres under the surface: the sun and sky
// coming down through the water above that point (losing red first, so it turns bluer and darker
// with depth), times the water's scatter colour. At depth 0 this is the glow of the water body
// just under the surface. Depth darkening (ocean.shore7.z) scales how fast it fades with depth.
fn water_light_at( sun : vec3f, sky_irradiance : vec3f, depth : f32 ) -> WaterLight {
	let extinction = water_extinction() * ocean.shore7.z;
	let sun_height = max( frame.sun_dir.y, 0.0 );
	var light : WaterLight;
	// the sun's light travels a longer slanted path down to each depth
	light.sun_decay = extinction / max( sun_height, 0.2 );
	light.sky_decay = extinction;
	light.from_sun = sun * sun_height * exp( -light.sun_decay * depth ) / PI * ocean.scatter.rgb;
	light.from_sky = sky_irradiance * exp( -light.sky_decay * depth ) * ocean.scatter.rgb;
	return light;
}

// Both parts together (the water body seen from above, under the surface).
fn water_light( sun : vec3f, sky_irradiance : vec3f, depth : f32 ) -> vec3f {
	let light = water_light_at( sun, sky_irradiance, depth );
	return light.from_sun + light.from_sky;
}

// Something seen through `path` metres of water along view direction rd, starting `start_depth`
// metres under the surface: its light dims (red first), and the water's glow along the way is
// added, brighter where the ray passes nearer the surface. `behind` is the colour of what is hit
// (black when nothing is). `fog_scale` scales the water's thickness and `glow_scale` its glow:
// the underwater Fog and Water glow settings (ocean.shore7.y, ocean.under.z) seen from below,
// their "above" twins (ocean.above.y, ocean.above.x) seen from above the surface.
fn water_fog( behind : vec3f, rd : vec3f, start_depth : f32, path : f32, sun : vec3f, sky_irradiance : vec3f, fog_scale : f32, glow_scale : f32 ) -> vec3f {
	let sigma = water_extinction() * fog_scale;
	// a ray heading up leaves the water at the surface, start_depth / rd.y metres on (without this
	// limit, the glow growing toward the surface was integrated far past it and overflowed)
	var d = min( path, 4000.0 );
	if ( rd.y > 1e-4 ) {
		d = min( d, max( start_depth, 0.0 ) / rd.y );
	}
	let light = water_light_at( sun, sky_irradiance, start_depth );
	// the glow's depth falls by rd.y per metre along the ray, so its light changes by exp( decay * rd.y )
	// per metre: integral of sigma * L0 * exp( ( decay * rd.y - sigma ) * s ) ds from 0 to d
	let a_sun = sigma - light.sun_decay * rd.y;
	let a_sky = sigma - light.sky_decay * rd.y;
	let along_sun = water_path_integral( a_sun, d );
	let along_sky = water_path_integral( a_sky, d );
	// the sun's light travels down along its refracted direction; looking back along it is brightest
	let sun_in_water = -refract( -frame.sun_dir, vec3f( 0.0, 1.0, 0.0 ), 1.0 / 1.33 );
	let phase = 4.0 * PI * phase_hg( dot( rd, sun_in_water ), WATER_FORWARD_SCATTER );
	let glow = sigma * ( light.from_sun * mix( 1.0, phase, 0.5 ) * along_sun + light.from_sky * along_sky ) * glow_scale;
	return behind * exp( -sigma * d ) + glow;
}

// ( 1 - exp( -a * d ) ) / a per channel, safe where a is near 0 (then it is just d).
fn water_path_integral( a : vec3f, d : f32 ) -> vec3f {
	let tiny = abs( a ) < vec3f( 1e-5 );
	let safe_a = select( a, vec3f( 1e-5 ), tiny );
	return select( ( 1.0 - exp( -safe_a * d ) ) / safe_a, vec3f( d ), tiny );
}

// What lies `depth` metres under the surface was lit by light that came down through the water
// above it, losing colour on the way (red first). Depth darkening scales it.
fn water_seabed_light( colour : vec3f, depth : f32 ) -> vec3f {
	return colour * exp( -water_extinction() * ocean.shore7.z * max( depth, 0.0 ) );
}
