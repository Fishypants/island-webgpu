// ---------------------------------------------------------------------------
// The OceanRender uniform (packed in island/ocean.js, encodeOceanSimulation): the water's look,
// reflections, backlight and the shore simulation's settings. Shared by the
// water surface (ocean/ocean_render.wgsl) and the shore simulation (ocean/shore_sim.wgsl).
// ---------------------------------------------------------------------------

struct OceanRender {
	patch_size : vec4f,     // metres per wave tile, per cascade; w = finest grid spacing (m)
	fade : vec4f,           // distance where each cascade has faded out (m); w = grid quads per side
	look : vec4f,           // x = clarity (scales absorption), y = calm depth (m), z = foam amount, w = refraction strength
	absorb : vec4f,         // water absorption per metre (rgb); w = big refraction strength (the swell)
	scatter : vec4f,        // colour scattered back out of deep water (rgb); w = wind speed (m / s)
	foam : vec4f,           // x = foam texture tile size (m), y = foam warp strength, z = edge refraction strength, w = foam edge sharpness (0..1)
	foam_look : vec4f,      // x = foam opacity, y = foam normal map strength
	reflect : vec4f,        // x = 1: reflection cubemap on, y = 1: screen-space reflections on, z = SSR steps, w = SSR distance (m)
	reflect2 : vec4f,       // x = SSR thickness (m), y = SSR strength, z = cube face size (px), w = cube mip levels
	reflect3 : vec4f,       // x = glancing mirror (0 = averaged Fresnel, 1 = plain Fresnel), y = SSR smoothness, z = backlight view angle (radians)
	backlight : vec4f,      // x = backlight strength, y = backlight sharpness, z = crest height range (m), w = ambient scatter
	shore0 : vec4f,         // swell along the wind: x = period (s), y = waves per set, z = set strength, w = height (m)
	shore1 : vec4f,         // x = curl (the breaking lip thrown forward), y = 1: shore simulation on, z = web pattern tile size (m),
	                        // w = debug view (0 off, 1 stage, 2 depth, 3 in / out, 4 drive area)
	shore2 : vec4f,         // x = 1 / simulation cell size, y = wind direction (radians, the way the waves travel),
	                        // z = band width out from the waterline (m), w = sea drive strength
	shore3 : vec4f,         // surf foam: x = lip (solid) foam, y = web foam, z = crest falloff (power), w = foam flow (x the water speed)
	shore4 : vec4f,         // contact foam: x = width (m of water depth), y = strength, z = noise breakup (0..1); w = churned white water
	shore5 : vec4f,         // web foam breakup: x = amount (0..1), y = noise size (m); z = surf chop, w = surf detail (shading)
	shore6 : vec4f,         // x = web foam kept in the troughs (0..1), y = breakup flow (how fast the breakup noises move with the water, x),
	                        // z = surf normal smoothing (m: how far apart the wave surface's slope is measured),
	                        // w = wave spread (0..1: how wide the arc of coast facing the waves that gets the full surf)
	shore7 : vec4f,         // x = lee side (0..1: share of the surf the coast facing away from the waves still gets),
	                        // y = underwater fog (x the absorption, seen from below), z = depth darkening (how fast light fades with depth),
	                        // w = god ray softness (extra blur of the light pattern the rays are made from)
	under : vec4f,          // seen from under the water: x = window brightness (the sky through Snell's window),
	                        // y = underwater exposure (EV, added as the camera goes under), z = water glow (x the fog's scattered light),
	                        // w = god rays (strength of the light shafts in the water)
	swell : vec4f,          // x = swell crest shape (1 rounded .. higher = peaked), y = the swell shape's average (keeps its mean at sea level),
	                        // z = contact foam breakup size (m), w = edge foam breakup size (m)
	edge : vec4f,           // edge foam (the thin white line where the water meets the ground): x = amount, y = width (m),
	                        // z = needs motion (0 = everywhere, 1 = only where the water moves), w = breakup amount (0..1)
	above : vec4f,          // the water seen from above the surface: x = water glow (x the fog's scattered light),
	                        // y = fog (x the absorption), z = saturation of the water and what is seen through it (1 = as it is, 0 = grey),
	                        // w = sea blend (m: how far out beyond the shore band the open sea starts to give way)
}
