// ---------------------------------------------------------------------------
// Terrain material rules: where each terrain material goes (height, slope,
// distance from the shore, wetness, flow, curvature, the reef mask, breakup noise). Packed in
// island/terrain_materials.js. Shared by the terrain shader and anything that
// needs to know which material covers a spot (the reflection capture).
//
// The including shader must declare `materials : TerrainMaterials` (uniform) and
// include lib/noise.wgsl.
// ---------------------------------------------------------------------------

const MAX_MATERIALS : u32 = 8u;

// One terrain material's placement rules (packed in island/terrain_materials.js).
struct MaterialRule {
	height : vec4f,   // min, max, fade (metres), strength
	slope : vec4f,    // min, max, fade (degrees), breakup noise amount
	shore : vec4f,    // min, max, fade (metres from the coast, + inland), breakup noise scale (metres)
	extra : vec4f,    // wetness boost, flow boost, curvature boost, tile size (metres)
	extra2 : vec4f,   // reef boost (+ on the reef, - off it), displacement (metres), displacement scale (x the tile size), -
}

struct TerrainMaterials {
	count : u32,
	macro_variation : f32,
	distance_blend : f32,
	triplanar_slope : f32,      // degrees: steeper than this uses triplanar mapping
	height_blend_depth : f32,
	sand_material : f32,        // index of the material that blends up into the cliffs, -1 = none
	sand_blend : f32,           // metres: how far up the cliffs it fades out
	ledges : f32,               // how much soil and grass gather where the rock's own bumps face up, 0 .. 1
	overgrow : vec4f,           // degrees steeper that soil and grass climb, from height, full at height (metres), patches (degrees)
	overgrow_size : vec4f,      // size of the patches (metres), -, -, -
	rules : array<MaterialRule, 8>,
}

// 1 inside [ lo, hi ], fading to 0 over `fade` outside it.
fn in_range( v : f32, lo : f32, hi : f32, fade : f32 ) -> f32 {
	let f = max( fade, 1e-3 );
	return smoothstep( lo - f, lo, v ) * ( 1.0 - smoothstep( hi, hi + f, v ) );
}

// How overgrown the ground is by its height: 0 near the sea .. 1 up on the island.
fn overgrown( height : f32 ) -> f32 {
	return smoothstep( materials.overgrow.y, max( materials.overgrow.z, materials.overgrow.y + 0.1 ), height );
}

// The slope the material rules go by: higher up, the ground counts as less steep than it is, so soil and
// grass climb farther up the rock, by patches. Every caller of material_weight passes its slope
// through this, so the ground, the grass on it and the light from it all agree.
fn overgrown_slope( world : vec3f, slope_degrees : f32 ) -> f32 {
	let high = overgrown( world.y );
	if ( high <= 0.0 ) {
		return slope_degrees;
	}
	let noise = noise_fractal( world.xz / max( materials.overgrow_size.x, 0.4 ), vec2f( 0.0 ), 641u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.55 );
	return max( slope_degrees - high * ( materials.overgrow.x + noise * 2.0 * materials.overgrow.w ), 0.0 );
}

// Placement weight of material `index` from its rules and the masks.
fn material_weight( index : u32, world : vec3f, slope_degrees : f32, shore_metres : f32, wetness : f32, flow : f32, curvature : f32, reef : f32 ) -> f32 {
	let rule = materials.rules[ index ];
	var w = rule.height.w;
	w *= in_range( world.y, rule.height.x, rule.height.y, rule.height.z );
	w *= in_range( slope_degrees, rule.slope.x, rule.slope.y, rule.slope.z );
	w *= in_range( shore_metres, rule.shore.x, rule.shore.y, rule.shore.z );
	w *= max( 0.0, 1.0 + rule.extra.x * wetness + rule.extra.y * flow + rule.extra.z * ( curvature - 0.5 ) * 2.0 );
	// the reef: + only on the reef, - only off it (as the other masks, centred on half cover)
	w *= max( 0.0, 1.0 + rule.extra2.x * ( reef * 2.0 - 1.0 ) );
	// breakup noise, different for every material
	let noise = noise_fractal( world.xz / max( rule.shore.w, 0.4 ), vec2f( 0.0 ), 300u + index * 17u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 );
	w *= saturate( 1.0 + noise * rule.slope.w * 2.0 );
	return w;
}
