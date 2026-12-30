// ---------------------------------------------------------------------------
// Wet ground at the shore: a band by height that darkens a surface and makes it shine, whatever the
// material. Used by the terrain and the rocks, so the wet line runs on from the sand over the stones.
//
// Three heights (rules.wet in island/terrain_materials.js, TerrainInfo.wet_heights): dry above `start`, fully wet
// at `full`, and from there down it fades back to dry at `end`, deep under the water.
//
// Requires: lib/terrain_common.wgsl
// ---------------------------------------------------------------------------

// #include lib/noise.wgsl

const WET_EDGE_SIZE : f32 = 3.0;     // metres: size of the bends in the wet line
const WET_SMOOTHING : f32 = 0.35;    // how much of the fine bumps the water film fills in

struct WetSurface {
	albedo : vec3f,
	normal : vec3f,
	roughness : f32,
}

// 0 = dry .. 1 = fully wet.
fn wet_amount( world : vec3f, info : TerrainInfo ) -> f32 {
	let start = info.wet_heights.x;
	let full = info.wet_heights.y;
	let end = info.wet_heights.z;
	let edge = info.wet_heights.w;
	if ( world.y > start + edge || world.y < end - edge ) {
		return 0.0;
	}
	// noise moves the line up and down, so it does not follow the height exactly
	let bend = noise_fractal( world.xz / WET_EDGE_SIZE, vec2f( 0.0 ), 911u, NOISE_PERLIN, FRACTAL_FBM, 3, 2.0, 0.5 );
	let height = world.y + clamp( bend, -1.0, 1.0 ) * edge;
	if ( height > full ) {
		return 1.0 - smoothstep( full, max( start, full + 0.01 ), height );
	}
	return smoothstep( min( end, full - 0.01 ), full, height );
}

// A surface with its wetness. n = the normal without the material's fine bumps.
fn wet_surface( albedo : vec3f, normal : vec3f, roughness : f32, n : vec3f, world : vec3f, info : TerrainInfo ) -> WetSurface {
	var surface = WetSurface( albedo, normal, roughness );
	let wet = wet_amount( world, info );
	if ( wet <= 0.0 ) {
		return surface;
	}
	surface.albedo = albedo * ( 1.0 - info.wet_look.x * wet );
	// only a film of water in the air shines: under the sea there is water on both sides of it
	let film = wet * smoothstep( -0.1, 0.1, world.y );
	surface.roughness = mix( roughness, min( roughness, info.wet_look.y ), film );
	surface.normal = normalize( mix( normal, n, WET_SMOOTHING * film ) );
	return surface;
}
