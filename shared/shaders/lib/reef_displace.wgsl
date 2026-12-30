// ---------------------------------------------------------------------------
// The reef's displacement (DESIGN.md 4.7, "Reef"): how far the visible reef surface sits from
// the terrain's heightfield at a point. Pushed in or out along the ground's normal by a 3D noise,
// plus a little sideways, scaled by the reef mask (so it fades out where the reef meets the
// seabed) and by the Displacement setting (TerrainInfo.reef: amount, size).
// One function, so the terrain (terrain/terrain_render.wgsl) draws the surface and the scatter
// (scatter/scatter.wgsl) places objects on it in exactly the same place.
//
// The including shader must include lib/terrain_common.wgsl and lib/noise3d.wgsl.
// ---------------------------------------------------------------------------

// The offset from the heightfield point `world` (with its ground normal and reef mask) to the
// displaced surface, in metres.
fn reef_offset( world : vec3f, normal : vec3f, reef : f32, info : TerrainInfo ) -> vec3f {
	if ( info.reef.x <= 0.0 || reef <= 0.0 ) {
		return vec3f( 0.0 );
	}
	let q = world / max( info.reef.y, 0.2 );
	let out = noise_fractal3( q, 701u, 3, 2.0, 0.5, 0u );
	let sideways = vec3f(
		noise_fractal3( q + vec3f( 19.1, 0.0, 0.0 ), 703u, 3, 2.0, 0.5, 0u ),
		0.0,
		noise_fractal3( q + vec3f( 0.0, 0.0, 37.7 ), 707u, 3, 2.0, 0.5, 0u ),
	);
	return ( normal * out + sideways * 0.3 ) * info.reef.x * reef;
}
