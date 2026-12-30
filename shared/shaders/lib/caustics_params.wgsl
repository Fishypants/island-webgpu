// ---------------------------------------------------------------------------
// The caustics settings uniform (packed in island/ocean.js, encodeCaustics; renderer.caustics_buffer).
// Shared by the caustics generator (ocean/caustics.wgsl) and everything that shows them (lib/caustics.wgsl).
// ---------------------------------------------------------------------------

struct CausticsParams {
	strength : f32,       // 0 = no caustics
	focus : f32,          // metres under the surface where the light net is sharpest
	softness : f32,       // how fast it blurs away from the focus depth (mip levels per metre)
	aberration : f32,     // how far red and blue split apart (x depth)
	tile : f32,           // metres per caustics tile (the pattern's size)
	speed : f32,          // how fast the net warbles
	sharpness : f32,      // 0 = soft wide lines .. 1 = thin sharp lines
	stretch : f32,        // 1 = round cells .. higher = long along the wave crests (across the wind)
	wind_x : f32,         // the direction the waves travel (unit, world xz)
	wind_z : f32,
	drift : f32,          // metres per second the net travels with the waves
	warble : f32,         // metres of extra fine distortion that bends the straight lines
	warble_size : f32,    // metres per wiggle of that distortion
	radius : f32,         // metres from the camera where the caustics have faded out
	above : f32,          // x the strength while the camera is above the water (seen through the surface)
	above_size : f32,     // x the pattern's size while the camera is above the water
}
