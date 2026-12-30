// ---------------------------------------------------------------------------
// Surface foam particles: the particle layout and the settings uniform, shared by the
// simulation (surface_foam/surface_foam_sim.wgsl) and the drawing (surface_foam_render.wgsl).
// The settings are packed in island/surface_foam.js (encodeSurfaceFoam).
// ---------------------------------------------------------------------------

struct FoamParticle {
	position : vec3f,     // metres (world), on the water surface
	age : f32,            // seconds since it was placed; age >= life: waiting to be placed again
	life : f32,           // seconds it lives
	size : f32,           // metres across
	rotation : f32,       // radians (about the surface normal)
	variant : f32,        // which texture variant (0..3, the 2 x 2 grid)
}

struct SurfaceFoamParams {
	dt : f32,             // seconds this frame
	count : u32,          // particles in use (the first count slots)
	radius : f32,         // metres: the window around the camera the particles live in
	density : f32,        // how strongly the placement follows the foam amount (higher: more particles on thin foam)
	life : f32,           // seconds
	size_min : f32,       // metres
	size_max : f32,
	follow : f32,         // how much of the water's velocity carries them (x)
	opacity : f32,
	sharpness : f32,      // 0..1: how hard the edges of the bubble shapes are
	band : f32,           // metres: the shore simulation band's width (they only live where its surface is fully simulated)
	frame_seed : u32,     // changes every frame (different random placements)
}
