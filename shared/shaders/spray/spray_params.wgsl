// ---------------------------------------------------------------------------
// Spray particles: the particle layout and the settings uniform, shared by the
// simulation (spray/spray_sim.wgsl) and the drawing (spray/spray_render.wgsl).
// The settings are packed in island/spray.js (encodeSpray).
// ---------------------------------------------------------------------------

struct Particle {
	position : vec3f,     // metres (world)
	age : f32,            // seconds since it was made; age >= life: dead (not drawn)
	velocity : vec3f,     // metres per second
	life : f32,           // seconds it lives
	size : f32,           // metres across at birth
	rotation : f32,       // radians
	spin : f32,           // radians per second
	variant : f32,        // which texture variant (0..3, the 2 x 2 grid)
	sun_light : f32,      // 0..1: how much sunlight reaches it (1 = lit, 0 = in the shadow of the land or rocks)
	pad0 : f32,
	pad1 : f32,
	pad2 : f32,
}

struct SprayParams {
	dt : f32,             // seconds this frame
	count : u32,          // particles in the buffer
	tries : u32,          // emission tries this frame (random points around the camera)
	radius : f32,         // metres around the camera the tries land in
	threshold : f32,      // fresh foam (0..1) needed before a breaking crest throws spray
	life : f32,           // seconds
	life_random : f32,    // 0..1: how much shorter a particle may live
	burst_up : f32,       // metres per second, up (on top of the water's own movement)
	follow : f32,         // how much of the water's (wave's) velocity a particle starts with and keeps (x)
	spread : f32,         // metres per second, random in every direction
	gravity : f32,        // metres per second squared
	drag : f32,           // velocity lost per second (0..)
	size_min : f32,       // metres
	size_max : f32,
	growth : f32,         // how much larger a particle gets by the end of its life (x)
	spin : f32,           // radians per second at most, either way
	opacity : f32,
	softness : f32,       // metres: particles fade out over this height above the water and in front of the ground
	wind_push : f32,      // metres per second the wind adds to the spray (it is blown along)
	frame_seed : u32,     // changes every frame (different random tries)
	wind : vec2f,         // the way the wind blows (unit, x / z)
	backlight : f32,      // how bright the spray glows with the sun behind it
	stick : f32,          // 0..1: how firmly a particle rides the water surface (0 = flies free)
	band : f32,           // metres: the shore simulation band's width (spray only where its surface is fully simulated)
	sharpness : f32,      // 0..1: how hard the edges of the texture's spray shapes are
	shading : f32,        // 0..1: how much the particles are shaded like little round puffs (lit side, shadow side)
	wrap : f32,           // 0..1: wrap diffuse: how far the light wraps around the sphere's dark side
}
