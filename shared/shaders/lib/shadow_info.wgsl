// ---------------------------------------------------------------------------
// ShadowInfo: this frame's shadow cascades (written by island/shadows.js). Included by
// lib/shadows.wgsl (receivers), scatter/scatter.wgsl (caster culling) and
// rock/rock_shadow.wgsl (caster drawing).
// ---------------------------------------------------------------------------

const SHADOW_CASCADES : u32 = 4u;

struct ShadowInfo {
	view_proj : array<mat4x4f, 4>,      // camera-relative position -> shadow map clip space
	centre_radius : array<vec4f, 4>,    // camera-relative centre of each cascade, its radius (m)
	axis_x : vec4f,                     // the sun view's axes (world)
	axis_y : vec4f,
	axis_d : vec4f,                     // xyz: direction the sun shines, w: how far past a cascade toward the sun casters count (m)
	splits : vec4f,                     // view distance where each cascade ends (m)
	params : vec4f,                     // enabled (1 / 0), map size (texels), blend band (fraction), unused
}
