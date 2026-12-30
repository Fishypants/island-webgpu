// ---------------------------------------------------------------------------
// Above or below the water, per pixel. The water surface right at the camera is found once a
// frame (cs_water_level in ocean/ocean_render.wgsl): its height and slope there. Each pixel's
// view ray starts on the camera's near plane, a tiny patch only centimetres across, so over it
// the surface is a flat tilted plane: comparing the pixel's near-plane point with that plane
// says whether the ray starts in the water, and gives an exact (wavy, tilting) waterline across
// the screen when the surface cuts through the lens.
//
// A shader that includes this file must declare:
//	frame : Frame
//	water_level : array<vec4f, 2>   (storage, read: [ 0 ] = surface height at the camera (m),
//	                                 surface slope along x, along z, 1 when valid;
//	                                 [ 1 ] = exposure multiplier under the water, camera depth, -, 1 when valid)
// The buffer holds two more, for shaders that declare array<vec4f, 4>:
//	[ 2 ] = the time the camera last went under, last came up (0 = never), 1 while under, time of this frame
//	[ 3 ] = the middle of the bubbles dragged under by the last dive (m), -
// ---------------------------------------------------------------------------

// How far (metres) this pixel's near-plane point is under the water surface (+ = under water).
fn pixel_under_water( pixel : vec2f ) -> f32 {
	let level = water_level[ 0 ];
	if ( level.w < 0.5 ) {
		return -1e4;
	}
	// the near plane is depth 1 with the reversed-Z projection
	let ndc = vec2f( pixel.x / frame.resolution.x * 2.0 - 1.0, 1.0 - pixel.y / frame.resolution.y * 2.0 );
	let q = frame.inv_view_proj * vec4f( ndc, 1.0, 1.0 );
	let rel = q.xyz / q.w;
	let surface = level.x + level.y * rel.x + level.z * rel.z;
	return surface - ( frame.cam_pos.y + rel.y );
}
