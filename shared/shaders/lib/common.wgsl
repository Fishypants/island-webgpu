// ---------------------------------------------------------------------------
// Common shader code shared by every pass.
// Holds the per-frame uniform layout (Frame), constants, hashing, the fullscreen
// triangle, camera ray reconstruction and colour helpers (tone mapping, sRGB).
//
// The Frame struct must match the packing in island/main.js (writeFrameUniforms).
// Camera matrices are camera-relative: they contain rotation and projection only,
// and positions are made relative to the camera before use. This keeps precision
// high far from the world origin.
// ---------------------------------------------------------------------------

const PI : f32 = 3.14159265359;

struct Frame {
	view_proj : mat4x4f,        // camera-relative view * projection (reversed-Z, infinite far plane)
	inv_view_proj : mat4x4f,    // inverse of view_proj
	cam_pos : vec3f,            // camera position in metres
	time : f32,                 // seconds since start
	sun_dir : vec3f,            // unit vector pointing toward the sun
	exposure_ev : f32,          // manual exposure offset in EV stops
	sun_illum : vec3f,          // sun illuminance at the top of the atmosphere
	haze : f32,                 // extra low-altitude haze density
	resolution : vec2f,         // render target size in pixels
	sun_radius : f32,           // angular radius of the sun disk, radians
	texture_scale : f32,        // x the gradients textures are read with: below 1 (the scene drawn smaller) they
	                            // are read as sharp as at full size
}

// Hash: 3 x u32 in, 3 well-mixed u32 out (PCG3D, Jarzynski and Olano 2020).
fn pcg3d( v_in : vec3u ) -> vec3u {
	var v = v_in * 1664525u + 1013904223u;
	v.x += v.y * v.z;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	v = v ^ ( v >> vec3u( 16u ) );
	v.x += v.y * v.z;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	return v;
}

// Converts hashed u32 values to floats in [ 0, 1 ].
fn hash_to_unit( h : vec3u ) -> vec3f {
	return vec3f( h ) * ( 1.0 / 4294967295.0 );
}

// Fullscreen triangle: call with vertex_index 0, 1, 2 and draw 3 vertices, no buffers.
fn fullscreen_position( vertex_index : u32 ) -> vec4f {
	let x = f32( ( vertex_index << 1u ) & 2u );
	let y = f32( vertex_index & 2u );
	return vec4f( x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0 );
}

// World-space view direction through a pixel, from the camera-relative inverse view-projection.
// With reversed-Z the near plane is at depth 1, so we unproject a point on the near plane.
fn view_ray( frag_xy : vec2f, resolution : vec2f, inv_view_proj : mat4x4f ) -> vec3f {
	let ndc = vec2f( frag_xy.x / resolution.x * 2.0 - 1.0, 1.0 - frag_xy.y / resolution.y * 2.0 );
	let p = inv_view_proj * vec4f( ndc, 1.0, 1.0 );
	return normalize( p.xyz / p.w );
}

// ACES filmic tone mapping (Stephen Hill's fit), same as Cloudscape.
fn aces( color : vec3f ) -> vec3f {
	let input_mat = mat3x3f(
		0.59719, 0.07600, 0.02840,
		0.35458, 0.90834, 0.13383,
		0.04823, 0.01566, 0.83777,
	);
	let output_mat = mat3x3f(
		1.60475, -0.10208, -0.00327,
		-0.53108, 1.10813, -0.07276,
		-0.07367, -0.00605, 1.07602,
	);
	let v = input_mat * color;
	let a = v * ( v + 0.0245786 ) - 0.000090537;
	let b = v * ( 0.983729 * v + 0.4329510 ) + 0.238081;
	return saturate( output_mat * ( a / b ) );
}

// Linear to sRGB encoding (the canvas format is not an sRGB format, so we encode by hand).
fn linear_to_srgb( c : vec3f ) -> vec3f {
	let low = c * 12.92;
	let high = 1.055 * pow( c, vec3f( 1.0 / 2.4 ) ) - 0.055;
	return select( low, high, c > vec3f( 0.0031308 ) );
}
