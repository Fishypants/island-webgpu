// ---------------------------------------------------------------------------
// Clouds over the scene (island/clouds.js): the low-resolution cloud result
// (clouds/cloud_march.wgsl, after temporal accumulation) upsampled to the full screen with
// a depth-aware filter (each low-resolution tap weighted by how well its scene distance
// matches this pixel's, so clouds do not smear across hill and water silhouettes), and
// blended over the scene: scene * transmittance + cloud light (premultiplied alpha blend).
// Drawn after the water, before tone mapping.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var cloud_colour : texture_2d<f32>;   // rgb = cloud light, a = transmittance
@group( 0 ) @binding( 2 ) var cloud_depth : texture_2d<f32>;    // y = scene distance (km)
@group( 0 ) @binding( 3 ) var scene_depth : texture_depth_2d;

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

@fragment
fn fs_main( @builtin( position ) position : vec4f ) -> @location( 0 ) vec4f {
	let low_size = vec2f( textureDimensions( cloud_colour ) );
	let full_size = frame.resolution;
	// this pixel's scene distance (km; the sky counts as very far)
	let depth = textureLoad( scene_depth, vec2i( position.xy ), 0 );
	var scene_distance = 6.0e4;
	if ( depth > 0.0 ) {
		let ndc = vec2f( position.x / full_size.x * 2.0 - 1.0, 1.0 - position.y / full_size.y * 2.0 );
		let q = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		scene_distance = length( q.xyz / q.w ) * 0.001;
	}
	let log_distance = log( max( scene_distance, 1e-3 ) );
	// the 4 nearest low-resolution texels, bilinear weights times depth agreement
	let pos = position.xy / full_size * low_size - 0.5;
	let base = vec2i( floor( pos ) );
	let f = pos - floor( pos );
	let high = vec2i( low_size ) - 1;
	var sum = vec4f( 0.0 );
	var weight_sum = 0.0;
	for ( var k = 0; k < 4; k++ ) {
		let o = vec2i( k & 1, k >> 1 );
		let q = clamp( base + o, vec2i( 0 ), high );
		let bilinear = select( 1.0 - f.x, f.x, o.x == 1 ) * select( 1.0 - f.y, f.y, o.y == 1 );
		let tap_distance = textureLoad( cloud_depth, q, 0 ).y;
		let agreement = exp( -abs( log( max( tap_distance, 1e-3 ) ) - log_distance ) * 6.0 );
		let w = bilinear * agreement + 1e-4 * bilinear + 1e-6;
		sum += textureLoad( cloud_colour, q, 0 ) * w;
		weight_sum += w;
	}
	let cloud = sum / weight_sum;
	// premultiplied: the blend does scene * ( 1 - alpha ) + rgb, alpha = 1 - transmittance
	return vec4f( min( cloud.rgb, vec3f( 6.0e4 ) ), 1.0 - cloud.a );
}
