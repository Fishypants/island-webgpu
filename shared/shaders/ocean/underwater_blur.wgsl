// ---------------------------------------------------------------------------
// Underwater distance blur and edge wobble (island/underwater_fx.js), for pixels whose view starts
// under the water. Two full screen passes, across (fs_across, into a temporary texture) then down
// (fs_down, back into the scene).
//
// Blur: each pass takes 9 taps spread over the pixel's blur radius. The radius grows from 0 at
// the start distance to the full amount (pixels) at the full distance; pixels above the water
// keep a radius of 0. A tap only counts as much as its own blur radius reaches back to this
// pixel, so a sharp, near object does not smear out over the blurry water behind it.
//
// Edge wobble: the down pass reads the image a little to one side, by two soft noise patterns
// drifting across the screen, and only toward the edges of the screen (none in the middle):
// the edges of the view slowly undulate, as if seen through a mask's glass.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include ocean/water_level.wgsl

struct BlurParams {
	amount : f32,             // blur radius in pixels at the full distance
	start : f32,              // metres from the camera where the blur begins
	full : f32,               // metres from the camera where it reaches the full amount
	wobble : f32,             // how far the edges of the screen are pushed (pixels)
	wobble_size : f32,        // size of the wobble's bumps (fraction of the screen height)
	wobble_speed : f32,       // how fast the wobble drifts
	wobble_edge : f32,        // 0..1: how far out from the middle the wobble starts (1 = the corners)
	pad0 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> blur : BlurParams;
@group( 0 ) @binding( 2 ) var source : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 4 ) var<storage, read> water_level : array<vec4f, 2>;
@group( 0 ) @binding( 5 ) var source_sampler : sampler;   // linear, clamped

const TAPS : i32 = 4;   // taps each side of the centre

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

// The blur radius (pixels) of one pixel: by its distance from the camera, 0 above the water.
fn blur_radius( pixel : vec2i ) -> f32 {
	let centre = vec2f( pixel ) + 0.5;
	if ( pixel_under_water( centre ) <= 0.0 ) {
		return 0.0;
	}
	// how far away what this pixel sees is (where nothing was drawn: as far as it gets)
	let depth = textureLoad( scene_depth, pixel, 0 );
	var distance = 1e4;
	if ( depth > 0.0 ) {
		let ndc = vec2f( centre.x / frame.resolution.x * 2.0 - 1.0, 1.0 - centre.y / frame.resolution.y * 2.0 );
		let q = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		distance = length( q.xyz / q.w );
	}
	return blur.amount * smoothstep( blur.start, max( blur.full, blur.start + 0.01 ), distance );
}

// Soft value noise, -1..1 (smoothly blended random values on a grid).
fn soft_noise( p : vec2f ) -> f32 {
	let cell = floor( p );
	let f = p - cell;
	let s = f * f * ( 3.0 - 2.0 * f );
	let base = vec2i( cell );
	let a = hash_to_unit( pcg3d( vec3u( bitcast<vec2u>( base ), 7u ) ) ).x;
	let b = hash_to_unit( pcg3d( vec3u( bitcast<vec2u>( base + vec2i( 1, 0 ) ), 7u ) ) ).x;
	let c = hash_to_unit( pcg3d( vec3u( bitcast<vec2u>( base + vec2i( 0, 1 ) ), 7u ) ) ).x;
	let d = hash_to_unit( pcg3d( vec3u( bitcast<vec2u>( base + vec2i( 1, 1 ) ), 7u ) ) ).x;
	return mix( mix( a, b, s.x ), mix( c, d, s.x ), s.y ) * 2.0 - 1.0;
}

// How far (pixels) the down pass reads to one side at this pixel: two soft noise patterns
// drifting different ways, faded in toward the edges of the screen.
fn edge_wobble( position : vec2f ) -> vec2f {
	if ( blur.wobble <= 0.0 || pixel_under_water( position ) <= 0.0 ) {
		return vec2f( 0.0 );
	}
	// 0 in the middle of the screen, 1 in the corners
	let from_centre = ( position / frame.resolution - 0.5 ) * 2.0;
	let edge = length( from_centre ) / sqrt( 2.0 );
	let mask = smoothstep( blur.wobble_edge, 1.0, edge );
	// two layers of bumps (in screen heights), drifting slowly in different directions
	let p = position / ( frame.resolution.y * max( blur.wobble_size, 0.01 ) );
	let time = frame.time * blur.wobble_speed;
	let layer_a = vec2f( soft_noise( p + vec2f( time, time * 0.6 ) ), soft_noise( p + vec2f( 31.7 - time * 0.7, 17.3 + time ) ) );
	let layer_b = vec2f( soft_noise( p * 1.7 + vec2f( 5.1 - time * 1.3, 9.4 + time * 0.4 ) ), soft_noise( p * 1.7 + vec2f( 21.9 + time * 0.5, 2.6 - time * 1.1 ) ) );
	return ( layer_a + layer_b ) * 0.5 * blur.wobble * mask;
}

// One blur pass along `direction` (one pixel across or down), centred `shift` pixels to one side.
fn blur_along( position : vec2f, direction : vec2f, shift : vec2f ) -> vec4f {
	let pixel = vec2i( position );
	let size = vec2f( textureDimensions( source ) );
	let centre = position + shift;
	let radius = blur_radius( pixel );
	if ( radius < 0.5 ) {
		return vec4f( textureSampleLevel( source, source_sampler, centre / size, 0.0 ).rgb, 1.0 );
	}
	// the brightness where taps start counting for less: a small part of the sun's light
	let bright_level = max( dot( frame.sun_illum, vec3f( 0.2126, 0.7152, 0.0722 ) ) * 0.02, 1e-3 );
	var sum = vec3f( 0.0 );
	var weights = 0.0;
	for ( var i = -TAPS; i <= TAPS; i++ ) {
		// spread evenly over the radius, weighted like a bell curve
		let along = f32( i ) / f32( TAPS );
		let offset = along * radius;
		let tap = centre + direction * offset;
		var weight = exp( -2.0 * along * along );
		// only as much as the tap's own blur reaches this far
		if ( i != 0 ) {
			let tap_pixel = clamp( vec2i( tap ), vec2i( 0 ), vec2i( size ) - 1 );
			weight *= saturate( blur_radius( tap_pixel ) - abs( offset ) + 1.0 );
		}
		// very bright taps (sun glints) count for less, so one hot pixel does not spread into a
		// hard square of the blur's taps
		let colour = textureSampleLevel( source, source_sampler, tap / size, 0.0 ).rgb;
		weight /= 1.0 + dot( colour, vec3f( 0.2126, 0.7152, 0.0722 ) ) / bright_level;
		sum += colour * weight;
		weights += weight;
	}
	return vec4f( sum / weights, 1.0 );
}

@fragment
fn fs_across( @builtin( position ) position : vec4f ) -> @location( 0 ) vec4f {
	return blur_along( position.xy, vec2f( 1.0, 0.0 ), vec2f( 0.0 ) );
}

@fragment
fn fs_down( @builtin( position ) position : vec4f ) -> @location( 0 ) vec4f {
	return blur_along( position.xy, vec2f( 0.0, 1.0 ), edge_wobble( position.xy ) );
}
