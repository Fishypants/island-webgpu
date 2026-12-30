// ---------------------------------------------------------------------------
// Temporal anti-aliasing: calms the shimmer of leaves and thin edges by building each picture from
// this frame and the ones before it. Run by shared/taa.js, after the scene and before the lens.
//
// The camera is moved by a part of a pixel every frame, a different part each time, so over a few
// frames every pixel has seen its whole area. For each pixel:
//	1. this frame's colour: the 3 x 3 pixels around, by how close they really are to its middle
//	2. where it was in the last picture, from the depth and how the camera moved
//	3. the last picture's colour there, pulled into the range of colours seen around the pixel now:
//	   what does not belong any more (something moved, or came out from behind) cannot stay
//	4. a little of the new one over the old one
// Things that move by themselves (leaves in the wind, fish, waves) do not report it: step 3 deals
// with them.
//
// The scene can be smaller than the picture (render scale): the small camera moves then show a
// different part of the picture's pixels every frame, and the detail comes together over several.
//
// Bright colours are squeezed while blending ( c / ( 1 + brightness ) ), or one sparkle would
// outweigh all else.
// ---------------------------------------------------------------------------

struct Taa {
	inv_view_proj : mat4x4f,         // this frame's, with the camera's small move
	last_view_proj : mat4x4f,        // the last frame's, without it
	view_proj : mat4x4f,             // this frame's, without it
	camera_step : vec3f,             // metres the camera moved since the last frame
	keep : f32,                      // how much of the last picture stays (0 = no history yet)
	jitter : vec2f,                  // the small move, in pixels of the scene (y down)
	pad0 : vec2f,
}

@group( 0 ) @binding( 0 ) var<uniform> taa : Taa;
@group( 0 ) @binding( 1 ) var scene : texture_2d<f32>;
@group( 0 ) @binding( 2 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 3 ) var last_picture : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var linear : sampler;

const LUMINANCE : vec3f = vec3f( 0.2126, 0.7152, 0.0722 );
const SHARPNESS : f32 = 3.4;     // how quickly a pixel further from the middle counts less
const SOFTNESS : f32 = 1.9;      // the same for the wider reach, in the scene's pixels
const MOVING_KEEP : f32 = 0.82;  // the most that stays of the last picture when it moves a lot: reading it
                                 // between its pixels again and again makes it soft
const RANGE : f32 = 1.2;     // how far from the average a colour may be, x the usual spread around it

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	let corner = vec2f( f32( ( vertex_index << 1u ) & 2u ), f32( vertex_index & 2u ) );
	return vec4f( corner * 2.0 - 1.0, 0.0, 1.0 );
}

fn squeeze( colour : vec3f ) -> vec3f {
	let c = clamp( colour, vec3f( 0.0 ), vec3f( 6e4 ) );
	return c / ( 1.0 + dot( c, LUMINANCE ) );
}

fn unsqueeze( colour : vec3f ) -> vec3f {
	return colour / max( 1.0 - dot( colour, LUMINANCE ), 1e-4 );
}

// Brightness and two colour differences (YCoCg): a tighter range than red, green and blue.
fn to_ycocg( c : vec3f ) -> vec3f {
	return vec3f( dot( c, vec3f( 0.25, 0.5, 0.25 ) ), dot( c, vec3f( 0.5, 0.0, -0.5 ) ), dot( c, vec3f( -0.25, 0.5, -0.25 ) ) );
}

fn from_ycocg( c : vec3f ) -> vec3f {
	return vec3f( c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z );
}

// The last picture at a place between its pixels, kept sharp (Catmull-Rom in 5 readings, see
// tonemap.wgsl): it is read again every frame, so any softness would add up.
fn last_at( uv : vec2f, size : vec2f ) -> vec3f {
	let place = uv * size;
	let middle = floor( place - 0.5 ) + 0.5;
	let f = place - middle;
	let w0 = f * ( -0.5 + f * ( 1.0 - 0.5 * f ) );
	let w1 = 1.0 + f * f * ( -2.5 + 1.5 * f );
	let w2 = f * ( 0.5 + f * ( 2.0 - 1.5 * f ) );
	let w3 = f * f * ( -0.5 + 0.5 * f );
	let w12 = w1 + w2;
	let p12 = ( middle + w2 / w12 ) / size;
	let p0 = ( middle - 1.0 ) / size;
	let p3 = ( middle + 2.0 ) / size;
	var total = squeeze( textureSampleLevel( last_picture, linear, p12, 0.0 ).rgb ) * w12.x * w12.y;
	total += squeeze( textureSampleLevel( last_picture, linear, vec2f( p12.x, p0.y ), 0.0 ).rgb ) * w12.x * w0.y;
	total += squeeze( textureSampleLevel( last_picture, linear, vec2f( p0.x, p12.y ), 0.0 ).rgb ) * w0.x * w12.y;
	total += squeeze( textureSampleLevel( last_picture, linear, vec2f( p3.x, p12.y ), 0.0 ).rgb ) * w3.x * w12.y;
	total += squeeze( textureSampleLevel( last_picture, linear, vec2f( p12.x, p3.y ), 0.0 ).rgb ) * w12.x * w3.y;
	let weight = w12.x * w12.y + w12.x * w0.y + w0.x * w12.y + w3.x * w12.y + w12.x * w3.y;
	return max( total / weight, vec3f( 0.0 ) );
}

@fragment
fn fs_main( @builtin( position ) position : vec4f ) -> @location( 0 ) vec4f {
	let size = vec2f( textureDimensions( scene ) );
	let picture_size = vec2f( textureDimensions( last_picture ) );
	let last_pixel = vec2i( size ) - 1;
	// this place in the scene's pixels, and how many of the picture's pixels one of those covers
	let place = position.xy / picture_size * size;
	let pixel = vec2i( place );
	let stretch = picture_size.x / size.x;

	// 1. this frame around the pixel; also the average and spread of its colours, and the nearest depth
	// (so the edge of a leaf follows the leaf, not what is behind it)
	var now = vec3f( 0.0 );
	var now_weight = 0.0;
	var best_weight = 0.0;
	var soft = vec3f( 0.0 );      // the same with a wider reach, for a smaller scene where there is no history
	var soft_weight = 0.0;
	var sum = vec3f( 0.0 );
	var sum_squares = vec3f( 0.0 );
	var lowest = vec3f( 1e4 );
	var highest = vec3f( -1e4 );
	var nearest = 0.0;
	var nearest_pixel = pixel;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let there = clamp( pixel + vec2i( x, y ), vec2i( 0 ), last_pixel );
			let colour = to_ycocg( squeeze( textureLoad( scene, there, 0 ).rgb ) );
			// what this pixel really shows lies the small move away from its middle
			let off = ( vec2f( pixel + vec2i( x, y ) ) + 0.5 - taa.jitter - place ) * stretch;
			let weight = exp( -SHARPNESS * dot( off, off ) ) + 1e-6;
			best_weight = max( best_weight, weight );
			now += colour * weight;
			now_weight += weight;
			let wide = exp( -SOFTNESS * dot( off, off ) / ( stretch * stretch ) );
			soft += colour * wide;
			soft_weight += wide;
			sum += colour;
			sum_squares += colour * colour;
			lowest = min( lowest, colour );
			highest = max( highest, colour );
			let depth = textureLoad( scene_depth, there, 0 );   // larger is nearer
			if ( depth > nearest ) {
				nearest = depth;
				nearest_pixel = there;
			}
		}
	}
	now /= now_weight;
	soft /= soft_weight;
	if ( stretch <= 1.001 ) {
		soft = now;
	}

	// 2. where that was in the last picture. (Depth 0 is the sky, endlessly far: w comes out 0 and the
	// camera's step does not count.)
	let ndc = vec2f( ( f32( nearest_pixel.x ) + 0.5 ) / size.x * 2.0 - 1.0, 1.0 - ( f32( nearest_pixel.y ) + 0.5 ) / size.y * 2.0 );
	let point = taa.inv_view_proj * vec4f( ndc, nearest, 1.0 );
	let clip_now = taa.view_proj * point;
	let clip_last = taa.last_view_proj * vec4f( point.xyz + taa.camera_step * point.w, point.w );
	let moved = ( clip_last.xy / clip_last.w - clip_now.xy / clip_now.w ) * vec2f( 0.5, -0.5 );
	let last_uv = position.xy / picture_size + moved;
	let outside = any( last_uv < vec2f( 0.0 ) ) || any( last_uv > vec2f( 1.0 ) ) || clip_last.w * clip_now.w <= 0.0;
	if ( taa.keep <= 0.0 || outside ) {
		return vec4f( unsqueeze( max( from_ycocg( soft ), vec3f( 0.0 ) ) ), 1.0 );
	}

	// 3. the last picture there, pulled into the range of the colours seen now
	let average = sum / 9.0;
	let spread = sqrt( max( sum_squares / 9.0 - average * average, vec3f( 0.0 ) ) );
	let low = max( average - spread * RANGE, lowest );
	let high = min( average + spread * RANGE, highest );
	let old = to_ycocg( last_at( last_uv, picture_size ) );
	let middle = ( low + high ) * 0.5;
	let reach = max( ( high - low ) * 0.5, vec3f( 1e-4 ) );
	let past = abs( old - middle ) / reach;
	let farthest = max( past.x, max( past.y, past.z ) );
	let fitted = select( old, middle + ( old - middle ) / farthest, farthest > 1.0 );

	// 4. blend
	let moving = saturate( length( moved * picture_size ) / 10.0 );
	var keep = mix( taa.keep, min( taa.keep, MOVING_KEEP ), moving );
	if ( stretch > 1.001 ) {
		// a smaller scene: what this frame saw may lie well beside this pixel, then it counts for less
		keep = 1.0 - ( 1.0 - keep ) * clamp( best_weight * 1.6, 0.25, 1.0 );
	}
	// where the last picture did not fit, this frame's own pixels would show as blocks: smooth them
	let misfit = saturate( farthest - 1.0 );
	let result = mix( mix( now, soft, misfit ), fitted, keep * ( 1.0 - 0.35 * misfit * f32( stretch > 1.001 ) ) );
	return vec4f( unsqueeze( max( from_ycocg( result ), vec3f( 0.0 ) ) ), 1.0 );
}
