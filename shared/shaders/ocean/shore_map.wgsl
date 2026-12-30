// ---------------------------------------------------------------------------
// Shore map: where the shore is, for the shore simulation (ocean/shore_sim.wgsl).
// Built once per terrain (island/ocean.js, buildShoreMap) from the terrain's distance
// to the coast (mask b alpha, lib/terrain_common.wgsl shore_mask_decode, + inland, from the jump flood).
//
// Output texel (r, g, b, a) over the terrain square:
//	r     distance to the shore (metres, + inland, - out at sea), blurred so wave fronts
//	      (lines of equal distance) are smooth curves rather than following every rock
//	g, b  direction toward the shore (x, z), from the slope of the blurred distance
//	a     distance to the shore without the blur (metres): the true waterline, for the swash
//
// Passes: cs_seed (distance in), cs_blur (one direction per dispatch, run a few times
// across and down), cs_finish (direction from the blurred distance).
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl

struct ShoreParams {
	size : u32,           // shore map texels per side
	radius : i32,         // blur radius (texels)
	direction : u32,      // cs_blur: 0 = across (x), 1 = down (z)
	pad0 : u32,
}

@group( 0 ) @binding( 0 ) var<uniform> params : ShoreParams;
@group( 0 ) @binding( 1 ) var mask_b : texture_2d<f32>;                              // cs_seed
@group( 0 ) @binding( 2 ) var source : texture_2d<f32>;                              // cs_blur, cs_finish
@group( 0 ) @binding( 3 ) var output_map : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size( 8, 8 )
fn cs_seed( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= params.size || id.y >= params.size ) {
		return;
	}
	// average the mask texels that fall in this shore map texel
	let mask_size = textureDimensions( mask_b );
	let scale = max( mask_size.x / params.size, 1u );
	var sum = 0.0;
	for ( var j = 0u; j < scale; j++ ) {
		for ( var i = 0u; i < scale; i++ ) {
			sum += textureLoad( mask_b, id.xy * scale + vec2u( i, j ), 0 ).w;
		}
	}
	let metres = shore_mask_decode( sum / f32( scale * scale ) );
	textureStore( output_map, id.xy, vec4f( metres, metres, 0.0, 0.0 ) );   // y keeps the unblurred distance
}

@compute @workgroup_size( 8, 8 )
fn cs_blur( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= params.size || id.y >= params.size ) {
		return;
	}
	let step = select( vec2i( 1, 0 ), vec2i( 0, 1 ), params.direction == 1u );
	let last = i32( params.size ) - 1;
	var sum = 0.0;
	var weight_sum = 0.0;
	for ( var k = -params.radius; k <= params.radius; k++ ) {
		let p = clamp( vec2i( id.xy ) + step * k, vec2i( 0 ), vec2i( last ) );
		let weight = 1.0 - abs( f32( k ) ) / f32( params.radius + 1 );   // tent: repeated, close to a Gaussian
		sum += textureLoad( source, p, 0 ).x * weight;
		weight_sum += weight;
	}
	let unblurred = textureLoad( source, vec2i( id.xy ), 0 ).y;
	textureStore( output_map, id.xy, vec4f( sum / weight_sum, unblurred, 0.0, 0.0 ) );
}

@compute @workgroup_size( 8, 8 )
fn cs_finish( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= params.size || id.y >= params.size ) {
		return;
	}
	let last = i32( params.size ) - 1;
	let p = vec2i( id.xy );
	let centre = textureLoad( source, p, 0 );
	let distance = centre.x;
	let left = textureLoad( source, clamp( p - vec2i( 1, 0 ), vec2i( 0 ), vec2i( last ) ), 0 ).x;
	let right = textureLoad( source, clamp( p + vec2i( 1, 0 ), vec2i( 0 ), vec2i( last ) ), 0 ).x;
	let back = textureLoad( source, clamp( p - vec2i( 0, 1 ), vec2i( 0 ), vec2i( last ) ), 0 ).x;
	let front = textureLoad( source, clamp( p + vec2i( 0, 1 ), vec2i( 0 ), vec2i( last ) ), 0 ).x;
	// the distance grows inland, so its slope points toward the shore
	let slope = vec2f( right - left, front - back );
	let toward_shore = slope / max( length( slope ), 1e-5 );
	textureStore( output_map, id.xy, vec4f( distance, toward_shore, centre.y ) );
}
