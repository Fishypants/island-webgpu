// ---------------------------------------------------------------------------
// Caustics: the rippling net of light the waves focus onto the seabed (island/ocean.js; read by
// lib/caustics.wgsl). A stylised pattern rather than traced light (traced from the waves it read
// as noise): the thin bright lines between the cells of a cellular (Voronoi) pattern, in two
// layers of different sizes that overlap, each warped and with its cell points drifting in small
// circles, so the net warbles and evolves. The tile repeats seamlessly (whole cells per tile).
//
// cs_caustics: once a frame, the pattern (1 = average light, the lines brighter, the cells darker).
// cs_downsample: the mip chain (2 x 2 averages), read away from the focus depth where it blurs.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/caustics_params.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> caustics : CausticsParams;
@group( 0 ) @binding( 3 ) var caustics_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 4 ) var mip_in : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var mip_out : texture_storage_2d<rgba16float, write>;

const LAYER_A_CELLS : i32 = 7;    // cells per tile side, the bigger layer
const LAYER_B_CELLS : i32 = 11;   // the smaller layer
const MEAN_LIGHT : f32 = 0.55;    // the pattern's average before it is rescaled to average 1

// Distance from uv (0..1 over the tile) to the nearest cell border of a tiling Voronoi pattern
// with `cells` cells per side: F2 - F1 (0 on a border). Each cell's point drifts in a small circle.
fn cell_border( uv : vec2f, cells : i32, seed : u32, time : f32 ) -> f32 {
	let p = uv * f32( cells );
	let base = vec2i( floor( p ) );
	var f1 = 1e9;
	var f2 = 1e9;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let cell = base + vec2i( x, y );
			// wrap the cell index, so the pattern tiles
			let wrapped = ( cell % cells + cells ) % cells;
			let random = hash_to_unit( pcg3d( vec3u( vec2u( wrapped ), seed ) ) );
			let angle = random.z * 6.2832 + time * ( 0.6 + random.x );
			let point = vec2f( cell ) + 0.5 + ( random.xy - 0.5 ) * 0.6 + vec2f( cos( angle ), sin( angle ) ) * 0.18;
			let d = length( p - point );
			if ( d < f1 ) {
				f2 = f1;
				f1 = d;
			} else if ( d < f2 ) {
				f2 = d;
			}
		}
	}
	return f2 - f1;
}

@compute @workgroup_size( 8, 8 )
fn cs_caustics( @builtin( global_invocation_id ) id : vec3u ) {
	let size = textureDimensions( caustics_out ).x;
	if ( id.x >= size || id.y >= size ) {
		return;
	}
	let uv = ( vec2f( id.xy ) + 0.5 ) / f32( size );
	let time = frame.time * caustics.speed;
	let tau = 6.2832;
	// a gentle warp (whole waves per tile, so it still tiles), different for each layer
	let warp_a = vec2f( sin( tau * ( uv.y * 2.0 + time * 0.11 ) ), sin( tau * ( uv.x * 3.0 - time * 0.09 ) ) ) * 0.025;
	let warp_b = vec2f( sin( tau * ( uv.y * 3.0 - time * 0.13 ) + 1.7 ), sin( tau * ( uv.x * 2.0 + time * 0.1 ) + 0.6 ) ) * 0.02;
	// the warble: a finer wobble shared by both layers that bends the straight lines
	// (whole waves per tile so it still tiles; warble_size picks how many)
	let tile = max( caustics.tile, 0.01 );
	let waves = max( round( tile / max( caustics.warble_size, 0.01 ) ), 1.0 );
	let wobble = caustics.warble / tile;
	let warble_x = sin( tau * ( uv.y * waves + time * 0.21 ) ) + 0.5 * sin( tau * ( ( uv.x + uv.y ) * waves + time * 0.17 ) + 2.1 );
	let warble_y = sin( tau * ( uv.x * waves - time * 0.19 ) + 0.8 ) + 0.5 * sin( tau * ( ( uv.x - uv.y ) * waves - time * 0.23 ) + 4.0 );
	let warble = vec2f( warble_x, warble_y ) * wobble / 1.5;
	let border_a = cell_border( uv + warble + warp_a, LAYER_A_CELLS, 31u, time );
	let border_b = cell_border( uv + warble + warp_b, LAYER_B_CELLS, 57u, time * 1.3 );
	// thin bright lines on the borders (sharpness narrows them), the smaller layer a little fainter
	let width = mix( 0.35, 0.04, saturate( caustics.sharpness ) );
	let lines = exp( -border_a / width ) + 0.7 * exp( -border_b / ( width * 0.8 ) );
	// rescaled so the pattern averages about 1 (the light is moved, not added)
	let light = ( 0.25 + lines ) / MEAN_LIGHT;
	textureStore( caustics_out, id.xy, vec4f( light, 0.0, 0.0, 1.0 ) );
}

@compute @workgroup_size( 8, 8 )
fn cs_downsample( @builtin( global_invocation_id ) id : vec3u ) {
	let size = textureDimensions( mip_out );
	if ( any( id.xy >= size ) ) {
		return;
	}
	let base = vec2i( id.xy ) * 2;
	let sum = textureLoad( mip_in, base, 0 ) + textureLoad( mip_in, base + vec2i( 1, 0 ), 0 )
		+ textureLoad( mip_in, base + vec2i( 0, 1 ), 0 ) + textureLoad( mip_in, base + vec2i( 1, 1 ), 0 );
	textureStore( mip_out, id.xy, sum * 0.25 );
}
