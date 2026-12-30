// ---------------------------------------------------------------------------
// Noise test viewer: draws one square tile per noise / fractal mode so every
// function in lib/noise.wgsl can be inspected. Each tile covers exactly one
// tiling period, so "show tiling" (2 x 2 repeats) reveals any seams.
// Tile layout (origin, size, gap, columns) is computed in island/noise_viewer.js,
// which also places the text labels with the same numbers.
// The tile order must match NOISE_TILES in island/noise_viewer.js.
// ---------------------------------------------------------------------------

// #include lib/noise.wgsl

struct NoiseView {
	tile_origin : vec2f,     // top-left of the first tile, pixels
	tile_size : f32,         // tile width and height, pixels
	tile_gap : f32,          // gap between tiles, pixels
	columns : f32,
	tile_count : f32,
	scale : f32,             // cells per tile (also the tiling period)
	octaves : f32,
	lacunarity : f32,
	gain : f32,
	seed : f32,
	warp : f32,              // domain warp strength, cells
	base_type : f32,         // base noise for the fractal tiles (NOISE_* id)
	jitter : f32,            // Worley point jitter
	gabor_frequency : f32,
	gabor_orientation : f32, // radians
	gabor_anisotropy : f32,
	show_tiling : f32,       // 1 = repeat each tile 2 x 2
	pad0 : vec2f,
}

@group( 0 ) @binding( 0 ) var<uniform> view : NoiseView;

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

// Signed noise (about -1..1) to a grey value.
fn grey( n : f32 ) -> vec3f {
	return vec3f( saturate( n * 0.5 + 0.5 ) );
}

// A distinct colour for a random id in 0..1.
fn id_colour( id : f32 ) -> vec3f {
	return 0.5 + 0.45 * cos( 2.0 * PI * ( id + vec3f( 0.0, 0.33, 0.67 ) ) );
}

// Evaluates tile number `index` at noise position p.
fn tile_colour( index : u32, p : vec2f, period : vec2f ) -> vec3f {
	let seed = u32( view.seed );
	let octaves = i32( view.octaves );
	let base_type = u32( view.base_type );
	switch index {
		case 0u: {
			return grey( noise_value( p, period, seed ) );
		}
		case 1u: {
			return grey( noise_perlin( p, period, seed ) );
		}
		case 2u: {
			return grey( noise_simplex( p, seed ) );
		}
		case 3u: {
			return vec3f( saturate( noise_worley( p, period, seed, view.jitter ).x ) );
		}
		case 4u: {
			return vec3f( saturate( noise_worley( p, period, seed, view.jitter ).y * 0.8 ) );
		}
		case 5u: {
			let w = noise_worley( p, period, seed, view.jitter );
			return vec3f( saturate( ( w.y - w.x ) * 2.0 ) );
		}
		case 6u: {
			return id_colour( noise_worley( p, period, seed, view.jitter ).z );
		}
		case 7u: {
			return grey( noise_gabor( p, period, seed, view.gabor_frequency, view.gabor_orientation, view.gabor_anisotropy ) );
		}
		case 8u: {
			return grey( noise_fractal( p, period, seed, base_type, FRACTAL_FBM, octaves, view.lacunarity, view.gain ) );
		}
		case 9u: {
			return grey( noise_fractal( p, period, seed, base_type, FRACTAL_RIDGED, octaves, view.lacunarity, view.gain ) );
		}
		case 10u: {
			return grey( noise_fractal( p, period, seed, base_type, FRACTAL_BILLOW, octaves, view.lacunarity, view.gain ) );
		}
		case 11u: {
			return grey( noise_fractal( p, period, seed, base_type, FRACTAL_HYBRID, octaves, view.lacunarity, view.gain ) );
		}
		default: {
			// fBm looked up through a domain warp
			let warped = noise_domain_warp( p, period, seed, base_type, view.warp, octaves, view.lacunarity, view.gain );
			return grey( noise_fractal( warped, period, seed + 7u, base_type, FRACTAL_FBM, octaves, view.lacunarity, view.gain ) );
		}
	}
}

@fragment
fn fs_main( @builtin( position ) frag : vec4f ) -> @location( 0 ) vec4f {
	let background = vec4f( 0.035, 0.045, 0.06, 1.0 );
	// which tile is this pixel in?
	let local = frag.xy - view.tile_origin;
	let stride = view.tile_size + view.tile_gap;
	let column = floor( local.x / stride );
	let row = floor( local.y / stride );
	let in_tile = local - vec2f( column, row ) * stride;
	if ( local.x < 0.0 || local.y < 0.0 || column >= view.columns || in_tile.x >= view.tile_size || in_tile.y >= view.tile_size ) {
		return background;
	}
	let index = u32( row * view.columns + column );
	if ( f32( index ) >= view.tile_count ) {
		return background;
	}
	// position inside the tile; one tile = one tiling period
	var uv = in_tile / view.tile_size;
	if ( view.show_tiling > 0.5 ) {
		uv = fract( uv * 2.0 );
	}
	let period = vec2f( view.scale );
	let colour = tile_colour( index, uv * view.scale, period );
	// written straight to the (non-sRGB) canvas, so a noise value of 0.5 shows as mid grey on screen
	return vec4f( colour, 1.0 );
}
