// ---------------------------------------------------------------------------
// Material layer evaluation (compute). Used by the Material Editor and the island
// through shared/generators/material_eval.js. A stack is built one layer at a time:
//	cs_layer: computes one layer's value into `layer_out`
//	          (generators make new values; filters read `source` = the stack so far;
//	           Stack Input copies another stack's result from `input_tex`)
//	cs_blend: blends that layer over the stack so far, with blend mode, opacity and mask,
//	          writing the new stack value to `acc_out` (clamped to 0..1, so every stack,
//	          group and mask always stays in range)
//	cs_adjust: per-layer adjustments (levels, invert, then blur) on a layer's value (layer_tex -> layer_out)
//	cs_pack_orm: packs AO (source), roughness (input_tex) and metallic (mask_tex) into one texture
//	cs_downsample / cs_downsample_orm: build mip levels (see the comments there)
// Layer type and blend mode ids match LAYER_TYPES and BLEND_MODES in material_layers.js.
// Everything tiles: noises use the texture size as their period, filters wrap around the edges.
// ---------------------------------------------------------------------------

// #include lib/noise.wgsl

struct LayerParams {
	layer_type : u32,
	blend_mode : u32,
	opacity : f32,
	resolution : f32,          // texels per side
	seed : u32,
	use_mask : u32,
	mask_invert : u32,
	pad0 : u32,
	colour_a : vec4f,          // linear colour for value 0 (or the solid colour)
	colour_b : vec4f,          // linear colour for value 1
	p : array<vec4f, 6>,       // type-specific parameters, in LAYER_TYPES param order
	adjust_a : vec4f,          // per-layer adjust: in_low, in_high, gamma, blur radius (px at 1024)
	adjust_b : vec4f,          // per-layer adjust: out_low, out_high, invert (1 = on), unused
	adjust_c : vec4f,          // per-layer adjust: warp (px at 1024), warp scale (noise cells per tile), unused, unused
}

@group( 0 ) @binding( 0 ) var<uniform> layer : LayerParams;
@group( 0 ) @binding( 1 ) var source : texture_2d<f32>;          // the stack so far
@group( 0 ) @binding( 2 ) var input_tex : texture_2d<f32>;       // another stack (Stack Input)
@group( 0 ) @binding( 3 ) var mask_tex : texture_2d<f32>;        // mask stack
@group( 0 ) @binding( 4 ) var layer_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 5 ) var layer_tex : texture_2d<f32>;       // layer value for the blend pass
@group( 0 ) @binding( 6 ) var acc_out : texture_storage_2d<rgba16float, write>;

// Parameter slot i of the current layer.
fn param( i : u32 ) -> f32 {
	return layer.p[ i / 4u ][ i % 4u ];
}

// Texture fetch that wraps around the edges, so filters tile.
fn load_wrap( tex : texture_2d<f32>, p : vec2i ) -> vec4f {
	let r = i32( layer.resolution );
	return textureLoad( tex, ( ( p % r ) + r ) % r, 0 );
}

// Bilinear fetch at a fractional texel position, wrapping around the edges.
fn sample_wrap( tex : texture_2d<f32>, p : vec2f ) -> vec4f {
	let base = floor( p - 0.5 );
	let f = p - 0.5 - base;
	let b = vec2i( base );
	let a00 = load_wrap( tex, b );
	let a10 = load_wrap( tex, b + vec2i( 1, 0 ) );
	let a01 = load_wrap( tex, b + vec2i( 0, 1 ) );
	let a11 = load_wrap( tex, b + vec2i( 1, 1 ) );
	return mix( mix( a00, a10, f.x ), mix( a01, a11, f.x ), f.y );
}

// Filter sizes are given in pixels at 1024; this scales them to the current resolution.
fn px( size_at_1024 : f32 ) -> f32 {
	return size_at_1024 * layer.resolution / 1024.0;
}

// Gaussian-weighted blur of any texture: 32 taps on a spiral (Vogel disk), radius in texels.
fn blur_texture( tex : texture_2d<f32>, pixel : vec2i, radius : f32 ) -> vec4f {
	var total = vec4f( 0.0 );
	var weight_sum = 0.0;
	for ( var i = 0; i < 32; i++ ) {
		let t = ( f32( i ) + 0.5 ) / 32.0;
		let angle = f32( i ) * 2.39996;
		let offset = vec2f( cos( angle ), sin( angle ) ) * sqrt( t ) * radius;
		let w = exp( -t * 2.0 );
		total += sample_wrap( tex, vec2f( pixel ) + 0.5 + offset ) * w;
		weight_sum += w;
	}
	return total / weight_sum;
}

// Height gradient of the source (red channel), in value per texel.
fn source_gradient( p : vec2i ) -> vec2f {
	let dx = load_wrap( source, p + vec2i( 1, 0 ) ).r - load_wrap( source, p - vec2i( 1, 0 ) ).r;
	let dy = load_wrap( source, p + vec2i( 0, 1 ) ).r - load_wrap( source, p - vec2i( 0, 1 ) ).r;
	return vec2f( dx, dy ) * 0.5;
}

// Slope of the input stack (red channel), per 1/64 of the tile, so it does not depend on the resolution.
fn input_gradient( p : vec2i ) -> vec2f {
	let dx = load_wrap( input_tex, p + vec2i( 1, 0 ) ).r - load_wrap( input_tex, p - vec2i( 1, 0 ) ).r;
	let dy = load_wrap( input_tex, p + vec2i( 0, 1 ) ).r - load_wrap( input_tex, p - vec2i( 0, 1 ) ).r;
	return vec2f( dx, dy ) * 0.5 * layer.resolution / 64.0;
}

// Offset (in texels) of a tiling noise vector field, for warping. amount in px at 1024,
// scale = noise cells per tile (whole numbers tile).
fn warp_offset( pixel_pos : vec2f, amount : f32, scale_in : f32, seed : u32 ) -> vec2f {
	let scale = max( round( scale_in ), 1.0 );
	let uv = pixel_pos / layer.resolution;
	let period = vec2f( scale );
	let wx = noise_fractal( uv * scale, period, seed + 11u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.5 );
	let wy = noise_fractal( uv * scale, period, seed + 23u, NOISE_PERLIN, FRACTAL_FBM, 4, 2.0, 0.5 );
	return vec2f( wx, wy ) * px( amount );
}

// Generator value to colour.
fn ramp( v : f32 ) -> vec4f {
	return vec4f( mix( layer.colour_a.rgb, layer.colour_b.rgb, saturate( v ) ), 1.0 );
}

// One scattered shape, in shape-local coordinates where the shape spans about -1..1. Returns 0..1.
fn scatter_shape( shape : u32, q : vec2f, rnd : f32 ) -> f32 {
	let r = length( q );
	switch shape {
		case 0u: {
			// soft dot
			return exp( -r * r * 4.0 );
		}
		case 1u: {
			// hard disc
			return 1.0 - smoothstep( 0.9, 1.0, r );
		}
		case 2u: {
			// streak (stretched by elongation before this call), soft
			return exp( -r * r * 3.0 );
		}
		case 3u: {
			// pebble: a dome with a slightly irregular outline
			let angle = atan2( q.y, q.x );
			let wobble = 1.0 + 0.12 * sin( angle * 3.0 + rnd * 6.28 ) + 0.06 * sin( angle * 5.0 + rnd * 17.0 );
			let d = r / wobble;
			return sqrt( saturate( 1.0 - d * d ) );
		}
		default: {
			// leaf: pointed at both ends, with a faint central vein
			let x = q.x;
			let half_width = 0.42 * pow( max( 1.0 - x * x, 0.0 ), 0.8 );
			let edge = 1.0 - smoothstep( half_width - 0.04, half_width, abs( q.y ) );
			let vein = 1.0 - 0.3 * exp( -q.y * q.y / 0.002 );
			return edge * vein * step( abs( x ), 1.0 );
		}
	}
}

// A polygon with rounded corners: 0 outside, rising from its edge to its top over the bevel
// (part of the way to the middle; 1 = a pyramid). irregular moves every side in or out and turns
// it a little, by random numbers of its own, so no two shapes are the same.
fn scatter_polygon( q : vec2f, sides : f32, bevel : f32, irregular : f32, cell : vec2i ) -> f32 {
	let count = i32( clamp( round( sides ), 3.0, 8.0 ) );
	// distance from the middle, 1 on the edge: the farthest side counts. Adding high powers instead
	// of taking the maximum rounds the corners
	var sum = 0.0;
	for ( var k = 0; k < count; k++ ) {
		let rnd = cell_random( cell, layer.seed + 1013u + u32( k ) * 37u );
		let angle = ( f32( k ) + ( rnd.x - 0.5 ) * irregular * 0.8 ) / f32( count ) * 2.0 * PI;
		let reach = 1.0 - rnd.y * irregular * 0.45;
		sum += pow( max( dot( q, vec2f( cos( angle ), sin( angle ) ) ) / reach, 0.0 ), 10.0 );
	}
	let d = pow( sum, 0.1 );
	// steep at the edge, rounding off onto the top
	let t = saturate( ( 1.0 - d ) / max( bevel, 0.01 ) );
	return t * ( 2.0 - t );
}

// What the scatter generator knows about one texel.
struct ScatterResult {
	height : f32,   // height of the top shape (0 = no shape)
	second : f32,   // height of the next shape under it
	random : f32,   // a random number of the top shape
	slope : f32,    // a 0..1 ramp across the top shape, in a random direction of its own
}

// Scatter generator: at most one shape per grid cell, searched over the nearby cells,
// overlapping shapes keep the highest value (and remember the second highest). stretch makes the cells and the shapes in them this
// much taller than wide, so long shapes still fill the tile.
fn scatter( uv : vec2f ) -> ScatterResult {
	let cells = max( round( param( 0u ) ), 1.0 );
	let shape = u32( param( 1u ) );
	let density = param( 2u );
	let size_min = param( 3u );
	let size_max = param( 4u );
	let rotation = param( 5u );
	let value_min = param( 6u );
	let value_max = param( 7u );
	let elongation = param( 8u );
	let jitter = param( 9u );
	let turn = param( 10u ) * PI / 180.0;
	let sides = param( 11u );
	let bevel = param( 12u );
	let irregular = param( 13u );
	let tilt = param( 14u );
	// a whole number of cells each way (it has to tile), so the stretch is rounded to fit
	let period = vec2f( cells, max( round( cells / max( param( 15u ), 1.0 ) ), 1.0 ) );
	let stretch = period.x / period.y;
	let p = uv * period;
	let cell = vec2i( floor( p ) );
	// long shapes that lean reach farther sideways
	let reach_x = select( 2, 3, stretch > 1.01 );
	var result = ScatterResult( 0.0, 0.0, 0.0, 0.5 );
	for ( var oy = -2; oy <= 2; oy++ ) {
		for ( var ox = -reach_x; ox <= reach_x; ox++ ) {
			let neighbour = cell + vec2i( ox, oy );
			let wrapped = wrap_cell( neighbour, period );
			let rnd_a = cell_random( wrapped, layer.seed );
			let rnd_b = cell_random( wrapped, layer.seed + 7919u );
			if ( rnd_a.z > density ) {
				continue;
			}
			// position, size, rotation and value of this cell's shape
			let centre = vec2f( neighbour ) + 0.5 + ( rnd_a.xy - 0.5 ) * jitter;
			let size = mix( size_min, size_max, rnd_b.x ) * 0.5;
			let angle = rnd_b.y * 6.2832 * rotation + turn;
			let c = cos( angle );
			let s = sin( angle );
			let offset = ( p - centre ) * vec2f( 1.0, stretch );   // in cell widths
			var q = vec2f( c * offset.x + s * offset.y, -s * offset.x + c * offset.y ) / max( size, 1e-3 );
			q.y *= elongation / stretch;
			var value = mix( value_min, value_max, rnd_b.z );
			// tilt: the shape's top slopes down to one side, a random one
			if ( tilt > 0.0 ) {
				let side = cell_random( wrapped, layer.seed + 5077u ).x * 2.0 * PI;
				value *= 1.0 - tilt * saturate( 0.5 + 0.5 * dot( q, vec2f( cos( side ), sin( side ) ) ) );
			}
			if ( shape == 5u ) {
				value *= scatter_polygon( q, sides, bevel, irregular, wrapped );
			} else {
				value *= scatter_shape( shape, q, rnd_a.x );
			}
			if ( value > result.height ) {
				let own = cell_random( wrapped, layer.seed + 9173u );
				let toward = own.y * 2.0 * PI;
				result.second = result.height;
				result.height = value;
				result.random = own.x;
				result.slope = saturate( 0.5 + 0.5 * dot( q, vec2f( cos( toward ), sin( toward ) ) ) );
			} else {
				result.second = max( result.second, value );
			}
		}
	}
	return result;
}

// Gaussian blobs: random values per cell, smoothed with a gaussian over the 5 x 5 nearby cells.
fn gaussian_blobs( uv : vec2f ) -> f32 {
	let cells = max( round( param( 0u ) ), 1.0 );
	let p = uv * cells;
	let cell = vec2i( floor( p ) );
	var total = 0.0;
	var weight_sum = 0.0;
	for ( var oy = -2; oy <= 2; oy++ ) {
		for ( var ox = -2; ox <= 2; ox++ ) {
			let neighbour = cell + vec2i( ox, oy );
			let rnd = cell_random( wrap_cell( neighbour, vec2f( cells ) ), layer.seed );
			let d = p - ( vec2f( neighbour ) + 0.5 );
			let w = exp( -dot( d, d ) / 0.8 );
			total += rnd.x * w;
			weight_sum += w;
		}
	}
	let v = total / weight_sum;
	return saturate( ( v - 0.5 ) * param( 1u ) + 0.5 );
}

// High-passed white noise at one grain cell: its random value minus the average of its neighbours.
fn grain_cell( cell : vec2i, period : vec2f ) -> f32 {
	var centre = 0.0;
	var average = 0.0;
	for ( var oy = -1; oy <= 1; oy++ ) {
		for ( var ox = -1; ox <= 1; ox++ ) {
			let w = cell_random( wrap_cell( cell + vec2i( ox, oy ), period ), layer.seed ).x;
			average += w;
			if ( ox == 0 && oy == 0 ) {
				centre = w;
			}
		}
	}
	return centre - average / 9.0;
}

// Fine grain with little low-frequency content ("blue-ish" noise), with a fixed number of grains
// per tile, interpolated between grain cells, so it looks the same at every resolution.
fn blue_noise( uv : vec2f ) -> f32 {
	let grains = max( round( param( 0u ) ), 1.0 );
	let period = vec2f( grains );
	let p = uv * grains - 0.5;
	let base = vec2i( floor( p ) );
	let f = p - floor( p );
	let a = grain_cell( base, period );
	let b = grain_cell( base + vec2i( 1, 0 ), period );
	let c = grain_cell( base + vec2i( 0, 1 ), period );
	let d = grain_cell( base + vec2i( 1, 1 ), period );
	let v = mix( mix( a, b, f.x ), mix( c, d, f.x ), f.y );
	return saturate( 0.5 + v * 1.6 );
}

@compute @workgroup_size( 8, 8 )
fn cs_layer( @builtin( global_invocation_id ) id : vec3u ) {
	let r = u32( layer.resolution );
	if ( id.x >= r || id.y >= r ) {
		return;
	}
	let pixel = vec2i( id.xy );
	let uv = ( vec2f( id.xy ) + 0.5 ) / layer.resolution;
	let seed = layer.seed;
	var value_out = vec4f( 0.0, 0.0, 0.0, 1.0 );
	switch layer.layer_type {
		// ---- generators: a 0..1 value mapped from colour_a to colour_b ----
		case 0u: {
			value_out = vec4f( layer.colour_a.rgb, 1.0 );
		}
		case 1u: {
			let scale = max( round( param( 0u ) ), 1.0 );
			value_out = ramp( noise_value( uv * scale, vec2f( scale ), seed ) * 0.5 + 0.5 );
		}
		case 2u: {
			let scale = max( round( param( 0u ) ), 1.0 );
			value_out = ramp( noise_perlin( uv * scale, vec2f( scale ), seed ) * 0.5 + 0.5 );
		}
		case 3u: {
			let scale = max( round( param( 0u ) ), 1.0 );
			let w = noise_worley( uv * scale, vec2f( scale ), seed, param( 1u ) );
			let mode = u32( param( 2u ) );
			var v = w.x;
			if ( mode == 1u ) {
				v = w.y * 0.8;
			} else if ( mode == 2u ) {
				v = saturate( ( w.y - w.x ) * 2.0 );
			} else if ( mode == 3u ) {
				v = w.z;
			}
			value_out = ramp( v );
		}
		case 4u: {
			let scale = max( round( param( 0u ) ), 1.0 );
			let n = noise_gabor( uv * scale, vec2f( scale ), seed, param( 1u ), param( 2u ) * PI / 180.0, param( 3u ) );
			value_out = ramp( n * 0.5 + 0.5 );
		}
		case 5u: {
			let scale = max( round( param( 0u ) ), 1.0 );
			// base 0, 1, 2 = value, perlin, worley (simplex is skipped: it does not tile)
			var base = u32( param( 1u ) );
			if ( base == 2u ) {
				base = NOISE_WORLEY;
			}
			let fractal = u32( param( 2u ) );
			let octaves = i32( param( 3u ) );
			let lacunarity = max( round( param( 4u ) ), 1.0 );
			let gain = param( 5u );
			var period = vec2f( scale );
			// stretched: fewer cells one way (a whole number, so it still tiles) = long streaks
			let few = max( round( scale / max( param( 8u ), 1.0 ) ), 1.0 );
			period = select( vec2f( few, scale ), vec2f( scale, few ), param( 9u ) > 0.5 );
			var q = uv * period;
			if ( param( 6u ) > 0.0 ) {
				q = noise_domain_warp( q, period, seed + 500u, base, param( 6u ), octaves, lacunarity, gain );
			}
			let n = noise_fractal( q, period, seed, base, fractal, octaves, lacunarity, gain );
			value_out = ramp( n * 0.5 * param( 7u ) + 0.5 );
		}
		case 6u: {
			value_out = ramp( gaussian_blobs( uv ) );
		}
		case 7u: {
			value_out = ramp( blue_noise( uv ) );
		}
		case 8u: {
			value_out = ramp( scatter( uv ).height );
		}
		case 9u: {
			// info about the shapes of a scatter layer in another stack (the evaluator sends that
			// layer's own settings and seed; slot 16 = what to show)
			let shapes = scatter( uv );
			let show = u32( param( 16u ) );
			var v = shapes.random;
			if ( show == 1u ) {
				v = shapes.slope;
			} else if ( show == 2u ) {
				// how far the top shape rises above the next one: 0 on every seam and gap
				v = ( shapes.height - shapes.second ) * param( 17u );
			}
			value_out = ramp( v );
		}
		// ---- filters: work on the stack so far ----
		case 20u: {
			// levels
			let s = load_wrap( source, pixel ).rgb;
			let normalised = saturate( ( s - param( 0u ) ) / max( param( 1u ) - param( 0u ), 1e-4 ) );
			let curved = pow( normalised, vec3f( 1.0 / max( param( 2u ), 0.01 ) ) );
			value_out = vec4f( mix( vec3f( param( 3u ) ), vec3f( param( 4u ) ), curved ), 1.0 );
		}
		case 21u: {
			// contrast around a pivot
			let s = load_wrap( source, pixel ).rgb;
			value_out = vec4f( saturate( ( s - param( 1u ) ) * param( 0u ) + param( 1u ) ), 1.0 );
		}
		case 22u: {
			// blur of the stack so far
			value_out = vec4f( blur_texture( source, pixel, px( param( 0u ) ) ).rgb, 1.0 );
		}
		case 23u: {
			// slope blur: walk downhill along a slope, then blur / take min / take max. The slope is
			// the source's own (every step the same length), or that of the input stack: a noise there
			// sends every texel its own way, as far as the noise is steep, which chips the edges
			let distance = px( param( 0u ) );
			let mode = u32( param( 1u ) );
			var position = vec2f( pixel ) + 0.5;
			let first = load_wrap( source, pixel );
			var total = first;
			var low = first;
			var high = first;
			let steps = i32( clamp( param( 2u ), 1.0, 64.0 ) );
			let use_input = param( 23u ) > 0.5;
			for ( var i = 0; i < steps; i++ ) {
				var move_by = vec2f( 0.0 );
				if ( use_input ) {
					let g = input_gradient( vec2i( floor( position ) ) ) * param( 3u );
					move_by = g / ( 1.0 + length( g ) );
				} else {
					let g = source_gradient( vec2i( floor( position ) ) );
					let len = length( g );
					if ( len < 1e-6 ) {
						break;
					}
					move_by = g / len;
				}
				position -= move_by * ( distance / f32( steps ) );
				let value = sample_wrap( source, position );
				total += value;
				low = min( low, value );
				high = max( high, value );
			}
			if ( mode == 1u ) {
				value_out = vec4f( low.rgb, 1.0 );
			} else if ( mode == 2u ) {
				value_out = vec4f( high.rgb, 1.0 );
			} else {
				value_out = vec4f( ( total / f32( steps + 1 ) ).rgb, 1.0 );
			}
		}
		case 24u: {
			// warp: offset the lookup of the stack so far. Mode 0: by a tiling noise vector field.
			// Modes 1 / 2: along / across the slope of the input stack (its red channel), as far as
			// the slope is steep (flat areas stay put), so the warp follows that stack's shapes.
			// Mode 3: straight along the angle, by the input stack's value (0.5 = not at all).
			var offset = vec2f( 0.0 );
			let mode = u32( param( 2u ) );
			if ( mode == 0u ) {
				offset = warp_offset( vec2f( pixel ), param( 0u ), param( 1u ), seed );
			} else if ( mode == 3u ) {
				let angle = param( 3u ) * PI / 180.0;
				offset = vec2f( cos( angle ), sin( angle ) ) * ( load_wrap( input_tex, pixel ).r * 2.0 - 1.0 ) * px( param( 0u ) );
			} else {
				let g = input_gradient( pixel );
				let strength = saturate( length( g ) );
				var direction = g / max( length( g ), 1e-6 );
				if ( mode == 2u ) {
					direction = vec2f( -direction.y, direction.x );
				}
				offset = direction * strength * px( param( 0u ) );
			}
			value_out = vec4f( sample_wrap( source, vec2f( pixel ) + 0.5 + offset ).rgb, 1.0 );
		}
		case 25u: {
			// edge detect (Sobel magnitude of the red channel)
			// (slope per tile width, so the result does not depend on the resolution)
			let g = source_gradient( pixel ) * 2.0 * layer.resolution / 64.0;
			value_out = vec4f( vec3f( saturate( length( g ) * param( 0u ) * 0.1 ) ), 1.0 );
		}
		case 26u: {
			// normal from height (tangent space, +y up / OpenGL style), encoded 0..1.
			// The slope is measured per tile width (per texel times the resolution), so the
			// same material gives the same normals at every resolution.
			let g = source_gradient( pixel ) * param( 0u ) * layer.resolution / 64.0;
			let n = normalize( vec3f( -g.x, g.y, 1.0 ) );
			value_out = vec4f( n * 0.5 + 0.5, 1.0 );
		}
		case 27u: {
			// curvature: 0.5 = flat, brighter on bumps (convex), darker in dents (concave)
			let radius = i32( max( round( px( param( 0u ) ) ), 1.0 ) );
			let centre = load_wrap( source, pixel ).r;
			let ring = load_wrap( source, pixel + vec2i( radius, 0 ) ).r + load_wrap( source, pixel - vec2i( radius, 0 ) ).r
				+ load_wrap( source, pixel + vec2i( 0, radius ) ).r + load_wrap( source, pixel - vec2i( 0, radius ) ).r;
			let convex = centre - ring * 0.25;
			value_out = vec4f( vec3f( saturate( 0.5 + convex * param( 1u ) * 4.0 ) ), 1.0 );
		}
		case 28u: {
			// ambient occlusion from height: horizon search in 8 directions
			let radius = px( param( 0u ) );
			let strength = param( 1u ) * layer.resolution / 64.0;
			let centre = load_wrap( source, pixel ).r;
			var visibility = 0.0;
			for ( var k = 0; k < 8; k++ ) {
				let angle = ( f32( k ) + 0.5 ) / 8.0 * 2.0 * PI;
				let direction = vec2f( cos( angle ), sin( angle ) );
				var max_slope = 0.0;
				for ( var s = 1; s <= 8; s++ ) {
					let distance = radius * f32( s ) / 8.0;
					let h = sample_wrap( source, vec2f( pixel ) + 0.5 + direction * distance ).r;
					max_slope = max( max_slope, ( h - centre ) * strength / max( distance, 1.0 ) );
				}
				let sin_horizon = max_slope / sqrt( 1.0 + max_slope * max_slope );
				visibility += 1.0 - sin_horizon * sin_horizon;
			}
			value_out = vec4f( vec3f( visibility / 8.0 ), 1.0 );
		}
		case 29u: {
			// invert
			value_out = vec4f( 1.0 - load_wrap( source, pixel ).rgb, 1.0 );
		}
		case 30u: {
			// stack input: another stack's result
			value_out = vec4f( load_wrap( input_tex, pixel ).rgb, 1.0 );
		}
		case 31u: {
			// gradient map: the stack so far (red channel) through colour_a .. colour_b
			value_out = ramp( load_wrap( source, pixel ).r );
		}
		case 32u: {
			// fill: the smooth surface of sand settled on the stack so far (0 = none). It lies a bit
			// under the blurred surface, so it fills dents and leaves bumps bare. Looking the
			// blurred surface up a little lower down gathers it on ledges, where the rock below
			// sticks out farther than the rock here. Blend it over the rock with max.
			let angle = param( 3u ) * PI / 180.0;
			let down = vec2f( cos( angle ), sin( angle ) ) * px( param( 2u ) );
			let around = blur_texture( source, pixel + vec2i( round( down ) ), px( param( 0u ) ) ).r;
			value_out = vec4f( vec3f( saturate( max( around - param( 1u ), param( 4u ) ) ) ), 1.0 );
		}
		default: {
			value_out = load_wrap( source, pixel );
		}
	}
	textureStore( layer_out, pixel, value_out );
}

// Per-layer levels, then invert, on one value.
fn adjust_levels( v : vec3f ) -> vec3f {
	let normalised = saturate( ( v - layer.adjust_a.x ) / max( layer.adjust_a.y - layer.adjust_a.x, 1e-4 ) );
	let curved = pow( normalised, vec3f( 1.0 / max( layer.adjust_a.z, 0.01 ) ) );
	var result = mix( vec3f( layer.adjust_b.x ), vec3f( layer.adjust_b.y ), curved );
	if ( layer.adjust_b.z > 0.5 ) {
		result = 1.0 - result;
	}
	// typed out values can go beyond the sliders; keep every layer in 0..1
	return saturate( result );
}

// Per-layer adjustments on a layer's own value: warp, levels, invert, then blur (so the blur
// softens the edges that levels made). layer_tex -> layer_out.
@compute @workgroup_size( 8, 8 )
fn cs_adjust( @builtin( global_invocation_id ) id : vec3u ) {
	let r = u32( layer.resolution );
	if ( id.x >= r || id.y >= r ) {
		return;
	}
	let pixel = vec2i( id.xy );
	// warp first: every lookup below is pushed by the same noise field
	let warp = layer.adjust_c.x;
	var centre = vec2f( pixel ) + 0.5;
	if ( warp > 0.0 ) {
		centre += warp_offset( vec2f( pixel ), warp, layer.adjust_c.y, layer.seed );
	}
	var v = adjust_levels( sample_wrap( layer_tex, centre ).rgb );
	let radius = px( layer.adjust_a.w );
	if ( radius > 0.0 ) {
		// same spiral blur as blur_texture, with levels applied to every tap
		var total = vec3f( 0.0 );
		var weight_sum = 0.0;
		for ( var i = 0; i < 32; i++ ) {
			let t = ( f32( i ) + 0.5 ) / 32.0;
			let angle = f32( i ) * 2.39996;
			let offset = vec2f( cos( angle ), sin( angle ) ) * sqrt( t ) * radius;
			let w = exp( -t * 2.0 );
			total += adjust_levels( sample_wrap( layer_tex, centre + offset ).rgb ) * w;
			weight_sum += w;
		}
		v = total / weight_sum;
	}
	textureStore( layer_out, pixel, vec4f( v, 1.0 ) );
}

// Blend modes (per channel); base = stack so far, top = layer.
fn blend( mode : u32, base : vec3f, top : vec3f ) -> vec3f {
	switch mode {
		case 1u: { return base * top; }
		case 2u: { return 1.0 - ( 1.0 - base ) * ( 1.0 - top ); }
		case 3u: {
			let low = 2.0 * base * top;
			let high = 1.0 - 2.0 * ( 1.0 - base ) * ( 1.0 - top );
			return select( high, low, base < vec3f( 0.5 ) );
		}
		case 4u: { return base + top; }
		case 5u: { return base - top; }
		case 6u: { return min( base, top ); }
		case 7u: { return max( base, top ); }
		default: { return top; }
	}
}

@compute @workgroup_size( 8, 8 )
fn cs_blend( @builtin( global_invocation_id ) id : vec3u ) {
	let r = u32( layer.resolution );
	if ( id.x >= r || id.y >= r ) {
		return;
	}
	let pixel = vec2i( id.xy );
	let base = textureLoad( source, pixel, 0 ).rgb;
	let top = textureLoad( layer_tex, pixel, 0 ).rgb;
	// how much of the layer shows: opacity, times the mask if there is one
	var amount = layer.opacity;
	if ( layer.use_mask == 1u ) {
		var m = textureLoad( mask_tex, pixel, 0 ).r;
		if ( layer.mask_invert == 1u ) {
			m = 1.0 - m;
		}
		amount *= saturate( m );
	}
	var result = base;
	if ( layer.blend_mode == 8u ) {
		// height blend: the layer shows where it rises above what is below, with a soft edge
		let t = smoothstep( -0.02, 0.02, top.r - base.r );
		result = mix( base, top, t * amount );
	} else if ( layer.blend_mode == 9u ) {
		// normal detail (whiteout): adds the layer's bumps on top of the base normal
		let n1 = base * 2.0 - 1.0;
		let n2 = top * 2.0 - 1.0;
		let combined = normalize( vec3f( n1.xy + n2.xy, n1.z * n2.z ) );
		result = mix( base, combined * 0.5 + 0.5, amount );
	} else {
		result = mix( base, blend( layer.blend_mode, base, top ), amount );
	}
	// clamp, so add / subtract blends never carry values outside 0..1 into the next layer
	textureStore( acc_out, pixel, vec4f( saturate( result ), 1.0 ) );
}

@compute @workgroup_size( 8, 8 )
fn cs_pack_orm( @builtin( global_invocation_id ) id : vec3u ) {
	let r = u32( layer.resolution );
	if ( id.x >= r || id.y >= r ) {
		return;
	}
	let pixel = vec2i( id.xy );
	let ao = textureLoad( source, pixel, 0 ).r;
	let roughness = textureLoad( input_tex, pixel, 0 ).r;
	let metallic = textureLoad( mask_tex, pixel, 0 ).r;
	// alpha keeps the plain roughness, used when building the mip levels
	textureStore( layer_out, pixel, vec4f( ao, roughness, metallic, roughness ) );
}

// Mip level: each texel is the average of the 2 x 2 texels below it.
// source = the previous (larger) level, layer_out = this level, layer.resolution = this level's size.
// Normal maps are averaged without re-normalising: the shorter the averaged normal, the bumpier
// the detail that was lost, which cs_downsample_orm turns into extra roughness.
@compute @workgroup_size( 8, 8 )
fn cs_downsample( @builtin( global_invocation_id ) id : vec3u ) {
	let r = u32( layer.resolution );
	if ( id.x >= r || id.y >= r ) {
		return;
	}
	let p = vec2i( id.xy ) * 2;
	let sum = textureLoad( source, p, 0 ) + textureLoad( source, p + vec2i( 1, 0 ), 0 )
		+ textureLoad( source, p + vec2i( 0, 1 ), 0 ) + textureLoad( source, p + vec2i( 1, 1 ), 0 );
	textureStore( layer_out, vec2i( id.xy ), sum * 0.25 );
}

// ORM mip level, with roughness widened by the bumpiness lost in the normal map at this level
// (Toksvig): a short averaged normal means the surface underneath points many ways, which
// from a distance looks rougher. input_tex = the normal map's mip level of the same size.
@compute @workgroup_size( 8, 8 )
fn cs_downsample_orm( @builtin( global_invocation_id ) id : vec3u ) {
	let r = u32( layer.resolution );
	if ( id.x >= r || id.y >= r ) {
		return;
	}
	let p = vec2i( id.xy ) * 2;
	let average = ( textureLoad( source, p, 0 ) + textureLoad( source, p + vec2i( 1, 0 ), 0 )
		+ textureLoad( source, p + vec2i( 0, 1 ), 0 ) + textureLoad( source, p + vec2i( 1, 1 ), 0 ) ) * 0.25;
	let normal = textureLoad( input_tex, vec2i( id.xy ), 0 ).xyz * 2.0 - 1.0;
	let normal_length = clamp( length( normal ), 1e-3, 1.0 );
	let variance = ( 1.0 - normal_length ) / normal_length;
	let alpha = average.a * average.a;   // GGX alpha from the plain (unwidened) roughness
	let widened = pow( saturate( alpha * alpha + variance ), 0.25 );
	textureStore( layer_out, vec2i( id.xy ), vec4f( average.r, widened, average.b, average.a ) );
}
