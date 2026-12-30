// ---------------------------------------------------------------------------
// Shared 2D noise library: primitives, fractal modes and domain warping.
// Used by terrain, materials, rocks, plants and the noise viewer.
//
// Conventions:
//	- p is in noise cells (one cell = one lattice square).
//	- period is the tiling period in cells; pass vec2f( 0.0 ) for no tiling.
//	  Use whole numbers for the period, otherwise the result will not tile.
//	- seed selects an independent noise pattern.
//	- Signed noises return roughly [ -1, 1 ]. Worley returns distances.
//	- Simplex does not tile (its triangular grid does not fit a square period).
//
// Requires: lib/common.wgsl
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

// Noise type ids (shared with the JS side, keep in sync with NOISE_TYPES in the viewer).
const NOISE_VALUE : u32 = 0u;
const NOISE_PERLIN : u32 = 1u;
const NOISE_SIMPLEX : u32 = 2u;
const NOISE_WORLEY : u32 = 3u;

// Fractal type ids.
const FRACTAL_FBM : u32 = 0u;
const FRACTAL_RIDGED : u32 = 1u;
const FRACTAL_BILLOW : u32 = 2u;
const FRACTAL_HYBRID : u32 = 3u;

// Wraps a lattice cell into the tiling period (no change when period is zero).
fn wrap_cell( cell : vec2i, period : vec2f ) -> vec2i {
	if ( period.x <= 0.0 || period.y <= 0.0 ) {
		return cell;
	}
	let p = vec2i( period );
	return ( ( cell % p ) + p ) % p;
}

// Three random values in [ 0, 1 ] for a lattice cell.
fn cell_random( cell : vec2i, seed : u32 ) -> vec3f {
	return hash_to_unit( pcg3d( vec3u( bitcast<vec2u>( cell ), seed ) ) );
}

// Quintic fade curve, gives smooth (C2) interpolation between lattice points.
fn fade( t : vec2f ) -> vec2f {
	return t * t * t * ( t * ( t * 6.0 - 15.0 ) + 10.0 );
}

// Value noise: random values on the lattice, smoothly interpolated. Returns [ -1, 1 ].
fn noise_value( p : vec2f, period : vec2f, seed : u32 ) -> f32 {
	let cell = vec2i( floor( p ) );
	let u = fade( fract( p ) );
	let a = cell_random( wrap_cell( cell, period ), seed ).x;
	let b = cell_random( wrap_cell( cell + vec2i( 1, 0 ), period ), seed ).x;
	let c = cell_random( wrap_cell( cell + vec2i( 0, 1 ), period ), seed ).x;
	let d = cell_random( wrap_cell( cell + vec2i( 1, 1 ), period ), seed ).x;
	return mix( mix( a, b, u.x ), mix( c, d, u.x ), u.y ) * 2.0 - 1.0;
}

// Perlin (gradient) noise: random unit gradients on the lattice. Returns about [ -1, 1 ].
fn noise_perlin( p : vec2f, period : vec2f, seed : u32 ) -> f32 {
	let cell = vec2i( floor( p ) );
	let f = fract( p );
	let u = fade( f );
	// one random gradient direction per corner, dotted with the offset from that corner
	let angle_a = cell_random( wrap_cell( cell, period ), seed ).x * 2.0 * PI;
	let angle_b = cell_random( wrap_cell( cell + vec2i( 1, 0 ), period ), seed ).x * 2.0 * PI;
	let angle_c = cell_random( wrap_cell( cell + vec2i( 0, 1 ), period ), seed ).x * 2.0 * PI;
	let angle_d = cell_random( wrap_cell( cell + vec2i( 1, 1 ), period ), seed ).x * 2.0 * PI;
	let a = dot( vec2f( cos( angle_a ), sin( angle_a ) ), f );
	let b = dot( vec2f( cos( angle_b ), sin( angle_b ) ), f - vec2f( 1.0, 0.0 ) );
	let c = dot( vec2f( cos( angle_c ), sin( angle_c ) ), f - vec2f( 0.0, 1.0 ) );
	let d = dot( vec2f( cos( angle_d ), sin( angle_d ) ), f - vec2f( 1.0, 1.0 ) );
	// unit gradients give a range of about +-0.71, scale up to about +-1
	return mix( mix( a, b, u.x ), mix( c, d, u.x ), u.y ) * 1.4142;
}

// Simplex noise (2D): gradient noise on a triangular grid, fewer axis-aligned artifacts.
// Does not tile. Returns about [ -1, 1 ].
fn noise_simplex( p : vec2f, seed : u32 ) -> f32 {
	let skew = 0.36602540378;     // ( sqrt( 3 ) - 1 ) / 2
	let unskew = 0.21132486540;   // ( 3 - sqrt( 3 ) ) / 6
	// find the triangle containing p
	let base = floor( p + ( p.x + p.y ) * skew );
	let x0 = p - ( base - ( base.x + base.y ) * unskew );
	var step1 = vec2f( 0.0, 1.0 );
	if ( x0.x > x0.y ) {
		step1 = vec2f( 1.0, 0.0 );
	}
	let x1 = x0 - step1 + unskew;
	let x2 = x0 - 1.0 + 2.0 * unskew;
	// sum the contribution of the three corners
	let corners = array<vec2f, 3>( vec2f( 0.0 ), step1, vec2f( 1.0 ) );
	let offsets = array<vec2f, 3>( x0, x1, x2 );
	var total = 0.0;
	for ( var i = 0; i < 3; i++ ) {
		let offset = offsets[ i ];
		let falloff = 0.5 - dot( offset, offset );
		if ( falloff > 0.0 ) {
			let angle = cell_random( vec2i( base + corners[ i ] ), seed ).x * 2.0 * PI;
			let gradient = vec2f( cos( angle ), sin( angle ) );
			total += falloff * falloff * falloff * falloff * dot( gradient, offset );
		}
	}
	// scale so the result is about +-1 for unit-length gradients
	return total * 99.2;
}

// Worley / Voronoi (cellular) noise. One feature point per cell, moved by jitter (0 = grid, 1 = full random).
// Returns x = F1 (distance to nearest point), y = F2 (second nearest), z = random id of the nearest cell (0..1).
fn noise_worley( p : vec2f, period : vec2f, seed : u32, jitter : f32 ) -> vec4f {
	let cell = vec2i( floor( p ) );
	let f = fract( p );
	var f1 = 8.0;
	var f2 = 8.0;
	var cell_id = 0.0;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let neighbour = vec2i( x, y );
			let rnd = cell_random( wrap_cell( cell + neighbour, period ), seed );
			let point = vec2f( neighbour ) + 0.5 + ( rnd.xy - 0.5 ) * jitter;
			let distance = length( point - f );
			if ( distance < f1 ) {
				f2 = f1;
				f1 = distance;
				cell_id = rnd.z;
			} else if ( distance < f2 ) {
				f2 = distance;
			}
		}
	}
	return vec4f( f1, f2, cell_id, 0.0 );
}

// Gabor noise (sparse convolution): random oriented wave-packets scattered in each cell.
// frequency = waves per cell, orientation = angle in radians,
// anisotropy = 1 for all packets aligned to orientation, 0 for random directions.
// Returns about [ -1, 1 ].
fn noise_gabor( p : vec2f, period : vec2f, seed : u32, frequency : f32, orientation : f32, anisotropy : f32 ) -> f32 {
	let impulses_per_cell = 8u;
	let cell = vec2i( floor( p ) );
	let f = fract( p );
	var total = 0.0;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let neighbour = vec2i( x, y );
			let wrapped = bitcast<vec2u>( wrap_cell( cell + neighbour, period ) );
			for ( var k = 0u; k < impulses_per_cell; k++ ) {
				// position, weight and direction of this wave-packet
				let rnd_a = hash_to_unit( pcg3d( vec3u( wrapped, seed * 16u + k ) ) );
				let rnd_b = hash_to_unit( pcg3d( vec3u( wrapped.yx, seed * 16u + k + 977u ) ) );
				let offset = f - ( vec2f( neighbour ) + rnd_a.xy );
				let distance_sq = dot( offset, offset );
				if ( distance_sq < 1.0 ) {
					let weight = rnd_a.z * 2.0 - 1.0;
					let angle = mix( rnd_b.x * 2.0 * PI, orientation, anisotropy );
					let direction = vec2f( cos( angle ), sin( angle ) );
					// gaussian envelope reaches about zero at the edge of the 1-cell radius
					let envelope = exp( -7.85 * distance_sq );
					total += weight * envelope * cos( 2.0 * PI * frequency * dot( direction, offset ) );
				}
			}
		}
	}
	// empirical scale for 8 impulses per cell
	return total * 0.55;
}

// One octave of a chosen base noise, as a signed value of about [ -1, 1 ].
fn noise_base( p : vec2f, period : vec2f, seed : u32, base_type : u32 ) -> f32 {
	switch base_type {
		case NOISE_VALUE: {
			return noise_value( p, period, seed );
		}
		case NOISE_PERLIN: {
			return noise_perlin( p, period, seed );
		}
		case NOISE_SIMPLEX: {
			return noise_simplex( p, seed );
		}
		default: {
			// Worley F1, flipped so cell centres are bright, mapped to about [ -1, 1 ]
			let worley = noise_worley( p, period, seed, 1.0 );
			return 1.0 - worley.x * 2.0;
		}
	}
}

// Fractal noise: sums octaves of a base noise.
//	fractal_type: FRACTAL_FBM, FRACTAL_RIDGED, FRACTAL_BILLOW or FRACTAL_HYBRID
//	octaves: number of layers; lacunarity: frequency step per octave; gain: amplitude step per octave
// Tiles only when lacunarity is a whole number (each octave's period is period * frequency).
// Returns about [ -1, 1 ].
fn noise_fractal( p : vec2f, period : vec2f, seed : u32, base_type : u32, fractal_type : u32, octaves : i32, lacunarity : f32, gain : f32 ) -> f32 {
	var total = 0.0;
	var amplitude = 1.0;
	var amplitude_sum = 0.0;
	var frequency = 1.0;
	var weight = 1.0;
	for ( var i = 0; i < octaves; i++ ) {
		let n = noise_base( p * frequency, period * frequency, seed + u32( i ) * 1013u, base_type );
		if ( fractal_type == FRACTAL_RIDGED ) {
			// sharp ridges where the noise crosses zero; each octave is weighted by the previous one,
			// so detail gathers along the ridges (Musgrave)
			var ridge = 1.0 - abs( n );
			ridge = ridge * ridge * weight;
			weight = saturate( ridge * 2.0 );
			total += ridge * amplitude;
		} else if ( fractal_type == FRACTAL_BILLOW ) {
			// rounded puffs: absolute value folds the noise
			total += ( abs( n ) * 2.0 - 1.0 ) * amplitude;
		} else if ( fractal_type == FRACTAL_HYBRID ) {
			// hybrid multifractal: smooth low areas, rough high areas (good for terrain)
			let signal = ( n + 0.7 ) * amplitude;
			if ( i == 0 ) {
				total = signal;
				weight = signal;
			} else {
				weight = min( weight, 1.0 );
				total += weight * signal;
				weight *= signal;
			}
		} else {
			// fBm: plain sum of octaves
			total += n * amplitude;
		}
		amplitude_sum += amplitude;
		amplitude *= gain;
		frequency *= lacunarity;
	}
	// bring every mode back to about [ -1, 1 ]
	if ( fractal_type == FRACTAL_RIDGED ) {
		return total / amplitude_sum * 2.0 - 1.0;
	}
	if ( fractal_type == FRACTAL_HYBRID ) {
		return total / amplitude_sum * 2.1 - 1.05;
	}
	return total / amplitude_sum;
}

// Domain warp: offsets p by a 2D fBm field, so later noise lookups at the result look folded and organic.
// strength is in cells. The result keeps tiling, because the warp field itself tiles.
fn noise_domain_warp( p : vec2f, period : vec2f, seed : u32, base_type : u32, strength : f32, octaves : i32, lacunarity : f32, gain : f32 ) -> vec2f {
	let warp_x = noise_fractal( p, period, seed + 101u, base_type, FRACTAL_FBM, octaves, lacunarity, gain );
	let warp_y = noise_fractal( p, period, seed + 202u, base_type, FRACTAL_FBM, octaves, lacunarity, gain );
	return p + vec2f( warp_x, warp_y ) * strength;
}
