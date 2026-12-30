// ---------------------------------------------------------------------------
// Shared 3D noise library: Perlin, Worley and fractal sums in 3D.
// Used by the rock SDF (displacement, pitting, strata) and later by plants.
//
// Conventions:
//	- p is in noise cells (one cell = one lattice cube). No tiling in 3D.
//	- seed selects an independent noise pattern.
//	- Perlin returns roughly [ -1, 1 ]. Worley returns distances.
//
// Requires: lib/common.wgsl
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

// Three random values in [ 0, 1 ] for a 3D lattice cell.
// The seed is folded into the z component so different seeds give different patterns.
fn cell_random3( cell : vec3i, seed : u32 ) -> vec3f {
	let c = bitcast<vec3u>( cell );
	return hash_to_unit( pcg3d( vec3u( c.x, c.y, c.z ^ ( seed * 747796405u ) ) ) );
}

// Random unit gradient for a 3D lattice cell.
fn cell_gradient3( cell : vec3i, seed : u32 ) -> vec3f {
	let r = cell_random3( cell, seed );
	// uniform direction on the sphere from two random numbers
	let z = r.x * 2.0 - 1.0;
	let angle = r.y * 2.0 * PI;
	let ring = sqrt( max( 1.0 - z * z, 0.0 ) );
	return vec3f( ring * cos( angle ), ring * sin( angle ), z );
}

// Perlin (gradient) noise in 3D. Returns about [ -1, 1 ].
fn noise_perlin3( p : vec3f, seed : u32 ) -> f32 {
	let cell = vec3i( floor( p ) );
	let f = fract( p );
	let u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
	// dot each corner gradient with the offset from that corner
	let n000 = dot( cell_gradient3( cell + vec3i( 0, 0, 0 ), seed ), f - vec3f( 0.0, 0.0, 0.0 ) );
	let n100 = dot( cell_gradient3( cell + vec3i( 1, 0, 0 ), seed ), f - vec3f( 1.0, 0.0, 0.0 ) );
	let n010 = dot( cell_gradient3( cell + vec3i( 0, 1, 0 ), seed ), f - vec3f( 0.0, 1.0, 0.0 ) );
	let n110 = dot( cell_gradient3( cell + vec3i( 1, 1, 0 ), seed ), f - vec3f( 1.0, 1.0, 0.0 ) );
	let n001 = dot( cell_gradient3( cell + vec3i( 0, 0, 1 ), seed ), f - vec3f( 0.0, 0.0, 1.0 ) );
	let n101 = dot( cell_gradient3( cell + vec3i( 1, 0, 1 ), seed ), f - vec3f( 1.0, 0.0, 1.0 ) );
	let n011 = dot( cell_gradient3( cell + vec3i( 0, 1, 1 ), seed ), f - vec3f( 0.0, 1.0, 1.0 ) );
	let n111 = dot( cell_gradient3( cell + vec3i( 1, 1, 1 ), seed ), f - vec3f( 1.0, 1.0, 1.0 ) );
	// trilinear blend with the fade curve
	let x00 = mix( n000, n100, u.x );
	let x10 = mix( n010, n110, u.x );
	let x01 = mix( n001, n101, u.x );
	let x11 = mix( n011, n111, u.x );
	let y0 = mix( x00, x10, u.y );
	let y1 = mix( x01, x11, u.y );
	// unit gradients in 3D give about +-0.87, scale up to about +-1
	return mix( y0, y1, u.z ) * 1.15;
}

// Worley (cellular) noise in 3D.
// Returns ( nearest distance, second nearest distance, cell id random, unused ).
fn noise_worley3( p : vec3f, seed : u32, jitter : f32 ) -> vec4f {
	let cell = vec3i( floor( p ) );
	let f = fract( p );
	var d1 = 10.0;
	var d2 = 10.0;
	var id = 0.0;
	for ( var z = -1; z <= 1; z++ ) {
		for ( var y = -1; y <= 1; y++ ) {
			for ( var x = -1; x <= 1; x++ ) {
				let offset = vec3i( x, y, z );
				let r = cell_random3( cell + offset, seed );
				let point = vec3f( offset ) + 0.5 + ( r - 0.5 ) * jitter;
				let d = length( point - f );
				if ( d < d1 ) {
					d2 = d1;
					d1 = d;
					id = cell_random3( cell + offset, seed + 1u ).x;
				} else if ( d < d2 ) {
					d2 = d;
				}
			}
		}
	}
	return vec4f( d1, d2, id, 0.0 );
}

// Fractal sum of 3D Perlin noise. ridged = 1 folds each octave into ridges.
// Returns about [ -1, 1 ] for fbm and [ 0, 1 ] for ridged.
fn noise_fractal3( p : vec3f, seed : u32, octaves : i32, lacunarity : f32, gain : f32, ridged : u32 ) -> f32 {
	var sum = 0.0;
	var amplitude = 1.0;
	var total = 0.0;
	var q = p;
	for ( var i = 0; i < octaves; i++ ) {
		var n = noise_perlin3( q, seed + u32( i ) );
		if ( ridged == 1u ) {
			n = 1.0 - abs( n );
			n = n * n;
		}
		sum += n * amplitude;
		total += amplitude;
		amplitude *= gain;
		q *= lacunarity;
	}
	return sum / max( total, 1e-5 );
}
