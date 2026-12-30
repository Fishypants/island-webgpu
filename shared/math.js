// ---------------------------------------------------------------------------
// Small vector and matrix maths for the JS side.
// Vectors are plain arrays [ x, y, z ]. Matrices are Float32Array( 16 ) in
// column-major order, which is what WGSL expects for mat4x4f.
// World space is right-handed, y up, metres. Cameras look down -z.
// ---------------------------------------------------------------------------

export function vec3Dot( a, b ) {
	return a[ 0 ] * b[ 0 ] + a[ 1 ] * b[ 1 ] + a[ 2 ] * b[ 2 ];
}

export function vec3Cross( a, b ) {
	return [
		a[ 1 ] * b[ 2 ] - a[ 2 ] * b[ 1 ],
		a[ 2 ] * b[ 0 ] - a[ 0 ] * b[ 2 ],
		a[ 0 ] * b[ 1 ] - a[ 1 ] * b[ 0 ],
	];
}

export function vec3Normalize( a ) {
	const length = Math.hypot( a[ 0 ], a[ 1 ], a[ 2 ] ) || 1;
	return [ a[ 0 ] / length, a[ 1 ] / length, a[ 2 ] / length ];
}

// result = a * b (applies b first, then a)
export function mat4Multiply( a, b ) {
	const out = new Float32Array( 16 );
	for ( let column = 0; column < 4; column++ ) {
		for ( let row = 0; row < 4; row++ ) {
			let sum = 0;
			for ( let k = 0; k < 4; k++ ) {
				sum += a[ k * 4 + row ] * b[ column * 4 + k ];
			}
			out[ column * 4 + row ] = sum;
		}
	}
	return out;
}

// General 4x4 inverse (cofactor expansion). Returns the identity if the matrix cannot be inverted.
export function mat4Invert( m ) {
	const a00 = m[ 0 ], a01 = m[ 1 ], a02 = m[ 2 ], a03 = m[ 3 ];
	const a10 = m[ 4 ], a11 = m[ 5 ], a12 = m[ 6 ], a13 = m[ 7 ];
	const a20 = m[ 8 ], a21 = m[ 9 ], a22 = m[ 10 ], a23 = m[ 11 ];
	const a30 = m[ 12 ], a31 = m[ 13 ], a32 = m[ 14 ], a33 = m[ 15 ];
	const b00 = a00 * a11 - a01 * a10;
	const b01 = a00 * a12 - a02 * a10;
	const b02 = a00 * a13 - a03 * a10;
	const b03 = a01 * a12 - a02 * a11;
	const b04 = a01 * a13 - a03 * a11;
	const b05 = a02 * a13 - a03 * a12;
	const b06 = a20 * a31 - a21 * a30;
	const b07 = a20 * a32 - a22 * a30;
	const b08 = a20 * a33 - a23 * a30;
	const b09 = a21 * a32 - a22 * a31;
	const b10 = a21 * a33 - a23 * a31;
	const b11 = a22 * a33 - a23 * a32;
	const determinant = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
	const out = new Float32Array( 16 );
	if ( Math.abs( determinant ) < 1e-20 ) {
		out[ 0 ] = 1; out[ 5 ] = 1; out[ 10 ] = 1; out[ 15 ] = 1;
		return out;
	}
	const inv = 1 / determinant;
	out[ 0 ] = ( a11 * b11 - a12 * b10 + a13 * b09 ) * inv;
	out[ 1 ] = ( a02 * b10 - a01 * b11 - a03 * b09 ) * inv;
	out[ 2 ] = ( a31 * b05 - a32 * b04 + a33 * b03 ) * inv;
	out[ 3 ] = ( a22 * b04 - a21 * b05 - a23 * b03 ) * inv;
	out[ 4 ] = ( a12 * b08 - a10 * b11 - a13 * b07 ) * inv;
	out[ 5 ] = ( a00 * b11 - a02 * b08 + a03 * b07 ) * inv;
	out[ 6 ] = ( a32 * b02 - a30 * b05 - a33 * b01 ) * inv;
	out[ 7 ] = ( a20 * b05 - a22 * b02 + a23 * b01 ) * inv;
	out[ 8 ] = ( a10 * b10 - a11 * b08 + a13 * b06 ) * inv;
	out[ 9 ] = ( a01 * b08 - a00 * b10 - a03 * b06 ) * inv;
	out[ 10 ] = ( a30 * b04 - a31 * b02 + a33 * b00 ) * inv;
	out[ 11 ] = ( a21 * b02 - a20 * b04 - a23 * b00 ) * inv;
	out[ 12 ] = ( a11 * b07 - a10 * b09 - a12 * b06 ) * inv;
	out[ 13 ] = ( a00 * b09 - a01 * b07 + a02 * b06 ) * inv;
	out[ 14 ] = ( a31 * b01 - a30 * b03 - a32 * b00 ) * inv;
	out[ 15 ] = ( a20 * b03 - a21 * b01 + a22 * b00 ) * inv;
	return out;
}

// Perspective projection with reversed-Z and an infinite far plane.
// Depth is 1 at the near plane and goes toward 0 at infinity, which keeps depth
// precision high at long distances (important for horizon-scale views).
export function mat4PerspectiveReversedInfinite( fov_y_radians, aspect, near ) {
	const f = 1 / Math.tan( fov_y_radians / 2 );
	const out = new Float32Array( 16 );
	out[ 0 ] = f / aspect;
	out[ 5 ] = f;
	out[ 11 ] = -1;
	out[ 14 ] = near;
	return out;
}

// Camera-relative view matrix: rotation only (the camera sits at the origin).
// forward, right and up must be unit length and perpendicular.
export function mat4ViewRotation( forward, right, up ) {
	const out = new Float32Array( 16 );
	out[ 0 ] = right[ 0 ]; out[ 4 ] = right[ 1 ]; out[ 8 ] = right[ 2 ];
	out[ 1 ] = up[ 0 ]; out[ 5 ] = up[ 1 ]; out[ 9 ] = up[ 2 ];
	out[ 2 ] = -forward[ 0 ]; out[ 6 ] = -forward[ 1 ]; out[ 10 ] = -forward[ 2 ];
	out[ 15 ] = 1;
	return out;
}
