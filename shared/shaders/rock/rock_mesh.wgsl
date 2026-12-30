// ---------------------------------------------------------------------------
// Rock mesh building: evaluates a rock's signed distance field (SDF) on a grid and
// turns it into a triangle mesh with surface nets, all on the GPU.
//
// The rock is a list of instructions (packed by shared/generators/rock_layers.js):
// shapes combine with the rock so far, details reshape it, PUSH / POP build a group
// into its own slot of a small stack and then combine it back.
//
// Passes (one dispatch each, in this order):
//	cs_sdf       one thread per grid point: the SDF value (points on the volume's border are
//	             forced outside, so the mesh is always closed)
//	cs_vertices  one thread per cell: if the surface passes through the cell, one vertex at the
//	             average of the edge crossings, with a normal from the SDF gradient and an
//	             ambient occlusion value from the SDF along the normal
//	cs_quads     one thread per cell: for each of the cell's three edges that leave its lowest
//	             corner (+x, +y, +z) and cross the surface, a quad (two triangles) joining the
//	             vertices of the four cells around that edge
//	cs_finalize  one thread: clamps the counts to what fits, so the indirect draw is safe
// For a Smooth layer, rock_mesh.js first runs cs_sdf for the layers below it, then cs_blur_x / y / z
// (a 3D Gaussian blur of that volume, one axis per pass, ending in smooth_volume); the full build
// then reads smooth_volume where the Smooth layer is.
// The counters buffer doubles as the indirect draw arguments:
//	[ 0 ] index count (= vertex count of the draw), [ 1 ] instance count = 1, [ 2 ], [ 3 ] = 0,
//	[ 4 ] number of vertices made, [ 5 ] / [ 6 ] lowest / highest vertex y and [ 7 ] largest vertex
//	distance from the origin (the mesh bounds, as order-preserving u32s, see float_to_ordered).
//
// Requires: lib/noise3d.wgsl
// ---------------------------------------------------------------------------

// #include lib/noise3d.wgsl

const PUSH_ID : u32 = 30u;
const POP_ID : u32 = 31u;
const MAX_DEPTH : u32 = 6u;
const EMPTY : f32 = 1e5;
const NO_VERTEX : u32 = 0xffffffffu;

struct RockInfo {
	grid : u32,           // cells across the volume (points = grid + 1)
	count : u32,          // number of instructions
	max_vertices : u32,
	max_indices : u32,
	extent : f32,         // half size of the volume in metres
	cell_size : f32,      // 2 * extent / grid
	facet_count : u32,    // triangles in facet_triangles (for a Facet layer)
	smooth_ready : u32,   // 1 = smooth_volume holds the blurred rock (for a Smooth layer)
	blur_cells : f32,     // Gaussian blur radius in cells (for the blur passes)
	pad0 : f32,
	pad1 : f32,
	pad2 : f32,
}

struct RockInstruction {
	head : vec4u,         // type id, op id, seed, unused
	position : vec4f,     // xyz, w = blend radius
	rot0 : vec4f,         // inverse rotation rows
	rot1 : vec4f,
	rot2 : vec4f,
	pad : vec4f,
}

struct RockVertex {
	position_ao : vec4f,  // position in metres (rock space), w = ambient occlusion
	normal : vec4f,
}

@group( 0 ) @binding( 0 ) var<uniform> info : RockInfo;
@group( 0 ) @binding( 1 ) var<storage, read> instructions : array<RockInstruction>;
@group( 0 ) @binding( 2 ) var<storage, read> params : array<vec4f>;   // two vec4s per instruction
@group( 0 ) @binding( 3 ) var<storage, read_write> sdf : array<f32>;
@group( 0 ) @binding( 4 ) var<storage, read_write> cell_vertex : array<u32>;
@group( 0 ) @binding( 5 ) var<storage, read_write> vertices : array<RockVertex>;
@group( 0 ) @binding( 6 ) var<storage, read_write> indices : array<u32>;
@group( 0 ) @binding( 7 ) var<storage, read_write> counters : array<atomic<u32>, 8>;
@group( 0 ) @binding( 8 ) var<storage, read> facet_triangles : array<vec4f>;   // three corners per triangle
@group( 0 ) @binding( 9 ) var<storage, read_write> smooth_volume : array<f32>;  // blurred rock, one value per grid point

// ---- distance helpers ----

// Polynomial smooth minimum: like min, but rounds the join over radius k.
fn smin( a : f32, b : f32, k : f32 ) -> f32 {
	if ( k <= 0.0 ) {
		return min( a, b );
	}
	let h = max( k - abs( a - b ), 0.0 ) / k;
	return min( a, b ) - h * h * k * 0.25;
}

fn smax( a : f32, b : f32, k : f32 ) -> f32 {
	return -smin( -a, -b, k );
}

// Combines distance b into the rock so far (a) with op: 0 union, 1 smooth union,
// 2 subtract, 3 smooth subtract, 4 intersect.
fn combine( a : f32, b : f32, op : u32, k : f32 ) -> f32 {
	switch op {
		case 0u: { return min( a, b ); }
		case 1u: { return smin( a, b, k ); }
		case 2u: { return max( a, -b ); }
		case 3u: { return smax( a, -b, k ); }
		default: { return max( a, b ); }
	}
}

// ---- shapes (q is in the layer's own space) ----

fn sd_ellipsoid( q : vec3f, r : vec3f ) -> f32 {
	// good approximation (exact on the axes), see Inigo Quilez's distance functions
	let k0 = length( q / r );
	let k1 = length( q / ( r * r ) );
	return k0 * ( k0 - 1.0 ) / max( k1, 1e-6 );
}

fn sd_round_box( q : vec3f, half_size : vec3f, corner : f32 ) -> f32 {
	let r = min( corner, min( half_size.x, min( half_size.y, half_size.z ) ) );
	let d = abs( q ) - ( half_size - r );
	return length( max( d, vec3f( 0.0 ) ) ) + min( max( d.x, max( d.y, d.z ) ), 0.0 ) - r;
}

fn sd_capsule( q : vec3f, radius : f32, half_length : f32 ) -> f32 {
	var p = q;
	p.y -= clamp( p.y, -half_length, half_length );
	return length( p ) - radius;
}

fn sd_cylinder( q : vec3f, radius : f32, half_height : f32, corner : f32 ) -> f32 {
	let r = min( corner, min( radius, half_height ) );
	let d = vec2f( length( q.xz ) - radius + r, abs( q.y ) - half_height + r );
	return min( max( d.x, d.y ), 0.0 ) + length( max( d, vec2f( 0.0 ) ) ) - r;
}

fn sd_torus( q : vec3f, major : f32, minor : f32 ) -> f32 {
	return length( vec2f( length( q.xz ) - major, q.y ) ) - minor;
}

// ---- the faceted mesh of a Facet layer ----

// Distance from p to triangle a b c (unsigned), see Inigo Quilez's distance functions.
fn triangle_distance( p : vec3f, a : vec3f, b : vec3f, c : vec3f ) -> f32 {
	let ba = b - a;
	let pa = p - a;
	let cb = c - b;
	let pb = p - b;
	let ac = a - c;
	let pc = p - c;
	let n = cross( ba, ac );
	let outside_edges = sign( dot( cross( ba, n ), pa ) ) + sign( dot( cross( cb, n ), pb ) ) + sign( dot( cross( ac, n ), pc ) ) < 2.0;
	if ( outside_edges ) {
		let d_ab = ba * clamp( dot( ba, pa ) / dot( ba, ba ), 0.0, 1.0 ) - pa;
		let d_bc = cb * clamp( dot( cb, pb ) / dot( cb, cb ), 0.0, 1.0 ) - pb;
		let d_ca = ac * clamp( dot( ac, pc ) / dot( ac, ac ), 0.0, 1.0 ) - pc;
		return sqrt( min( min( dot( d_ab, d_ab ), dot( d_bc, d_bc ) ), dot( d_ca, d_ca ) ) );
	}
	return sqrt( dot( n, pa ) * dot( n, pa ) / dot( n, n ) );
}

// Solid angle triangle a b c covers seen from p (signed by winding; Van Oosterom and Strackee).
fn triangle_solid_angle( p : vec3f, a : vec3f, b : vec3f, c : vec3f ) -> f32 {
	let ra = a - p;
	let rb = b - p;
	let rc = c - p;
	let la = length( ra );
	let lb = length( rb );
	let lc = length( rc );
	let numerator = dot( ra, cross( rb, rc ) );
	let denominator = la * lb * lc + dot( ra, rb ) * lc + dot( ra, rc ) * lb + dot( rb, rc ) * la;
	return 2.0 * atan2( numerator, denominator );
}

// Signed distance to the faceted mesh: the distance to the nearest triangle, negative inside.
// Inside means the triangles wrap around p (winding number about 1), which works whichever way
// the triangles face and does not mind small gaps.
fn facet_sdf( p : vec3f ) -> f32 {
	var nearest = 1e9;
	var solid_angle = 0.0;
	for ( var t = 0u; t < info.facet_count; t++ ) {
		let a = facet_triangles[ t * 3u ].xyz;
		let b = facet_triangles[ t * 3u + 1u ].xyz;
		let c = facet_triangles[ t * 3u + 2u ].xyz;
		nearest = min( nearest, triangle_distance( p, a, b, c ) );
		solid_angle += triangle_solid_angle( p, a, b, c );
	}
	let winding = abs( solid_angle ) / ( 4.0 * PI );
	return select( nearest, -nearest, winding > 0.5 );
}

// ---- the blurred volume of a Smooth layer ----

// The blurred rock at p, trilinear between grid points (clamped to the volume).
fn smooth_sdf( p : vec3f ) -> f32 {
	let n = info.grid + 1u;
	let g = clamp( ( p + info.extent ) / info.cell_size, vec3f( 0.0 ), vec3f( f32( info.grid ) - 0.001 ) );
	let c = vec3u( floor( g ) );
	let f = g - floor( g );
	var corners : array<f32, 8>;
	for ( var k = 0u; k < 8u; k++ ) {
		let q = c + vec3u( k & 1u, ( k >> 1u ) & 1u, ( k >> 2u ) & 1u );
		corners[ k ] = smooth_volume[ ( q.z * n + q.y ) * n + q.x ];
	}
	let x00 = mix( corners[ 0 ], corners[ 1 ], f.x );
	let x10 = mix( corners[ 2 ], corners[ 3 ], f.x );
	let x01 = mix( corners[ 4 ], corners[ 5 ], f.x );
	let x11 = mix( corners[ 6 ], corners[ 7 ], f.x );
	return mix( mix( x00, x10, f.y ), mix( x01, x11, f.y ), f.z );
}

// ---- the whole rock ----

// The rock's signed distance at p (metres, rock space): negative inside.
fn rock_sdf( p : vec3f ) -> f32 {
	var stack : array<f32, MAX_DEPTH>;
	var depth = 0u;
	stack[ 0 ] = EMPTY;
	for ( var i = 0u; i < info.count; i++ ) {
		let ins = instructions[ i ];
		let type_id = ins.head.x;
		let op = ins.head.y;
		let seed = ins.head.z;
		let k = ins.position.w;
		// a group starts its own empty rock one level up
		if ( type_id == PUSH_ID ) {
			depth = min( depth + 1u, MAX_DEPTH - 1u );
			stack[ depth ] = EMPTY;
			continue;
		}
		// and at its end combines into the level below with the group's op
		if ( type_id == POP_ID ) {
			if ( depth > 0u ) {
				let group = stack[ depth ];
				depth -= 1u;
				stack[ depth ] = combine( stack[ depth ], group, op, k );
			}
			continue;
		}
		// the point in the layer's space: moved, then rotated
		let local = p - ins.position.xyz;
		let q = vec3f( dot( ins.rot0.xyz, local ), dot( ins.rot1.xyz, local ), dot( ins.rot2.xyz, local ) );
		let a = params[ i * 2u ];
		let b = params[ i * 2u + 1u ];
		var d = stack[ depth ];
		switch type_id {
			// ---- shapes: combine with the rock so far ----
			case 0u: { d = combine( d, sd_ellipsoid( q, max( a.xyz, vec3f( 0.01 ) ) ), op, k ); }
			case 1u: { d = combine( d, sd_round_box( q, a.xyz, a.w ), op, k ); }
			case 2u: { d = combine( d, sd_capsule( q, a.x, a.y ), op, k ); }
			case 3u: { d = combine( d, sd_cylinder( q, a.x, a.y, a.z ), op, k ); }
			case 4u: { d = combine( d, sd_torus( q, a.x, a.y ), op, k ); }
			// ---- details: reshape the rock so far ----
			case 10u: {
				// noise displacement: amount, size, octaves, type, lacunarity, gain
				let n = noise_fractal3( q / max( a.y, 0.01 ), seed, i32( a.z ), b.x, b.y, u32( a.w ) );
				d += n * a.x;
			}
			case 11u: {
				// fracture planes: count, distance, variation, smoothing, keep top / bottom
				let plane_count = u32( a.x );
				for ( var j = 0u; j < plane_count; j++ ) {
					let r = cell_random3( vec3i( i32( j ), 17, 3 ), seed );
					let z = r.x * 2.0 - 1.0;
					let angle = r.y * 2.0 * PI;
					let ring = sqrt( max( 1.0 - z * z, 0.0 ) );
					var n = vec3f( ring * cos( angle ), z, ring * sin( angle ) );
					// lean the planes toward vertical so the top and bottom stay whole
					n.y *= 1.0 - b.x;
					n = normalize( n );
					let offset = a.y - r.z * a.z;
					d = smax( d, dot( q, n ) - offset, a.w );
				}
			}
			case 12u: {
				// strata: spacing, depth, sharpness, wobble (grooves along local y)
				let spacing = max( a.x, 0.01 );
				let y = q.y + noise_perlin3( q / ( spacing * 4.0 ), seed ) * a.w * spacing;
				let t = fract( y / spacing );
				let edge = min( t, 1.0 - t );
				let width = mix( 0.5, 0.05, a.z );
				d += a.y * ( 1.0 - smoothstep( 0.0, width, edge ) );
			}
			case 13u: {
				// pitting: pit size, depth, coverage
				let w = noise_worley3( q / max( a.x, 0.005 ), seed, 1.0 );
				let pit = 1.0 - smoothstep( 0.0, 0.5, w.x );
				let keep = select( 0.0, 1.0, w.z < a.z );
				d += a.y * pit * pit * keep;
			}
			case 14u: {
				// grow / shrink
				d -= a.x;
			}
			case 16u: {
				// facet: blend toward the low-poly mesh of everything below (built first, see rock_mesh.js);
				// a: triangles (used on the CPU), blend
				if ( info.facet_count > 0u ) {
					d = mix( d, facet_sdf( p ), a.y );
				}
			}
			case 17u: {
				// smooth: blend toward the blurred version of everything below (blurred first, see
				// rock_mesh.js); a: radius (used for the blur), strength
				if ( info.smooth_ready == 1u ) {
					d = mix( d, smooth_sdf( p ), a.y );
				}
			}
			case 15u: {
				// undercut: height, depth, width (a notch around local y = height)
				let t = ( q.y - a.x ) / max( a.z, 0.01 );
				d += a.y * exp( -t * t );
			}
			default: {}
		}
		stack[ depth ] = d;
	}
	return stack[ 0 ];
}

// ---- grid helpers ----

fn point_index( c : vec3u ) -> u32 {
	let n = info.grid + 1u;
	return ( c.z * n + c.y ) * n + c.x;
}

fn cell_index( c : vec3u ) -> u32 {
	return ( c.z * info.grid + c.y ) * info.grid + c.x;
}

fn point_position( c : vec3u ) -> vec3f {
	return vec3f( c ) * info.cell_size - info.extent;
}

// ---- passes ----

@compute @workgroup_size( 4, 4, 4 )
fn cs_sdf( @builtin( global_invocation_id ) id : vec3u ) {
	let n = info.grid + 1u;
	if ( any( id >= vec3u( n ) ) ) {
		return;
	}
	var d = rock_sdf( point_position( id ) );
	// the border is always outside, so the surface closes inside the volume
	if ( any( id == vec3u( 0u ) ) || any( id == vec3u( info.grid ) ) ) {
		d = max( d, info.cell_size * 0.5 );
	}
	sdf[ point_index( id ) ] = d;
}

// Corner offsets of a cell, bit 0 = x, bit 1 = y, bit 2 = z.
fn corner_offset( corner : u32 ) -> vec3u {
	return vec3u( corner & 1u, ( corner >> 1u ) & 1u, ( corner >> 2u ) & 1u );
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_vertices( @builtin( global_invocation_id ) id : vec3u ) {
	if ( any( id >= vec3u( info.grid ) ) ) {
		return;
	}
	// the eight corner values and which are inside
	var values : array<f32, 8>;
	var inside = 0u;
	for ( var c = 0u; c < 8u; c++ ) {
		values[ c ] = sdf[ point_index( id + corner_offset( c ) ) ];
		if ( values[ c ] < 0.0 ) {
			inside |= 1u << c;
		}
	}
	if ( inside == 0u || inside == 255u ) {
		cell_vertex[ cell_index( id ) ] = NO_VERTEX;
		return;
	}
	// average of the points where the surface crosses the cell's twelve edges
	var sum = vec3f( 0.0 );
	var crossings = 0.0;
	for ( var c = 0u; c < 8u; c++ ) {
		for ( var axis = 0u; axis < 3u; axis++ ) {
			let other = c | ( 1u << axis );
			if ( other == c ) {
				continue;   // c is already on the far side of this axis
			}
			let a = values[ c ];
			let b = values[ other ];
			if ( ( a < 0.0 ) == ( b < 0.0 ) ) {
				continue;
			}
			let t = a / ( a - b );
			sum += mix( vec3f( corner_offset( c ) ), vec3f( corner_offset( other ) ), t );
			crossings += 1.0;
		}
	}
	let position = point_position( id ) + ( sum / crossings ) * info.cell_size;
	// normal from the gradient of the SDF (central differences, half a cell apart)
	let e = info.cell_size * 0.5;
	let normal = normalize( vec3f(
		rock_sdf( position + vec3f( e, 0.0, 0.0 ) ) - rock_sdf( position - vec3f( e, 0.0, 0.0 ) ),
		rock_sdf( position + vec3f( 0.0, e, 0.0 ) ) - rock_sdf( position - vec3f( 0.0, e, 0.0 ) ),
		rock_sdf( position + vec3f( 0.0, 0.0, e ) ) - rock_sdf( position - vec3f( 0.0, 0.0, e ) ),
	) + vec3f( 0.0, 1e-6, 0.0 ) );
	// ambient occlusion: how much closer the rock is than the distance stepped out along the normal
	var occlusion = 0.0;
	var weight = 1.0;
	let ao_step = max( info.extent * 0.04, info.cell_size );
	for ( var s = 1; s <= 5; s++ ) {
		let h = ao_step * f32( s );
		occlusion += ( h - rock_sdf( position + normal * h ) ) / h * weight;
		weight *= 0.6;
	}
	let ao = clamp( 1.0 - occlusion * 0.45, 0.0, 1.0 );
	let index = atomicAdd( &counters[ 4 ], 1u );
	if ( index >= info.max_vertices ) {
		cell_vertex[ cell_index( id ) ] = NO_VERTEX;
		return;
	}
	// mesh bounds (where its bottom is, how far it reaches)
	atomicMin( &counters[ 5 ], float_to_ordered( position.y ) );
	atomicMax( &counters[ 6 ], float_to_ordered( position.y ) );
	atomicMax( &counters[ 7 ], float_to_ordered( length( position ) ) );
	vertices[ index ].position_ao = vec4f( position, ao );
	vertices[ index ].normal = vec4f( normal, 0.0 );
	cell_vertex[ cell_index( id ) ] = index;
}

// A float as a u32 whose unsigned order matches the float order (so atomicMin / atomicMax work).
// rock_mesh.js turns it back with orderedToFloat.
fn float_to_ordered( f : f32 ) -> u32 {
	let bits = bitcast<u32>( f );
	if ( ( bits & 0x80000000u ) != 0u ) {
		return ~bits;
	}
	return bits | 0x80000000u;
}

// Writes the two triangles of a quad, wound so the front faces outward.
fn emit_quad( v0 : u32, v1 : u32, v2 : u32, v3 : u32, flip : bool ) {
	if ( v0 == NO_VERTEX || v1 == NO_VERTEX || v2 == NO_VERTEX || v3 == NO_VERTEX ) {
		return;
	}
	let base = atomicAdd( &counters[ 0 ], 6u );
	if ( base + 6u > info.max_indices ) {
		return;
	}
	if ( flip ) {
		indices[ base + 0u ] = v0;
		indices[ base + 1u ] = v2;
		indices[ base + 2u ] = v1;
		indices[ base + 3u ] = v0;
		indices[ base + 4u ] = v3;
		indices[ base + 5u ] = v2;
	} else {
		indices[ base + 0u ] = v0;
		indices[ base + 1u ] = v1;
		indices[ base + 2u ] = v2;
		indices[ base + 3u ] = v0;
		indices[ base + 4u ] = v2;
		indices[ base + 5u ] = v3;
	}
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_quads( @builtin( global_invocation_id ) id : vec3u ) {
	if ( any( id >= vec3u( info.grid ) ) ) {
		return;
	}
	let inside = sdf[ point_index( id ) ] < 0.0;
	// edge along +x: the four cells around it differ in y and z
	if ( id.y > 0u && id.z > 0u ) {
		let other = sdf[ point_index( id + vec3u( 1u, 0u, 0u ) ) ] < 0.0;
		if ( inside != other ) {
			emit_quad(
				cell_vertex[ cell_index( id ) ],
				cell_vertex[ cell_index( id - vec3u( 0u, 1u, 0u ) ) ],
				cell_vertex[ cell_index( id - vec3u( 0u, 1u, 1u ) ) ],
				cell_vertex[ cell_index( id - vec3u( 0u, 0u, 1u ) ) ],
				inside,
			);
		}
	}
	// edge along +y: cells differ in z and x
	if ( id.x > 0u && id.z > 0u ) {
		let other = sdf[ point_index( id + vec3u( 0u, 1u, 0u ) ) ] < 0.0;
		if ( inside != other ) {
			emit_quad(
				cell_vertex[ cell_index( id ) ],
				cell_vertex[ cell_index( id - vec3u( 0u, 0u, 1u ) ) ],
				cell_vertex[ cell_index( id - vec3u( 1u, 0u, 1u ) ) ],
				cell_vertex[ cell_index( id - vec3u( 1u, 0u, 0u ) ) ],
				inside,
			);
		}
	}
	// edge along +z: cells differ in x and y
	if ( id.x > 0u && id.y > 0u ) {
		let other = sdf[ point_index( id + vec3u( 0u, 0u, 1u ) ) ] < 0.0;
		if ( inside != other ) {
			emit_quad(
				cell_vertex[ cell_index( id ) ],
				cell_vertex[ cell_index( id - vec3u( 1u, 0u, 0u ) ) ],
				cell_vertex[ cell_index( id - vec3u( 1u, 1u, 0u ) ) ],
				cell_vertex[ cell_index( id - vec3u( 0u, 1u, 0u ) ) ],
				inside,
			);
		}
	}
}

@compute @workgroup_size( 1 )
fn cs_finalize() {
	let index_limit = info.max_indices - info.max_indices % 6u;
	atomicMin( &counters[ 0 ], index_limit );
	atomicMin( &counters[ 4 ], info.max_vertices );
}

// ---- Smooth layer: 3D Gaussian blur of the SDF volume, one axis per pass ----
// x: sdf -> smooth_volume, y: smooth_volume -> sdf, z: sdf -> smooth_volume.

// Gaussian-weighted average along one axis around grid point id, reading from the sdf
// buffer (from_sdf = true) or from smooth_volume.
fn blur_axis( id : vec3u, axis : u32, from_sdf : bool ) -> f32 {
	let n = i32( info.grid ) + 1;
	let radius = max( info.blur_cells, 0.01 );
	let reach = min( i32( ceil( radius * 2.0 ) ), 48 );
	var total = 0.0;
	var weight_sum = 0.0;
	for ( var k = -reach; k <= reach; k++ ) {
		var q = vec3i( id );
		q[ axis ] = clamp( q[ axis ] + k, 0, n - 1 );
		let index = u32( ( q.z * n + q.y ) * n + q.x );
		let w = exp( -0.5 * f32( k * k ) / ( radius * radius ) );
		var value = 0.0;
		if ( from_sdf ) {
			value = sdf[ index ];
		} else {
			value = smooth_volume[ index ];
		}
		total += value * w;
		weight_sum += w;
	}
	return total / weight_sum;
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_blur_x( @builtin( global_invocation_id ) id : vec3u ) {
	if ( any( id >= vec3u( info.grid + 1u ) ) ) {
		return;
	}
	smooth_volume[ point_index( id ) ] = blur_axis( id, 0u, true );
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_blur_y( @builtin( global_invocation_id ) id : vec3u ) {
	if ( any( id >= vec3u( info.grid + 1u ) ) ) {
		return;
	}
	sdf[ point_index( id ) ] = blur_axis( id, 1u, false );
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_blur_z( @builtin( global_invocation_id ) id : vec3u ) {
	if ( any( id >= vec3u( info.grid + 1u ) ) ) {
		return;
	}
	smooth_volume[ point_index( id ) ] = blur_axis( id, 2u, true );
}
