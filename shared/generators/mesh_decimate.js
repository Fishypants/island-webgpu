// ---------------------------------------------------------------------------
// Mesh decimation: reduces a closed triangle mesh to a triangle budget while keeping
// its shape, using quadric error metrics (Garland and Heckbert 1997) with half-edge
// collapses: an edge collapses by moving one end onto the other, so every remaining
// vertex is an original vertex and keeps its normal and AO exactly. That lets every
// LOD share one vertex buffer and differ only in their index lists.
//
// How it works:
//	1. each vertex gets a quadric: the sum of the squared distances to the planes of its
//	   triangles (weighted by area), so its "error" grows as it moves off the surface
//	2. every edge gets a cost: the error of moving one end onto the other (the cheaper way)
//	3. the cheapest edge collapses, unless that would flip a triangle over; the costs of the
//	   edges around it are worked out again; repeat until the triangle budget is reached
// Costs live in a binary heap; stale entries (edges changed since they were pushed) are
// skipped when they come out.
//
// Usage:
//	const indices = decimateMesh( positions, indices, 500 );   // positions: Float32Array xyz per vertex
// Returns a new Uint32Array of indices into the same vertices (fewer triangles).
// ---------------------------------------------------------------------------

export function decimateMesh( positions, source_indices, target_triangles ) {
	const vertex_count = positions.length / 3;
	const triangle_count = source_indices.length / 3;
	if ( triangle_count <= target_triangles ) {
		return new Uint32Array( source_indices );
	}
	const tris = new Uint32Array( source_indices );           // corners, changed as vertices merge
	const alive = new Uint8Array( triangle_count ).fill( 1 );
	let alive_count = triangle_count;

	// 1. quadrics (10 unique values of a symmetric 4 x 4 matrix per vertex) and vertex -> triangles
	const quadrics = new Float64Array( vertex_count * 10 );
	const vertex_tris = [];
	for ( let v = 0; v < vertex_count; v++ ) {
		vertex_tris.push( [] );
	}
	for ( let t = 0; t < triangle_count; t++ ) {
		const plane = trianglePlane( positions, tris, t );
		for ( let c = 0; c < 3; c++ ) {
			const v = tris[ t * 3 + c ];
			addPlaneQuadric( quadrics, v, plane );
			vertex_tris[ v ].push( t );
		}
	}

	// 2. every edge into the heap, with a version per vertex so stale entries can be spotted
	const version = new Uint32Array( vertex_count );
	const removed = new Uint8Array( vertex_count );
	const heap = createHeap();
	const seen = new Set();
	for ( let t = 0; t < triangle_count; t++ ) {
		for ( let c = 0; c < 3; c++ ) {
			const a = tris[ t * 3 + c ];
			const b = tris[ t * 3 + ( c + 1 ) % 3 ];
			const key = a < b ? a * vertex_count + b : b * vertex_count + a;
			if ( !seen.has( key ) ) {
				seen.add( key );
				pushEdge( heap, quadrics, positions, version, a, b );
			}
		}
	}

	// 3. collapse the cheapest edges until the budget is reached (or nothing more can go)
	while ( alive_count > target_triangles && heap.size > 0 ) {
		const item = popHeap( heap );
		const from = item.from;
		const to = item.to;
		if ( removed[ from ] || removed[ to ] || version[ from ] !== item.version_from || version[ to ] !== item.version_to ) {
			continue;   // stale: an end has changed since this entry was pushed
		}
		if ( wouldFlip( positions, tris, alive, vertex_tris[ from ], from, to ) ) {
			continue;
		}
		// move `from` onto `to`: triangles using both disappear, the rest now use `to`
		for ( const t of vertex_tris[ from ] ) {
			if ( !alive[ t ] ) {
				continue;
			}
			const base = t * 3;
			if ( tris[ base ] === to || tris[ base + 1 ] === to || tris[ base + 2 ] === to ) {
				alive[ t ] = 0;
				alive_count--;
				continue;
			}
			for ( let c = 0; c < 3; c++ ) {
				if ( tris[ base + c ] === from ) {
					tris[ base + c ] = to;
				}
			}
			vertex_tris[ to ].push( t );
		}
		removed[ from ] = 1;
		for ( let k = 0; k < 10; k++ ) {
			quadrics[ to * 10 + k ] += quadrics[ from * 10 + k ];
		}
		version[ to ]++;
		// new costs for the edges around `to`
		vertex_tris[ to ] = vertex_tris[ to ].filter( ( t ) => alive[ t ] );
		const neighbours = new Set();
		for ( const t of vertex_tris[ to ] ) {
			for ( let c = 0; c < 3; c++ ) {
				const v = tris[ t * 3 + c ];
				if ( v !== to ) {
					neighbours.add( v );
				}
			}
		}
		for ( const v of neighbours ) {
			pushEdge( heap, quadrics, positions, version, to, v );
		}
	}

	// the surviving triangles
	const result = new Uint32Array( alive_count * 3 );
	let n = 0;
	for ( let t = 0; t < triangle_count; t++ ) {
		if ( alive[ t ] ) {
			result[ n++ ] = tris[ t * 3 ];
			result[ n++ ] = tris[ t * 3 + 1 ];
			result[ n++ ] = tris[ t * 3 + 2 ];
		}
	}
	return result;
}

// Number of distinct vertices an index list uses.
export function countUsedVertices( indices ) {
	return new Set( indices ).size;
}

// ---- quadrics ----

// Plane ( nx, ny, nz, d ) of triangle t, with the normal scaled by the triangle's area.
function trianglePlane( positions, tris, t ) {
	const a = tris[ t * 3 ] * 3;
	const b = tris[ t * 3 + 1 ] * 3;
	const c = tris[ t * 3 + 2 ] * 3;
	const e1 = [ positions[ b ] - positions[ a ], positions[ b + 1 ] - positions[ a + 1 ], positions[ b + 2 ] - positions[ a + 2 ] ];
	const e2 = [ positions[ c ] - positions[ a ], positions[ c + 1 ] - positions[ a + 1 ], positions[ c + 2 ] - positions[ a + 2 ] ];
	const n = [ e1[ 1 ] * e2[ 2 ] - e1[ 2 ] * e2[ 1 ], e1[ 2 ] * e2[ 0 ] - e1[ 0 ] * e2[ 2 ], e1[ 0 ] * e2[ 1 ] - e1[ 1 ] * e2[ 0 ] ];
	const length = Math.hypot( n[ 0 ], n[ 1 ], n[ 2 ] );
	if ( length < 1e-12 ) {
		return [ 0, 0, 0, 0 ];
	}
	// unit normal, weighted by the square root of the area (so the quadric is area-weighted)
	const weight = Math.sqrt( length * 0.5 ) / length;
	const nx = n[ 0 ] * weight;
	const ny = n[ 1 ] * weight;
	const nz = n[ 2 ] * weight;
	return [ nx, ny, nz, -( nx * positions[ a ] + ny * positions[ a + 1 ] + nz * positions[ a + 2 ] ) ];
}

// Adds the plane's quadric ( p p^T ) to vertex v.
function addPlaneQuadric( quadrics, v, plane ) {
	const [ a, b, c, d ] = plane;
	const q = v * 10;
	quadrics[ q + 0 ] += a * a;
	quadrics[ q + 1 ] += a * b;
	quadrics[ q + 2 ] += a * c;
	quadrics[ q + 3 ] += a * d;
	quadrics[ q + 4 ] += b * b;
	quadrics[ q + 5 ] += b * c;
	quadrics[ q + 6 ] += b * d;
	quadrics[ q + 7 ] += c * c;
	quadrics[ q + 8 ] += c * d;
	quadrics[ q + 9 ] += d * d;
}

// Error of the summed quadrics of vertices a and b, at point ( x, y, z ).
function quadricError( quadrics, a, b, x, y, z ) {
	const qa = a * 10;
	const qb = b * 10;
	const q = ( k ) => quadrics[ qa + k ] + quadrics[ qb + k ];
	return q( 0 ) * x * x + 2 * q( 1 ) * x * y + 2 * q( 2 ) * x * z + 2 * q( 3 ) * x
		+ q( 4 ) * y * y + 2 * q( 5 ) * y * z + 2 * q( 6 ) * y
		+ q( 7 ) * z * z + 2 * q( 8 ) * z
		+ q( 9 );
}

// Pushes the cheaper direction of collapsing edge a - b.
function pushEdge( heap, quadrics, positions, version, a, b ) {
	const cost_ab = quadricError( quadrics, a, b, positions[ b * 3 ], positions[ b * 3 + 1 ], positions[ b * 3 + 2 ] );
	const cost_ba = quadricError( quadrics, a, b, positions[ a * 3 ], positions[ a * 3 + 1 ], positions[ a * 3 + 2 ] );
	const from = cost_ab <= cost_ba ? a : b;
	const to = from === a ? b : a;
	pushHeap( heap, { cost: Math.min( cost_ab, cost_ba ), from: from, to: to, version_from: version[ from ], version_to: version[ to ] } );
}

// True if moving `from` onto `to` would turn any of from's remaining triangles over
// (or squash one flat), which would fold the surface.
function wouldFlip( positions, tris, alive, triangles, from, to ) {
	for ( const t of triangles ) {
		if ( !alive[ t ] ) {
			continue;
		}
		const base = t * 3;
		const corners = [ tris[ base ], tris[ base + 1 ], tris[ base + 2 ] ];
		if ( corners.includes( to ) ) {
			continue;   // this one disappears
		}
		const before = faceNormal( positions, corners[ 0 ], corners[ 1 ], corners[ 2 ] );
		const moved = corners.map( ( v ) => v === from ? to : v );
		const after = faceNormal( positions, moved[ 0 ], moved[ 1 ], moved[ 2 ] );
		const after_length = Math.hypot( after[ 0 ], after[ 1 ], after[ 2 ] );
		const before_length = Math.hypot( before[ 0 ], before[ 1 ], before[ 2 ] );
		if ( after_length < 1e-12 ) {
			return true;
		}
		const cosine = ( before[ 0 ] * after[ 0 ] + before[ 1 ] * after[ 1 ] + before[ 2 ] * after[ 2 ] ) / ( after_length * Math.max( before_length, 1e-12 ) );
		if ( cosine < 0.2 ) {
			return true;
		}
	}
	return false;
}

function faceNormal( positions, a, b, c ) {
	const ax = positions[ a * 3 ];
	const ay = positions[ a * 3 + 1 ];
	const az = positions[ a * 3 + 2 ];
	const e1 = [ positions[ b * 3 ] - ax, positions[ b * 3 + 1 ] - ay, positions[ b * 3 + 2 ] - az ];
	const e2 = [ positions[ c * 3 ] - ax, positions[ c * 3 + 1 ] - ay, positions[ c * 3 + 2 ] - az ];
	return [ e1[ 1 ] * e2[ 2 ] - e1[ 2 ] * e2[ 1 ], e1[ 2 ] * e2[ 0 ] - e1[ 0 ] * e2[ 2 ], e1[ 0 ] * e2[ 1 ] - e1[ 1 ] * e2[ 0 ] ];
}

// ---- binary min-heap on cost ----

function createHeap() {
	return { items: [], size: 0 };
}

function pushHeap( heap, item ) {
	const items = heap.items;
	let i = heap.size++;
	items[ i ] = item;
	while ( i > 0 ) {
		const parent = ( i - 1 ) >> 1;
		if ( items[ parent ].cost <= items[ i ].cost ) {
			break;
		}
		[ items[ parent ], items[ i ] ] = [ items[ i ], items[ parent ] ];
		i = parent;
	}
}

function popHeap( heap ) {
	const items = heap.items;
	const top = items[ 0 ];
	heap.size--;
	items[ 0 ] = items[ heap.size ];
	items.length = heap.size;
	let i = 0;
	while ( true ) {
		const left = i * 2 + 1;
		const right = left + 1;
		let smallest = i;
		if ( left < heap.size && items[ left ].cost < items[ smallest ].cost ) {
			smallest = left;
		}
		if ( right < heap.size && items[ right ].cost < items[ smallest ].cost ) {
			smallest = right;
		}
		if ( smallest === i ) {
			break;
		}
		[ items[ smallest ], items[ i ] ] = [ items[ i ], items[ smallest ] ];
		i = smallest;
	}
	return top;
}
