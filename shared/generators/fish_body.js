// ---------------------------------------------------------------------------
// Fish mesh builder: turns a species file (assets/fish/<name>.json) into a triangle mesh, for the
// island (island/fish.js) and the Fish Editor. The fish is 1 long, nose at x = +0.5, tail end at
// x = -0.5, back up (+y), its left side toward +z; the island scales it to the fish's size.
//
// Body: lofted from nose to tail from two curves, each a list of [ along, value ] points (along =
// 0 at the nose to 1 at the tail end, values as fractions of the length):
//	side_profile.top / .bottom : the height of the back and of the belly
//	top_profile                : the full width
// Each slice is an ellipse fitted to that slice's height and width, centred halfway between the
// back and the belly.
//
// Fins: each a flat outline of [ back, out ] points (fractions of the length) round its root
// point at [ 0, 0 ]; every point must be seen from the root (it is drawn as a fan from there).
// The fin's type says where the root is and which way "out" points:
//	tail     - the middle of the tail end, out = up
//	dorsal   - the top of the back at `attach` (0 nose .. 1 tail), out = up
//	anal     - the bottom of the belly at `attach`, out = down
//	pectoral - both sides at `attach`, out = sideways (a left and a right fin)
//	pelvic   - both sides of the belly at `attach`, out = down and sideways
// `angle` (degrees) turns the fin round its back axis (positive tips it up; mirrored on the right
// side). Then the modifiers bend it out of its flat plane (all in fish lengths):
//	bend   - curls it, growing with the distance out
//	twist  - turns it more the further back and out
//	ripple - waves along it (ripple_size long), growing with the distance out
// When swimming, `follow` is how much it moves with the body's wave and `flutter` how much it
// flaps on its own (fish lengths).
//
// Materials: the body and each fin name a fish material file (assets/fish_materials/); each
// vertex carries the number of its material in the mesh's `materials` list.
//
// Each vertex is FISH_VERTEX_FLOATS floats: position x, y, z, along (for the swimming wave),
// normal x, y, z, part (0 = body, 1 = fin), material number, follow, flutter, edge (0 at a
// fin's root .. 1 at its furthest point). Triangles are listed one after another (no index).
//
// Usage:
//	const species = createFishSpecies( 'new fish', 'silver.json' );   // a starting species
//	species.fins.push( createFin( 'dorsal', 'silver.json' ) );
//	const mesh = buildFishMesh( species );   // { data: Float32Array, vertex_count, materials: [ file names ] }
// ---------------------------------------------------------------------------

export const FISH_VERTEX_FLOATS = 12;
export const FIN_TYPES = [ 'tail', 'dorsal', 'anal', 'pectoral', 'pelvic' ];

const FIN_RINGS = 5;   // rings of points from a fin's root to its outline (room for bending)

export function buildFishMesh( species ) {
	const body = species.body;
	const fins = species.fins || [];

	// the materials used: the body's first, then each fin's, each once
	const materials = [ body.material ];
	for ( const fin of fins ) {
		if ( !materials.includes( fin.material ) ) {
			materials.push( fin.material );
		}
	}
	const data = [];
	const vertex = ( position, along, normal, part, material, follow, flutter, edge ) => {
		data.push( position[ 0 ], position[ 1 ], position[ 2 ], along, normal[ 0 ], normal[ 1 ], normal[ 2 ], part, material, follow, flutter, edge );
	};

	// ---- the body: rings of points from the nose to the tail end ----
	// A ring is one slice: an ellipse round the slice's centre line, its points going round from
	// the back, down the left side, under the belly and back up the right side.
	const slices = body.slices;
	const around = body.around;
	const rings = [];
	for ( let i = 0; i <= slices; i++ ) {
		const along = i / slices;
		const slice = bodySlice( body, along );
		const ring = [];
		for ( let j = 0; j < around; j++ ) {
			const angle = j / around * Math.PI * 2;
			ring.push( [ 0.5 - along, slice.centre_y + Math.cos( angle ) * slice.half_height, Math.sin( angle ) * slice.half_width ] );
		}
		rings.push( { along: along, centre: [ 0.5 - along, slice.centre_y, 0 ], points: ring } );
	}
	// normals: across the ring and along the body, from the neighbouring points (one-sided at the
	// nose and tail end), turned to face out from the slice's centre
	const normals = [];
	for ( let i = 0; i <= slices; i++ ) {
		const ring_normals = [];
		for ( let j = 0; j < around; j++ ) {
			const before = rings[ Math.max( i - 1, 0 ) ].points[ j ];
			const after = rings[ Math.min( i + 1, slices ) ].points[ j ];
			const left = rings[ i ].points[ ( j + around - 1 ) % around ];
			const right = rings[ i ].points[ ( j + 1 ) % around ];
			let normal = normalize( cross( subtract( right, left ), subtract( after, before ) ) );
			const out = subtract( rings[ i ].points[ j ], rings[ i ].centre );
			if ( dot( normal, out ) < 0 ) {
				normal = scale( normal, -1 );
			}
			// the nose tip has no width: point it forward
			if ( length( out ) < 1e-3 ) {
				normal = [ 1, 0, 0 ];
			}
			ring_normals.push( normal );
		}
		normals.push( ring_normals );
	}
	// two triangles per quad between neighbouring rings, then a cap over the tail end
	const body_material = 0;
	const body_vertex = ( i, j ) => {
		vertex( rings[ i ].points[ j % around ], rings[ i ].along, normals[ i ][ j % around ], 0, body_material, 1, 0, 0 );
	};
	for ( let i = 0; i < slices; i++ ) {
		for ( let j = 0; j < around; j++ ) {
			body_vertex( i, j );
			body_vertex( i + 1, j );
			body_vertex( i, j + 1 );
			body_vertex( i, j + 1 );
			body_vertex( i + 1, j );
			body_vertex( i + 1, j + 1 );
		}
	}
	const tail_ring = rings[ slices ];
	for ( let j = 0; j < around; j++ ) {
		vertex( tail_ring.centre, 1, [ -1, 0, 0 ], 0, body_material, 1, 0, 0 );
		body_vertex( slices, j );
		body_vertex( slices, j + 1 );
	}

	// ---- the fins ----
	for ( const fin of fins ) {
		const material = materials.indexOf( fin.material );
		const sides = ( fin.type === 'pectoral' || fin.type === 'pelvic' ) ? [ 1, -1 ] : [ 1 ];
		for ( const side of sides ) {
			addFin( vertex, body, fin, side, material );
		}
	}

	return { data: new Float32Array( data ), vertex_count: data.length / FISH_VERTEX_FLOATS, materials: materials };
}

// A new species: a plain torpedo-shaped body with a tail fin, in the given material.
export function createFishSpecies( name, material ) {
	return {
		name: name,
		body: {
			side_profile: {
				top: [ [ 0, 0 ], [ 0.05, 0.05 ], [ 0.3, 0.1 ], [ 0.7, 0.06 ], [ 1, 0.02 ] ],
				bottom: [ [ 0, -0.01 ], [ 0.05, -0.045 ], [ 0.3, -0.09 ], [ 0.7, -0.05 ], [ 1, -0.015 ] ],
			},
			top_profile: [ [ 0, 0 ], [ 0.05, 0.04 ], [ 0.3, 0.07 ], [ 0.7, 0.045 ], [ 1, 0.01 ] ],
			slices: 20,
			around: 12,
			material: material,
		},
		fins: [ createFin( 'tail', material ) ],
		swim: { wave_length: 1, amplitude: 0.06, beats_per_length: 0.8 },
		behaviour: { size: [ 0.2, 0.3 ], speed: 0.6, depth: [ 1, 10 ], school_radius: [ 2, 4 ], school_size: [ 5, 20 ] },
		boids: { sight: 3, space: 2, alignment: 0.6, cohesion: 0.5, separation: 1.5, goal: 0.3, turn_rate: 2, acceleration: 1, flee_distance: 4, flee_strength: 1.2 },
	};
}

// A new fin of a type, with a starting outline that suits it.
export function createFin( fin_type, material ) {
	const outlines = {
		tail: [ [ 0, 0.02 ], [ 0.15, 0.13 ], [ 0.19, 0.12 ], [ 0.1, 0 ], [ 0.19, -0.12 ], [ 0.15, -0.13 ], [ 0, -0.02 ] ],
		dorsal: [ [ 0, 0 ], [ 0.03, 0.07 ], [ 0.08, 0.06 ], [ 0.12, 0 ] ],
		anal: [ [ 0, 0 ], [ 0.02, 0.04 ], [ 0.07, 0.035 ], [ 0.09, 0 ] ],
		pectoral: [ [ 0, 0.005 ], [ 0.06, 0.04 ], [ 0.1, 0.03 ], [ 0.06, 0 ] ],
		pelvic: [ [ 0, 0.005 ], [ 0.04, 0.03 ], [ 0.07, 0.02 ], [ 0.04, 0 ] ],
	};
	const side_fin = fin_type === 'pectoral' || fin_type === 'pelvic';
	return {
		type: fin_type,
		outline: outlines[ fin_type ].map( ( p ) => p.slice() ),
		attach: { tail: 1, dorsal: 0.4, anal: 0.6, pectoral: 0.22, pelvic: 0.35 }[ fin_type ],
		angle: side_fin ? -20 : 0,
		bend: 0,
		twist: 0,
		ripple: 0,
		ripple_size: 0.1,
		follow: side_fin ? 0.3 : 1,
		flutter: side_fin ? 0.01 : 0,
		material: material,
	};
}

// The body's slice at `along`: its centre height, half height and half width.
export function bodySlice( body, along ) {
	const top = curveValue( body.side_profile.top, along );
	const bottom = curveValue( body.side_profile.bottom, along );
	const width = curveValue( body.top_profile, along );
	return {
		centre_y: ( top + bottom ) * 0.5,
		half_height: Math.max( ( top - bottom ) * 0.5, 1e-4 ),
		half_width: Math.max( width * 0.5, 1e-4 ),
	};
}

// The root point and the directions of a fin (back, out, and the flat fin's normal), on one side
// (1 left, -1 right).
export function finFrame( body, fin, side ) {
	const along = fin.type === 'tail' ? 1 : fin.attach;
	const slice = bodySlice( body, along );
	const x = 0.5 - along;
	let root = [ x, slice.centre_y, 0 ];
	let out = [ 0, 1, 0 ];
	if ( fin.type === 'dorsal' ) {
		root = [ x, slice.centre_y + slice.half_height * 0.95, 0 ];
	} else if ( fin.type === 'anal' ) {
		root = [ x, slice.centre_y - slice.half_height * 0.95, 0 ];
		out = [ 0, -1, 0 ];
	} else if ( fin.type === 'pectoral' ) {
		root = [ x, slice.centre_y, slice.half_width * 0.95 * side ];
		out = [ 0, 0, side ];
	} else if ( fin.type === 'pelvic' ) {
		root = [ x, slice.centre_y - slice.half_height * 0.7, slice.half_width * 0.7 * side ];
		out = normalize( [ 0, -0.6, side ] );
	}
	// turned round the back axis by its angle (mirrored on the right side, so both tip the same way)
	const back = [ -1, 0, 0 ];
	const turn = ( fin.angle || 0 ) * Math.PI / 180 * side;
	const across = cross( back, out );
	out = normalize( add( scale( out, Math.cos( turn ) ), scale( across, Math.sin( turn ) ) ) );
	const normal = normalize( cross( back, out ) );
	return { root: root, back: back, out: out, normal: normal };
}

// How far a fin point ( back, out ) is pushed out of the fin's flat plane by its modifiers.
function finOffset( fin, p_back, p_out ) {
	const ripple_size = Math.max( fin.ripple_size || 0.1, 0.01 );
	return ( fin.bend || 0 ) * p_out * p_out
		+ ( fin.twist || 0 ) * p_back * p_out
		+ ( fin.ripple || 0 ) * Math.sin( p_back / ripple_size * Math.PI * 2 ) * Math.abs( p_out );
}

// A fin as a fan of triangles from its root, FIN_RINGS rings of points out to its outline, bent
// by its modifiers; normals from the bent shape (by the slope of the offset).
function addFin( vertex, body, fin, side, material ) {
	const frame = finFrame( body, fin, side );
	const outline = fin.outline;
	let furthest = 1e-4;
	for ( const point of outline ) {
		furthest = Math.max( furthest, Math.hypot( point[ 0 ], point[ 1 ] ) );
	}
	const place = ( p_back, p_out ) => {
		const offset = finOffset( fin, p_back, p_out );
		const position = add( add( add( frame.root, scale( frame.back, p_back ) ), scale( frame.out, p_out ) ), scale( frame.normal, offset ) );
		const step = 0.002;
		const slope_back = ( finOffset( fin, p_back + step, p_out ) - finOffset( fin, p_back - step, p_out ) ) / ( 2 * step );
		const slope_out = ( finOffset( fin, p_back, p_out + step ) - finOffset( fin, p_back, p_out - step ) ) / ( 2 * step );
		const normal = normalize( subtract( subtract( frame.normal, scale( frame.back, slope_back ) ), scale( frame.out, slope_out ) ) );
		const edge = Math.hypot( p_back, p_out ) / furthest;
		vertex( position, 0.5 - position[ 0 ], normal, 1, material, fin.follow ?? 1, fin.flutter || 0, edge );
	};
	for ( let k = 0; k + 1 < outline.length; k++ ) {
		const a = outline[ k ];
		const b = outline[ k + 1 ];
		for ( let r = 0; r < FIN_RINGS; r++ ) {
			const t0 = r / FIN_RINGS;
			const t1 = ( r + 1 ) / FIN_RINGS;
			const a0 = [ a[ 0 ] * t0, a[ 1 ] * t0 ];
			const b0 = [ b[ 0 ] * t0, b[ 1 ] * t0 ];
			const a1 = [ a[ 0 ] * t1, a[ 1 ] * t1 ];
			const b1 = [ b[ 0 ] * t1, b[ 1 ] * t1 ];
			place( a0[ 0 ], a0[ 1 ] );
			place( a1[ 0 ], a1[ 1 ] );
			place( b1[ 0 ], b1[ 1 ] );
			if ( r > 0 ) {
				place( a0[ 0 ], a0[ 1 ] );
				place( b1[ 0 ], b1[ 1 ] );
				place( b0[ 0 ], b0[ 1 ] );
			}
		}
	}
}

// A smooth curve through [ along, value ] points (Catmull-Rom between them; flat beyond the ends).
export function curveValue( points, along ) {
	if ( along <= points[ 0 ][ 0 ] ) {
		return points[ 0 ][ 1 ];
	}
	const last = points.length - 1;
	if ( along >= points[ last ][ 0 ] ) {
		return points[ last ][ 1 ];
	}
	let k = 0;
	while ( points[ k + 1 ][ 0 ] < along ) {
		k++;
	}
	const p0 = points[ Math.max( k - 1, 0 ) ][ 1 ];
	const p1 = points[ k ][ 1 ];
	const p2 = points[ k + 1 ][ 1 ];
	const p3 = points[ Math.min( k + 2, last ) ][ 1 ];
	const t = ( along - points[ k ][ 0 ] ) / Math.max( points[ k + 1 ][ 0 ] - points[ k ][ 0 ], 1e-6 );
	const t2 = t * t;
	const t3 = t2 * t;
	return 0.5 * ( 2 * p1 + ( p2 - p0 ) * t + ( 2 * p0 - 5 * p1 + 4 * p2 - p3 ) * t2 + ( 3 * p1 - p0 - 3 * p2 + p3 ) * t3 );
}

function add( a, b ) {
	return [ a[ 0 ] + b[ 0 ], a[ 1 ] + b[ 1 ], a[ 2 ] + b[ 2 ] ];
}

function subtract( a, b ) {
	return [ a[ 0 ] - b[ 0 ], a[ 1 ] - b[ 1 ], a[ 2 ] - b[ 2 ] ];
}

function scale( a, s ) {
	return [ a[ 0 ] * s, a[ 1 ] * s, a[ 2 ] * s ];
}

function dot( a, b ) {
	return a[ 0 ] * b[ 0 ] + a[ 1 ] * b[ 1 ] + a[ 2 ] * b[ 2 ];
}

function cross( a, b ) {
	return [ a[ 1 ] * b[ 2 ] - a[ 2 ] * b[ 1 ], a[ 2 ] * b[ 0 ] - a[ 0 ] * b[ 2 ], a[ 0 ] * b[ 1 ] - a[ 1 ] * b[ 0 ] ];
}

function length( a ) {
	return Math.sqrt( dot( a, a ) );
}

function normalize( a ) {
	const l = length( a );
	return l > 1e-8 ? scale( a, 1 / l ) : [ 0, 1, 0 ];
}
