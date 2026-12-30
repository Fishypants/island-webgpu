// ---------------------------------------------------------------------------
// Rock definitions: the shape and detail layer types a rock is built from.
// This table is the single description of every rock layer type: the Rock Editor
// builds its controls from it, packRockInstructions() packs GPU parameters from it,
// and the shader (rock/rock_mesh.wgsl) switches on its ids.
//
// A rock is a signed distance field (SDF): negative inside the rock, positive outside.
// Layers are applied top to bottom:
//	- shape layers (ellipsoid, box, ...) combine with the rock so far by their op
//	  (union, smooth union, subtract, smooth subtract, intersect) and blend radius
//	- detail layers (noise, fracture planes, strata, ...) reshape the rock so far
//	- a group builds its own layers into a separate rock (starting empty), which then
//	  combines with the rock so far by the group's op, so details inside a group only
//	  affect that group
// Every layer has a position (metres) and rotation (degrees, applied X then Y then Z);
// a shape's size comes from its own parameters.
//
// A rock is plain JSON:
//	{
//		name: 'boulder',
//		grid: 'low' | 'medium' | 'small' | 'hero',   // 40, 64, 96 or 160 cells across the volume
//		extent: 2,                         // half size of the volume in metres (rock must fit)
//		main_material: 'limestone.json',
//		top_material: null | 'grass_moss.json',
//		top_amount: 0.5,                   // 0 = no top material, 1 = all upward faces
//		top_sharpness: 4,
//		top_noise: 0.5,
//		lod_fractions: [ 0.5, 0.25, 0.12, 0.06, 0.03 ],   // LOD 1 - 5 triangles, as fractions of LOD 0
//		layers: [ layer, ... ],
//	}
// A layer:
//	{ type: 'ellipsoid', name: 'Main', enabled: true, op: 'smooth union', blend: 0.2,
//	  position: [ 0, 0, 0 ], rotation: [ 0, 0, 0 ], seed: 0, params: { ... } }
// ---------------------------------------------------------------------------

// Ways a shape (or group) combines with the rock so far, in shader id order.
export const ROCK_OPS = [
	'union',
	'smooth union',
	'subtract',
	'smooth subtract',
	'intersect',
];

// Grid sizes (cells across the volume), coarsest first (the editor lists them in this order).
// Most scattered rocks look right at 'medium'; 'hero' is for big set pieces like arches.
export const ROCK_GRIDS = { low: 40, medium: 64, small: 96, hero: 160 };

// Instruction ids that are not layer types (groups are flattened into push / pop).
export const ROCK_PUSH_ID = 30;
export const ROCK_POP_ID = 31;
export const MAX_ROCK_INSTRUCTIONS = 64;
export const MAX_ROCK_GROUP_DEPTH = 6;
export const ROCK_INSTRUCTION_FLOATS = 24;   // RockInstruction in rock_mesh.wgsl
export const ROCK_FACET_ID = 16;
export const MAX_FACET_TRIANGLES = 4000;
export const DEFAULT_LOD_FRACTIONS = [ 0.5, 0.25, 0.12, 0.06, 0.03 ];

// Layer types. id = shader switch value; category = 'Shapes' or 'Details' (decides the Add menu
// and whether op / blend apply). params: [ name, label, min, max, step, default, choices ]
// in GPU slot order (8 slots max). Sizes and distances are in metres.
export const ROCK_LAYER_TYPES = {
	// ---- shapes ----
	ellipsoid: {
		id: 0, label: 'Ellipsoid', category: 'Shapes',
		params: [
			[ 'radius_x', 'Radius X', 0.05, 20, 0.01, 1 ],
			[ 'radius_y', 'Radius Y', 0.05, 20, 0.01, 0.8 ],
			[ 'radius_z', 'Radius Z', 0.05, 20, 0.01, 1 ],
		],
	},
	box: {
		id: 1, label: 'Rounded box', category: 'Shapes',
		params: [
			[ 'size_x', 'Half size X', 0.05, 20, 0.01, 1 ],
			[ 'size_y', 'Half size Y', 0.05, 20, 0.01, 1 ],
			[ 'size_z', 'Half size Z', 0.05, 20, 0.01, 1 ],
			[ 'round', 'Corner radius', 0, 5, 0.01, 0.1 ],
		],
	},
	capsule: {
		id: 2, label: 'Capsule', category: 'Shapes',
		params: [
			[ 'radius', 'Radius', 0.05, 10, 0.01, 0.5 ],
			[ 'length', 'Half length', 0, 20, 0.01, 1 ],
		],
	},
	cylinder: {
		id: 3, label: 'Cylinder', category: 'Shapes',
		params: [
			[ 'radius', 'Radius', 0.05, 20, 0.01, 1 ],
			[ 'height', 'Half height', 0.05, 20, 0.01, 1 ],
			[ 'round', 'Edge radius', 0, 5, 0.01, 0.1 ],
		],
	},
	torus: {
		id: 4, label: 'Torus', category: 'Shapes',
		params: [
			[ 'major', 'Ring radius', 0.05, 20, 0.01, 1.5 ],
			[ 'minor', 'Tube radius', 0.02, 10, 0.01, 0.5 ],
		],
	},
	// ---- details ----
	noise: {
		id: 10, label: 'Noise displacement', category: 'Details',
		params: [
			[ 'amount', 'Amount', 0, 5, 0.01, 0.15 ],
			[ 'scale', 'Size', 0.05, 20, 0.01, 1 ],
			[ 'octaves', 'Octaves', 1, 8, 1, 4 ],
			[ 'type', 'Type', 0, 1, 1, 0, [ 'fBm', 'Ridged' ] ],
			[ 'lacunarity', 'Lacunarity', 1.5, 3, 0.01, 2 ],
			[ 'gain', 'Gain', 0, 1, 0.01, 0.5 ],
		],
	},
	fracture: {
		id: 11, label: 'Fracture planes', category: 'Details',
		params: [
			[ 'count', 'Planes', 1, 24, 1, 6 ],
			[ 'distance', 'Distance', 0, 20, 0.01, 0.9 ],
			[ 'variation', 'Variation', 0, 5, 0.01, 0.3 ],
			[ 'smooth', 'Edge smoothing', 0, 1, 0.01, 0.03 ],
			[ 'upward', 'Keep top / bottom', 0, 1, 0.01, 0.3 ],
		],
	},
	strata: {
		id: 12, label: 'Strata (layers)', category: 'Details',
		params: [
			[ 'spacing', 'Spacing', 0.02, 5, 0.01, 0.25 ],
			[ 'depth', 'Depth', 0, 1, 0.005, 0.04 ],
			[ 'sharpness', 'Sharpness', 0, 1, 0.01, 0.7 ],
			[ 'wobble', 'Wobble', 0, 1, 0.01, 0.3 ],
		],
	},
	pitting: {
		id: 13, label: 'Pitting', category: 'Details',
		params: [
			[ 'scale', 'Pit size', 0.01, 2, 0.005, 0.12 ],
			[ 'depth', 'Depth', 0, 0.5, 0.005, 0.03 ],
			[ 'coverage', 'Coverage', 0, 1, 0.01, 0.6 ],
		],
	},
	rounding: {
		id: 14, label: 'Grow / shrink', category: 'Details',
		params: [
			[ 'amount', 'Amount', -2, 2, 0.01, 0.05 ],
		],
	},
	undercut: {
		id: 15, label: 'Undercut (wave notch)', category: 'Details',
		params: [
			[ 'height', 'Height', -20, 20, 0.01, 0 ],
			[ 'depth', 'Depth', 0, 5, 0.01, 0.3 ],
			[ 'width', 'Width', 0.05, 10, 0.01, 0.4 ],
		],
	},
	facet: {
		id: 16, label: 'Facet (low poly)', category: 'Details',
		params: [
			[ 'triangles', 'Triangles', 4, 4000, 1, 150 ],
			[ 'blend', 'Blend', 0, 1, 0.01, 1 ],
		],
	},
	smooth: {
		id: 17, label: 'Smooth', category: 'Details',
		params: [
			[ 'radius', 'Radius', 0.01, 3, 0.01, 0.15 ],
			[ 'strength', 'Strength', 0, 1, 0.01, 1 ],
		],
	},
	// ---- grouping ----
	group: {
		id: 40, label: 'Group', category: 'Group',
		params: [],
	},
};

// A new layer of the given type with default settings.
export function createRockLayer( layer_type ) {
	const info = ROCK_LAYER_TYPES[ layer_type ];
	const params = {};
	for ( const param of info.params ) {
		params[ param[ 0 ] ] = param[ 5 ];
	}
	return {
		type: layer_type,
		name: info.label,
		enabled: true,
		op: 'smooth union',
		blend: 0.2,
		position: [ 0, 0, 0 ],
		rotation: [ 0, 0, 0 ],
		seed: 0,
		params: params,
	};
}

// A new group holding the given layers.
export function createRockGroup( layers ) {
	const group = createRockLayer( 'group' );
	group.layers = layers;
	group.collapsed = false;
	return group;
}

// A new rock: one ellipsoid with a little noise.
export function createRock( name ) {
	return {
		name: name,
		grid: 'medium',
		extent: 2,
		main_material: 'limestone.json',
		top_material: null,
		top_amount: 0.5,
		top_sharpness: 4,
		top_noise: 0.5,
		lod_fractions: DEFAULT_LOD_FRACTIONS.slice(),
		layers: [ createRockLayer( 'ellipsoid' ), createRockLayer( 'noise' ) ],
	};
}

// Fills in anything a rock saved by an older version is missing. Returns the rock.
export function upgradeRock( rock ) {
	const defaults = createRock( rock.name || 'rock' );
	for ( const key of Object.keys( defaults ) ) {
		if ( rock[ key ] === undefined ) {
			rock[ key ] = defaults[ key ];
		}
	}
	forEachRockLayer( rock.layers, ( layer ) => {
		const fresh = createRockLayer( layer.type );
		for ( const key of Object.keys( fresh ) ) {
			if ( layer[ key ] === undefined ) {
				layer[ key ] = fresh[ key ];
			}
		}
		for ( const param of Object.keys( fresh.params ) ) {
			if ( layer.params[ param ] === undefined ) {
				layer.params[ param ] = fresh.params[ param ];
			}
		}
		if ( layer.type === 'group' && !layer.layers ) {
			layer.layers = [];
		}
	} );
	return rock;
}

// Calls fn( layer ) for every layer, including layers inside groups.
export function forEachRockLayer( layers, fn ) {
	for ( const layer of layers ) {
		fn( layer );
		if ( layer.type === 'group' ) {
			forEachRockLayer( layer.layers, fn );
		}
	}
}

// Flattens the enabled layers into the GPU instruction list (RockInstruction in rock_mesh.wgsl):
//	[ 0..3 ]   type id, op id, seed, unused     (as u32)
//	[ 4..7 ]   position xyz, blend radius
//	[ 8..19 ]  inverse rotation, three rows (xyz + unused)
//	[ 20..23 ] unused
// and, in a separate array, 8 parameter floats per instruction (the type's params in order).
// A group becomes PUSH, its layers, then POP carrying the group's op and blend.
// Facet and Smooth are "two-step" layers: they need the whole rock below them first (meshed for
// Facet, blurred as a volume for Smooth). They are packed like any other layer, and their positions
// are returned so the builder can do that step first. One of each per rock, at the top level.
// Returns { header: Float32Array, params: Float32Array, count, steps: [ { type, index, layer } ] }
// (steps in layer order). Throws if there are too many instructions, groups nest too deep, or the
// two-step layer rules are broken.
export function packRockInstructions( rock ) {
	const header = new Float32Array( MAX_ROCK_INSTRUCTIONS * ROCK_INSTRUCTION_FLOATS );
	const as_uint = new Uint32Array( header.buffer );
	const params = new Float32Array( MAX_ROCK_INSTRUCTIONS * 8 );
	let count = 0;
	const steps = [];

	function add( type_id, layer ) {
		if ( count >= MAX_ROCK_INSTRUCTIONS ) {
			throw new Error( 'Too many rock layers (the limit is ' + MAX_ROCK_INSTRUCTIONS + ' including groups)' );
		}
		const base = count * ROCK_INSTRUCTION_FLOATS;
		as_uint[ base + 0 ] = type_id;
		as_uint[ base + 1 ] = layer ? Math.max( 0, ROCK_OPS.indexOf( layer.op ) ) : 0;
		as_uint[ base + 2 ] = layer ? layer.seed >>> 0 : 0;
		if ( layer ) {
			header.set( [ layer.position[ 0 ], layer.position[ 1 ], layer.position[ 2 ], layer.blend ], base + 4 );
			header.set( inverseRotationRows( layer.rotation ), base + 8 );
			const info = ROCK_LAYER_TYPES[ layer.type ];
			for ( let i = 0; i < info.params.length; i++ ) {
				params[ count * 8 + i ] = layer.params[ info.params[ i ][ 0 ] ];
			}
		}
		count++;
	}

	function walk( layers, depth ) {
		for ( const layer of layers ) {
			if ( !layer.enabled ) {
				continue;
			}
			if ( layer.type === 'group' ) {
				if ( depth + 1 >= MAX_ROCK_GROUP_DEPTH ) {
					throw new Error( 'Rock groups nest too deep (the limit is ' + ( MAX_ROCK_GROUP_DEPTH - 1 ) + ')' );
				}
				add( ROCK_PUSH_ID, null );
				walk( layer.layers, depth + 1 );
				add( ROCK_POP_ID, layer );
				continue;
			}
			if ( layer.type === 'facet' || layer.type === 'smooth' ) {
				const label = ROCK_LAYER_TYPES[ layer.type ].label;
				if ( depth > 0 ) {
					throw new Error( `${ label } works at the top level only (not inside a group) for now` );
				}
				if ( steps.some( ( step ) => step.type === layer.type ) ) {
					throw new Error( `Only one ${ label } layer per rock for now` );
				}
				steps.push( { type: layer.type, index: count, layer: layer } );
			}
			add( ROCK_LAYER_TYPES[ layer.type ].id, layer );
		}
	}

	walk( rock.layers, 0 );
	return { header: header, params: params, count: count, steps: steps };
}

// Rows of the inverse of the rotation X, then Y, then Z (degrees), padded to vec4s.
// The inverse of a rotation is its transpose, so the rows are the columns of the rotation.
function inverseRotationRows( degrees ) {
	const [ ax, ay, az ] = degrees.map( ( d ) => d * Math.PI / 180 );
	const cx = Math.cos( ax );
	const sx = Math.sin( ax );
	const cy = Math.cos( ay );
	const sy = Math.sin( ay );
	const cz = Math.cos( az );
	const sz = Math.sin( az );
	// R = Rz * Ry * Rx (X applied first), written out row by row
	const r = [
		[ cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx ],
		[ sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx ],
		[ -sy, cy * sx, cy * cx ],
	];
	// transpose
	return [
		r[ 0 ][ 0 ], r[ 1 ][ 0 ], r[ 2 ][ 0 ], 0,
		r[ 0 ][ 1 ], r[ 1 ][ 1 ], r[ 2 ][ 1 ], 0,
		r[ 0 ][ 2 ], r[ 1 ][ 2 ], r[ 2 ][ 2 ], 0,
	];
}

// A copy of the rock with every layer's seed shifted, so the same recipe gives a different
// rock (variant 0 is the rock itself). Used to make several versions of one rock for scatter.
export function rockVariant( rock, variant ) {
	const copy = JSON.parse( JSON.stringify( rock ) );
	forEachRockLayer( copy.layers, ( layer ) => {
		layer.seed = ( layer.seed || 0 ) + variant * 101;
	} );
	return copy;
}
