// ---------------------------------------------------------------------------
// Material definitions: the layer types, blend modes and stacks a material is
// built from. This table is the single description of every layer type: the
// editor builds its controls from it, the evaluator packs GPU parameters from it,
// and the shader (material/material_layer.wgsl) switches on its ids.
//
// A material is plain JSON:
//	{
//		name: 'sand',
//		tile_size: 2,                     // metres covered by one tile in the world
//		stacks: {
//			height: { layers: [ layer, ... ] },
//			albedo: { layers: [ ... ] },
//			...                               // plus any helper stacks
//		},
//	}
// A layer:
//	{ type: 'fractal', name: 'Big shapes', enabled: true, blend: 'normal', opacity: 1,
//	  mask: null | 'stack name', mask_invert: false, input: null | 'stack name',
//	  colour_a: '#000000', colour_b: '#ffffff', seed: 0, params: { scale: 8, ... },
//	  adjust: { in_low, in_high, gamma, out_low, out_high, invert, blur, warp, warp_scale } }   // applied to this layer only
// A group is a layer of type 'group' with its own `layers` list. Its layers are built
// like a small stack of their own (starting from black), so filters inside a group only
// affect the group; the result then blends in with the group's blend, opacity, mask and adjust.
// ---------------------------------------------------------------------------

// Stacks every material has, in display order, with the value they start from (linear RGB).
export const CORE_STACKS = [
	{ name: 'height', clear: [ 0, 0, 0 ] },
	{ name: 'albedo', clear: [ 0.5, 0.5, 0.5 ] },
	{ name: 'roughness', clear: [ 0.8, 0.8, 0.8 ] },
	{ name: 'metallic', clear: [ 0, 0, 0 ] },
	{ name: 'normal', clear: [ 0.5, 0.5, 1 ] },
	{ name: 'ao', clear: [ 1, 1, 1 ] },
];
export const HELPER_STACK_CLEAR = [ 0, 0, 0 ];

// Blend modes, in shader id order.
export const BLEND_MODES = [
	'normal',
	'multiply',
	'screen',
	'overlay',
	'add',
	'subtract',
	'min',
	'max',
	'height',          // the layer shows where it is higher than what is below (piles, fills)
	'normal detail',   // combines two normal maps (whiteout blend)
];

// Layer types. id = shader switch value; category decides where it appears in the Add menu;
// colours = whether the layer uses colour_a / colour_b (generators map their 0..1 value
// from colour_a to colour_b); input = whether it reads another stack.
// params: [ name, label, min, max, step, default, choices ] in GPU slot order (20 slots max).
// When `choices` (a list of names) is given, the editor shows a dropdown and stores the index.
export const LAYER_TYPES = {
	// ---- generators ----
	solid: {
		id: 0, label: 'Solid colour', category: 'Generators', colours: true,
		params: [],
	},
	value: {
		id: 1, label: 'Value noise', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Scale', 1, 64, 1, 8 ],
		],
	},
	perlin: {
		id: 2, label: 'Perlin noise', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Scale', 1, 64, 1, 8 ],
		],
	},
	worley: {
		id: 3, label: 'Worley / cells', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Scale', 1, 64, 1, 8 ],
			[ 'jitter', 'Jitter', 0, 1, 0.01, 1 ],
			[ 'mode', 'Mode', 0, 3, 1, 0, [ 'F1 (distance)', 'F2', 'Edges (F2 - F1)', 'Cell id' ] ],
		],
	},
	gabor: {
		id: 4, label: 'Gabor (directional)', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Scale', 1, 64, 1, 4 ],
			[ 'frequency', 'Frequency', 0.5, 8, 0.01, 3 ],
			[ 'angle', 'Angle', 0, 180, 1, 0 ],
			[ 'anisotropy', 'Anisotropy', 0, 1, 0.01, 1 ],
		],
	},
	fractal: {
		id: 5, label: 'Fractal noise', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Scale', 1, 64, 1, 4 ],
			[ 'base', 'Base noise', 0, 2, 1, 1, [ 'Value', 'Perlin', 'Worley' ] ],
			[ 'fractal', 'Type', 0, 3, 1, 0, [ 'fBm', 'Ridged', 'Billow', 'Hybrid multifractal' ] ],
			[ 'octaves', 'Octaves', 1, 10, 1, 6 ],
			[ 'lacunarity', 'Lacunarity', 1, 4, 1, 2 ],
			[ 'gain', 'Gain', 0, 1, 0.01, 0.5 ],
			[ 'warp', 'Domain warp', 0, 4, 0.01, 0 ],
			[ 'contrast', 'Contrast', 0, 4, 0.01, 1 ],
			[ 'stretch', 'Stretch', 1, 32, 0.1, 1 ],
			[ 'stretch_way', 'Stretch direction', 0, 1, 1, 0, [ 'Sideways (layer lines)', 'Upright' ] ],
		],
	},
	gaussian: {
		id: 6, label: 'Gaussian blobs', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Scale', 1, 64, 1, 8 ],
			[ 'contrast', 'Contrast', 0, 6, 0.01, 2.5 ],
		],
	},
	blue_noise: {
		id: 7, label: 'Blue noise (grain)', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Grains per tile', 16, 2048, 1, 512 ],
		],
	},
	scatter: {
		id: 8, label: 'Scatter shapes', category: 'Generators', colours: true,
		params: [
			[ 'scale', 'Grid cells', 1, 128, 1, 12 ],
			[ 'shape', 'Shape', 0, 5, 1, 3, [ 'Dot', 'Disc', 'Streak', 'Pebble', 'Leaf', 'Polygon' ] ],
			[ 'density', 'Density', 0, 1, 0.01, 0.8 ],
			[ 'size_min', 'Size min', 0.05, 2, 0.01, 0.5 ],
			[ 'size_max', 'Size max', 0.05, 2, 0.01, 0.9 ],
			[ 'rotation', 'Random rotation', 0, 1, 0.01, 1 ],
			[ 'value_min', 'Value min', 0, 1, 0.01, 0.6 ],
			[ 'value_max', 'Value max', 0, 1, 0.01, 1 ],
			[ 'elongation', 'Elongation', 1, 8, 0.01, 1 ],
			[ 'jitter', 'Jitter', 0, 1, 0.01, 1 ],
			[ 'angle', 'Angle', -180, 180, 1, 0 ],
			[ 'sides', 'Polygon sides', 3, 8, 1, 5 ],
			[ 'bevel', 'Polygon bevel', 0.01, 1, 0.01, 0.4 ],
			[ 'irregular', 'Polygon irregularity', 0, 1, 0.01, 0.5 ],
			[ 'tilt', 'Tilt', 0, 1, 0.01, 0 ],
			[ 'stretch', 'Grid stretch (upright)', 1, 8, 0.1, 1 ],
		],
	},
	// ---- inputs ----
	// reads the bottom scatter layer of another stack (see the evaluator), so it always matches it
	scatter_info: {
		id: 9, label: 'Shape info (per shape)', category: 'Inputs', input: true, colours: true,
		params: [
			[ 'show', 'Give every shape', 0, 2, 1, 0, [ 'A random value', 'A slope of its own', 'Its distance from the seams' ] ],
			[ 'spread', 'Seam distance strength', 0.5, 20, 0.1, 4 ],
		],
	},
	stack_input: {
		id: 30, label: 'Stack input', category: 'Inputs', input: true,
		params: [],
	},
	// ---- group (made with the Group button, not the Add menu) ----
	group: {
		id: 40, label: 'Group', category: 'Group',
		params: [],
	},
	// ---- filters (they work on everything below them in the stack) ----
	levels: {
		id: 20, label: 'Levels', category: 'Filters',
		params: [
			[ 'in_low', 'In low', 0, 1, 0.01, 0 ],
			[ 'in_high', 'In high', 0, 1, 0.01, 1 ],
			[ 'gamma', 'Gamma', 0.1, 4, 0.01, 1 ],
			[ 'out_low', 'Out low', 0, 1, 0.01, 0 ],
			[ 'out_high', 'Out high', 0, 1, 0.01, 1 ],
		],
	},
	curve: {
		id: 21, label: 'Contrast curve', category: 'Filters',
		params: [
			[ 'contrast', 'Contrast', 0, 6, 0.01, 1.5 ],
			[ 'pivot', 'Pivot', 0, 1, 0.01, 0.5 ],
		],
	},
	invert: {
		id: 29, label: 'Invert', category: 'Filters',
		params: [],
	},
	gradient_map: {
		id: 31, label: 'Gradient map', category: 'Filters', colours: true,
		params: [],
	},
	blur: {
		id: 22, label: 'Blur', category: 'Filters',
		params: [
			[ 'radius', 'Radius (px at 1024)', 0, 32, 0.1, 4 ],
		],
	},
	slope_blur: {
		id: 23, label: 'Slope blur', category: 'Filters', input: true, input_optional: true,
		params: [
			[ 'radius', 'Distance (px at 1024)', 0, 64, 0.1, 12 ],
			[ 'mode', 'Mode', 0, 2, 1, 0, [ 'Blur', 'Min (eats edges away)', 'Max (grows edges)' ] ],
			[ 'samples', 'Samples', 4, 64, 1, 16 ],
			[ 'input_strength', 'Input slope strength', 0, 20, 0.1, 4 ],
		],
	},
	warp: {
		id: 24, label: 'Warp', category: 'Filters', input: true, input_optional: true,
		params: [
			[ 'intensity', 'Intensity (px at 1024)', 0, 64, 0.1, 8 ],
			[ 'scale', 'Warp scale', 1, 32, 1, 6 ],
			[ 'mode', 'Direction from', 0, 2, 1, 0, [ 'Noise', 'Input stack: along its slope', 'Input stack: across its slope', 'Input stack: its value, along the angle' ] ],
			[ 'angle', 'Angle', -180, 180, 1, 90 ],
		],
	},
	edge_detect: {
		id: 25, label: 'Edge detect', category: 'Filters',
		params: [
			[ 'strength', 'Strength', 0, 20, 0.01, 4 ],
		],
	},
	normal_from_height: {
		id: 26, label: 'Normal from height', category: 'Filters',
		params: [
			[ 'strength', 'Strength', 0, 20, 0.01, 4 ],
		],
	},
	curvature: {
		id: 27, label: 'Curvature', category: 'Filters',
		params: [
			[ 'radius', 'Radius (px at 1024)', 1, 32, 0.1, 3 ],
			[ 'strength', 'Strength', 0, 20, 0.01, 4 ],
		],
	},
	fill: {
		id: 32, label: 'Fill (settled sand)', category: 'Filters',
		params: [
			[ 'radius', 'Smoothness (px at 1024)', 1, 64, 0.1, 20 ],
			[ 'depth', 'Below the surface', 0, 0.5, 0.005, 0.05 ],
			[ 'ledge', 'Gather on ledges (px at 1024)', 0, 64, 0.1, 10 ],
			[ 'angle', 'Downhill angle', -180, 180, 1, -90 ],
			[ 'level', 'Fill everything below', 0, 1, 0.005, 0 ],
		],
	},
	ao_from_height: {
		id: 28, label: 'AO from height', category: 'Filters',
		params: [
			[ 'radius', 'Radius (px at 1024)', 1, 64, 0.1, 16 ],
			[ 'strength', 'Height strength', 0, 20, 0.01, 4 ],
		],
	},
};

// A new layer of the given type with default settings.
export function createLayer( layer_type ) {
	const info = LAYER_TYPES[ layer_type ];
	const params = {};
	for ( const param of info.params ) {
		params[ param[ 0 ] ] = param[ 5 ];
	}
	return {
		type: layer_type,
		name: info.label,
		enabled: true,
		blend: 'normal',
		opacity: 1,
		mask: null,
		mask_invert: false,
		input: null,
		colour_a: '#000000',
		colour_b: '#ffffff',
		seed: 0,
		params: params,
		adjust: createAdjust(),
	};
}

// Neutral per-layer adjustments (no change).
export function createAdjust() {
	return { in_low: 0, in_high: 1, gamma: 1, out_low: 0, out_high: 1, invert: false, blur: 0, warp: 0, warp_scale: 6 };
}

// True when a layer's adjustments would change nothing (so the evaluator can skip them).
export function isNeutralAdjust( adjust ) {
	if ( !adjust ) {
		return true;
	}
	return adjust.in_low === 0 && adjust.in_high === 1 && adjust.gamma === 1 && adjust.out_low === 0 && adjust.out_high === 1 && !adjust.invert && adjust.blur === 0 && !adjust.warp;
}

// A new group holding the given layers.
export function createGroup( layers ) {
	const group = createLayer( 'group' );
	group.layers = layers;
	group.collapsed = false;
	return group;
}

// Fills in anything a material saved by an older version is missing (new parameters,
// per-layer adjustments, group fields), so every layer has every setting. Returns the material.
export function upgradeMaterial( material ) {
	if ( material.tile_size === undefined ) {
		material.tile_size = 2;
	}
	for ( const stack of Object.values( material.stacks ) ) {
		forEachLayer( stack.layers, ( layer ) => {
			const info = LAYER_TYPES[ layer.type ];
			layer.params = layer.params || {};
			for ( const param of info.params ) {
				if ( layer.params[ param[ 0 ] ] === undefined ) {
					layer.params[ param[ 0 ] ] = param[ 5 ];
				}
			}
			layer.adjust = Object.assign( createAdjust(), layer.adjust || {} );
			if ( layer.seed === undefined ) {
				layer.seed = 0;
			}
			if ( layer.type === 'group' && !layer.layers ) {
				layer.layers = [];
			}
		} );
	}
	return material;
}

// Calls fn( layer ) for every layer, including layers inside groups.
export function forEachLayer( layers, fn ) {
	for ( const layer of layers ) {
		fn( layer );
		if ( layer.type === 'group' ) {
			forEachLayer( layer.layers, fn );
		}
	}
}

// A new material with the core stacks: flat grey, normal and AO derived from height.
export function createMaterial( name ) {
	const stacks = {};
	for ( const stack of CORE_STACKS ) {
		stacks[ stack.name ] = { layers: [] };
	}
	const normal_input = createLayer( 'stack_input' );
	normal_input.input = 'height';
	normal_input.name = 'Height';
	stacks.normal.layers = [ normal_input, createLayer( 'normal_from_height' ) ];
	const ao_input = createLayer( 'stack_input' );
	ao_input.input = 'height';
	ao_input.name = 'Height';
	stacks.ao.layers = [ ao_input, createLayer( 'ao_from_height' ) ];
	return { name: name, tile_size: 2, stacks: stacks };
}

// The start value of a stack (core stacks have their own, helper stacks start black).
export function stackClearValue( stack_name ) {
	const core = CORE_STACKS.find( ( stack ) => stack.name === stack_name );
	return core ? core.clear : HELPER_STACK_CLEAR;
}

// Stack names in an order where every stack comes after the stacks it reads
// (through Stack Input layers or masks). Throws a readable error on a circular reference.
export function sortStacks( material ) {
	const names = Object.keys( material.stacks );
	const order = [];
	const state = {};   // undefined = not visited, 'visiting', 'done'

	function visit( name, path ) {
		if ( state[ name ] === 'done' ) {
			return;
		}
		if ( state[ name ] === 'visiting' ) {
			throw new Error( 'Circular stack reference: ' + path.concat( name ).join( ' -> ' ) );
		}
		state[ name ] = 'visiting';
		const stack = material.stacks[ name ];
		const references = [];
		forEachLayer( stack.layers, ( layer ) => {
			if ( layer.enabled ) {
				references.push( layer.input, layer.mask );
			}
		} );
		for ( const reference of references ) {
			if ( !reference ) {
				continue;
			}
			if ( !material.stacks[ reference ] ) {
				throw new Error( `Stack '${ name }' refers to a missing stack '${ reference }'` );
			}
			visit( reference, path.concat( name ) );
		}
		state[ name ] = 'done';
		order.push( name );
	}

	for ( const name of names ) {
		visit( name, [] );
	}
	return order;
}

// '#rrggbb' (sRGB, as colour pickers use) to linear RGB 0..1.
export function hexToLinear( hex ) {
	const value = parseInt( hex.slice( 1 ), 16 );
	const channels = [ ( value >> 16 ) & 255, ( value >> 8 ) & 255, value & 255 ];
	return channels.map( ( c ) => {
		const s = c / 255;
		return s <= 0.04045 ? s / 12.92 : Math.pow( ( s + 0.055 ) / 1.055, 2.4 );
	} );
}
