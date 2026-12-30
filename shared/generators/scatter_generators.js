// ---------------------------------------------------------------------------
// Scatter generators and influence volumes: what gets placed over the island, where,
// and how volumes change that locally. This file is the single description of every
// generator control: the island panel builds its sliders from GENERATOR_PARAMS, the
// packing below fills the GPU uniform from it in the same order, volumes override
// controls by its keys, and scatter/scatter.wgsl reads the values by index.
//
// The file (assets/terrain/generators.json) is plain JSON:
//	{
//		generators: [
//			{ name: 'Beach rocks', enabled: true, type: 'rock', seed: 1, variants: 2,
//			  pool: [ { file: 'beach_rock.json', weight: 1 }, ... ],      // assets/rocks files
//			                                    // (assets/plants files when type is 'plant')
//			  excludes: [ 'Boulders' ],     // keep away from what these generators placed
//			  params: { density: 2, min_spacing: 1, ... } },              // GENERATOR_PARAMS keys
//		],
//		volumes: [
//			{ name: 'Clearing', enabled: true, shape: 'sphere' | 'box',
//			  position: [ x, y, z ], size: [ x, y, z ], rotation: 0, falloff: 10,
//			  affects: [] (all generators) | [ 'Boulders', ... ],
//			  overrides: [ { param: 'density', mode: 'multiply' | 'set', value: 0 }, ... ] },
//		],
//	}
// Generators run in list order, so a generator can keep away from the ones above it.
// Density is objects per 100 m2; min spacing is the gap kept between neighbouring objects of the same
// generator, on top of a share of their sizes (so big objects keep further apart than small ones).
// Volumes apply in list order too (later ones on top), each fading out over its falloff.
// ---------------------------------------------------------------------------

// (at most 31: each generator marks the occupancy grid with its own bit, and bit 31 is the placed
// objects')
export const MAX_GENERATORS = 31;
export const MAX_POOL = 8;
export const MAX_VOLUMES = 32;
export const MAX_OVERRIDES = 8;
export const GENERATOR_FLOATS = 64;          // params block of GenInfo in scatter.wgsl
export const VOLUME_FLOATS = 44;             // Volume in scatter.wgsl (11 vec4s)
export const VOLUME_SHAPES = [ 'sphere', 'box' ];
export const OVERRIDE_MODES = [ 'multiply', 'set' ];
export const GENERATOR_TYPES = [ 'rock', 'plant' ];   // what a generator's pool picks from

// Generator controls, in GPU slot order: [ key, label, min, max, step, default, section, local ].
// local = false: the control cannot be overridden by volumes.
// Pool weights are not listed here; they follow at WEIGHT_SLOT (one per pool entry).
export const GENERATOR_PARAMS = [
	// placement
	[ 'density', 'Density (per 100 m\u00b2)', 0, 300, 0.05, 6, 'Placement', true ],
	[ 'min_spacing', 'Min spacing (gap)', 0, 12, 0.02, 0.4, 'Placement', true ],
	[ 'clumping', 'Clumping', 0, 1, 0.01, 0.3, 'Placement', true ],
	[ 'clump_size', 'Clump size', 1, 160, 0.5, 16, 'Placement', true ],
	// size and look
	[ 'scale_min', 'Scale min', 0.05, 10, 0.01, 0.6, 'Size and look', true ],
	[ 'scale_max', 'Scale max', 0.05, 10, 0.01, 1.2, 'Size and look', true ],
	[ 'scale_bias', 'Small bias', 0.2, 5, 0.01, 1.5, 'Size and look', true ],
	[ 'tilt', 'Random tilt', 0, 90, 1, 10, 'Size and look', true ],
	[ 'align', 'Align to surface', 0, 1, 0.01, 0.7, 'Size and look', true ],
	[ 'sink_min', 'Sink min (x size)', 0, 1, 0.01, 0.1, 'Size and look', true ],
	[ 'sink_max', 'Sink max (x size)', 0, 1, 0.01, 0.3, 'Size and look', true ],
	[ 'brightness', 'Brightness variation', 0, 1, 0.01, 0.15, 'Size and look', true ],
	[ 'tint_r', 'Tint red', 0, 2, 0.01, 1, 'Size and look', true ],
	[ 'tint_g', 'Tint green', 0, 2, 0.01, 1, 'Size and look', true ],
	[ 'tint_b', 'Tint blue', 0, 2, 0.01, 1, 'Size and look', true ],
	[ 'tint_amount', 'Tint amount', 0, 1, 0.01, 0, 'Size and look', true ],
	// where: height, slope and distance from the shore ranges, each with a soft edge
	[ 'height_min', 'Height min', -32, 100, 0.2, 0.2, 'Where', true ],
	[ 'height_max', 'Height max', -32, 100, 0.2, 100, 'Where', true ],
	[ 'height_fade', 'Height fade', 0, 20, 0.05, 0.4, 'Where', true ],
	[ 'slope_min', 'Slope min', 0, 90, 0.5, 0, 'Where', true ],
	[ 'slope_max', 'Slope max', 0, 90, 0.5, 45, 'Where', true ],
	[ 'slope_fade', 'Slope fade', 0, 30, 0.5, 5, 'Where', true ],
	[ 'shore_min', 'Shore distance min', -200, 200, 0.5, -200, 'Where', true ],
	[ 'shore_max', 'Shore distance max', -200, 200, 0.5, 200, 'Where', true ],
	[ 'shore_fade', 'Shore fade', 0, 40, 0.2, 2, 'Where', true ],
	// where: noise mask and terrain masks
	[ 'noise_amount', 'Noise mask', 0, 1, 0.01, 0, 'Masks', true ],
	[ 'noise_scale', 'Noise size', 2, 200, 0.5, 32, 'Masks', true ],
	[ 'noise_threshold', 'Noise threshold', 0, 1, 0.01, 0.5, 'Masks', true ],
	[ 'wetness', 'Prefer wet', -1, 1, 0.01, 0, 'Masks', true ],
	[ 'flow', 'Prefer water flow', -1, 1, 0.01, 0, 'Masks', true ],
	[ 'curvature', 'Prefer ridges (+) / hollows (-)', -1, 1, 0.01, 0, 'Masks', true ],
	// other
	[ 'clearance', 'Clearance from excluded', 0, 8, 0.05, 0.4, 'Other', true ],
	[ 'draw_distance', 'Draw distance', 8, 4000, 4, 320, 'Other', true ],
	// (added after the first version, so it sits at the end to keep the earlier slots)
	[ 'face_downslope', 'Face downslope', 0, 1, 0.01, 0, 'Size and look', true ],
	[ 'reef', 'Reef (+ on it, - off it)', -1, 1, 0.01, 0, 'Masks', true ],
	[ 'surface_clearance', 'Stay below surface (m)', 0, 6, 0.1, 1, 'Where', true ],
	[ 'face_water', 'Face the water', 0, 1, 0.01, 0, 'Size and look', true ],
	[ 'hue_variation', 'Hue variation (degrees)', 0, 60, 0.5, 0, 'Size and look', true ],
	[ 'saturation_variation', 'Saturation variation', 0, 1, 0.01, 0, 'Size and look', true ],
	[ 'saturation', 'Saturation', 0, 2, 0.01, 1, 'Size and look', true ],
	[ 'noise_softness', 'Noise edge softness', 0, 0.5, 0.01, 0.08, 'Masks', true ],
	[ 'cliff_reach', 'Near cliffs (m, 0 = anywhere)', 0, 20, 0.1, 0, 'Where', true ],
	[ 'cliff_hug', 'Hug the cliff', 0, 1, 0.01, 0.5, 'Where', true ],
];
export const WEIGHT_SLOT = GENERATOR_PARAMS.length;   // pool weights start here

// Every key a volume can override, with its GPU slot: the local GENERATOR_PARAMS, then one
// weight per pool entry ('weight_0' ... 'weight_7').
export function overridableParams() {
	const list = [];
	GENERATOR_PARAMS.forEach( ( param, slot ) => {
		if ( param[ 7 ] ) {
			list.push( { key: param[ 0 ], label: param[ 1 ], slot: slot } );
		}
	} );
	for ( let i = 0; i < MAX_POOL; i++ ) {
		list.push( { key: 'weight_' + i, label: 'Pool weight ' + ( i + 1 ), slot: WEIGHT_SLOT + i } );
	}
	return list;
}

// A new generator with default settings, placing the given rock (or plant) file.
export function createGenerator( name, file, object_type = 'rock' ) {
	const params = {};
	for ( const param of GENERATOR_PARAMS ) {
		params[ param[ 0 ] ] = param[ 5 ];
	}
	return {
		name: name,
		enabled: true,
		type: object_type,
		seed: 1,
		variants: 2,
		pool: [ { file: file, weight: 1 } ],
		excludes: [],
		params: params,
	};
}

// A new volume (a sphere that thins everything out) at a position.
export function createVolume( name, position ) {
	return {
		name: name,
		enabled: true,
		shape: 'sphere',
		position: position.slice(),
		size: [ 12, 12, 12 ],
		rotation: 0,
		falloff: 4,
		affects: [],
		overrides: [ { param: 'density', mode: 'multiply', value: 0 } ],
	};
}

// Fills in anything a file saved by an older version is missing. Returns the data.
export function upgradeGenerators( data ) {
	data.generators = data.generators || [];
	data.volumes = data.volumes || [];
	for ( const generator of data.generators ) {
		const fresh = createGenerator( generator.name, '' );
		for ( const key of Object.keys( fresh ) ) {
			if ( generator[ key ] === undefined ) {
				generator[ key ] = fresh[ key ];
			}
		}
		// 'spacing' (a placement grid size) was replaced by 'min_spacing' (a real gap)
		if ( generator.params.spacing !== undefined ) {
			delete generator.params.spacing;
		}
		for ( const key of Object.keys( fresh.params ) ) {
			if ( generator.params[ key ] === undefined ) {
				generator.params[ key ] = fresh.params[ key ];
			}
		}
	}
	for ( const volume of data.volumes ) {
		const fresh = createVolume( volume.name, [ 0, 0, 0 ] );
		for ( const key of Object.keys( fresh ) ) {
			if ( volume[ key ] === undefined ) {
				volume[ key ] = fresh[ key ];
			}
		}
	}
	return data;
}

// The key a pool entry's meshes are known by in the built assets: rock files by their name (placed
// objects use those too), plant files with 'plant:' in front, so a rock and a plant may share a name.
export function poolKey( generator, file ) {
	return generator.type === 'plant' ? 'plant:' + file : file;
}

// The generator's params block (GENERATOR_FLOATS floats): GENERATOR_PARAMS in order, then the
// pool weights (unused pool slots stay 0).
export function packGeneratorParams( generator ) {
	const data = new Float32Array( GENERATOR_FLOATS );
	GENERATOR_PARAMS.forEach( ( param, slot ) => {
		data[ slot ] = generator.params[ param[ 0 ] ];
	} );
	generator.pool.slice( 0, MAX_POOL ).forEach( ( entry, i ) => {
		data[ WEIGHT_SLOT + i ] = entry.weight;
	} );
	return data;
}

// All enabled volumes, packed for scatter.wgsl (VOLUME_FLOATS each):
//	[ 0..3 ]   shape, override count, affects mask (one bit per generator index), unused  (as u32)
//	[ 4..7 ]   position xyz, falloff
//	[ 8..11 ]  half size xyz (a sphere uses x as its radius), rotation around y (radians)
//	[ 12.. ]   overrides, one vec4 each: param slot, mode (0 multiply, 1 set), value, unused
// Returns { data, count }.
export function packVolumes( data, generator_names ) {
	const packed = new Float32Array( MAX_VOLUMES * VOLUME_FLOATS );
	const as_uint = new Uint32Array( packed.buffer );
	const slots = {};
	for ( const param of overridableParams() ) {
		slots[ param.key ] = param.slot;
	}
	let count = 0;
	for ( const volume of data.volumes ) {
		if ( !volume.enabled || count >= MAX_VOLUMES ) {
			continue;
		}
		// which generators it affects: all, or the named ones
		let mask = 0;
		if ( volume.affects.length === 0 ) {
			mask = 0xffffffff;
		} else {
			generator_names.forEach( ( name, index ) => {
				if ( volume.affects.includes( name ) ) {
					mask |= ( 1 << index );
				}
			} );
		}
		const overrides = volume.overrides.filter( ( item ) => slots[ item.param ] !== undefined ).slice( 0, MAX_OVERRIDES );
		const base = count * VOLUME_FLOATS;
		as_uint[ base + 0 ] = Math.max( 0, VOLUME_SHAPES.indexOf( volume.shape ) );
		as_uint[ base + 1 ] = overrides.length;
		as_uint[ base + 2 ] = mask >>> 0;
		packed.set( [ volume.position[ 0 ], volume.position[ 1 ], volume.position[ 2 ], volume.falloff ], base + 4 );
		packed.set( [ volume.size[ 0 ], volume.size[ 1 ], volume.size[ 2 ], volume.rotation * Math.PI / 180 ], base + 8 );
		overrides.forEach( ( item, i ) => {
			packed.set( [ slots[ item.param ], Math.max( 0, OVERRIDE_MODES.indexOf( item.mode ) ), item.value, 0 ], base + 12 + i * 4 );
		} );
		count++;
	}
	return { data: packed, count: count };
}

// The largest value a control can reach anywhere: the generator's own value, raised by any enabled
// volume that affects this generator. Overlapping volumes stack, so this is an upper bound: the
// highest base or set value, times every multiply above 1. Placement sizes its grid from this.
export function maxParamValue( data, generator, key ) {
	let highest = generator.params[ key ];
	let multiplier = 1;
	for ( const volume of data.volumes ) {
		if ( !volume.enabled ) {
			continue;
		}
		if ( volume.affects.length > 0 && !volume.affects.includes( generator.name ) ) {
			continue;
		}
		for ( const item of volume.overrides ) {
			if ( item.param !== key ) {
				continue;
			}
			if ( item.mode === 'multiply' ) {
				multiplier *= Math.max( item.value, 1 );
			} else {
				highest = Math.max( highest, item.value );
			}
		}
	}
	return highest * multiplier;
}

// ---- placed objects ----
// One-off objects (the arch, sea stacks, landmarks), each a rock file at a chosen spot, saved in
// assets/terrain/placed_objects.json as { objects: [ ... ] }. They are written into the instance
// list before the generators run, and keep every generator out of their clear radius.
//	{ name, enabled, file, position: [ x, y, z ], turn, tilt_x, tilt_z (degrees), scale,
//	  on_ground (stand on the terrain under the position; y is then ignored), sink (metres),
//	  clear_radius (metres) }

export const MAX_PLACED = 64;
export const PLACED_FLOATS = 16;   // PlacedObject in scatter.wgsl (4 vec4s)

export function createPlacedObject( name, file, position ) {
	return {
		name: name,
		enabled: true,
		file: file,
		position: position.slice(),
		turn: 0,
		tilt_x: 0,
		tilt_z: 0,
		scale: 1,
		on_ground: true,
		sink: 0.5,
		clear_radius: 15,
	};
}

// Fills in anything a file saved by an older version is missing. Returns the data.
export function upgradePlacedObjects( data ) {
	data.objects = data.objects || [];
	for ( const object of data.objects ) {
		const fresh = createPlacedObject( object.name, object.file, [ 0, 0, 0 ] );
		for ( const key of Object.keys( fresh ) ) {
			if ( object[ key ] === undefined ) {
				object[ key ] = fresh[ key ];
			}
		}
	}
	return data;
}

// The enabled placed objects whose rock is built, packed for scatter.wgsl:
//	[ 0..3 ]   position xyz, on ground (1 / 0)
//	[ 4..7 ]   turn, tilt x, tilt z (radians), scale
//	[ 8..11 ]  mesh index, bounding radius, lowest point y (rock space), clear radius
//	[ 12..15 ] sink, unused...
// pool_meshes: rock file -> { first, radius, bottom } (from the built assets). Returns { data, count }.
export function packPlacedObjects( objects, pool_meshes ) {
	const packed = new Float32Array( MAX_PLACED * PLACED_FLOATS );
	const to_radians = Math.PI / 180;
	let count = 0;
	for ( const object of objects ) {
		const mesh = pool_meshes[ object.file ];
		if ( !object.enabled || !mesh || count >= MAX_PLACED ) {
			continue;
		}
		const base = count * PLACED_FLOATS;
		packed.set( [ object.position[ 0 ], object.position[ 1 ], object.position[ 2 ], object.on_ground ? 1 : 0 ], base );
		packed.set( [ object.turn * to_radians, object.tilt_x * to_radians, object.tilt_z * to_radians, object.scale ], base + 4 );
		packed.set( [ mesh.first, mesh.radius, mesh.bottom, object.clear_radius ], base + 8 );
		packed.set( [ object.sink, 0, 0, 0 ], base + 12 );
		count++;
	}
	return { data: packed, count: count };
}
