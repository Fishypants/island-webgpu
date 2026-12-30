// ---------------------------------------------------------------------------
// The island's "Generators", "Influence volumes" and "Placed objects" panel sections.
// Edits change state.scatter_data (generators and volumes from assets/terrain/generators.json,
// plus .placed, the objects from assets/terrain/placed_objects.json) and set:
//	state.scatter_place_dirty    placement runs again on the next frame (fast)
//	state.scatter_assets_dirty   rock / plant meshes and materials are rebuilt first (pool or variants changed)
// A generator places rocks or plants (its type); its pool picks from assets/rocks or assets/plants.
// The frame loop in main.js does the work, so dragging a slider re-places live.
//
// Volumes and placed objects are positioned with the mouse: "Place with mouse" sets
// state.placing to 'volume' or 'object', then a click on the terrain (handled in main.js)
// calls placeAtPoint.
// ---------------------------------------------------------------------------

import { addFrame, addItemList, addSlider, addCheckbox, addSelect } from '../shared/panel.js';
import { GENERATOR_PARAMS, GENERATOR_TYPES, MAX_GENERATORS, MAX_POOL, MAX_VOLUMES, MAX_OVERRIDES, MAX_PLACED, VOLUME_SHAPES, OVERRIDE_MODES, overridableParams, createGenerator, createVolume, createPlacedObject } from '../shared/generators/scatter_generators.js';
import { listLibrary, saveAsset } from '../editors/framework/file_io.js';

const SECTIONS = [ 'Placement', 'Size and look', 'Where', 'Masks', 'Other' ];

// Builds the three frames into `parent` (the panel's Objects tab).
export async function buildScatterPanel( state, parent ) {
	state.ui_scatter = {
		generator: 0,          // selected generator index
		volume: 0,             // selected volume index
		object: 0,             // selected placed object index
		rock_files: [],
		plant_files: [],
	};
	state.show_volumes = true;
	state.placing = null;   // 'volume' or 'object' while "Place with mouse" is on
	// the frames first (so their order does not depend on the file list loading)
	state.ui_scatter.gen_section = addFrame( parent, 'Generators' );
	state.ui_scatter.volume_section = addFrame( parent, 'Influence volumes', { open: false } );
	state.ui_scatter.object_section = addFrame( parent, 'Placed objects', { open: false } );
	state.ui_scatter.rock_files = await listLibrary( 'rocks' );
	state.ui_scatter.plant_files = await listLibrary( 'plants' );
	refreshGeneratorSection( state );
	refreshVolumeSection( state );
	refreshObjectSection( state );
}

// ---- small helpers ----

function addNote( section, text ) {
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = text;
	section.appendChild( note );
	return note;
}

// A row of small buttons: [ [ label, on_click ], ... ]. Returns the buttons by label.
function addButtonRow( section, buttons ) {
	const row = document.createElement( 'div' );
	row.className = 'button-row';
	const made = {};
	for ( const [ label, on_click ] of buttons ) {
		const button = document.createElement( 'button' );
		button.textContent = label;
		button.addEventListener( 'click', on_click );
		row.appendChild( button );
		made[ label ] = button;
	}
	section.appendChild( row );
	return made;
}

// A collapsible group: a frame inside the section (it remembers whether it was open).
function addGroup( state, section, title, open = false ) {
	return addFrame( section, title, { open: open } );
}

// A name not used by any item yet: 'Generator 3', 'Volume 2'...
function freshName( items, base ) {
	let n = items.length + 1;
	while ( items.some( ( item ) => item.name === base + ' ' + n ) ) {
		n++;
	}
	return base + ' ' + n;
}

function setStatusText( state, text ) {
	if ( state.ui_scatter.status ) {
		state.ui_scatter.status.textContent = text;
	}
}

// Called by main.js after placement, to show how many objects were placed.
export function showScatterCount( state, result ) {
	const overflow = result.overflow ? '  (limit reached: lower densities)' : '';
	setStatusText( state, `${ result.placed.toLocaleString() } objects placed${ overflow }` );
}

function placeAgain( state ) {
	state.scatter_place_dirty = true;
}

function rebuildAssets( state ) {
	state.scatter_assets_dirty = true;
	state.scatter_place_dirty = true;
}

// ---- generators ----

function refreshGeneratorSection( state ) {
	const section = state.ui_scatter.gen_section;
	const data = state.scatter_data;
	const generators = data.generators;
	section.innerHTML = '';
	state.ui_scatter.generator = Math.min( state.ui_scatter.generator, generators.length - 1 );
	const index = state.ui_scatter.generator;
	const generator = generators[ index ];

	// the list: click to select, tick to enable, double-click to rename
	addItemList( section, {
		items: generators,
		selected: index,
		name: ( item ) => item.name,
		is_enabled: ( item ) => item.enabled,
		on_select: ( i ) => { state.ui_scatter.generator = i; refreshGeneratorSection( state ); },
		on_toggle: ( i, enabled ) => { generators[ i ].enabled = enabled; rebuildAssets( state ); },
		on_rename: ( i, name ) => renameGenerator( state, i, name ),
		on_add: () => {
			if ( generators.length >= MAX_GENERATORS ) {
				alert( `The island can have at most ${ MAX_GENERATORS } generators.` );
				return;
			}
			generators.push( createGenerator( freshName( generators, 'Generator' ), state.ui_scatter.rock_files[ 0 ] || 'boulder.json' ) );
			state.ui_scatter.generator = generators.length - 1;
			refreshAll( state );
			rebuildAssets( state );
		},
		on_duplicate: ( i ) => {
			if ( generators.length >= MAX_GENERATORS ) {
				alert( `The island can have at most ${ MAX_GENERATORS } generators.` );
				return;
			}
			const copy = JSON.parse( JSON.stringify( generators[ i ] ) );
			copy.name = freshName( generators, generators[ i ].name + ' copy' );
			generators.splice( i + 1, 0, copy );
			state.ui_scatter.generator = i + 1;
			refreshAll( state );
			rebuildAssets( state );
		},
		on_remove: ( i ) => {
			if ( !confirm( `Remove the generator '${ generators[ i ].name }'?` ) ) {
				return;
			}
			generators.splice( i, 1 );
			refreshAll( state );
			rebuildAssets( state );
		},
		on_move: ( i, direction ) => moveGenerator( state, i, direction ),
	} );
	if ( !generator ) {
		addNote( section, 'No generators. Add one to scatter rocks or plants over the island.' );
		addSaveRow( state, section );
		return;
	}
	addNote( section, 'Generators run top to bottom, so one can keep away from the objects of those above it.' );
	// what it places: rocks or plants (switching starts the pool over, with settings that suit them)
	addSelect( section, {
		label: 'Places',
		options: GENERATOR_TYPES,
		value: generator.type,
		on_change: ( v ) => {
			generator.type = v;
			const type_files = v === 'plant' ? state.ui_scatter.plant_files : state.ui_scatter.rock_files;
			generator.pool = [ { file: type_files[ 0 ] || '', weight: 1 } ];
			if ( v === 'plant' ) {
				Object.assign( generator.params, { align: 0, tilt: 5, sink_min: 0, sink_max: 0, scale_min: 0.8, scale_max: 1.2, min_spacing: 0.2 } );
			}
			refreshGeneratorSection( state );
			rebuildAssets( state );
		},
	} );
	addSlider( section, { label: 'Seed', min: 0, max: 100, step: 1, value: generator.seed, on_change: ( v ) => { generator.seed = v; placeAgain( state ); } } );
	addSlider( section, { label: 'Variants per object', min: 1, max: 3, step: 1, value: generator.variants, on_change: ( v ) => { generator.variants = v; rebuildAssets( state ); } } );

	// the object pool
	const pool = addGroup( state, section, 'Objects' );
	const is_plant = generator.type === 'plant';
	const files = is_plant ? state.ui_scatter.plant_files : state.ui_scatter.rock_files;
	generator.pool.forEach( ( entry, i ) => {
		addSelect( pool, { label: ( is_plant ? 'Plant ' : 'Rock ' ) + ( i + 1 ), options: files, value: entry.file, on_change: ( v ) => { entry.file = v; rebuildAssets( state ); } } );
		addSlider( pool, { label: 'Weight', min: 0, max: 10, step: 0.1, value: entry.weight, on_change: ( v ) => { entry.weight = v; placeAgain( state ); } } );
	} );
	addButtonRow( pool, [
		[ 'Add object', () => {
			if ( generator.pool.length < MAX_POOL ) {
				generator.pool.push( { file: files[ 0 ] || '', weight: 1 } );
				refreshGeneratorSection( state );
				rebuildAssets( state );
			}
		} ],
		[ 'Remove last', () => {
			if ( generator.pool.length > 1 ) {
				generator.pool.pop();
				refreshGeneratorSection( state );
				rebuildAssets( state );
			}
		} ],
	] );

	// keep away from other generators
	const others = generators.filter( ( item ) => item !== generator );
	if ( others.length > 0 ) {
		const keep = addGroup( state, section, 'Keep away from' );
		for ( const other of others ) {
			addCheckbox( keep, {
				label: other.name,
				value: generator.excludes.includes( other.name ),
				on_change: ( v ) => {
					generator.excludes = generator.excludes.filter( ( item ) => item !== other.name );
					if ( v ) {
						generator.excludes.push( other.name );
					}
					placeAgain( state );
				},
			} );
		}
		addNote( keep, 'Only generators above this one in the list have placed anything yet. Distance: Clearance (in Other).' );
	}

	// the controls, grouped by section
	for ( const group_name of SECTIONS ) {
		const group = addGroup( state, section, group_name, group_name === 'Placement' );
		for ( const param of GENERATOR_PARAMS ) {
			const [ key, label, min, max, step, , param_section ] = param;
			if ( param_section !== group_name ) {
				continue;
			}
			addSlider( group, {
				label: label,
				min: min,
				max: max,
				step: step,
				value: generator.params[ key ],
				on_change: ( v ) => {
					generator.params[ key ] = v;
					placeAgain( state );
				},
			} );
		}
	}
	addSaveRow( state, section );
}

// Renames a generator, keeping the other generators' "keep away from" and the volumes' "affects"
// lists pointing at it.
function renameGenerator( state, index, name ) {
	const data = state.scatter_data;
	const generator = data.generators[ index ];
	for ( const other of data.generators ) {
		other.excludes = other.excludes.map( ( item ) => item === generator.name ? name : item );
	}
	for ( const volume of data.volumes ) {
		volume.affects = volume.affects.map( ( item ) => item === generator.name ? name : item );
	}
	generator.name = name;
	refreshAll( state );
}

function moveGenerator( state, index, direction ) {
	const generators = state.scatter_data.generators;
	const target = index + direction;
	if ( target < 0 || target >= generators.length ) {
		return;
	}
	const [ moving ] = generators.splice( index, 1 );
	generators.splice( target, 0, moving );
	state.ui_scatter.generator = target;
	refreshAll( state );
	placeAgain( state );
}

// Status line plus Save / Reload objects buttons (under the generators).
function addSaveRow( state, section ) {
	state.ui_scatter.status = addNote( section, '' );
	addButtonRow( section, [
		[ 'Save generators', async () => {
			// placed objects live in their own file
			const data = { generators: state.scatter_data.generators, volumes: state.scatter_data.volumes };
			const result = await saveAsset( 'terrain', 'generators.json', data, true );
			setStatusText( state, result === 'saved' ? 'Saved assets/terrain/generators.json' : 'Downloaded generators.json (no local server)' );
		} ],
		[ 'Reload objects', async () => {
			// picks up rock and plant files changed in the Rock and Plant Editors
			state.ui_scatter.rock_files = await listLibrary( 'rocks' );
			state.ui_scatter.plant_files = await listLibrary( 'plants' );
			refreshAll( state );
			rebuildAssets( state );
		} ],
	] );
}

function refreshAll( state ) {
	refreshGeneratorSection( state );
	refreshVolumeSection( state );
	refreshObjectSection( state );
}

// ---- volumes ----

function refreshVolumeSection( state ) {
	const section = state.ui_scatter.volume_section;
	const data = state.scatter_data;
	const volumes = data.volumes;
	section.innerHTML = '';
	state.ui_scatter.volume = Math.min( state.ui_scatter.volume, volumes.length - 1 );
	const index = state.ui_scatter.volume;
	const volume = volumes[ index ];

	addItemList( section, {
		items: volumes,
		selected: index,
		name: ( item ) => item.name,
		is_enabled: ( item ) => item.enabled,
		on_select: ( i ) => { state.ui_scatter.volume = i; refreshVolumeSection( state ); },
		on_toggle: ( i, enabled ) => { volumes[ i ].enabled = enabled; placeAgain( state ); },
		on_rename: ( i, name ) => { volumes[ i ].name = name; refreshVolumeSection( state ); },
		on_add: () => {
			if ( volumes.length >= MAX_VOLUMES ) {
				return;
			}
			// starts where the camera looks; then click on the terrain to move it
			volumes.push( createVolume( freshName( volumes, 'Volume' ), state.camera_target || [ 0, 0, 0 ] ) );
			state.ui_scatter.volume = volumes.length - 1;
			state.placing = 'volume';
			refreshAll( state );
			placeAgain( state );
		},
		on_duplicate: ( i ) => {
			if ( volumes.length >= MAX_VOLUMES ) {
				return;
			}
			const copy = JSON.parse( JSON.stringify( volumes[ i ] ) );
			copy.name = freshName( volumes, volumes[ i ].name + ' copy' );
			volumes.splice( i + 1, 0, copy );
			state.ui_scatter.volume = i + 1;
			refreshVolumeSection( state );
			placeAgain( state );
		},
		on_remove: ( i ) => {
			if ( !confirm( `Remove the volume '${ volumes[ i ].name }'?` ) ) {
				return;
			}
			volumes.splice( i, 1 );
			refreshVolumeSection( state );
			placeAgain( state );
		},
		on_move: ( i, direction ) => {
			const [ moving ] = volumes.splice( i, 1 );
			volumes.splice( i + direction, 0, moving );
			state.ui_scatter.volume = i + direction;
			refreshVolumeSection( state );
			placeAgain( state );
		},
	} );
	const buttons = addButtonRow( section, [
		[ 'Place with mouse', () => {
			state.placing = state.placing === 'volume' ? null : 'volume';
			refreshAll( state );
		} ],
	] );
	buttons[ 'Place with mouse' ].classList.toggle( 'active', state.placing === 'volume' );
	addCheckbox( section, { label: 'Show outlines', value: state.show_volumes, on_change: ( v ) => { state.show_volumes = v; } } );
	if ( !volume ) {
		addNote( section, 'Volumes change generator controls inside them (fading out over their falloff): clear an area, thicken a patch, make rocks bigger...' );
		return;
	}
	addSelect( section, { label: 'Shape', options: VOLUME_SHAPES, value: volume.shape, on_change: ( v ) => { volume.shape = v; refreshVolumeSection( state ); placeAgain( state ); } } );

	// where and how big
	const shape = addGroup( state, section, 'Position and size' );
	const axes = [ 'X', 'Y', 'Z' ];
	state.ui_scatter.position_sliders = [];
	for ( let i = 0; i < 3; i++ ) {
		state.ui_scatter.position_sliders.push( addSlider( shape, {
			label: 'Position ' + axes[ i ],
			min: i === 1 ? -40 : -400,
			max: i === 1 ? 120 : 400,
			step: 0.2,
			value: volume.position[ i ],
			format: ( v ) => v.toFixed( 1 ) + ' m',
			on_change: ( v ) => { volume.position[ i ] = v; placeAgain( state ); },
		} ) );
	}
	const size_count = volume.shape === 'sphere' ? 1 : 3;
	for ( let i = 0; i < size_count; i++ ) {
		addSlider( shape, {
			label: volume.shape === 'sphere' ? 'Radius' : 'Half size ' + axes[ i ],
			min: 0.2,
			max: 240,
			step: 0.2,
			value: volume.size[ i ],
			format: ( v ) => v.toFixed( 1 ) + ' m',
			on_change: ( v ) => { volume.size[ i ] = v; placeAgain( state ); },
		} );
	}
	if ( volume.shape === 'box' ) {
		addSlider( shape, { label: 'Rotation', min: -180, max: 180, step: 1, value: volume.rotation, format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { volume.rotation = v; placeAgain( state ); } } );
	}
	addSlider( shape, { label: 'Falloff', min: 0, max: 80, step: 0.2, value: volume.falloff, format: ( v ) => v.toFixed( 1 ) + ' m', on_change: ( v ) => { volume.falloff = v; placeAgain( state ); } } );

	// which generators
	const affects = addGroup( state, section, 'Affects' );
	for ( const generator of data.generators ) {
		addCheckbox( affects, {
			label: generator.name,
			value: volume.affects.includes( generator.name ),
			on_change: ( v ) => {
				volume.affects = volume.affects.filter( ( item ) => item !== generator.name );
				if ( v ) {
					volume.affects.push( generator.name );
				}
				placeAgain( state );
			},
		} );
	}
	addNote( affects, 'None ticked = every generator.' );

	// what it changes
	const changes = addGroup( state, section, 'Overrides' );
	changes.open = true;
	const params = overridableParams();
	const labels = params.map( ( item ) => item.label );
	volume.overrides.forEach( ( item, i ) => {
		const param = params.find( ( candidate ) => candidate.key === item.param ) || params[ 0 ];
		addSelect( changes, { label: 'Control ' + ( i + 1 ), options: labels, value: param.label, on_change: ( v ) => { item.param = params[ labels.indexOf( v ) ].key; refreshVolumeSection( state ); placeAgain( state ); } } );
		addSelect( changes, { label: 'Mode', options: OVERRIDE_MODES, value: item.mode, on_change: ( v ) => { item.mode = v; refreshVolumeSection( state ); placeAgain( state ); } } );
		const range = overrideRange( item );
		addSlider( changes, { label: item.mode === 'multiply' ? 'Times' : 'Value', min: range[ 0 ], max: range[ 1 ], step: range[ 2 ], value: item.value, on_change: ( v ) => { item.value = v; placeAgain( state ); } } );
	} );
	addButtonRow( changes, [
		[ 'Add override', () => {
			if ( volume.overrides.length < MAX_OVERRIDES ) {
				volume.overrides.push( { param: 'density', mode: 'multiply', value: 1 } );
				refreshVolumeSection( state );
			}
		} ],
		[ 'Remove last', () => {
			volume.overrides.pop();
			refreshVolumeSection( state );
			placeAgain( state );
		} ],
	] );
	addNote( changes, 'Multiply: scales the generator\'s value (0 removes, 2 doubles). Set: blends to this value. Both fade out over the falloff.' );
}

// Slider range for an override: [ min, max, step ].
function overrideRange( item ) {
	if ( item.mode === 'multiply' ) {
		return [ 0, 5, 0.01 ];
	}
	if ( item.param.startsWith( 'weight_' ) ) {
		return [ 0, 10, 0.1 ];
	}
	const param = GENERATOR_PARAMS.find( ( candidate ) => candidate[ 0 ] === item.param );
	return [ param[ 2 ], param[ 3 ], param[ 4 ] ];
}

// Moves the selected volume or placed object (whichever "Place with mouse" is on for) to a
// picked terrain point (main.js calls this after a click).
export function placeAtPoint( state, point ) {
	if ( state.placing === 'object' ) {
		const object = state.scatter_data.placed[ state.ui_scatter.object ];
		if ( object ) {
			object.position = point.slice();
			refreshObjectSection( state );
			placeAgain( state );
		}
		return;
	}
	const volume = state.scatter_data.volumes[ state.ui_scatter.volume ];
	if ( !volume ) {
		return;
	}
	volume.position = point.slice();
	for ( let i = 0; i < 3; i++ ) {
		state.ui_scatter.position_sliders[ i ].set( point[ i ] );
	}
	placeAgain( state );
}

// ---- placed objects ----

function refreshObjectSection( state ) {
	const section = state.ui_scatter.object_section;
	const objects = state.scatter_data.placed;
	section.innerHTML = '';
	state.ui_scatter.object = Math.min( state.ui_scatter.object, objects.length - 1 );
	const index = state.ui_scatter.object;
	const object = objects[ index ];
	const files = state.ui_scatter.rock_files;

	addItemList( section, {
		items: objects,
		selected: index,
		name: ( item ) => item.name,
		is_enabled: ( item ) => item.enabled,
		on_select: ( i ) => { state.ui_scatter.object = i; refreshObjectSection( state ); },
		on_toggle: ( i, enabled ) => { objects[ i ].enabled = enabled; rebuildAssets( state ); },
		on_rename: ( i, name ) => { objects[ i ].name = name; refreshObjectSection( state ); },
		on_add: () => {
			if ( objects.length >= MAX_PLACED ) {
				return;
			}
			// starts where the camera looks; then click on the terrain to move it
			objects.push( createPlacedObject( freshName( objects, 'Object' ), files.includes( 'granite_boulder.json' ) ? 'granite_boulder.json' : files[ 0 ], state.camera_target || [ 0, 0, 0 ] ) );
			state.ui_scatter.object = objects.length - 1;
			state.placing = 'object';
			refreshAll( state );
			rebuildAssets( state );
		},
		on_duplicate: ( i ) => {
			if ( objects.length >= MAX_PLACED ) {
				return;
			}
			const copy = JSON.parse( JSON.stringify( objects[ i ] ) );
			copy.name = freshName( objects, objects[ i ].name + ' copy' );
			objects.splice( i + 1, 0, copy );
			state.ui_scatter.object = i + 1;
			state.placing = 'object';   // a copy sits on the original, so move it straight away
			refreshAll( state );
			placeAgain( state );
		},
		on_remove: ( i ) => {
			if ( !confirm( `Remove the object '${ objects[ i ].name }'?` ) ) {
				return;
			}
			objects.splice( i, 1 );
			refreshObjectSection( state );
			rebuildAssets( state );
		},
	} );
	const buttons = addButtonRow( section, [
		[ 'Place with mouse', () => {
			state.placing = state.placing === 'object' ? null : 'object';
			refreshAll( state );
		} ],
	] );
	buttons[ 'Place with mouse' ].classList.toggle( 'active', state.placing === 'object' );
	if ( !object ) {
		addNote( section, 'One-off objects (a big boulder, a landmark): a rock file at a chosen spot. Generators keep out of each one\'s clear radius.' );
		addObjectSaveRow( state, section );
		return;
	}
	addSelect( section, { label: 'Rock', options: files, value: object.file, on_change: ( v ) => { object.file = v; rebuildAssets( state ); } } );
	const where = addGroup( state, section, 'Position and turn' );
	where.open = true;
	const axes = [ 'X', 'Y', 'Z' ];
	for ( let i = 0; i < 3; i++ ) {
		if ( i === 1 && object.on_ground ) {
			continue;   // stands on the terrain: no height to set
		}
		addSlider( where, {
			label: 'Position ' + axes[ i ],
			min: i === 1 ? -40 : -400,
			max: i === 1 ? 120 : 400,
			step: 0.2,
			value: object.position[ i ],
			format: ( v ) => v.toFixed( 1 ) + ' m',
			on_change: ( v ) => { object.position[ i ] = v; placeAgain( state ); },
		} );
	}
	addCheckbox( where, { label: 'Stand on the ground', value: object.on_ground, on_change: ( v ) => { object.on_ground = v; refreshObjectSection( state ); placeAgain( state ); } } );
	if ( object.on_ground ) {
		addSlider( where, { label: 'Sink', min: -2, max: 8, step: 0.05, value: object.sink, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { object.sink = v; placeAgain( state ); } } );
	}
	addSlider( where, { label: 'Turn', min: -180, max: 180, step: 1, value: object.turn, format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { object.turn = v; placeAgain( state ); } } );
	addSlider( where, { label: 'Tilt X', min: -45, max: 45, step: 0.5, value: object.tilt_x, format: ( v ) => v + ' deg', on_change: ( v ) => { object.tilt_x = v; placeAgain( state ); } } );
	addSlider( where, { label: 'Tilt Z', min: -45, max: 45, step: 0.5, value: object.tilt_z, format: ( v ) => v + ' deg', on_change: ( v ) => { object.tilt_z = v; placeAgain( state ); } } );
	addSlider( where, { label: 'Scale', min: 0.1, max: 5, step: 0.01, value: object.scale, on_change: ( v ) => { object.scale = v; placeAgain( state ); } } );
	addSlider( where, { label: 'Clear radius', min: 0, max: 48, step: 0.2, value: object.clear_radius, format: ( v ) => v + ' m', on_change: ( v ) => { object.clear_radius = v; placeAgain( state ); } } );
	addObjectSaveRow( state, section );
}

function addObjectSaveRow( state, section ) {
	const status = addNote( section, '' );
	addButtonRow( section, [
		[ 'Save placed objects', async () => {
			const result = await saveAsset( 'terrain', 'placed_objects.json', { objects: state.scatter_data.placed }, true );
			status.textContent = result === 'saved' ? 'Saved assets/terrain/placed_objects.json' : 'Downloaded placed_objects.json (no local server)';
		} ],
	] );
}

// Stops "Place with mouse" (Esc in main.js) and redraws the buttons.
export function stopPlacing( state ) {
	state.placing = null;
	refreshAll( state );
}

// What is being placed with the mouse, for the banner over the view ('' when nothing is).
export function placingLabel( state ) {
	if ( state.placing === 'volume' ) {
		const volume = state.scatter_data.volumes[ state.ui_scatter.volume ];
		return volume ? 'volume: ' + volume.name : '';
	}
	if ( state.placing === 'object' ) {
		const object = state.scatter_data.placed[ state.ui_scatter.object ];
		return object ? 'object: ' + object.name : '';
	}
	return '';
}

// Index of the selected volume (for drawing it highlighted).
export function selectedVolume( state ) {
	return state.ui_scatter ? state.ui_scatter.volume : -1;
}
