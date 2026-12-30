// ---------------------------------------------------------------------------
// The island's "Fish" panel section (Objects tab): the overall fish settings (settings.fish:
// show, Max fish, spawn and despawn distances) and the fish spawners list
// (assets/terrain/fish_spawners.json, shared/generators/fish_spawners.js), like the rock
// generators: add, duplicate, remove, rename, enable; the selected spawner's pool and rules.
// Edits change state.fish_spawners and set state.fish_spawners_dirty; the frame loop in main.js
// passes them to the fish (island/fish.js setFishSpawners), so sliders work live.
// ---------------------------------------------------------------------------

import { addFrame, addItemList, addSlider, addCheckbox, addSelect } from '../shared/panel.js';
import { MAX_SPAWNERS, MAX_SPAWNER_POOL, createFishSpawner } from '../shared/generators/fish_spawners.js';
import { listLibrary, saveAsset } from '../editors/framework/file_io.js';

// Builds the Fish frame into `parent` (the panel's Objects tab).
export async function buildFishPanel( state, parent, settings ) {
	state.ui_fish = { spawner: 0, species_files: await listLibrary( 'fish' ) };
	const frame = addFrame( parent, 'Fish' );
	const metres = ( v ) => v.toFixed( 0 ) + ' m';
	addCheckbox( frame, { label: 'Show fish', value: settings.show, on_change: ( v ) => { settings.show = v; } } );
	addSlider( frame, { label: 'Max fish', min: 0, max: 16384, step: 32, value: settings.max_fish, format: ( v ) => v.toFixed( 0 ), on_change: ( v ) => { settings.max_fish = v; } } );
	addSlider( frame, { label: 'Spawn from', min: 5, max: 150, step: 1, value: settings.spawn_inner, format: metres, on_change: ( v ) => { settings.spawn_inner = v; } } );
	addSlider( frame, { label: 'Spawn to', min: 10, max: 200, step: 1, value: settings.spawn_outer, format: metres, on_change: ( v ) => { settings.spawn_outer = v; } } );
	addSlider( frame, { label: 'Despawn past', min: 10, max: 250, step: 1, value: settings.despawn, format: metres, on_change: ( v ) => { settings.despawn = v; } } );
	state.ui_fish.section = addFrame( frame, 'Fish spawners' );
	refreshSpawners( state );
}

function changed( state ) {
	state.fish_spawners_dirty = true;
}

function addNote( section, text ) {
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = text;
	section.appendChild( note );
	return note;
}

function addButtonRow( section, buttons ) {
	const row = document.createElement( 'div' );
	row.className = 'button-row';
	for ( const [ label, on_click ] of buttons ) {
		const button = document.createElement( 'button' );
		button.textContent = label;
		button.addEventListener( 'click', on_click );
		row.appendChild( button );
	}
	section.appendChild( row );
}

function freshName( items, base ) {
	let n = items.length + 1;
	while ( items.some( ( item ) => item.name === base + ' ' + n ) ) {
		n++;
	}
	return base + ' ' + n;
}

function refreshSpawners( state ) {
	const section = state.ui_fish.section;
	const spawners = state.fish_spawners.spawners;
	const files = state.ui_fish.species_files;
	section.innerHTML = '';
	state.ui_fish.spawner = Math.max( Math.min( state.ui_fish.spawner, spawners.length - 1 ), 0 );
	const index = state.ui_fish.spawner;
	const spawner = spawners[ index ];

	addItemList( section, {
		items: spawners,
		selected: index,
		name: ( item ) => item.name,
		is_enabled: ( item ) => item.enabled,
		on_select: ( i ) => { state.ui_fish.spawner = i; refreshSpawners( state ); },
		on_toggle: ( i, enabled ) => { spawners[ i ].enabled = enabled; changed( state ); },
		on_rename: ( i, name ) => { spawners[ i ].name = name; refreshSpawners( state ); },
		on_add: () => {
			if ( spawners.length >= MAX_SPAWNERS ) {
				return;
			}
			spawners.push( createFishSpawner( freshName( spawners, 'Spawner' ), files[ 0 ] || 'silver_baitfish.json' ) );
			state.ui_fish.spawner = spawners.length - 1;
			refreshSpawners( state );
			changed( state );
		},
		on_duplicate: ( i ) => {
			if ( spawners.length >= MAX_SPAWNERS ) {
				return;
			}
			const copy = JSON.parse( JSON.stringify( spawners[ i ] ) );
			copy.name = freshName( spawners, spawners[ i ].name + ' copy' );
			spawners.splice( i + 1, 0, copy );
			state.ui_fish.spawner = i + 1;
			refreshSpawners( state );
			changed( state );
		},
		on_remove: ( i ) => {
			if ( !confirm( `Remove the fish spawner '${ spawners[ i ].name }'?` ) ) {
				return;
			}
			spawners.splice( i, 1 );
			refreshSpawners( state );
			changed( state );
		},
	} );
	addSaveRow( state, section );
	if ( !spawner ) {
		addNote( section, 'No fish spawners. Add one to fill the water with fish.' );
		return;
	}

	const slider = ( group, label, object, key, min, max, step, format ) => addSlider( group, {
		label: label,
		min: min,
		max: max,
		step: step,
		value: object[ key ],
		format: format,
		on_change: ( v ) => {
			object[ key ] = v;
			changed( state );
		},
	} );
	const metres = ( v ) => v.toFixed( 1 ) + ' m';
	const plain = ( v ) => v.toFixed( 2 );

	// the fish pool
	const pool = addFrame( section, 'Fish' );
	spawner.pool.forEach( ( entry, i ) => {
		addSelect( pool, { label: 'Species ' + ( i + 1 ), options: files, value: entry.species, on_change: ( v ) => { entry.species = v; changed( state ); } } );
		slider( pool, 'Weight', entry, 'weight', 0, 10, 0.1, ( v ) => v.toFixed( 1 ) );
	} );
	addButtonRow( pool, [
		[ 'Add species', () => {
			if ( spawner.pool.length < MAX_SPAWNER_POOL ) {
				spawner.pool.push( { species: files[ 0 ] || 'silver_baitfish.json', weight: 1 } );
				refreshSpawners( state );
				changed( state );
			}
		} ],
		[ 'Remove last', () => {
			if ( spawner.pool.length > 1 ) {
				spawner.pool.pop();
				refreshSpawners( state );
				changed( state );
			}
		} ],
		[ 'Reload fish', async () => {
			// picks up species saved in the Fish Editor (the fish are loaded again)
			state.ui_fish.species_files = await listLibrary( 'fish' );
			state.fish_reload = true;
			refreshSpawners( state );
			changed( state );
		} ],
	] );

	// how many, and how dense
	const amount = addFrame( section, 'Density' );
	slider( amount, 'Share of Max fish', spawner, 'cap', 0, 1, 0.01, ( v ) => Math.round( v * 100 ) + '%' );
	slider( amount, 'Amount', spawner, 'amount', 0, 3, 0.01, plain );
	slider( amount, 'Patch size', spawner, 'density_scale', 10, 600, 1, ( v ) => v.toFixed( 0 ) + ' m' );
	slider( amount, 'Threshold', spawner, 'density_threshold', 0, 1, 0.01, plain );
	slider( amount, 'Seed', spawner, 'seed', 0, 100, 1, ( v ) => v.toFixed( 0 ) );

	// where
	const where = addFrame( section, 'Where', { open: false } );
	slider( where, 'Water depth from', spawner.depth, 0, 0, 100, 0.5, metres );
	slider( where, 'Water depth to', spawner.depth, 1, 0, 100, 0.5, metres );
	slider( where, 'Out from the coast from', spawner.shore, 0, 0, 200, 1, metres );
	slider( where, 'Out from the coast to', spawner.shore, 1, 0, 200, 1, metres );
	slider( where, 'Above the seabed from', spawner.above_seabed, 0, 0, 40, 0.1, metres );
	slider( where, 'Above the seabed to', spawner.above_seabed, 1, 0, 40, 0.1, metres );
	slider( where, 'Steepest seabed', spawner, 'slope', 0, 90, 1, ( v ) => Math.round( v ) + ' deg' );
	addNote( where, 'The coast distance is measured up to 200 m out. Each species\' own depth band still applies.' );

	// school size
	const school = addFrame( section, 'Schools', { open: false } );
	addCheckbox( school, {
		label: 'Own school size (not the species\')',
		value: spawner.school_size[ 1 ] > 0,
		on_change: ( v ) => {
			spawner.school_size = v ? [ 5, 20 ] : [ 0, 0 ];
			refreshSpawners( state );
			changed( state );
		},
	} );
	if ( spawner.school_size[ 1 ] > 0 ) {
		slider( school, 'Fish from', spawner.school_size, 0, 1, 32, 1, ( v ) => v.toFixed( 0 ) );
		slider( school, 'Fish to', spawner.school_size, 1, 1, 32, 1, ( v ) => v.toFixed( 0 ) );
		addNote( school, 'At most 32 fish per school; bigger groups form when schools of a species meet.' );
	}
}

function addSaveRow( state, section ) {
	const status = addNote( section, '' );
	addButtonRow( section, [
		[ 'Save spawners', async () => {
			const result = await saveAsset( 'terrain', 'fish_spawners.json', state.fish_spawners, true );
			status.textContent = result === 'saved' ? 'Saved assets/terrain/fish_spawners.json' : 'Downloaded fish_spawners.json (no local server)';
		} ],
	] );
}
