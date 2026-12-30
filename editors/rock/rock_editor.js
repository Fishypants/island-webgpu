// ---------------------------------------------------------------------------
// Rock Editor: builds rocks from a list of SDF shape and detail layers
// (shared/generators/rock_layers.js), meshes them on the GPU with surface nets
// (shared/generators/rock_mesh.js) in three levels of detail, and previews them
// with a main material and an optional top material from the Material Editor.
// Rocks save as JSON in assets/rocks/ for the island to rebuild.
//
// Flow: a shape edit marks the rock dirty and the frame loop rebuilds the meshes;
// a material change rebuilds the material array (slower, only when the file changes).
// Structure edits (select, add, delete, move...) redraw the sidebar lists;
// parameter edits only rebuild, so sliders stay under the mouse while dragging.
// Layers are addressed by path (editors/framework/layer_tree.js), so layers inside
// groups are selected and edited the same way.
// ---------------------------------------------------------------------------

import { initGpu } from '../../shared/gpu/device.js';
import { createResource } from '../../shared/gpu/resources.js';
import { loadShaderSource } from '../../shared/gpu/shader_loader.js';
import { addFrame, addSlider, addCheckbox, addSelect, addButton } from '../../shared/panel.js';
import { HDR_FORMAT, DEPTH_FORMAT, createRenderer, resizeRenderTargets, writeFrameUniforms, encodeAtmosphere, beginScenePass, drawSkyBackground, encodeTonemap } from '../../shared/renderer.js';
import { ROCK_LAYER_TYPES, ROCK_OPS, ROCK_GRIDS, createRockLayer, createRockGroup, createRock, upgradeRock } from '../../shared/generators/rock_layers.js';
import { createRockMeshBuilder, buildRockMeshes, readRockMeshCounts, ROCK_LOD_COUNT } from '../../shared/generators/rock_mesh.js';
import { createMaterialArray, buildMaterialIntoArray } from '../../shared/generators/material_array.js';
import { createEditorPage, setStatus, isTypingInText } from '../framework/editor_page.js';
import { createHistory, resetHistory, recordHistory, undoHistory, redoHistory } from '../framework/history.js';
import { renderLayerList } from '../framework/layer_list.js';
import { layerAt, pathOf, topPath, insertLayer, deleteLayers, groupLayers, ungroupLayer, moveLayer, clickSelection } from '../framework/layer_tree.js';
import { createOrbitCamera, attachOrbitInput, getOrbitMatrices } from '../framework/orbit_camera.js';
import { saveAsset, openJsonFile, listLibrary, loadLibraryFile, assetFileName } from '../framework/file_io.js';

const MATERIAL_SIZE = 1024;
const PREVIEW_FLOATS = 12;                       // size of RockPreview in rock_preview.wgsl
const VIEW_MODES = [ 'Shaded', 'Normals', 'Ambient occlusion', 'Grey' ];
const LOD_CHOICES = [ 'Auto (by distance)', 'LOD 0', 'LOD 1', 'LOD 2', 'LOD 3', 'LOD 4', 'LOD 5' ];

// Preview and lighting settings (not part of the rock).
const view = {
	view_mode: 'Shaded',
	wireframe: false,
	lod: 'Auto (by distance)',
	rotate_light: false,
	time_of_day: 10.5,
	sun_heading: -40,
	sun_size: 0.75,
	haze: 0.78,
	exposure_ev: 0,
};

start();

async function start() {
	const page = createEditorPage( {
		title: 'Rock Editor',
		hint: 'drag: rotate \u00b7 wheel: zoom \u00b7 Ctrl / Shift click: select several layers \u00b7 Delete: remove \u00b7 Ctrl+G: group \u00b7 Ctrl+Z / Ctrl+Y: undo / redo \u00b7 Ctrl+S: save',
	} );
	try {
		setStatus( page, 'Starting WebGPU...' );
		const gpu = await initGpu( page.canvas, ( message ) => setStatus( page, message, true ) );
		const device = gpu.device;
		setStatus( page, 'Compiling shaders...' );
		const renderer = await createRenderer( device, gpu.format );
		const builder = await createRockMeshBuilder( device );
		const module = await createResource( device, 'shader', { label: 'rock_preview.wgsl', code: await loadShaderSource( 'rock/rock_preview.wgsl' ) } );
		const preview = {
			pipeline: await createResource( device, 'render_pipeline', {
				label: 'rock preview',
				module: module,
				vertex_entry: 'vs_rock',
				fragment_entry: 'fs_rock',
				target_format: HDR_FORMAT,
				depth_format: DEPTH_FORMAT,
				depth_compare: 'greater',
				depth_write: true,
			} ),
			buffer: await createResource( device, 'buffer', {
				label: 'rock preview params',
				size: PREVIEW_FLOATS * 4,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			} ),
		};
		setStatus( page, 'Preparing materials...' );
		const materials = await createMaterialArray( device, { label: 'rock', layers: 2, size: MATERIAL_SIZE } );

		const state = {
			page: page,
			gpu: gpu,
			device: device,
			renderer: renderer,
			builder: builder,
			preview: preview,
			materials: materials,
			built_materials: [ null, null ],   // material file in each array layer
			orbit: createOrbitCamera( { target: [ 0, 2.2, 0 ], distance: 7, yaw_degrees: 30, pitch_degrees: -18 } ),
			rock: createRock( 'new rock' ),
			selected: null,   // path of the selected layer (the one whose settings show), or null
			multi: [],        // paths of all selected layers (includes `selected`)
			history: createHistory(),
			dirty: true,
			building: false,
			meshes: null,
			counts: null,
			lod_in_use: 0,
			material_files: [],
			start_time: performance.now(),
			last_time: performance.now(),
		};
		attachOrbitInput( state.orbit, page.canvas );
		state.material_files = await listLibrary( 'materials' );
		buildSidebar( state );
		await buildTopBar( state );
		setStatus( page, 'Ready' );
		requestAnimationFrame( ( now ) => frameLoop( state, now ) );
	} catch ( error ) {
		console.error( error );
		setStatus( page, error.message, true );
	}
}

// ---- frame loop ----

async function frameLoop( state, now ) {
	try {
		await renderFrame( state, now );
	} catch ( error ) {
		console.error( error );
		setStatus( state.page, error.message, true );
	}
	requestAnimationFrame( ( next ) => frameLoop( state, next ) );
}

// Rebuilds the materials and meshes when they changed, then draws the preview.
async function renderFrame( state, now ) {
	const device = state.device;
	const renderer = state.renderer;
	const preview = state.preview;
	const rock = state.rock;
	await resizeRenderTargets( renderer, state.page.canvas );
	const dt = Math.min( ( now - state.last_time ) / 1000, 0.1 );
	state.last_time = now;
	if ( view.rotate_light ) {
		view.sun_heading = ( ( view.sun_heading + dt * 25 + 180 ) % 360 ) - 180;
		state.ui.heading_slider.set( view.sun_heading );
	}

	if ( !state.building ) {
		// materials: rebuild a layer only when its file changed
		const wanted = [ rock.main_material, rock.top_material ];
		for ( let i = 0; i < 2; i++ ) {
			if ( wanted[ i ] && wanted[ i ] !== state.built_materials[ i ] ) {
				state.building = true;
				setStatus( state.page, 'Building material ' + wanted[ i ] + '...' );
				try {
					await buildMaterialIntoArray( state.materials, i, wanted[ i ] );
					state.built_materials[ i ] = wanted[ i ];
				} catch ( error ) {
					state.built_materials[ i ] = wanted[ i ];   // do not retry every frame
					setStatus( state.page, 'Material ' + wanted[ i ] + ': ' + error.message, true );
				}
				state.building = false;
			}
		}
		// meshes
		if ( state.dirty ) {
			state.dirty = false;
			state.building = true;
			const start = performance.now();
			try {
				state.meshes = await buildRockMeshes( state.builder, rock );
				const ms = performance.now() - start;
				state.counts = await readRockMeshCounts( state.builder, state.meshes );
				const grid = ROCK_GRIDS[ rock.grid ];
				setStatus( state.page, `Built in ${ ms.toFixed( 0 ) } ms  (${ grid } cells, ${ ( 2 * rock.extent / grid * 100 ).toFixed( 1 ) } cm per cell)` );
				refreshStats( state );
			} catch ( error ) {
				setStatus( state.page, error.message, true );
			}
			state.building = false;
		}
	}
	if ( !state.meshes ) {
		return;
	}

	// which LOD to draw: chosen, or by how far the camera is compared with the rock's size
	let lod = LOD_CHOICES.indexOf( view.lod ) - 1;
	if ( lod < 0 ) {
		// the island's rule (scatter.wgsl): the next LOD each time the distance doubles past 12 sizes
		const ratio = state.orbit.distance / Math.max( rock.extent, 0.1 );
		lod = 0;
		while ( lod < ROCK_LOD_COUNT - 1 && ratio > 12 * Math.pow( 2, lod ) ) {
			lod++;
		}
	}
	if ( lod !== state.lod_in_use ) {
		state.lod_in_use = lod;
		refreshStats( state );
	}
	const mesh = state.meshes[ lod ];

	// uniforms
	const matrices = getOrbitMatrices( state.orbit, renderer.size[ 0 ] / renderer.size[ 1 ] );
	writeFrameUniforms( renderer, { camera_position: state.orbit.camera.position, matrices: matrices }, view, ( now - state.start_time ) / 1000 );
	const params = new ArrayBuffer( PREVIEW_FLOATS * 4 );
	const as_uint = new Uint32Array( params );
	const as_float = new Float32Array( params );
	as_float.set( rockOffset( rock ), 0 );
	as_uint[ 3 ] = VIEW_MODES.indexOf( view.view_mode );
	as_uint[ 4 ] = view.wireframe ? 1 : 0;
	as_uint[ 5 ] = rock.top_material ? 1 : 0;
	as_float[ 6 ] = rock.top_amount;
	as_float[ 7 ] = rock.top_sharpness;
	as_float[ 8 ] = rock.top_noise;
	as_float[ 9 ] = state.materials.tile_sizes[ 0 ];
	as_float[ 10 ] = state.materials.tile_sizes[ 1 ];
	device.queue.writeBuffer( preview.buffer, 0, params );

	// draw
	const encoder = device.createCommandEncoder( { label: 'rock preview' } );
	encodeAtmosphere( encoder, renderer );
	const canvas_view = state.gpu.context.getCurrentTexture().createView();
	const group = await createResource( device, 'bind_group', {
		label: 'rock preview lod ' + lod,
		pipeline: preview.pipeline,
		bindings: {
			0: renderer.frame_buffer,
			1: preview.buffer,
			2: mesh.vertices,
			3: mesh.indices,
			4: state.materials.views.albedo,
			5: state.materials.views.normal,
			6: state.materials.views.orm,
			7: state.materials.views.height,
			8: state.materials.sampler,
			9: renderer.transmittance_lut,
			10: renderer.lut_sampler,
			11: renderer.irradiance_buffer,
		},
	} );
	const pass = beginScenePass( encoder, renderer );
	pass.setPipeline( preview.pipeline );
	pass.setBindGroup( 0, group );
	pass.drawIndirect( mesh.counters, 0 );
	drawSkyBackground( pass, renderer );
	pass.end();
	encodeTonemap( encoder, renderer, canvas_view );
	device.queue.submit( [ encoder.finish() ] );
}

// The rock's origin in the preview world: raised so the bottom of the volume sits just
// above the placeholder sea.
function rockOffset( rock ) {
	return [ 0, rock.extent + 0.2, 0 ];
}

// ---- rock changes ----

// A change that needs the meshes rebuilt: rebuild and record an undo step.
function markDirty( state ) {
	state.dirty = true;
	noteChange( state );
}

// Records an undo step (also for changes that do not need a rebuild, like renaming).
function noteChange( state ) {
	recordHistory( state.history, snapshot( state ) );
}

// What undo / redo restores: the rock, plus which layer was selected.
function snapshot( state ) {
	return { data: JSON.stringify( state.rock ), selected: state.selected };
}

function restoreSnapshot( state, step ) {
	if ( !step ) {
		return;
	}
	state.rock = JSON.parse( step.data );
	state.selected = layerAt( state.rock.layers, step.selected ) ? step.selected : topPath( state.rock.layers );
	state.multi = [];
	state.page.name_input.value = state.rock.name;
	refreshAll( state );
	state.dirty = true;
}

function undo( state ) {
	restoreSnapshot( state, undoHistory( state.history ) );
}

function redo( state ) {
	restoreSnapshot( state, redoHistory( state.history ) );
}

// Replaces the whole rock (new / load / library) and redraws the UI.
function setRock( state, rock ) {
	state.rock = upgradeRock( rock );
	state.selected = topPath( state.rock.layers );
	state.page.name_input.value = state.rock.name;
	refreshAll( state );
	frameRock( state );
	state.dirty = true;
	resetHistory( state.history, snapshot( state ) );
}

// Points the camera at the rock, from a distance that fits its volume.
function frameRock( state ) {
	const offset = rockOffset( state.rock );
	state.orbit.target = offset.slice();
	state.orbit.distance = state.rock.extent * 3.2;
	// zoom far enough out to see the lower levels of detail take over
	state.orbit.min_distance = state.rock.extent * 0.6;
	state.orbit.max_distance = state.rock.extent * 250;
}

// ---- layer edits (the tree functions change the list; these redraw and record undo) ----

function addLayer( state, layer_type ) {
	const layer = layer_type === 'group' ? createRockGroup( [] ) : createRockLayer( layer_type );
	state.selected = insertLayer( state.rock.layers, state.selected, layer );
	refreshLayers( state );
	markDirty( state );
}

function duplicateLayer( state ) {
	const layer = layerAt( state.rock.layers, state.selected );
	if ( !layer ) {
		return;
	}
	const copy = JSON.parse( JSON.stringify( layer ) );
	copy.name += ' copy';
	// insert next to the original (not inside it, even when it is a group)
	const list = state.selected.length > 1 ? layerAt( state.rock.layers, state.selected.slice( 0, -1 ) ).layers : state.rock.layers;
	list.splice( state.selected[ state.selected.length - 1 ] + 1, 0, copy );
	state.selected = pathOf( state.rock.layers, copy );
	refreshLayers( state );
	markDirty( state );
}

function deleteSelected( state ) {
	if ( state.multi.length === 0 ) {
		return;
	}
	state.selected = deleteLayers( state.rock.layers, state.multi );
	state.multi = [];
	refreshLayers( state );
	markDirty( state );
}

function groupSelected( state ) {
	const path = groupLayers( state.rock.layers, state.multi, ( layers ) => {
		const group = createRockGroup( layers );
		group.name = 'Group';
		return group;
	} );
	if ( !path ) {
		setStatus( state.page, 'To group layers, select layers that are in the same list (not in different groups)', true );
		return;
	}
	state.selected = path;
	state.multi = [];
	refreshLayers( state );
	markDirty( state );
}

function ungroupSelected( state ) {
	const path = ungroupLayer( state.rock.layers, state.selected );
	if ( path === undefined ) {
		setStatus( state.page, 'Select a group to ungroup', true );
		return;
	}
	state.selected = path;
	refreshLayers( state );
	markDirty( state );
}

// ---- sidebar ----

// Creates the sidebar sections once; the parts that depend on the selection are refilled by refresh* functions.
function buildSidebar( state ) {
	const panel = state.page.panel;
	state.ui = {};

	const layers_section = addFrame( panel, 'Layers (top is applied last)' );
	state.ui.list = document.createElement( 'div' );
	layers_section.appendChild( state.ui.list );
	const layer_buttons = document.createElement( 'div' );
	layer_buttons.className = 'layer-buttons';
	const add_select = document.createElement( 'select' );
	add_select.innerHTML = '<option value="">Add layer...</option>';
	for ( const category of [ 'Shapes', 'Details', 'Group' ] ) {
		const group = document.createElement( 'optgroup' );
		group.label = category;
		for ( const [ key, info ] of Object.entries( ROCK_LAYER_TYPES ) ) {
			if ( info.category === category ) {
				const option = document.createElement( 'option' );
				option.value = key;
				option.textContent = info.label;
				group.appendChild( option );
			}
		}
		add_select.appendChild( group );
	}
	add_select.addEventListener( 'change', () => {
		if ( add_select.value ) {
			addLayer( state, add_select.value );
		}
		add_select.value = '';
	} );
	layer_buttons.appendChild( add_select );
	const duplicate = document.createElement( 'button' );
	duplicate.textContent = 'Duplicate';
	duplicate.addEventListener( 'click', () => duplicateLayer( state ) );
	layer_buttons.appendChild( duplicate );
	const remove = document.createElement( 'button' );
	remove.textContent = 'Delete';
	remove.addEventListener( 'click', () => deleteSelected( state ) );
	layer_buttons.appendChild( remove );
	layers_section.appendChild( layer_buttons );
	const group_buttons = document.createElement( 'div' );
	group_buttons.className = 'layer-buttons';
	group_buttons.innerHTML = '<button data-action="group" title="Ctrl+G">Group</button><button data-action="ungroup">Ungroup</button>';
	group_buttons.querySelector( '[data-action=group]' ).addEventListener( 'click', () => groupSelected( state ) );
	group_buttons.querySelector( '[data-action=ungroup]' ).addEventListener( 'click', () => ungroupSelected( state ) );
	layers_section.appendChild( group_buttons );

	state.ui.props_section = addFrame( panel, 'Layer settings' );

	// the rock as a whole (saved with it); filled by refreshRockSettings
	state.ui.rock_section = addFrame( panel, 'Rock' );

	// preview settings (not saved with the rock)
	const preview = addFrame( panel, 'Preview' );
	addSelect( preview, { label: 'View', options: VIEW_MODES, value: view.view_mode, on_change: ( v ) => { view.view_mode = v; } } );
	addCheckbox( preview, { label: 'Wireframe', value: view.wireframe, on_change: ( v ) => { view.wireframe = v; } } );
	addSelect( preview, { label: 'Level of detail', options: LOD_CHOICES, value: view.lod, on_change: ( v ) => { view.lod = v; } } );
	state.ui.stats = document.createElement( 'div' );
	state.ui.stats.className = 'panel-note';
	preview.appendChild( state.ui.stats );
	addButton( preview, { label: 'Frame the rock', on_click: () => frameRock( state ) } );
	addSlider( preview, { label: 'Time', min: 5, max: 19, step: 0.01, value: view.time_of_day, format: formatTime, on_change: ( v ) => { view.time_of_day = v; } } );
	state.ui.heading_slider = addSlider( preview, { label: 'Sun heading', min: -180, max: 180, step: 1, value: view.sun_heading, format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { view.sun_heading = v; } } );
	addCheckbox( preview, { label: 'Rotate the light', value: view.rotate_light, on_change: ( v ) => { view.rotate_light = v; } } );
	addSlider( preview, { label: 'Exposure', min: -3, max: 3, step: 0.05, value: view.exposure_ev, format: ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV', on_change: ( v ) => { view.exposure_ev = v; } } );

	refreshAll( state );
}

function refreshAll( state ) {
	refreshRockSettings( state );
	refreshLayers( state );
}

// Settings of the rock as a whole: grid, volume size and materials.
function refreshRockSettings( state ) {
	const section = state.ui.rock_section;
	const rock = state.rock;
	section.innerHTML = '';
	const grids = Object.keys( ROCK_GRIDS );
	const grid_labels = grids.map( ( key ) => `${ key } (${ ROCK_GRIDS[ key ] } cells)` );
	addSelect( section, { label: 'Grid', options: grid_labels, value: grid_labels[ grids.indexOf( rock.grid ) ], on_change: ( v ) => { rock.grid = grids[ grid_labels.indexOf( v ) ]; markDirty( state ); } } );
	addSlider( section, { label: 'Volume half size', min: 0.25, max: 40, step: 0.05, value: rock.extent, format: ( v ) => v + ' m', on_change: ( v ) => { rock.extent = v; markDirty( state ); } } );
	const files = state.material_files;
	addSelect( section, { label: 'Main material', options: files, value: rock.main_material, on_change: ( v ) => { rock.main_material = v; noteChange( state ); } } );
	const top_options = [ 'none' ].concat( files );
	addSelect( section, { label: 'Top material', options: top_options, value: rock.top_material || 'none', on_change: ( v ) => { rock.top_material = v === 'none' ? null : v; noteChange( state ); } } );
	addSlider( section, { label: 'Top amount', min: 0, max: 1, step: 0.01, value: rock.top_amount, on_change: ( v ) => { rock.top_amount = v; noteChange( state ); } } );
	addSlider( section, { label: 'Top sharpness', min: 0.5, max: 20, step: 0.1, value: rock.top_sharpness, on_change: ( v ) => { rock.top_sharpness = v; noteChange( state ); } } );
	addSlider( section, { label: 'Top breakup', min: 0, max: 2, step: 0.01, value: rock.top_noise, on_change: ( v ) => { rock.top_noise = v; noteChange( state ); } } );
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = 'The rock must fit inside the volume (a cube of twice the half size). Smaller volumes give finer detail for the same grid. The top material covers upward faces, like moss or sand.';
	section.appendChild( note );
	// level of detail budgets
	const details = addFrame( section, 'Levels of detail (triangles, fraction of LOD 0)', { open: false } );
	for ( let lod = 1; lod < ROCK_LOD_COUNT; lod++ ) {
		addSlider( details, { label: 'LOD ' + lod, min: 0.005, max: 1, step: 0.005, value: rock.lod_fractions[ lod - 1 ], format: ( v ) => ( v * 100 ).toFixed( 1 ) + ' %', on_change: ( v ) => { rock.lod_fractions[ lod - 1 ] = v; markDirty( state ); } } );
	}
}

// Triangle counts of each LOD, with the one being drawn marked.
function refreshStats( state ) {
	if ( !state.counts ) {
		state.ui.stats.textContent = '';
		return;
	}
	const lines = [];
	for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
		const count = state.counts[ lod ];
		const mark = lod === state.lod_in_use ? '  (showing)' : '';
		lines.push( `LOD ${ lod }: ${ count.triangles.toLocaleString() } triangles, ${ count.vertices.toLocaleString() } vertices${ mark }` );
	}
	state.ui.stats.textContent = lines.join( '\n' );
	state.ui.stats.style.whiteSpace = 'pre';
}

// The layer list, then the selected layer's settings.
function refreshLayers( state ) {
	// a multi-selection only survives a refresh straight after a click that made it
	if ( !state.keep_multi ) {
		state.multi = state.selected ? [ state.selected ] : [];
	}
	state.keep_multi = false;
	renderLayerList( state.ui.list, state.rock.layers, state.multi, listHandlers( state ) );
	refreshProperties( state );
}

// Short summary under each layer name.
function describeLayer( layer ) {
	const info = ROCK_LAYER_TYPES[ layer.type ];
	if ( layer.type === 'group' ) {
		return `Group of ${ layer.layers.length } layer${ layer.layers.length === 1 ? '' : 's' } \u00b7 ${ layer.op }`;
	}
	if ( info.category === 'Shapes' ) {
		return `${ info.label } \u00b7 ${ layer.op }${ layer.op.startsWith( 'smooth' ) ? ' ' + layer.blend + ' m' : '' }`;
	}
	return info.label;
}

// Controls for the selected layer, built from its type's parameter list.
function refreshProperties( state ) {
	const section = state.ui.props_section;
	section.innerHTML = '';
	if ( state.multi.length > 1 ) {
		state.ui.props_section.set_title( 'Layer settings' );
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = `${ state.multi.length } layers selected. Group them (Group or Ctrl+G, keeps their order) or Delete them. Click a single layer to edit its settings.`;
		section.appendChild( note );
		return;
	}
	const layer = layerAt( state.rock.layers, state.selected );
	if ( !layer ) {
		state.ui.props_section.set_title( 'Layer settings' );
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'Select a layer to edit it.';
		section.appendChild( note );
		return;
	}
	const info = ROCK_LAYER_TYPES[ layer.type ];
	state.ui.props_section.set_title( 'Layer settings: ' + ( layer.type === 'group' ? layer.name : info.label ) );
	const changed = () => {
		markDirty( state );
	};
	// the summary text in the list shows the op, so redraw just the list too
	const changed_summary = () => {
		markDirty( state );
		renderLayerList( state.ui.list, state.rock.layers, state.multi, listHandlers( state ) );
	};
	const extent = state.rock.extent;

	if ( layer.type === 'group' ) {
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'A group builds its layers into a rock of its own (starting empty), so details inside it only affect the group. The result then combines with the layers below like one shape.';
		section.appendChild( note );
	}
	if ( info.category !== 'Details' ) {
		addSelect( section, { label: 'Combine', options: ROCK_OPS, value: layer.op, on_change: ( v ) => { layer.op = v; changed_summary(); } } );
		addSlider( section, { label: 'Blend radius', min: 0, max: 5, step: 0.01, value: layer.blend, format: ( v ) => v + ' m', on_change: ( v ) => { layer.blend = v; changed_summary(); } } );
	}
	for ( const param of info.params ) {
		const [ key, label, min, max, step, , choices ] = param;
		if ( choices ) {
			addSelect( section, { label: label, options: choices, value: choices[ layer.params[ key ] ] || choices[ 0 ], on_change: ( v ) => { layer.params[ key ] = choices.indexOf( v ); changed(); } } );
		} else {
			addSlider( section, { label: label, min: min, max: max, step: step, value: layer.params[ key ], on_change: ( v ) => { layer.params[ key ] = v; changed(); } } );
		}
	}
	if ( layer.type === 'facet' ) {
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'Turns everything below this layer into a low-poly version with about this many triangles, then blends toward it. Layers above it (noise, pitting...) still apply. One Facet per rock, not inside a group.';
		section.appendChild( note );
	}
	if ( layer.type === 'smooth' ) {
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'Blurs everything below this layer (softens edges and small bumps, about this radius), then blends toward it. Layers above it still apply, so you can smooth a shape and add fresh detail on top. One Smooth per rock, not inside a group.';
		section.appendChild( note );
	}
	if ( layer.type !== 'group' && layer.type !== 'facet' && layer.type !== 'smooth' ) {
		if ( info.category === 'Details' ) {
			addSlider( section, { label: 'Seed', min: 0, max: 100, step: 1, value: layer.seed || 0, on_change: ( v ) => { layer.seed = v; changed(); } } );
		}
		// position and rotation (for details: moves / turns the pattern, e.g. tilts strata)
		const axes = [ 'X', 'Y', 'Z' ];
		for ( let i = 0; i < 3; i++ ) {
			addSlider( section, { label: 'Position ' + axes[ i ], min: -extent, max: extent, step: 0.01, value: layer.position[ i ], format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { layer.position[ i ] = v; changed(); } } );
		}
		for ( let i = 0; i < 3; i++ ) {
			addSlider( section, { label: 'Rotation ' + axes[ i ], min: -180, max: 180, step: 1, value: layer.rotation[ i ], format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { layer.rotation[ i ] = v; changed(); } } );
		}
	}
}

// What the layer list does on click, toggle, rename, collapse and drag.
function listHandlers( state ) {
	return {
		on_select: ( path, mode ) => {
			const result = clickSelection( state.selected, state.multi, path, mode );
			state.selected = result.selected;
			state.multi = result.multi;
			state.keep_multi = true;
			refreshLayers( state );
		},
		on_toggle: ( path, enabled ) => {
			layerAt( state.rock.layers, path ).enabled = enabled;
			refreshLayers( state );
			markDirty( state );
		},
		on_rename: ( path, name ) => {
			layerAt( state.rock.layers, path ).name = name;
			refreshLayers( state );
			noteChange( state );
		},
		on_collapse: ( path, collapsed ) => {
			layerAt( state.rock.layers, path ).collapsed = collapsed;
			refreshLayers( state );
			noteChange( state );
		},
		on_move: ( from_path, to_parent_path, to_index ) => {
			const path = moveLayer( state.rock.layers, from_path, to_parent_path, to_index );
			if ( path ) {
				state.selected = path;
				refreshLayers( state );
				markDirty( state );
			}
		},
		describe: describeLayer,
	};
}

// ---- top bar ----

async function buildTopBar( state ) {
	const page = state.page;
	const buttons = page.buttons;
	page.name_input.value = state.rock.name;
	page.name_input.addEventListener( 'change', () => {
		state.rock.name = page.name_input.value.trim() || 'untitled';
		noteChange( state );
	} );
	buttons.undo.addEventListener( 'click', () => undo( state ) );
	buttons.redo.addEventListener( 'click', () => redo( state ) );
	buttons.new.addEventListener( 'click', () => {
		if ( confirm( 'Start a new rock? Unsaved changes will be lost.' ) ) {
			setRock( state, createRock( 'new rock' ) );
		}
	} );
	buttons.load.addEventListener( 'click', async () => {
		try {
			const rock = await openJsonFile();
			if ( rock ) {
				setRock( state, rock );
			}
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
	} );
	// Save: into assets/rocks/ through the local server (asks before replacing a file),
	// or as a download when there is no server
	const save = async () => {
		const file_name = assetFileName( state.rock.name );
		let result = await saveAsset( 'rocks', file_name, state.rock, false );
		if ( result === 'exists' ) {
			if ( !confirm( `${ file_name } already exists in the library. Overwrite it?` ) ) {
				setStatus( page, 'Not saved' );
				return;
			}
			result = await saveAsset( 'rocks', file_name, state.rock, true );
		}
		if ( result === 'saved' ) {
			setStatus( page, `Saved assets/rocks/${ file_name }` );
			await refreshLibrary();
		} else {
			setStatus( page, `Downloaded ${ file_name } (no local server to save into the project)` );
		}
	};
	buttons.save.addEventListener( 'click', save );

	// library: the rock files in assets/rocks/ (refreshed after every save)
	const select = page.library_select;
	let files = [];
	const refreshLibrary = async () => {
		files = await listLibrary( 'rocks' );
		select.innerHTML = '<option value="">Library...</option>';
		for ( const file of files ) {
			const option = document.createElement( 'option' );
			option.value = file;
			option.textContent = file.replace( /\.json$/, '' );
			select.appendChild( option );
		}
	};
	await refreshLibrary();
	select.addEventListener( 'change', async () => {
		if ( !select.value ) {
			return;
		}
		try {
			setRock( state, await loadLibraryFile( 'rocks', select.value ) );
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
		select.value = '';
	} );
	// start with the first library rock, if there is one
	if ( files.length > 0 ) {
		setRock( state, await loadLibraryFile( 'rocks', files[ 0 ] ) );
	} else {
		setRock( state, state.rock );
	}

	// keyboard shortcuts (left alone while typing in a text field)
	window.addEventListener( 'keydown', ( event ) => {
		const typing = isTypingInText( event.target );
		const ctrl = event.ctrlKey || event.metaKey;
		const key = event.key.toLowerCase();
		if ( ctrl && key === 'z' && !event.shiftKey && !typing ) {
			event.preventDefault();
			undo( state );
		} else if ( ctrl && ( key === 'y' || ( key === 'z' && event.shiftKey ) ) && !typing ) {
			event.preventDefault();
			redo( state );
		} else if ( ctrl && key === 's' ) {
			event.preventDefault();
			save();
		} else if ( ctrl && key === 'g' && !typing ) {
			event.preventDefault();
			groupSelected( state );
		} else if ( event.key === 'Delete' && !typing ) {
			deleteSelected( state );
		}
	} );
}

function formatTime( hours ) {
	const h = Math.floor( hours ) % 24;
	const m = Math.floor( ( hours - Math.floor( hours ) ) * 60 );
	return String( h ).padStart( 2, '0' ) + ':' + String( m ).padStart( 2, '0' );
}
