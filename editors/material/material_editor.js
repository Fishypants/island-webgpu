// ---------------------------------------------------------------------------
// Material Editor: builds tiling PBR materials from linked layer stacks.
// Each stack (height, albedo, roughness, metallic, normal, ao, plus helper stacks)
// is a list of layers: generators, filters and Stack Input layers, each with a
// blend mode, opacity and optional mask. The result previews live on a 3D shape
// or as flat textures, and saves as JSON for the island to regenerate.
//
// Flow: any edit marks the material dirty; the frame loop re-evaluates it on the
// GPU (shared/generators/material_eval.js) and redraws the preview.
// Structure edits (select, add, delete, move...) redraw the sidebar lists;
// parameter edits only re-evaluate, so sliders stay under the mouse while dragging.
// The selected layer is addressed by its path (see editors/framework/layer_list.js),
// so layers inside groups can be selected and edited the same way. Several layers can be
// selected (Ctrl / Shift click) to group or delete them together.
// ---------------------------------------------------------------------------

import { initGpu } from '../../shared/gpu/device.js';
import { createResource } from '../../shared/gpu/resources.js';
import { loadShaderSource } from '../../shared/gpu/shader_loader.js';
import { addFrame, addSlider, addCheckbox, addSelect, addColour, addButton } from '../../shared/panel.js';
import { HDR_FORMAT, DEPTH_FORMAT, createRenderer, resizeRenderTargets, writeFrameUniforms, encodeAtmosphere, beginScenePass, drawSkyBackground, encodeTonemap } from '../../shared/renderer.js';
import { LAYER_TYPES, BLEND_MODES, CORE_STACKS, createLayer, createMaterial, createGroup, createAdjust, upgradeMaterial } from '../../shared/generators/material_layers.js';
import { createMaterialEvaluator, evaluateMaterial } from '../../shared/generators/material_eval.js';
import { createEditorPage, setStatus, isTypingInText } from '../framework/editor_page.js';
import { createHistory, resetHistory, recordHistory, undoHistory, redoHistory } from '../framework/history.js';
import { renderLayerList } from '../framework/layer_list.js';
import { createOrbitCamera, attachOrbitInput, getOrbitMatrices } from '../framework/orbit_camera.js';
import { saveAsset, openJsonFile, listLibrary, loadLibraryFile, assetFileName } from '../framework/file_io.js';

const PREVIEW_SHAPES = [ 'Sphere', 'Plane', 'Rounded cube' ];
const PREVIEW_SEGMENTS = [ 256, 256, 128 ];    // grid quads per side (per face for the cube)
const RESOLUTIONS = [ '512', '1024', '2048' ];
const PREVIEW_FLOATS = 8;                       // size of PreviewParams in material_preview.wgsl
const CORE_NAMES = CORE_STACKS.map( ( stack ) => stack.name );

// Preview and lighting settings (not part of the material).
const view = {
	mode: '3D',                 // '3D' or '2D'
	flat_source: 'Current stack',
	shape: 'Sphere',
	tiling: 2,                  // texture repeats across the object
	displacement: 0.03,         // metres for a height of 1
	resolution: '1024',
	show_tiling: false,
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
		title: 'Material Editor',
		hint: 'drag: rotate \u00b7 wheel: zoom \u00b7 Ctrl / Shift click: select several layers \u00b7 Delete: remove \u00b7 Ctrl+G: group \u00b7 Ctrl+Z / Ctrl+Y: undo / redo \u00b7 Ctrl+S: save',
	} );
	try {
		setStatus( page, 'Starting WebGPU...' );
		const gpu = await initGpu( page.canvas, ( message ) => setStatus( page, message, true ) );
		const device = gpu.device;
		setStatus( page, 'Compiling shaders...' );
		const renderer = await createRenderer( device, gpu.format );
		const evaluator = await createMaterialEvaluator( device );

		// preview pipelines: the 3D mesh into the HDR scene, the flat view straight to the canvas
		const module = await createResource( device, 'shader', { label: 'material_preview.wgsl', code: await loadShaderSource( 'material/material_preview.wgsl' ) } );
		const preview = {
			mesh_pipeline: await createResource( device, 'render_pipeline', {
				label: 'material preview mesh',
				module: module,
				vertex_entry: 'vs_mesh',
				fragment_entry: 'fs_mesh',
				target_format: HDR_FORMAT,
				depth_format: DEPTH_FORMAT,
				depth_compare: 'greater',
				depth_write: true,
			} ),
			flat_pipeline: await createResource( device, 'render_pipeline', {
				label: 'material preview flat',
				module: module,
				vertex_entry: 'vs_flat',
				fragment_entry: 'fs_flat',
				target_format: gpu.format,
			} ),
			buffer: await createResource( device, 'buffer', {
				label: 'preview params',
				size: PREVIEW_FLOATS * 4,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			} ),
			sampler: await createResource( device, 'sampler', { label: 'repeat sampler', filter: 'linear', address: 'repeat', anisotropy: 16 } ),
		};

		const state = {
			page: page,
			gpu: gpu,
			device: device,
			renderer: renderer,
			evaluator: evaluator,
			preview: preview,
			orbit: createOrbitCamera( { target: [ 0, 1.5, 0 ], distance: 3.6, yaw_degrees: 30, pitch_degrees: -18 } ),
			material: createMaterial( 'new material' ),
			stack: 'height',
			selected: null,   // path of the selected layer (the one whose settings show), or null
			multi: [],        // paths of all selected layers (includes `selected`)
			history: createHistory(),
			dirty: true,
			evaluating: false,
			result: null,
			start_time: performance.now(),
			last_time: performance.now(),
		};
		attachOrbitInput( state.orbit, page.canvas );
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

// Re-evaluates the material when it changed, then draws the preview.
async function renderFrame( state, now ) {
	const device = state.device;
	const renderer = state.renderer;
	const preview = state.preview;
	await resizeRenderTargets( renderer, state.page.canvas );
	const dt = Math.min( ( now - state.last_time ) / 1000, 0.1 );
	state.last_time = now;
	if ( view.rotate_light ) {
		view.sun_heading = ( ( view.sun_heading + dt * 25 + 180 ) % 360 ) - 180;
	}

	// rebuild the material textures if anything changed
	if ( state.dirty && !state.evaluating ) {
		state.dirty = false;
		state.evaluating = true;
		const start = performance.now();
		try {
			state.result = await evaluateMaterial( state.evaluator, state.material, Number( view.resolution ) );
			setStatus( state.page, `Built in ${ ( performance.now() - start ).toFixed( 0 ) } ms  (${ view.resolution } px)` );
		} catch ( error ) {
			setStatus( state.page, error.message, true );
		}
		state.evaluating = false;
	}
	if ( !state.result ) {
		return;
	}
	const textures = state.result.textures;

	// uniforms
	const matrices = getOrbitMatrices( state.orbit, renderer.size[ 0 ] / renderer.size[ 1 ] );
	writeFrameUniforms( renderer, { camera_position: state.orbit.camera.position, matrices: matrices }, view, ( now - state.start_time ) / 1000 );
	const shape = PREVIEW_SHAPES.indexOf( view.shape );
	const flat = flatSource( state );
	const params = new ArrayBuffer( PREVIEW_FLOATS * 4 );
	const as_uint = new Uint32Array( params );
	const as_float = new Float32Array( params );
	as_uint[ 0 ] = shape;
	as_uint[ 1 ] = PREVIEW_SEGMENTS[ shape ];
	as_float[ 2 ] = view.tiling;
	as_float[ 3 ] = view.displacement;
	as_uint[ 4 ] = flat.view_mode;
	as_uint[ 5 ] = view.show_tiling ? 1 : 0;
	as_float[ 6 ] = 1;
	device.queue.writeBuffer( preview.buffer, 0, params );

	// draw
	const encoder = device.createCommandEncoder( { label: 'material preview' } );
	encodeAtmosphere( encoder, renderer );
	const canvas_view = state.gpu.context.getCurrentTexture().createView();
	if ( view.mode === '3D' ) {
		const group = await createResource( device, 'bind_group', {
			label: 'preview mesh',
			pipeline: preview.mesh_pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: preview.buffer,
				2: textures.albedo,
				3: textures.normal,
				4: state.result.orm,
				5: textures.height,
				6: preview.sampler,
				7: renderer.transmittance_lut,
				8: renderer.lut_sampler,
				9: renderer.irradiance_buffer,
			},
		} );
		const pass = beginScenePass( encoder, renderer );
		pass.setPipeline( preview.mesh_pipeline );
		pass.setBindGroup( 0, group );
		const faces = shape === 2 ? 6 : 1;
		pass.draw( PREVIEW_SEGMENTS[ shape ] * PREVIEW_SEGMENTS[ shape ] * 6 * faces );
		drawSkyBackground( pass, renderer );
		pass.end();
		encodeTonemap( encoder, renderer, canvas_view );
	} else {
		const group = await createResource( device, 'bind_group', {
			label: 'preview flat',
			pipeline: preview.flat_pipeline,
			bindings: { 0: renderer.frame_buffer, 1: preview.buffer, 6: preview.sampler, 10: flat.texture },
		} );
		const pass = encoder.beginRenderPass( {
			label: 'flat view',
			colorAttachments: [ { view: canvas_view, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ],
		} );
		pass.setPipeline( preview.flat_pipeline );
		pass.setBindGroup( 0, group );
		pass.draw( 3 );
		pass.end();
	}
	device.queue.submit( [ encoder.finish() ] );
}

// Which texture the 2D view shows, and how to display it
// (view_mode: 0 colour as-is, 1 grey, 2 normal map, 3 linear colour -> sRGB).
function flatSource( state ) {
	let name = view.flat_source === 'Current stack' ? state.stack : view.flat_source;
	if ( name === 'ORM' ) {
		return { texture: state.result.orm, view_mode: 0 };
	}
	if ( !state.result.textures[ name ] ) {
		name = 'albedo';
	}
	let view_mode = 1;
	if ( name === 'albedo' ) {
		view_mode = 3;
	} else if ( name === 'normal' ) {
		view_mode = 2;
	}
	return { texture: state.result.textures[ name ], view_mode: view_mode };
}

// ---- material changes ----

// A change that needs the textures rebuilt: rebuild and record an undo step.
function markDirty( state ) {
	state.dirty = true;
	noteChange( state );
}

// Records an undo step (also for changes that do not need a rebuild, like renaming).
function noteChange( state ) {
	recordHistory( state.history, snapshot( state ) );
}

// What undo / redo restores: the material, plus which stack and layer were selected.
function snapshot( state ) {
	return { data: JSON.stringify( state.material ), stack: state.stack, selected: state.selected };
}

function restoreSnapshot( state, step ) {
	if ( !step ) {
		return;
	}
	state.material = JSON.parse( step.data );
	state.stack = state.material.stacks[ step.stack ] ? step.stack : 'height';
	state.selected = step.selected;
	state.multi = [];
	if ( !layerAt( state, state.selected ) ) {
		state.selected = topPath( state );
	}
	state.page.name_input.value = state.material.name;
	refreshStacks( state );
	state.dirty = true;
}

function undo( state ) {
	restoreSnapshot( state, undoHistory( state.history ) );
}

function redo( state ) {
	restoreSnapshot( state, redoHistory( state.history ) );
}

// Replaces the whole material (new / load / library) and redraws the UI.
function setMaterial( state, material ) {
	state.material = upgradeMaterial( material );
	state.stack = 'height';
	state.selected = topPath( state );
	state.page.name_input.value = material.name;
	refreshStacks( state );
	state.dirty = true;
	resetHistory( state.history, snapshot( state ) );
}

// ---- layer paths: [ i ] = layer i of the stack, [ i, j ] = layer j inside group i ----

function stackLayers( state ) {
	return state.material.stacks[ state.stack ].layers;
}

// The list a path's layer sits in (the stack's list, or a group's list).
function parentList( state, path ) {
	let list = stackLayers( state );
	for ( let i = 0; i < path.length - 1; i++ ) {
		list = list[ path[ i ] ].layers;
	}
	return list;
}

function layerAt( state, path ) {
	if ( !path || path.length === 0 ) {
		return null;
	}
	const list = parentList( state, path );
	return list[ path[ path.length - 1 ] ] || null;
}

// Path of a layer object (searching the current stack), or null.
function pathOf( state, target ) {
	function search( list, prefix ) {
		for ( let i = 0; i < list.length; i++ ) {
			if ( list[ i ] === target ) {
				return prefix.concat( i );
			}
			if ( list[ i ].type === 'group' ) {
				const found = search( list[ i ].layers, prefix.concat( i ) );
				if ( found ) {
					return found;
				}
			}
		}
		return null;
	}
	return search( stackLayers( state ), [] );
}

// Path of the top layer of the current stack, or null when it is empty.
function topPath( state ) {
	const layers = stackLayers( state );
	return layers.length > 0 ? [ layers.length - 1 ] : null;
}

// Adds a layer above the selected one (or at the top of the selected group).
function addLayer( state, layer_type ) {
	const layer = createLayer( layer_type );
	const selected = layerAt( state, state.selected );
	if ( selected && selected.type === 'group' ) {
		selected.layers.push( layer );
		selected.collapsed = false;
	} else if ( selected ) {
		const list = parentList( state, state.selected );
		list.splice( state.selected[ state.selected.length - 1 ] + 1, 0, layer );
	} else {
		stackLayers( state ).push( layer );
	}
	state.selected = pathOf( state, layer );
	refreshLayers( state );
	markDirty( state );
}

function duplicateLayer( state ) {
	const layer = layerAt( state, state.selected );
	if ( !layer ) {
		return;
	}
	const copy = JSON.parse( JSON.stringify( layer ) );
	copy.name += ' copy';
	const list = parentList( state, state.selected );
	list.splice( state.selected[ state.selected.length - 1 ] + 1, 0, copy );
	state.selected = pathOf( state, copy );
	refreshLayers( state );
	markDirty( state );
}

function deleteLayer( state ) {
	// every selected layer, by object (paths shift as layers are removed)
	const doomed = state.multi.map( ( path ) => layerAt( state, path ) ).filter( ( layer ) => layer );
	if ( doomed.length === 0 ) {
		return;
	}
	const first_path = state.multi[ 0 ];
	for ( const layer of doomed ) {
		const path = pathOf( state, layer );
		if ( path ) {
			parentList( state, path ).splice( path[ path.length - 1 ], 1 );
		}
	}
	// select a neighbour in the same list if one is left, else the parent group, else the top layer
	const list = layerAt( state, first_path.slice( 0, -1 ) ) ? layerAt( state, first_path.slice( 0, -1 ) ).layers : stackLayers( state );
	if ( list.length > 0 ) {
		state.selected = first_path.slice( 0, -1 ).concat( Math.min( first_path[ first_path.length - 1 ], list.length - 1 ) );
	} else {
		state.selected = first_path.length > 1 ? first_path.slice( 0, -1 ) : topPath( state );
	}
	state.multi = [];
	refreshLayers( state );
	markDirty( state );
}

// Wraps the selected layer in a new group, in the same place.
function groupLayer( state ) {
	const paths = state.multi.filter( ( path ) => layerAt( state, path ) );
	if ( paths.length === 0 ) {
		return;
	}
	// all selected layers must sit in the same list
	const parent_key = paths[ 0 ].slice( 0, -1 ).join( '/' );
	if ( paths.some( ( path ) => path.slice( 0, -1 ).join( '/' ) !== parent_key ) ) {
		setStatus( state.page, 'To group layers, select layers that are in the same list (not in different groups)', true );
		return;
	}
	const list = parentList( state, paths[ 0 ] );
	const indices = paths.map( ( path ) => path[ path.length - 1 ] ).sort( ( a, b ) => a - b );
	const layers = indices.map( ( index ) => list[ index ] );
	// remove them (from the top down so indices stay valid), then put the group where the topmost was
	for ( let i = indices.length - 1; i >= 0; i-- ) {
		list.splice( indices[ i ], 1 );
	}
	const group = createGroup( layers );
	group.name = 'Group';
	list.splice( indices[ indices.length - 1 ] - ( indices.length - 1 ), 0, group );
	state.selected = pathOf( state, group );
	state.multi = [];
	refreshLayers( state );
	markDirty( state );
}

// Changes the selection after a click: 'single' selects just this layer, 'toggle' (Ctrl) adds or
// removes it, 'range' (Shift) selects every layer between the current one and this one in the same list.
function selectLayer( state, path, mode ) {
	const key = path.join( '/' );
	if ( mode === 'toggle' ) {
		const already = state.multi.some( ( p ) => p.join( '/' ) === key );
		state.multi = already ? state.multi.filter( ( p ) => p.join( '/' ) !== key ) : state.multi.concat( [ path ] );
		state.selected = already ? ( state.multi[ state.multi.length - 1 ] || null ) : path;
		return;
	}
	const anchor = state.selected;
	const same_list = anchor && anchor.length === path.length && anchor.slice( 0, -1 ).join( '/' ) === path.slice( 0, -1 ).join( '/' );
	if ( mode === 'range' && same_list ) {
		const parent = path.slice( 0, -1 );
		const from = Math.min( anchor[ anchor.length - 1 ], path[ path.length - 1 ] );
		const to = Math.max( anchor[ anchor.length - 1 ], path[ path.length - 1 ] );
		state.multi = [];
		for ( let i = from; i <= to; i++ ) {
			state.multi.push( parent.concat( i ) );
		}
		state.selected = path;
		return;
	}
	state.selected = path;
	state.multi = [ path ];
}

// Replaces the selected group with its layers, in order.
function ungroupLayer( state ) {
	const group = layerAt( state, state.selected );
	if ( !group || group.type !== 'group' ) {
		setStatus( state.page, 'Select a group to ungroup', true );
		return;
	}
	const list = parentList( state, state.selected );
	const index = state.selected[ state.selected.length - 1 ];
	list.splice( index, 1, ...group.layers );
	state.selected = group.layers.length > 0 ? pathOf( state, group.layers[ group.layers.length - 1 ] ) : null;
	refreshLayers( state );
	markDirty( state );
}

// Moves a layer to position to_index of the list at to_parent_path (a group's path, or [] for the stack).
function moveLayer( state, from_path, to_parent_path, to_index ) {
	const moving = layerAt( state, from_path );
	const target_list = to_parent_path.length === 0 ? stackLayers( state ) : layerAt( state, to_parent_path ).layers;
	// a group cannot move inside itself
	if ( moving.type === 'group' && ( moving.layers === target_list || containsList( moving, target_list ) ) ) {
		return;
	}
	// remember what sits at the target position, then remove the layer and re-insert it before that
	const anchor = target_list[ to_index ] || null;
	if ( anchor === moving ) {
		return;
	}
	const from_list = parentList( state, from_path );
	from_list.splice( from_path[ from_path.length - 1 ], 1 );
	const index = anchor ? target_list.indexOf( anchor ) : target_list.length;
	target_list.splice( index, 0, moving );
	state.selected = pathOf( state, moving );
	refreshLayers( state );
	markDirty( state );
}

// True if list is the layer list of a group somewhere inside group (at any depth).
function containsList( group, list ) {
	for ( const layer of group.layers ) {
		if ( layer.type === 'group' && ( layer.layers === list || containsList( layer, list ) ) ) {
			return true;
		}
	}
	return false;
}

// ---- sidebar ----

// Creates the sidebar sections once; the parts that depend on the selection are refilled by refresh* functions.
function buildSidebar( state ) {
	const panel = state.page.panel;

	const stacks = addFrame( panel, 'Stacks' );
	state.ui = {};
	state.ui.tabs = document.createElement( 'div' );
	state.ui.tabs.className = 'stack-tabs';
	stacks.appendChild( state.ui.tabs );
	const stack_buttons = document.createElement( 'div' );
	stack_buttons.className = 'layer-buttons';
	stack_buttons.innerHTML = '<button data-action="add">Add helper stack</button><button data-action="remove">Remove helper stack</button>';
	stack_buttons.querySelector( '[data-action=add]' ).addEventListener( 'click', () => {
		const name = ( prompt( 'Name of the new helper stack (for masks and shared shapes):', 'mask' ) || '' ).trim().toLowerCase().replace( /[^a-z0-9_]+/g, '_' );
		if ( !name || state.material.stacks[ name ] ) {
			return;
		}
		state.material.stacks[ name ] = { layers: [] };
		state.stack = name;
		state.selected = null;
		refreshStacks( state );
		markDirty( state );
	} );
	stack_buttons.querySelector( '[data-action=remove]' ).addEventListener( 'click', () => {
		if ( CORE_NAMES.includes( state.stack ) ) {
			setStatus( state.page, 'Core stacks cannot be removed', true );
			return;
		}
		if ( !confirm( `Remove the helper stack '${ state.stack }'? Layers that read it will stop working.` ) ) {
			return;
		}
		delete state.material.stacks[ state.stack ];
		state.stack = 'height';
		state.selected = topPath( state );
		refreshStacks( state );
		markDirty( state );
	} );
	stacks.appendChild( stack_buttons );

	state.ui.layers_section = addFrame( panel, 'Layers' );
	state.ui.list = document.createElement( 'div' );
	state.ui.layers_section.appendChild( state.ui.list );
	const layer_buttons = document.createElement( 'div' );
	layer_buttons.className = 'layer-buttons';
	const add_select = document.createElement( 'select' );
	add_select.innerHTML = '<option value="">Add layer...</option>';
	for ( const category of [ 'Generators', 'Inputs', 'Filters' ] ) {
		const group = document.createElement( 'optgroup' );
		group.label = category;
		for ( const [ key, info ] of Object.entries( LAYER_TYPES ) ) {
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
	remove.addEventListener( 'click', () => deleteLayer( state ) );
	layer_buttons.appendChild( remove );
	state.ui.layers_section.appendChild( layer_buttons );
	const group_buttons = document.createElement( 'div' );
	group_buttons.className = 'layer-buttons';
	group_buttons.innerHTML = '<button data-action="group" title="Ctrl+G">Group</button><button data-action="ungroup">Ungroup</button>';
	group_buttons.querySelector( '[data-action=group]' ).addEventListener( 'click', () => groupLayer( state ) );
	group_buttons.querySelector( '[data-action=ungroup]' ).addEventListener( 'click', () => ungroupLayer( state ) );
	state.ui.layers_section.appendChild( group_buttons );

	state.ui.props_section = addFrame( panel, 'Layer settings' );

	// preview settings (not saved with the material)
	const preview = addFrame( panel, 'Preview' );
	addSelect( preview, { label: 'View', options: [ '3D', '2D' ], value: view.mode, on_change: ( v ) => { view.mode = v; } } );
	state.ui.flat_select = addSelect( preview, { label: '2D shows', options: [ 'Current stack' ], value: view.flat_source, on_change: ( v ) => { view.flat_source = v; } } );
	addCheckbox( preview, { label: 'Show tiling in 2D (2 x 2)', value: view.show_tiling, on_change: ( v ) => { view.show_tiling = v; } } );
	addSelect( preview, { label: 'Shape', options: PREVIEW_SHAPES, value: view.shape, on_change: ( v ) => { view.shape = v; } } );
	addSlider( preview, { label: 'Tiling', min: 1, max: 8, step: 1, value: view.tiling, format: ( v ) => v + ' x', on_change: ( v ) => { view.tiling = v; } } );
	addSlider( preview, { label: 'Displacement', min: 0, max: 0.3, step: 0.005, value: view.displacement, format: ( v ) => v.toFixed( 3 ) + ' m', on_change: ( v ) => { view.displacement = v; } } );
	addSelect( preview, { label: 'Resolution', options: RESOLUTIONS, value: view.resolution, on_change: ( v ) => { view.resolution = v; markDirty( state ); } } );
	addSlider( preview, { label: 'Time', min: 5, max: 19, step: 0.01, value: view.time_of_day, format: formatTime, on_change: ( v ) => { view.time_of_day = v; } } );
	state.ui.heading_slider = addSlider( preview, { label: 'Sun heading', min: -180, max: 180, step: 1, value: view.sun_heading, format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { view.sun_heading = v; } } );
	addCheckbox( preview, { label: 'Rotate the light', value: view.rotate_light, on_change: ( v ) => { view.rotate_light = v; } } );
	addSlider( preview, { label: 'Exposure', min: -3, max: 3, step: 0.05, value: view.exposure_ev, format: ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV', on_change: ( v ) => { view.exposure_ev = v; } } );

	const material = addFrame( panel, 'Material' );
	state.ui.tile_slider = addSlider( material, { label: 'Tile size', min: 0.25, max: 16, step: 0.05, value: state.material.tile_size, format: ( v ) => v + ' m', on_change: ( v ) => { state.material.tile_size = v; noteChange( state ); } } );
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = 'Tile size: how many metres one repeat of this material covers in the island.';
	material.appendChild( note );

	refreshStacks( state );
}

// Stack tabs, the 2D source list and everything below them.
function refreshStacks( state ) {
	const tabs = state.ui.tabs;
	tabs.innerHTML = '';
	for ( const name of Object.keys( state.material.stacks ) ) {
		const button = document.createElement( 'button' );
		button.textContent = name;
		button.className = ( name === state.stack ? 'selected' : '' ) + ( CORE_NAMES.includes( name ) ? '' : ' helper' );
		button.addEventListener( 'click', () => {
			state.stack = name;
			state.selected = topPath( state );
			refreshStacks( state );
		} );
		tabs.appendChild( button );
	}
	// 2D view choices follow the stacks
	const choices = [ 'Current stack' ].concat( Object.keys( state.material.stacks ), [ 'ORM' ] );
	if ( !choices.includes( view.flat_source ) ) {
		view.flat_source = 'Current stack';
	}
	state.ui.flat_select.setOptions( choices );
	state.ui.flat_select.set( view.flat_source );
	state.ui.tile_slider.set( state.material.tile_size );
	refreshLayers( state );
}

// The layer list for the current stack, then the selected layer's settings.
function refreshLayers( state ) {
	// a multi-selection only survives a refresh straight after a click that made it
	// (any other change - add, delete, move, undo... - selects just state.selected)
	if ( !state.keep_multi ) {
		state.multi = state.selected ? [ state.selected ] : [];
	}
	state.keep_multi = false;
	state.ui.layers_section.set_title( `Layers: ${ state.stack }  (top is applied last)` );
	renderLayerList( state.ui.list, stackLayers( state ), state.multi, listHandlers( state ) );
	refreshProperties( state );
}

// Short summary under each layer name.
function describeLayer( layer ) {
	const info = LAYER_TYPES[ layer.type ];
	let text = info.label;
	if ( layer.type === 'group' ) {
		text = `Group of ${ layer.layers.length } layer${ layer.layers.length === 1 ? '' : 's' }`;
	}
	if ( layer.input ) {
		text += ' of ' + layer.input;
	}
	if ( layer.blend !== 'normal' || layer.opacity < 1 ) {
		text += ` \u00b7 ${ layer.blend } ${ Math.round( layer.opacity * 100 ) }%`;
	}
	if ( layer.mask ) {
		text += ` \u00b7 mask: ${ layer.mask_invert ? 'not ' : '' }${ layer.mask }`;
	}
	return text;
}

// Controls for the selected layer, built from its type's parameter list,
// then blend / opacity / mask, then the collapsible per-layer adjustments.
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
	const layer = layerAt( state, state.selected );
	if ( !layer ) {
		state.ui.props_section.set_title( 'Layer settings' );
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'Select a layer to edit it.';
		section.appendChild( note );
		return;
	}
	const info = LAYER_TYPES[ layer.type ];
	state.ui.props_section.set_title( 'Layer settings: ' + ( layer.type === 'group' ? layer.name : info.label ) );
	const other_stacks = Object.keys( state.material.stacks ).filter( ( name ) => name !== state.stack );
	const changed = () => {
		markDirty( state );
	};
	// the summary text in the list shows blend / opacity / mask, so redraw just the list too
	const changed_summary = () => {
		markDirty( state );
		renderLayerList( state.ui.list, stackLayers( state ), state.multi, listHandlers( state ) );
	};

	if ( layer.type === 'group' ) {
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'A group builds its layers on their own (starting from black), so filters inside it only affect the group. The result then blends in like a single layer.';
		section.appendChild( note );
	}
	if ( layer.type === 'scatter_info' ) {
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'Reads the bottom Scatter shapes layer of the input stack and always matches it, so every shape can get its own shade, tilt or offset. For an offset, use it as the input of a Warp set to "its value, along the angle".';
		section.appendChild( note );
	}
	if ( info.input && info.input_optional ) {
		// an input that is not always needed (Warp: direction from another stack; Slope blur: noise that chips the edges)
		addSelect( section, { label: 'Input stack', options: [ 'none' ].concat( other_stacks ), value: layer.input || 'none', on_change: ( v ) => { layer.input = v === 'none' ? null : v; changed_summary(); } } );
	} else if ( info.input ) {
		if ( !layer.input ) {
			layer.input = other_stacks[ 0 ] || null;
			changed();
		}
		addSelect( section, { label: 'Input stack', options: other_stacks, value: layer.input, on_change: ( v ) => { layer.input = v; changed_summary(); } } );
	}
	for ( const param of info.params ) {
		const [ key, label, min, max, step, , choices ] = param;
		if ( choices ) {
			// a choice between named options: dropdown, stored as the option's index
			addSelect( section, { label: label, options: choices, value: choices[ layer.params[ key ] ] || choices[ 0 ], on_change: ( v ) => { layer.params[ key ] = choices.indexOf( v ); changed(); } } );
		} else {
			addSlider( section, { label: label, min: min, max: max, step: step, value: layer.params[ key ], on_change: ( v ) => { layer.params[ key ] = v; changed(); } } );
		}
	}
	if ( info.colours ) {
		if ( layer.type === 'solid' ) {
			addColour( section, { label: 'Colour', value: layer.colour_a, on_change: ( v ) => { layer.colour_a = v; changed(); } } );
		} else {
			addColour( section, { label: 'Colour at 0', value: layer.colour_a, on_change: ( v ) => { layer.colour_a = v; changed(); } } );
			addColour( section, { label: 'Colour at 1', value: layer.colour_b, on_change: ( v ) => { layer.colour_b = v; changed(); } } );
		}
	}
	if ( info.category === 'Generators' || layer.type === 'warp' ) {
		addSlider( section, { label: 'Seed', min: 0, max: 100, step: 1, value: layer.seed || 0, on_change: ( v ) => { layer.seed = v; changed(); } } );
	}
	addSelect( section, { label: 'Blend', options: BLEND_MODES, value: layer.blend, on_change: ( v ) => { layer.blend = v; changed_summary(); } } );
	addSlider( section, { label: 'Opacity', min: 0, max: 1, step: 0.01, value: layer.opacity, on_change: ( v ) => { layer.opacity = v; changed_summary(); } } );
	addSelect( section, { label: 'Mask', options: [ 'none' ].concat( other_stacks ), value: layer.mask || 'none', on_change: ( v ) => { layer.mask = v === 'none' ? null : v; changed_summary(); } } );
	addCheckbox( section, { label: 'Invert mask', value: layer.mask_invert, on_change: ( v ) => { layer.mask_invert = v; changed_summary(); } } );

	// per-layer adjustments, applied to this layer (or group) only, before it blends in
	if ( !layer.adjust ) {
		layer.adjust = createAdjust();
	}
	const adjust = layer.adjust;
	// a frame remembers whether it was open, so it stays open from layer to layer
	const details = addFrame( section, 'Adjust this layer (warp, levels, invert, blur)', { open: false } );
	addSlider( details, { label: 'Warp', min: 0, max: 64, step: 0.1, value: adjust.warp || 0, format: ( v ) => v + ' px', on_change: ( v ) => { adjust.warp = v; changed(); } } );
	addSlider( details, { label: 'Warp scale', min: 1, max: 32, step: 1, value: adjust.warp_scale || 6, on_change: ( v ) => { adjust.warp_scale = v; changed(); } } );
	addSlider( details, { label: 'Blur', min: 0, max: 32, step: 0.1, value: adjust.blur, format: ( v ) => v + ' px', on_change: ( v ) => { adjust.blur = v; changed(); } } );
	addSlider( details, { label: 'In low', min: 0, max: 1, step: 0.01, value: adjust.in_low, on_change: ( v ) => { adjust.in_low = v; changed(); } } );
	addSlider( details, { label: 'In high', min: 0, max: 1, step: 0.01, value: adjust.in_high, on_change: ( v ) => { adjust.in_high = v; changed(); } } );
	addSlider( details, { label: 'Gamma', min: 0.1, max: 4, step: 0.01, value: adjust.gamma, on_change: ( v ) => { adjust.gamma = v; changed(); } } );
	addSlider( details, { label: 'Out low', min: 0, max: 1, step: 0.01, value: adjust.out_low, on_change: ( v ) => { adjust.out_low = v; changed(); } } );
	addSlider( details, { label: 'Out high', min: 0, max: 1, step: 0.01, value: adjust.out_high, on_change: ( v ) => { adjust.out_high = v; changed(); } } );
	addCheckbox( details, { label: 'Invert', value: Boolean( adjust.invert ), on_change: ( v ) => { adjust.invert = v; changed(); } } );
	const reset = document.createElement( 'button' );
	reset.className = 'adjust-reset';
	reset.textContent = 'Reset adjustments';
	reset.addEventListener( 'click', () => {
		layer.adjust = createAdjust();
		refreshProperties( state );
		changed();
	} );
	details.appendChild( reset );
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = 'Applied in order: warp, levels, invert, then blur (so blur softens the edges levels made). Warp pushes the layer around by a noise field (the layer\'s seed picks the pattern). Warp and blur are in pixels at 1024, so they look the same at every resolution.';
	details.appendChild( note );
}

// What the layer list does on click, toggle, rename, collapse and drag.
function listHandlers( state ) {
	return {
		on_select: ( path, mode ) => {
			selectLayer( state, path, mode );
			state.keep_multi = true;
			refreshLayers( state );
		},
		on_toggle: ( path, enabled ) => {
			layerAt( state, path ).enabled = enabled;
			refreshLayers( state );
			markDirty( state );
		},
		on_rename: ( path, name ) => {
			layerAt( state, path ).name = name;
			refreshLayers( state );
			noteChange( state );
		},
		on_collapse: ( path, collapsed ) => {
			layerAt( state, path ).collapsed = collapsed;
			refreshLayers( state );
			noteChange( state );
		},
		on_move: ( from_path, to_parent_path, to_index ) => {
			moveLayer( state, from_path, to_parent_path, to_index );
		},
		describe: describeLayer,
	};
}

// ---- top bar ----

async function buildTopBar( state ) {
	const page = state.page;
	const buttons = page.buttons;
	page.name_input.value = state.material.name;
	page.name_input.addEventListener( 'change', () => {
		state.material.name = page.name_input.value.trim() || 'untitled';
		noteChange( state );
	} );
	buttons.undo.addEventListener( 'click', () => undo( state ) );
	buttons.redo.addEventListener( 'click', () => redo( state ) );
	buttons.new.addEventListener( 'click', () => {
		if ( confirm( 'Start a new material? Unsaved changes will be lost.' ) ) {
			setMaterial( state, createMaterial( 'new material' ) );
		}
	} );
	buttons.load.addEventListener( 'click', async () => {
		try {
			const material = await openJsonFile();
			if ( material ) {
				setMaterial( state, material );
			}
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
	} );
	// Save: into assets/materials/ through the local server (asks before replacing a file),
	// or as a download when there is no server
	const save = async () => {
		const file_name = assetFileName( state.material.name );
		let result = await saveAsset( 'materials', file_name, state.material, false );
		if ( result === 'exists' ) {
			if ( !confirm( `${ file_name } already exists in the library. Overwrite it?` ) ) {
				setStatus( page, 'Not saved' );
				return;
			}
			result = await saveAsset( 'materials', file_name, state.material, true );
		}
		if ( result === 'saved' ) {
			setStatus( page, `Saved assets/materials/${ file_name }` );
			await refreshLibrary();
		} else {
			setStatus( page, `Downloaded ${ file_name } (no local server to save into the project)` );
		}
	};
	buttons.save.addEventListener( 'click', save );

	// library: the material files in assets/materials/ (refreshed after every save)
	const select = page.library_select;
	let files = [];
	const refreshLibrary = async () => {
		files = await listLibrary( 'materials' );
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
			setMaterial( state, await loadLibraryFile( 'materials', select.value ) );
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
		select.value = '';
	} );
	// start with the first library material, if there is one
	if ( files.length > 0 ) {
		setMaterial( state, await loadLibraryFile( 'materials', files[ 0 ] ) );
	} else {
		setMaterial( state, state.material );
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
		} else if ( event.key === 's' && ( event.ctrlKey || event.metaKey ) ) {
			event.preventDefault();
			save();
		} else if ( event.key === 'g' && ( event.ctrlKey || event.metaKey ) && !typing ) {
			event.preventDefault();
			groupLayer( state );
		} else if ( event.key === 'Delete' && !typing ) {
			deleteLayer( state );
		}
	} );
}

function formatTime( hours ) {
	const h = Math.floor( hours ) % 24;
	const m = Math.floor( ( hours - Math.floor( hours ) ) * 60 );
	return String( h ).padStart( 2, '0' ) + ':' + String( m ).padStart( 2, '0' );
}
