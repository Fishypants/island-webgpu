// ---------------------------------------------------------------------------
// Fish Editor (DESIGN.md 4.18): makes fish species (assets/fish/<name>.json) and fish materials
// (assets/fish_materials/<name>.json) for the island's fish (island/fish.js).
//	Body     - the side and top profiles (edited as curves in the pane under the preview) and
//	           the mesh resolution
//	Fins     - a list of fins, each an outline (edited in the curve pane) with its place on the
//	           body and its modifiers (shared/generators/fish_body.js)
//	Material - fish materials: colours, silver, translucency, scales and pattern layers
//	           (shared/generators/fish_material.js); the body and each fin pick one
//	Swimming, Behaviour, Schooling - the rest of the species file (where fish spawn is set by the
//	           island's fish spawners, shared/generators/fish_spawners.js)
// The preview draws the fish with the island's own fish shader (shared/shaders/fish/fish.wgsl),
// swimming in place.
//
// Flow: an edit marks the mesh (or the materials) dirty and records an undo step; the frame loop
// rebuilds what is dirty, then draws. Structure edits (fins, patterns, which material) redraw the
// sidebar; slider edits do not, so a slider stays under the mouse while dragging.
// Save writes the species and every material changed since it was loaded.
// ---------------------------------------------------------------------------

import { initGpu } from '../../shared/gpu/device.js';
import { createResource } from '../../shared/gpu/resources.js';
import { loadShaderSource } from '../../shared/gpu/shader_loader.js';
import { addFrame, addSlider, addCheckbox, addSelect, addButton, addColour, addItemList } from '../../shared/panel.js';
import { HDR_FORMAT, DEPTH_FORMAT, createRenderer, resizeRenderTargets, writeFrameUniforms, encodeAtmosphere, beginScenePass, drawSkyBackground, encodeTonemap } from '../../shared/renderer.js';
import { buildFishMesh, createFishSpecies, createFin, curveValue, FIN_TYPES } from '../../shared/generators/fish_body.js';
import { createFishMaterial, createFishPattern, packFishMaterials, PATTERN_TYPES, MAX_PATTERNS } from '../../shared/generators/fish_material.js';
import { createEditorPage, setStatus, isTypingInText } from '../framework/editor_page.js';
import { createHistory, resetHistory, recordHistory, undoHistory, redoHistory } from '../framework/history.js';
import { createOrbitCamera, attachOrbitInput, getOrbitMatrices } from '../framework/orbit_camera.js';
import { createCurveEditor, setCurves, frameCurves, drawCurves } from '../framework/curve_editor.js';
import { saveAsset, openJsonFile, listLibrary, loadLibraryFile, assetFileName } from '../framework/file_io.js';

// as shared/shaders/fish/fish_common.wgsl
const SPECIES_STRIDE = 10;
const SLOT_STRIDE = 4;
const FISH_HEIGHT = 1.5;   // metres: where the preview fish swims (above the placeholder sea)

// Preview and lighting settings (not part of the fish).
const view = {
	turntable: false,
	swim: 1,              // x the species' swimming speed
	time_of_day: 10.5,
	sun_heading: -40,
	sun_size: 0.75,
	haze: 0.78,
	exposure_ev: 0,
};

start();

async function start() {
	const page = createEditorPage( {
		title: 'Fish Editor',
		hint: 'drag: rotate \u00b7 wheel: zoom \u00b7 Ctrl+Z / Ctrl+Y: undo / redo \u00b7 Ctrl+S: save',
	} );
	const curve_canvas = buildCurvePane( page );
	try {
		setStatus( page, 'Starting WebGPU...' );
		const gpu = await initGpu( page.canvas, ( message ) => setStatus( page, message, true ) );
		const device = gpu.device;
		setStatus( page, 'Compiling shaders...' );
		const renderer = await createRenderer( device, gpu.format );
		const module = await createResource( device, 'shader', { label: 'fish.wgsl', code: await loadShaderSource( 'fish/fish.wgsl' ) } );
		const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
		const preview = {
			pipeline: await createResource( device, 'render_pipeline', {
				label: 'fish preview',
				module: module,
				target_format: HDR_FORMAT,
				depth_format: DEPTH_FORMAT,
				depth_compare: 'greater',
				depth_write: true,
			} ),
			// one species (number 0) and one fish in slot 0, first on its draw list
			draw_buffer: await createResource( device, 'buffer', { label: 'fish preview draw', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data: new Uint32Array( [ 0, 0, 0, 0 ] ) } ),
			species_buffer: await createResource( device, 'buffer', { label: 'fish preview species', size: SPECIES_STRIDE * 16, usage: storage } ),
			fish_buffer: await createResource( device, 'buffer', { label: 'fish preview fish', size: SLOT_STRIDE * 16, usage: storage } ),
			list_buffer: await createResource( device, 'buffer', { label: 'fish preview list', size: 16, usage: storage, data: new Uint32Array( [ 0, 0, 0, 0 ] ) } ),
			mesh_buffer: null,
			material_buffer: null,
			group: null,
			vertex_count: 0,
		};

		const state = {
			page: page,
			gpu: gpu,
			device: device,
			renderer: renderer,
			preview: preview,
			orbit: createOrbitCamera( { target: [ 0, FISH_HEIGHT, 0 ], distance: 1.8, yaw_degrees: 200, pitch_degrees: -10 } ),
			species: null,
			materials: {},          // file -> material (every material the species uses, and any opened)
			changed_materials: [],  // files changed since loaded (saved with the species)
			material_files: [],     // the fish materials in the library, plus new ones
			editing_material: null, // file of the material shown in the Material frame
			selected_fin: 0,
			selected_pattern: 0,
			curve_mode: 'side',     // 'side', 'top' or 'fin': what the curve pane shows
			history: createHistory(),
			mesh_dirty: true,
			materials_dirty: true,
			start_time: performance.now(),
			last_time: performance.now(),
		};
		state.orbit.min_distance = 0.4;
		attachOrbitInput( state.orbit, page.canvas );
		state.curves = createCurveEditor( curve_canvas, {
			on_change: () => {
				state.mesh_dirty = true;
			},
			on_commit: () => noteChange( state ),
		} );
		state.material_files = await listLibrary( 'fish_materials' );
		buildSidebar( state );
		await buildTopBar( state );
		setStatus( page, 'Ready' );
		requestAnimationFrame( ( now ) => frameLoop( state, now ) );
	} catch ( error ) {
		console.error( error );
		setStatus( page, error.message, true );
	}
}

// The pane under the preview: buttons to pick what to edit, and the curve editor's canvas.
function buildCurvePane( page ) {
	const view_element = page.canvas.parentElement;
	view_element.style.display = 'flex';
	view_element.style.flexDirection = 'column';
	page.canvas.style.flex = '1 1 auto';
	page.canvas.style.minHeight = '0';
	const pane = document.createElement( 'div' );
	pane.style.cssText = 'flex: 0 0 300px; display: flex; flex-direction: column; border-top: 1px solid rgba( 255, 255, 255, 0.1 );';
	const bar = document.createElement( 'div' );
	bar.className = 'stack-tabs';
	bar.style.cssText = 'margin: 0; padding: 6px 8px; background: #111723;';
	pane.appendChild( bar );
	const canvas = document.createElement( 'canvas' );
	canvas.style.cssText = 'flex: 1 1 auto; min-height: 0; width: 100%; cursor: crosshair;';
	pane.appendChild( canvas );
	view_element.appendChild( pane );
	// the preview's hint at the top of the preview, clear of the pane
	const hint = view_element.querySelector( '.editor-hint' );
	hint.style.top = '10px';
	hint.style.bottom = 'auto';
	page.curve_bar = bar;
	return canvas;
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

// Rebuilds the mesh and the materials when they changed, then draws the fish swimming in place.
async function renderFrame( state, now ) {
	const device = state.device;
	const renderer = state.renderer;
	const preview = state.preview;
	const species = state.species;
	if ( !species ) {
		return;
	}
	await resizeRenderTargets( renderer, state.page.canvas );
	const dt = Math.min( ( now - state.last_time ) / 1000, 0.1 );
	state.last_time = now;
	if ( view.turntable ) {
		state.orbit.camera.yaw += dt * 0.4;
	}

	// the mesh and the materials, into their buffers (a new bind group when a buffer is replaced)
	let rebind = false;
	if ( state.mesh_dirty || state.materials_dirty ) {
		const mesh = buildFishMesh( species );
		// the mesh's material numbers are the places in its own list: the preview's material buffer
		// is that same list
		const list = mesh.materials.map( ( file ) => state.materials[ file ] || createFishMaterial( 'missing' ) );
		if ( state.mesh_dirty ) {
			state.mesh_dirty = false;
			if ( preview.mesh_buffer ) {
				preview.mesh_buffer.destroy();
			}
			preview.mesh_buffer = await createResource( device, 'buffer', { label: 'fish preview mesh', size: mesh.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, data: mesh.data } );
			preview.vertex_count = mesh.vertex_count;
			rebind = true;
		}
		state.materials_dirty = false;
		const packed = packFishMaterials( list );
		if ( preview.material_buffer ) {
			preview.material_buffer.destroy();
		}
		preview.material_buffer = await createResource( device, 'buffer', { label: 'fish preview materials', size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, data: packed } );
		rebind = true;
		refreshStats( state, mesh );
	}
	if ( rebind || !preview.group ) {
		preview.group = await createResource( device, 'bind_group', {
			label: 'fish preview',
			pipeline: preview.pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: preview.draw_buffer,
				2: preview.mesh_buffer,
				3: preview.species_buffer,
				4: preview.fish_buffer,
				5: preview.list_buffer,
				6: renderer.irradiance_buffer,
				7: renderer.transmittance_lut,
				8: renderer.lut_sampler,
				9: renderer.cloud_shadow_map,
				10: renderer.caustics_buffer,
				11: renderer.caustics_map,
				12: renderer.caustics_sampler,
				13: preview.material_buffer,
			},
		} );
	}

	// the species' swimming, and the one fish: 1 m long, in place, swimming along +x at the
	// species' speed in body lengths per second (so the tail beats as it would in the water)
	const swim = species.swim;
	const behaviour = species.behaviour;
	const table = new Float32Array( SPECIES_STRIDE * 4 );
	table.set( [ 1, 1, behaviour.speed, swim.amplitude ], 8 );
	table.set( [ swim.wave_length, swim.beats_per_length, 0, 0 ], 12 );
	device.queue.writeBuffer( preview.species_buffer, 0, table );
	const mean_size = ( behaviour.size[ 0 ] + behaviour.size[ 1 ] ) * 0.5;
	const speed = behaviour.speed / Math.max( mean_size, 0.01 ) * view.swim;
	// the tail beat moves on by the lengths swum this frame (as the island's simulation does)
	state.tail_phase = ( ( state.tail_phase || 0 ) + Math.max( speed, behaviour.speed / Math.max( mean_size, 0.01 ) * 0.3 ) * dt * swim.beats_per_length ) % 1;
	device.queue.writeBuffer( preview.fish_buffer, 0, new Float32Array( [
		0, FISH_HEIGHT, 0, 1,
		Math.max( speed, 1e-3 ), 0, 0, 0.3,
		0, 1, 1, 0.5,
		0, state.tail_phase, 0, 0,
	] ) );

	// draw
	const matrices = getOrbitMatrices( state.orbit, renderer.size[ 0 ] / renderer.size[ 1 ] );
	writeFrameUniforms( renderer, { camera_position: state.orbit.camera.position, matrices: matrices }, view, ( now - state.start_time ) / 1000 );
	const encoder = device.createCommandEncoder( { label: 'fish preview' } );
	encodeAtmosphere( encoder, renderer );
	const canvas_view = state.gpu.context.getCurrentTexture().createView();
	const pass = beginScenePass( encoder, renderer );
	pass.setPipeline( preview.pipeline );
	pass.setBindGroup( 0, preview.group );
	pass.draw( preview.vertex_count, 1 );
	drawSkyBackground( pass, renderer );
	pass.end();
	encodeTonemap( encoder, renderer, canvas_view );
	device.queue.submit( [ encoder.finish() ] );
}

// ---- changes and undo ----

// A parameter changed: rebuild, and record an undo step (quick changes merge into one).
function noteChange( state ) {
	state.mesh_dirty = true;
	state.materials_dirty = true;
	recordHistory( state.history, snapshot( state ) );
}

// A material changed: remember to save it, rebuild, record an undo step.
function noteMaterialChange( state, file ) {
	if ( !state.changed_materials.includes( file ) ) {
		state.changed_materials.push( file );
	}
	noteChange( state );
}

function snapshot( state ) {
	const changed = {};
	for ( const file of state.changed_materials ) {
		changed[ file ] = state.materials[ file ];
	}
	return {
		data: JSON.stringify( { species: state.species, materials: changed } ),
		selected_fin: state.selected_fin,
	};
}

function restoreSnapshot( state, step ) {
	const data = JSON.parse( step.data );
	state.species = data.species;
	for ( const [ file, material ] of Object.entries( data.materials ) ) {
		state.materials[ file ] = material;
	}
	state.selected_fin = Math.min( step.selected_fin, state.species.fins.length - 1 );
	state.page.name_input.value = state.species.name;
	state.mesh_dirty = true;
	state.materials_dirty = true;
	refreshAll( state );
}

function undo( state ) {
	const step = undoHistory( state.history );
	if ( step ) {
		restoreSnapshot( state, step );
	}
}

function redo( state ) {
	const step = redoHistory( state.history );
	if ( step ) {
		restoreSnapshot( state, step );
	}
}

// Shows a species (after New / Load), loading the materials it uses.
async function setSpecies( state, species ) {
	state.species = species;
	state.changed_materials = [];
	state.selected_fin = 0;
	state.selected_pattern = 0;
	state.page.name_input.value = species.name;
	await loadMaterials( state );
	state.editing_material = species.body.material;
	state.mesh_dirty = true;
	state.materials_dirty = true;
	resetHistory( state.history, snapshot( state ) );
	state.curve_mode = 'side';
	refreshAll( state );
	frameCurves( state.curves );
	drawCurves( state.curves );
}

// Loads every material the species uses that is not loaded yet (a missing file becomes a new
// default material of that name, to be saved with the species).
async function loadMaterials( state ) {
	const files = [ state.species.body.material ].concat( state.species.fins.map( ( fin ) => fin.material ) );
	for ( const file of files ) {
		if ( state.materials[ file ] ) {
			continue;
		}
		try {
			state.materials[ file ] = await loadLibraryFile( 'fish_materials', file );
		} catch ( error ) {
			state.materials[ file ] = createFishMaterial( file.replace( /\.json$/, '' ).replace( /_/g, ' ' ) );
			state.changed_materials.push( file );
			setStatus( state.page, `Material ${ file } not found: made a new one`, true );
		}
		if ( !state.material_files.includes( file ) ) {
			state.material_files.push( file );
		}
	}
}

// ---- sidebar ----

function buildSidebar( state ) {
	const panel = state.page.panel;
	state.ui = {};
	state.ui.body = addFrame( panel, 'Body' );
	state.ui.fins = addFrame( panel, 'Fins' );
	state.ui.material = addFrame( panel, 'Material' );
	state.ui.swim = addFrame( panel, 'Swimming' );
	state.ui.behaviour = addFrame( panel, 'Behaviour', { open: false } );
	state.ui.boids = addFrame( panel, 'Schooling', { open: false } );

	// preview settings (not saved with the fish)
	const preview = addFrame( panel, 'Preview' );
	state.ui.stats = document.createElement( 'div' );
	state.ui.stats.className = 'panel-note';
	preview.appendChild( state.ui.stats );
	addCheckbox( preview, { label: 'Turntable', value: view.turntable, on_change: ( v ) => { view.turntable = v; } } );
	addSlider( preview, { label: 'Swim speed', min: 0, max: 3, step: 0.01, value: view.swim, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { view.swim = v; } } );
	addSlider( preview, { label: 'Time', min: 5, max: 19, step: 0.01, value: view.time_of_day, format: formatTime, on_change: ( v ) => { view.time_of_day = v; } } );
	addSlider( preview, { label: 'Sun heading', min: -180, max: 180, step: 1, value: view.sun_heading, format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { view.sun_heading = v; } } );
	addSlider( preview, { label: 'Exposure', min: -3, max: 3, step: 0.05, value: view.exposure_ev, format: ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV', on_change: ( v ) => { view.exposure_ev = v; } } );
}

function refreshAll( state ) {
	refreshBody( state );
	refreshFins( state );
	refreshMaterial( state );
	refreshSpeciesSettings( state );
	refreshCurvePane( state );
}

// A slider for one number in an object; `material` marks it as a material edit.
function numberSlider( state, section, label, object, key, min, max, step, format, material ) {
	return addSlider( section, {
		label: label,
		min: min,
		max: max,
		step: step,
		value: object[ key ],
		format: format,
		on_change: ( v ) => {
			object[ key ] = v;
			if ( material ) {
				noteMaterialChange( state, material );
			} else {
				noteChange( state );
			}
		},
	} );
}

// A material picker: the library's fish materials (and any new ones).
function materialSelect( state, section, label, object, key ) {
	addSelect( section, {
		label: label,
		options: state.material_files,
		value: object[ key ],
		on_change: async ( v ) => {
			object[ key ] = v;
			await loadMaterials( state );
			state.editing_material = v;
			noteChange( state );
			refreshMaterial( state );
		},
	} );
}

function refreshBody( state ) {
	const section = state.ui.body;
	const body = state.species.body;
	section.innerHTML = '';
	materialSelect( state, section, 'Material', body, 'material' );
	numberSlider( state, section, 'Slices', body, 'slices', 4, 48, 1, ( v ) => v.toFixed( 0 ) );
	numberSlider( state, section, 'Points around', body, 'around', 4, 32, 1, ( v ) => v.toFixed( 0 ) );
	addButton( section, { label: 'Edit the side profile', on_click: () => showCurves( state, 'side' ) } );
	addButton( section, { label: 'Edit the top profile', on_click: () => showCurves( state, 'top' ) } );
}

function finName( fin, fins ) {
	const same = fins.filter( ( other ) => other.type === fin.type );
	return same.length > 1 ? `${ fin.type } ${ same.indexOf( fin ) + 1 }` : fin.type;
}

function refreshFins( state ) {
	const section = state.ui.fins;
	const fins = state.species.fins;
	section.innerHTML = '';
	addItemList( section, {
		items: fins,
		selected: state.selected_fin,
		name: ( fin ) => finName( fin, fins ),
		on_select: ( index ) => {
			state.selected_fin = index;
			refreshFins( state );
			showCurves( state, 'fin' );
		},
		on_add: () => {
			fins.push( createFin( 'dorsal', state.species.body.material ) );
			state.selected_fin = fins.length - 1;
			noteChange( state );
			refreshFins( state );
			showCurves( state, 'fin' );
		},
		on_duplicate: ( index ) => {
			fins.splice( index + 1, 0, JSON.parse( JSON.stringify( fins[ index ] ) ) );
			state.selected_fin = index + 1;
			noteChange( state );
			refreshFins( state );
		},
		on_remove: ( index ) => {
			fins.splice( index, 1 );
			state.selected_fin = Math.min( index, fins.length - 1 );
			noteChange( state );
			refreshFins( state );
			showCurves( state, fins.length > 0 ? 'fin' : 'side' );
		},
	} );
	const fin = fins[ state.selected_fin ];
	if ( !fin ) {
		return;
	}
	const lengths = ( v ) => v.toFixed( 3 );
	addSelect( section, {
		label: 'Type',
		options: FIN_TYPES,
		value: fin.type,
		on_change: ( v ) => {
			fin.type = v;
			noteChange( state );
			refreshFins( state );
		},
	} );
	materialSelect( state, section, 'Material', fin, 'material' );
	if ( fin.type !== 'tail' ) {
		numberSlider( state, section, 'Along the body', fin, 'attach', 0, 1, 0.005, ( v ) => v.toFixed( 3 ) );
	}
	numberSlider( state, section, 'Angle', fin, 'angle', -90, 90, 1, ( v ) => Math.round( v ) + ' deg' );
	numberSlider( state, section, 'Bend', fin, 'bend', -3, 3, 0.01, ( v ) => v.toFixed( 2 ) );
	numberSlider( state, section, 'Twist', fin, 'twist', -3, 3, 0.01, ( v ) => v.toFixed( 2 ) );
	numberSlider( state, section, 'Ripple', fin, 'ripple', 0, 0.03, 0.0005, lengths );
	numberSlider( state, section, 'Ripple size', fin, 'ripple_size', 0.01, 0.3, 0.005, lengths );
	numberSlider( state, section, 'Follows the body', fin, 'follow', 0, 1.5, 0.01, ( v ) => v.toFixed( 2 ) );
	numberSlider( state, section, 'Flutter', fin, 'flutter', 0, 0.05, 0.0005, lengths );
	addButton( section, { label: 'Edit the outline', on_click: () => showCurves( state, 'fin' ) } );
}

function refreshMaterial( state ) {
	const section = state.ui.material;
	section.innerHTML = '';
	addSelect( section, {
		label: 'Editing',
		options: state.material_files,
		value: state.editing_material,
		on_change: async ( v ) => {
			state.editing_material = v;
			if ( !state.materials[ v ] ) {
				state.materials[ v ] = await loadLibraryFile( 'fish_materials', v );
			}
			state.selected_pattern = 0;
			refreshMaterial( state );
		},
	} );
	addButton( section, {
		label: 'New material',
		on_click: () => {
			const name = prompt( 'Name of the new material?', 'new material' );
			if ( !name ) {
				return;
			}
			const file = assetFileName( name );
			if ( !state.materials[ file ] ) {
				state.materials[ file ] = createFishMaterial( name );
			}
			if ( !state.material_files.includes( file ) ) {
				state.material_files.push( file );
			}
			state.editing_material = file;
			noteMaterialChange( state, file );
			refreshAll( state );
		},
	} );
	const file = state.editing_material;
	const material = state.materials[ file ];
	if ( !material ) {
		return;
	}
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = state.changed_materials.includes( file ) ? `${ file } (changed: saved with the fish)` : file;
	section.appendChild( note );
	const colour = ( label, object, key ) => addColour( section, {
		label: label,
		value: toHex( object[ key ] ),
		on_change: ( v ) => {
			object[ key ] = fromHex( v );
			noteMaterialChange( state, file );
		},
	} );
	const amount = ( v ) => v.toFixed( 2 );
	colour( 'Back', material, 'back' );
	colour( 'Belly', material, 'belly' );
	numberSlider( state, section, 'Silver', material, 'silver', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Roughness', material, 'roughness', 0.03, 1, 0.01, amount, file );
	numberSlider( state, section, 'Translucency', material, 'translucency', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Scales', material, 'scales', 0, 1, 0.01, amount, file );

	// pattern layers
	const patterns = material.patterns;
	addItemList( section, {
		items: patterns,
		selected: state.selected_pattern,
		name: ( pattern ) => pattern.type,
		on_select: ( index ) => {
			state.selected_pattern = index;
			refreshMaterial( state );
		},
		on_add: () => {
			if ( patterns.length >= MAX_PATTERNS ) {
				setStatus( state.page, `At most ${ MAX_PATTERNS } pattern layers`, true );
				return;
			}
			patterns.push( createFishPattern( 'stripes' ) );
			state.selected_pattern = patterns.length - 1;
			noteMaterialChange( state, file );
			refreshMaterial( state );
		},
		on_remove: ( index ) => {
			patterns.splice( index, 1 );
			state.selected_pattern = Math.max( index - 1, 0 );
			noteMaterialChange( state, file );
			refreshMaterial( state );
		},
		on_move: ( index, direction ) => {
			const moved = patterns.splice( index, 1 )[ 0 ];
			patterns.splice( index + direction, 0, moved );
			state.selected_pattern = index + direction;
			noteMaterialChange( state, file );
			refreshMaterial( state );
		},
	} );
	const pattern = patterns[ state.selected_pattern ];
	if ( !pattern ) {
		return;
	}
	addSelect( section, {
		label: 'Pattern',
		options: PATTERN_TYPES,
		value: pattern.type,
		on_change: ( v ) => {
			pattern.type = v;
			noteMaterialChange( state, file );
			refreshMaterial( state );
		},
	} );
	colour( 'Colour', pattern, 'colour' );
	numberSlider( state, section, 'Amount', pattern, 'amount', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Scale', pattern, 'scale', 0.5, 60, 0.1, ( v ) => v.toFixed( 1 ) + ' per length', file );
	numberSlider( state, section, 'Rotation', pattern, 'rotation', -90, 90, 1, ( v ) => Math.round( v ) + ' deg', file );
	numberSlider( state, section, 'Along from', pattern.along, 0, 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Along to', pattern.along, 1, 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Height from', pattern.height, 0, -1, 1, 0.01, amount, file );
	numberSlider( state, section, 'Height to', pattern.height, 1, -1, 1, 0.01, amount, file );
}

// Swimming, behaviour and schooling: plain numbers of the species file.
function refreshSpeciesSettings( state ) {
	const species = state.species;
	const metres = ( v ) => v.toFixed( 2 ) + ' m';
	const plain = ( v ) => v.toFixed( 2 );

	let section = state.ui.swim;
	section.innerHTML = '';
	numberSlider( state, section, 'Wave length', species.swim, 'wave_length', 0.2, 3, 0.01, ( v ) => v.toFixed( 2 ) + ' lengths' );
	numberSlider( state, section, 'Wave amount', species.swim, 'amplitude', 0, 0.2, 0.001, ( v ) => v.toFixed( 3 ) );
	numberSlider( state, section, 'Tail beats', species.swim, 'beats_per_length', 0.1, 3, 0.01, ( v ) => v.toFixed( 2 ) + ' per length' );

	const behaviour = species.behaviour;
	section = state.ui.behaviour;
	section.innerHTML = '';
	numberSlider( state, section, 'Length from', behaviour.size, 0, 0.03, 3, 0.01, metres );
	numberSlider( state, section, 'Length to', behaviour.size, 1, 0.03, 3, 0.01, metres );
	numberSlider( state, section, 'Swim speed', behaviour, 'speed', 0.05, 4, 0.01, ( v ) => v.toFixed( 2 ) + ' m/s' );
	numberSlider( state, section, 'Shallowest', behaviour.depth, 0, 0.3, 40, 0.1, metres );
	numberSlider( state, section, 'Deepest', behaviour.depth, 1, 0.5, 60, 0.1, metres );
	numberSlider( state, section, 'School from', behaviour.school_size, 0, 1, 150, 1, ( v ) => v.toFixed( 0 ) + ' fish' );
	numberSlider( state, section, 'School to', behaviour.school_size, 1, 1, 150, 1, ( v ) => v.toFixed( 0 ) + ' fish' );
	numberSlider( state, section, 'School radius from', behaviour.school_radius, 0, 0.5, 20, 0.1, metres );
	numberSlider( state, section, 'School radius to', behaviour.school_radius, 1, 0.5, 20, 0.1, metres );

	const boids = species.boids;
	section = state.ui.boids;
	section.innerHTML = '';
	numberSlider( state, section, 'Sight', boids, 'sight', 0.5, 15, 0.1, metres );
	numberSlider( state, section, 'Personal space', boids, 'space', 0.5, 6, 0.1, ( v ) => v.toFixed( 1 ) + ' lengths' );
	numberSlider( state, section, 'Alignment', boids, 'alignment', 0, 3, 0.01, plain );
	numberSlider( state, section, 'Cohesion', boids, 'cohesion', 0, 3, 0.01, plain );
	numberSlider( state, section, 'Separation', boids, 'separation', 0, 5, 0.01, plain );
	numberSlider( state, section, 'Goal pull', boids, 'goal', 0, 2, 0.01, plain );
	numberSlider( state, section, 'Turn rate', boids, 'turn_rate', 0.2, 8, 0.05, ( v ) => v.toFixed( 2 ) + ' rad/s' );
	numberSlider( state, section, 'Acceleration', boids, 'acceleration', 0.1, 5, 0.05, ( v ) => v.toFixed( 2 ) + ' m/s2' );
	numberSlider( state, section, 'Flee distance', boids, 'flee_distance', 0, 15, 0.1, metres );
	numberSlider( state, section, 'Flee strength', boids, 'flee_strength', 0, 4, 0.05, plain );
}

function refreshStats( state, mesh ) {
	if ( state.ui && state.ui.stats ) {
		state.ui.stats.textContent = `${ mesh.vertex_count / 3 } triangles, ${ mesh.materials.length } material(s)`;
	}
}

// ---- the curve pane ----

// Shows the side profile, the top profile or the selected fin's outline in the curve pane.
function showCurves( state, mode ) {
	state.curve_mode = mode;
	refreshCurvePane( state );
}

function refreshCurvePane( state ) {
	const bar = state.page.curve_bar;
	const species = state.species;
	const fin = species.fins[ state.selected_fin ];
	if ( state.curve_mode === 'fin' && !fin ) {
		state.curve_mode = 'side';
	}
	bar.innerHTML = '';
	const choices = [ [ 'side', 'Side profile' ], [ 'top', 'Top profile' ] ];
	if ( fin ) {
		choices.push( [ 'fin', 'Fin outline: ' + finName( fin, species.fins ) ] );
	}
	for ( const [ mode, label ] of choices ) {
		const button = document.createElement( 'button' );
		button.textContent = label;
		button.classList.toggle( 'selected', state.curve_mode === mode );
		button.addEventListener( 'click', () => showCurves( state, mode ) );
		bar.appendChild( button );
	}
	const frame = document.createElement( 'button' );
	frame.textContent = 'Frame';
	frame.addEventListener( 'click', () => {
		frameCurves( state.curves );
		drawCurves( state.curves );
	} );
	bar.appendChild( frame );
	const hint = document.createElement( 'span' );
	hint.style.cssText = 'margin-left: auto; color: rgba( 255, 255, 255, 0.45 ); font-size: 11px; align-self: center;';
	hint.textContent = 'drag: move point \u00b7 double-click: add \u00b7 right-click: delete \u00b7 wheel: zoom \u00b7 drag empty: pan';
	bar.appendChild( hint );

	const body = species.body;
	if ( state.curve_mode === 'side' ) {
		setCurves( state.curves, {
			curves: [
				{ points: body.side_profile.top, type: 'profile', colour: '#ffb36b' },
				{ points: body.side_profile.bottom, type: 'profile', colour: '#7fc4ff' },
			],
			fill_between: [ 0, 1 ],
			smooth: curveValue,
		} );
	} else if ( state.curve_mode === 'top' ) {
		setCurves( state.curves, {
			curves: [ { points: body.top_profile, type: 'profile', colour: '#ffb36b' } ],
			fill_mirror: 0,
			smooth: curveValue,
		} );
	} else {
		setCurves( state.curves, { curves: [ { points: fin.outline, type: 'outline', colour: '#ffb36b' } ] } );
	}
}

// ---- top bar ----

async function buildTopBar( state ) {
	const page = state.page;
	const buttons = page.buttons;
	page.name_input.addEventListener( 'change', () => {
		state.species.name = page.name_input.value.trim() || 'untitled';
		noteChange( state );
	} );
	buttons.undo.addEventListener( 'click', () => undo( state ) );
	buttons.redo.addEventListener( 'click', () => redo( state ) );
	buttons.new.addEventListener( 'click', async () => {
		if ( confirm( 'Start a new fish? Unsaved changes will be lost.' ) ) {
			await setSpecies( state, createFishSpecies( 'new fish', state.material_files[ 0 ] || 'new_material.json' ) );
		}
	} );
	buttons.load.addEventListener( 'click', async () => {
		try {
			const species = await openJsonFile();
			if ( species ) {
				await setSpecies( state, species );
			}
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
	} );
	// Save: the species into assets/fish/ (asks before replacing a file), then every material
	// changed since it was loaded into assets/fish_materials/; downloads when there is no server
	const save = async () => {
		const file_name = assetFileName( state.species.name );
		let result = await saveAsset( 'fish', file_name, state.species, false );
		if ( result === 'exists' ) {
			if ( !confirm( `${ file_name } already exists in the library. Overwrite it?` ) ) {
				setStatus( page, 'Not saved' );
				return;
			}
			result = await saveAsset( 'fish', file_name, state.species, true );
		}
		for ( const file of state.changed_materials ) {
			await saveAsset( 'fish_materials', file, state.materials[ file ], true );
		}
		const materials_note = state.changed_materials.length > 0 ? ` and ${ state.changed_materials.length } material(s)` : '';
		state.changed_materials = [];
		refreshMaterial( state );
		if ( result === 'saved' ) {
			setStatus( page, `Saved assets/fish/${ file_name }${ materials_note }` );
			await refreshLibrary();
		} else {
			setStatus( page, `Downloaded ${ file_name }${ materials_note } (no local server to save into the project)` );
		}
	};
	buttons.save.addEventListener( 'click', save );

	// library: the species files in assets/fish/ (refreshed after every save)
	const select = page.library_select;
	let files = [];
	const refreshLibrary = async () => {
		files = await listLibrary( 'fish' );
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
			await setSpecies( state, await loadLibraryFile( 'fish', select.value ) );
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
		select.value = '';
	} );
	// start with the first library fish, if there is one
	if ( files.length > 0 ) {
		await setSpecies( state, await loadLibraryFile( 'fish', files[ 0 ] ) );
	} else {
		await setSpecies( state, createFishSpecies( 'new fish', state.material_files[ 0 ] || 'new_material.json' ) );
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
		}
	} );
}

// ---- small helpers ----

// Material colours are linear; the colour picker shows them as sRGB.
function toHex( colour ) {
	return '#' + colour.map( ( c ) => Math.round( Math.pow( Math.max( 0, Math.min( 1, c ) ), 1 / 2.2 ) * 255 ).toString( 16 ).padStart( 2, '0' ) ).join( '' );
}

function fromHex( hex ) {
	const value = [ 1, 3, 5 ].map( ( at ) => parseInt( hex.slice( at, at + 2 ), 16 ) / 255 );
	return value.map( ( c ) => Math.round( Math.pow( c, 2.2 ) * 1000 ) / 1000 );
}

function formatTime( hours ) {
	const h = Math.floor( hours ) % 24;
	const m = Math.floor( ( hours - Math.floor( hours ) ) * 60 );
	return String( h ).padStart( 2, '0' ) + ':' + String( m ).padStart( 2, '0' );
}
