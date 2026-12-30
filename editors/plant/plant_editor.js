// ---------------------------------------------------------------------------
// Plant Editor (DESIGN.md 4.10): makes plants (assets/plants/<name>.json) and plant materials
// (assets/plant_materials/<name>.json) for the island's plant generators (island/scatter.js).
//	Plant    - seed, how strongly it sways and flutters
//	Levels   - the list of levels (level 0 grows from the root, each later level along the one
//	           before it) and the selected level's controls (shared/generators/plant.js)
//	Material - the plant material of the selected level (shared/generators/plant_material.js)
//	Preview  - under or above the water, the current / surge / wind, which LOD to show
// The preview draws the plant with the island's own plant shader (shared/shaders/plant/plant.wgsl)
// and shadow cascades (island/shadows.js), so a tree shadows itself as it will in the island.
// A tree's cards show a spray: another plant file, whose pictures are taken here when it is picked
// (shared/generators/plant_spray.js). Open the spray itself in the editor to change its leaves.
//
// The last LOD of a tree is its impostor (shared/generators/plant_impostor.js): its pictures are
// taken again after each edit while that LOD is showing.
//
// Flow: an edit marks the mesh dirty and records an undo step; the frame loop rebuilds what is
// dirty, then draws. Structure edits (levels, types, materials) redraw the sidebar; slider edits
// do not, so a slider stays under the mouse while dragging.
// Save writes the plant and every material changed since it was loaded.
// ---------------------------------------------------------------------------

import { initGpu } from '../../shared/gpu/device.js';
import { createResource } from '../../shared/gpu/resources.js';
import { loadShaderSource } from '../../shared/gpu/shader_loader.js';
import { addFrame, addSlider, addCheckbox, addSelect, addButton, addColour, addItemList } from '../../shared/panel.js';
import { HDR_FORMAT, DEPTH_FORMAT, createRenderer, getSunDirection, resizeRenderTargets, writeFrameUniforms, encodeAtmosphere, beginScenePass, drawSkyBackground, encodeTonemap } from '../../shared/renderer.js';
import { createPlant, createPlantLevel, upgradePlant, buildPlantMesh, plantMaterialFiles, plantSprayFile, hasImpostor, PLANT_FORMS, LEVEL_TYPES, ARRANGEMENTS, MAX_LEVELS, PLANT_LOD_COUNT, PLANT_VERTEX_FLOATS } from '../../shared/generators/plant.js';
import { createMaterialArray, syncMaterialArray } from '../../shared/generators/material_array.js';
import { createPlantMaterial, upgradePlantMaterial, packPlantDraw, plantTextureFiles, MAX_PLANT_TEXTURES, PLANT_TEXTURE_SIZE, PLANT_DRAW_BYTES } from '../../shared/generators/plant_material.js';
import { measureSpray, bakeSpray, createBlankSpray, destroySpray } from '../../shared/generators/plant_spray.js';
import { createImpostorBaker, bakeImpostor, destroyImpostor, IMPOSTOR_VERTICES, IMPOSTOR_BAKE_LOD } from '../../shared/generators/plant_impostor.js';
import { createShadows, updateShadows, SHADOW_CASCADES, SHADOW_FORMAT } from '../../island/shadows.js';
import { createEditorPage, setStatus, isTypingInText } from '../framework/editor_page.js';
import { createHistory, resetHistory, recordHistory, undoHistory, redoHistory } from '../framework/history.js';
import { createOrbitCamera, attachOrbitInput, getOrbitMatrices } from '../framework/orbit_camera.js';
import { saveAsset, openJsonFile, listLibrary, loadLibraryFile, assetFileName } from '../framework/file_io.js';

const PLANT_MOTION_BYTES = 48;   // PlantMotion in plant.wgsl

// Preview and lighting settings (not part of the plant).
const view = {
	turntable: false,
	under_water: true,
	shadows: true,
	current: 0.4,
	surge: 1,
	surge_period: 7,
	wind_speed: 6,
	lod: 0,
	time_of_day: 10.5,
	sun_heading: -40,
	sun_size: 0.75,
	haze: 0.78,
	exposure_ev: 0,
};

start();

async function start() {
	const page = createEditorPage( {
		title: 'Plant Editor',
		hint: 'drag: rotate \u00b7 wheel: zoom \u00b7 Ctrl+Z / Ctrl+Y: undo / redo \u00b7 Ctrl+S: save',
	} );
	try {
		setStatus( page, 'Starting WebGPU...' );
		const gpu = await initGpu( page.canvas, ( message ) => setStatus( page, message, true ) );
		const device = gpu.device;
		setStatus( page, 'Compiling shaders...' );
		const renderer = await createRenderer( device, gpu.format );
		const module = await createResource( device, 'shader', { label: 'plant.wgsl', code: await loadShaderSource( 'plant/plant.wgsl' ) } );
		const impostor_module = await createResource( device, 'shader', { label: 'impostor.wgsl', code: await loadShaderSource( 'plant/impostor.wgsl' ) } );
		const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
		const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
		// one plant instance at the origin, standing up, first on its visible list
		const instance = new Float32Array( [ 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0 ] );
		const preview = {
			pipeline: await createResource( device, 'render_pipeline', {
				label: 'plant preview',
				module: module,
				vertex_entry: 'vs_main',
				fragment_entry: 'fs_main',
				target_format: HDR_FORMAT,
				depth_format: DEPTH_FORMAT,
				depth_compare: 'greater',
				depth_write: true,
			} ),
			draw_buffer: await createResource( device, 'buffer', { label: 'plant preview draw', size: PLANT_DRAW_BYTES, usage: uniform } ),
			motion_buffer: await createResource( device, 'buffer', { label: 'plant preview motion', size: PLANT_MOTION_BYTES, usage: uniform } ),
			instance_buffer: await createResource( device, 'buffer', { label: 'plant preview instance', size: 64, usage: storage, data: instance } ),
			visible_buffer: await createResource( device, 'buffer', { label: 'plant preview visible', size: 16, usage: storage, data: new Uint32Array( [ 0, 0, 0, 0 ] ) } ),
			// the same plant drawn into the shadow cascades
			shadow_pipeline: await createResource( device, 'render_pipeline', {
				label: 'plant preview shadow',
				module: module,
				vertex_entry: 'vs_shadow',
				fragment_entry: 'fs_shadow',
				target_formats: [],
				depth_format: SHADOW_FORMAT,
				depth_compare: 'less',
				depth_write: true,
				depth_bias_slope: 2,
			} ),
			// a tree's last LOD, and the same into the shadow cascades
			impostor_pipeline: await createResource( device, 'render_pipeline', {
				label: 'impostor preview',
				module: impostor_module,
				target_format: HDR_FORMAT,
				depth_format: DEPTH_FORMAT,
				depth_compare: 'greater',
				depth_write: true,
			} ),
			impostor_shadow_pipeline: await createResource( device, 'render_pipeline', {
				label: 'impostor preview shadow',
				module: impostor_module,
				vertex_entry: 'vs_shadow',
				fragment_entry: 'fs_shadow',
				target_formats: [],
				depth_format: SHADOW_FORMAT,
				depth_compare: 'less',
				depth_write: true,
				depth_bias_slope: 2,
			} ),
			baker: await createImpostorBaker( device ),
			impostor: null,          // the tree's pictures while its last LOD shows, else null
			shadows: await createShadows( device ),
			spray_sampler: await createResource( device, 'sampler', { label: 'spray sampler', filter: 'linear', address: 'clamp-to-edge', anisotropy: 8 } ),
			blank_spray: await createBlankSpray( device ),
			textures: await createMaterialArray( device, { label: 'plant', layers: MAX_PLANT_TEXTURES, size: PLANT_TEXTURE_SIZE } ),   // on corals and sponges
			vertex_buffer: null,
			index_buffer: null,
			pivot_buffer: null,
			group: null,
			shadow_groups: [],
			index_count: 0,
		};

		const state = {
			page: page,
			gpu: gpu,
			device: device,
			renderer: renderer,
			preview: preview,
			orbit: createOrbitCamera( { target: [ 0, 1, 0 ], distance: 4, yaw_degrees: 200, pitch_degrees: -5 } ),
			plant: null,
			materials: {},          // file -> material (every material the plant uses, and any opened)
			changed_materials: [],  // files changed since loaded (saved with the plant)
			material_files: [],     // the plant materials in the library, plus new ones
			texture_files: [],      // the Material Editor materials, for the textures of corals and sponges
			plant_files: [],        // the plants in the library (a tree's cards pick their spray from these)
			spray: null,            // the plant's spray: { file, measured, pictures }, or null
			selected_level: 0,
			history: createHistory(),
			mesh_dirty: true,
			start_time: performance.now(),
			last_time: performance.now(),
		};
		state.orbit.min_distance = 0.3;
		state.orbit.max_distance = 80;
		attachOrbitInput( state.orbit, page.canvas );
		state.material_files = await listLibrary( 'plant_materials' );
		state.plant_files = await listLibrary( 'plants' );
		state.texture_files = await listLibrary( 'materials' );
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

// Rebuilds the mesh (at the chosen LOD) and the materials when they changed, then draws the plant.
async function renderFrame( state, now ) {
	const device = state.device;
	const renderer = state.renderer;
	const preview = state.preview;
	const plant = state.plant;
	if ( !plant ) {
		return;
	}
	await resizeRenderTargets( renderer, state.page.canvas );
	const dt = Math.min( ( now - state.last_time ) / 1000, 0.1 );
	state.last_time = now;
	if ( view.turntable ) {
		state.orbit.camera.yaw += dt * 0.3;
	}

	// the mesh and its materials (a new bind group when a buffer is replaced)
	if ( state.mesh_dirty ) {
		state.mesh_dirty = false;
		// the last LOD of a tree shows pictures, taken of one of its meshes
		const as_impostor = hasImpostor( plant ) && view.lod === PLANT_LOD_COUNT - 1;
		const mesh = buildPlantMesh( plant, as_impostor ? IMPOSTOR_BAKE_LOD : view.lod, state.spray ? state.spray.measured : null );
		const vertex_data = mesh.vertices.length > 0 ? mesh.vertices : new Float32Array( PLANT_VERTEX_FLOATS );
		const index_data = mesh.indices.length > 0 ? mesh.indices : new Uint32Array( 4 );
		const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
		if ( preview.vertex_buffer ) {
			preview.vertex_buffer.destroy();
			preview.index_buffer.destroy();
			preview.pivot_buffer.destroy();
		}
		preview.vertex_buffer = await createResource( device, 'buffer', { label: 'plant preview vertices', size: vertex_data.byteLength, usage: storage, data: vertex_data } );
		preview.index_buffer = await createResource( device, 'buffer', { label: 'plant preview indices', size: index_data.byteLength, usage: storage, data: index_data } );
		preview.pivot_buffer = await createResource( device, 'buffer', { label: 'plant preview pivots', size: mesh.pivots.byteLength, usage: storage, data: mesh.pivots } );
		preview.index_count = mesh.index_count;
		const used_materials = {};
		for ( const file of mesh.materials ) {
			used_materials[ file ] = state.materials[ file ] || {};
		}
		await syncMaterialArray( preview.textures, plantTextureFiles( used_materials ) );
		device.queue.writeBuffer( preview.draw_buffer, 0, packPlantDraw( plant, mesh, state.materials, preview.textures ) );
		const pictures = state.spray ? state.spray.pictures : preview.blank_spray;
		if ( preview.impostor ) {
			destroyImpostor( preview.impostor );
			preview.impostor = null;
		}
		// what the mesh and the impostor both need
		const bindings = {
			0: renderer.frame_buffer,
			1: preview.draw_buffer,
			2: preview.motion_buffer,
			5: preview.instance_buffer,
			6: preview.visible_buffer,
			7: renderer.irradiance_buffer,
			8: renderer.transmittance_lut,
			9: renderer.lut_sampler,
			10: renderer.cloud_shadow_map,
			11: renderer.caustics_buffer,
			12: renderer.caustics_map,
			13: renderer.caustics_sampler,
			17: preview.shadows.info_buffer,
			18: preview.shadows.array_view,
			19: preview.shadows.sampler,
			24: renderer.sky_voxel_buffer,
			25: renderer.sky_voxel_map,
			26: renderer.sky_ground_map,
		};
		const shadow_bindings = {
			0: renderer.frame_buffer,
			1: preview.draw_buffer,
			2: preview.motion_buffer,
			5: preview.instance_buffer,
			6: preview.visible_buffer,
			17: preview.shadows.info_buffer,
		};
		if ( as_impostor ) {
			const buffers = { draw: preview.draw_buffer, vertices: preview.vertex_buffer, indices: preview.index_buffer, pivots: preview.pivot_buffer };
			preview.impostor = await bakeImpostor( preview.baker, renderer.frame_buffer, mesh, buffers, pictures, plant );
			preview.index_count = IMPOSTOR_VERTICES;
			const own = { 3: preview.impostor.info_buffer, 14: preview.impostor.colour, 15: preview.impostor.normal, 16: preview.impostor.detail, 21: preview.baker.sampler };
			Object.assign( bindings, own );
			Object.assign( shadow_bindings, own );
		} else {
			Object.assign( bindings, { 3: preview.vertex_buffer, 4: preview.index_buffer, 14: pictures.colour_view, 15: pictures.detail_view, 16: preview.spray_sampler, 21: preview.pivot_buffer } );
			Object.assign( bindings, { 27: preview.textures.views.albedo, 28: preview.textures.views.normal, 29: preview.textures.views.orm, 30: preview.textures.views.height, 31: preview.textures.sampler } );
			Object.assign( shadow_bindings, { 3: preview.vertex_buffer, 4: preview.index_buffer, 14: pictures.colour_view, 16: preview.spray_sampler, 21: preview.pivot_buffer } );
		}
		preview.group = await createResource( device, 'bind_group', {
			label: 'plant preview',
			pipeline: as_impostor ? preview.impostor_pipeline : preview.pipeline,
			bindings: bindings,
		} );
		preview.shadow_groups = [];
		for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
			preview.shadow_groups.push( await createResource( device, 'bind_group', {
				label: 'plant preview shadow ' + k,
				pipeline: as_impostor ? preview.impostor_shadow_pipeline : preview.shadow_pipeline,
				bindings: Object.assign( { 20: preview.shadows.cascade_buffers[ k ] }, shadow_bindings ),
			} ) );
		}
		// the counts of every LOD take a while on a big tree, so wait until the sliders rest
		clearTimeout( state.stats_timer );
		state.stats_timer = setTimeout( () => refreshStats( state ), 400 );
	}

	// the motion: the current (or wind) along +x, under or above the water as picked
	device.queue.writeBuffer( preview.motion_buffer, 0, new Float32Array( [
		1, 0, view.current, view.surge,
		1, 0, view.wind_speed, view.surge_period,
		view.under_water ? 0 : 1, 0, 0, 0,
	] ) );

	// draw
	const matrices = getOrbitMatrices( state.orbit, renderer.size[ 0 ] / renderer.size[ 1 ] );
	writeFrameUniforms( renderer, { camera_position: state.orbit.camera.position, matrices: matrices }, view, ( now - state.start_time ) / 1000 );
	const encoder = device.createCommandEncoder( { label: 'plant preview' } );
	encodeAtmosphere( encoder, renderer );
	// shadow cascades out to just past the plant
	const orbit = state.orbit;
	updateShadows( preview.shadows, orbit.camera.position, matrices.basis, orbit.camera.fov_degrees, renderer.size[ 0 ] / renderer.size[ 1 ], getSunDirection( view.time_of_day, view.sun_heading ), view.shadows, orbit.distance * 2 + 5 );
	for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
		const shadow_pass = encoder.beginRenderPass( {
			label: 'plant preview shadow ' + k,
			colorAttachments: [],
			depthStencilAttachment: { view: preview.shadows.layer_views[ k ], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
		} );
		if ( preview.shadows.enabled && preview.index_count > 0 ) {
			shadow_pass.setPipeline( preview.impostor ? preview.impostor_shadow_pipeline : preview.shadow_pipeline );
			shadow_pass.setBindGroup( 0, preview.shadow_groups[ k ] );
			shadow_pass.draw( preview.index_count, 1 );
		}
		shadow_pass.end();
	}
	const canvas_view = state.gpu.context.getCurrentTexture().createView();
	const pass = beginScenePass( encoder, renderer );
	if ( preview.index_count > 0 ) {
		pass.setPipeline( preview.impostor ? preview.impostor_pipeline : preview.pipeline );
		pass.setBindGroup( 0, preview.group );
		pass.draw( preview.index_count, 1 );
	}
	drawSkyBackground( pass, renderer );
	pass.end();
	encodeTonemap( encoder, renderer, canvas_view );
	device.queue.submit( [ encoder.finish() ] );
}

// ---- changes and undo ----

// A parameter changed: rebuild, and record an undo step (quick changes merge into one).
function noteChange( state ) {
	state.mesh_dirty = true;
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
		data: JSON.stringify( { plant: state.plant, materials: changed } ),
		selected_level: state.selected_level,
	};
}

function restoreSnapshot( state, step ) {
	const data = JSON.parse( step.data );
	state.plant = data.plant;
	for ( const [ file, material ] of Object.entries( data.materials ) ) {
		state.materials[ file ] = material;
	}
	state.selected_level = Math.min( step.selected_level, state.plant.levels.length - 1 );
	state.page.name_input.value = state.plant.name;
	state.mesh_dirty = true;
	loadSpray( state );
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

// Shows a plant (after New / Load), loading the materials it uses, and frames it in the view.
async function setPlant( state, plant ) {
	state.plant = upgradePlant( plant );
	state.changed_materials = [];
	state.selected_level = 0;
	state.page.name_input.value = state.plant.name;
	await loadMaterials( state );
	await loadSpray( state );
	// trees start in the air, everything else as last picked
	if ( hasImpostor( state.plant ) ) {
		view.under_water = false;
		state.ui.under_water.set( false );
	}
	const mesh = buildPlantMesh( state.plant, 2, state.spray ? state.spray.measured : null );
	state.orbit.target = [ 0, mesh.height * 0.5, 0 ];
	state.orbit.distance = Math.max( 0.6, mesh.height * 1.7, mesh.reach * 1.7 );
	state.mesh_dirty = true;
	resetHistory( state.history, snapshot( state ) );
	refreshAll( state );
}

// Loads the spray the plant's cards show (a plant file and its materials) and takes its pictures.
// Kept when it is the same file as before, unless reload is true.
async function loadSpray( state, reload ) {
	const file = plantSprayFile( state.plant );
	const old = state.spray;
	if ( old && old.file === file && !reload ) {
		return;
	}
	state.spray = null;
	if ( file ) {
		try {
			setStatus( state.page, `Taking the pictures of ${ file }...` );
			const plant = upgradePlant( await loadLibraryFile( 'plants', file ) );
			const materials = {};
			for ( const material_file of plantMaterialFiles( plant ) ) {
				materials[ material_file ] = await loadLibraryFile( 'plant_materials', material_file );
			}
			const measured = measureSpray( plant );
			state.spray = { file: file, measured: measured, pictures: await bakeSpray( state.device, measured, materials ) };
			setStatus( state.page, 'Ready' );
		} catch ( error ) {
			setStatus( state.page, `Spray ${ file }: ${ error.message }`, true );
		}
	}
	state.mesh_dirty = true;
	if ( old ) {
		// a moment later, when no frame draws with it any more
		setTimeout( () => destroySpray( old.pictures ), 2000 );
	}
}

// Loads every material the plant uses that is not loaded yet (a missing file becomes a new
// default material of that name, to be saved with the plant).
async function loadMaterials( state ) {
	for ( const file of plantMaterialFiles( state.plant ) ) {
		if ( state.materials[ file ] ) {
			continue;
		}
		try {
			state.materials[ file ] = upgradePlantMaterial( await loadLibraryFile( 'plant_materials', file ) );
		} catch ( error ) {
			state.materials[ file ] = createPlantMaterial( file.replace( /\.json$/, '' ).replace( /_/g, ' ' ) );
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
	state.ui.plant = addFrame( panel, 'Plant' );
	state.ui.levels = addFrame( panel, 'Levels' );
	state.ui.material = addFrame( panel, 'Material' );

	// preview settings (not saved with the plant)
	const preview = addFrame( panel, 'Preview' );
	state.ui.stats = document.createElement( 'div' );
	state.ui.stats.className = 'panel-note';
	preview.appendChild( state.ui.stats );
	addCheckbox( preview, { label: 'Turntable', value: view.turntable, on_change: ( v ) => { view.turntable = v; } } );
	addCheckbox( preview, { label: 'Shadows (above the water)', value: view.shadows, on_change: ( v ) => { view.shadows = v; } } );
	state.ui.under_water = addCheckbox( preview, { label: 'Under the water', value: view.under_water, on_change: ( v ) => { view.under_water = v; } } );
	addSlider( preview, { label: 'Current', min: 0, max: 2, step: 0.01, value: view.current, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { view.current = v; } } );
	addSlider( preview, { label: 'Surge', min: 0, max: 3, step: 0.01, value: view.surge, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { view.surge = v; } } );
	addSlider( preview, { label: 'Surge period', min: 2, max: 16, step: 0.1, value: view.surge_period, format: ( v ) => v.toFixed( 1 ) + ' s', on_change: ( v ) => { view.surge_period = v; } } );
	addSlider( preview, { label: 'Wind speed', min: 0, max: 25, step: 0.1, value: view.wind_speed, format: ( v ) => v.toFixed( 1 ) + ' m/s', on_change: ( v ) => { view.wind_speed = v; } } );
	addSlider( preview, { label: 'LOD', min: 0, max: PLANT_LOD_COUNT - 1, step: 1, value: view.lod, format: ( v ) => String( v ), on_change: ( v ) => { view.lod = v; state.mesh_dirty = true; } } );
	addSlider( preview, { label: 'Time', min: 5, max: 19, step: 0.01, value: view.time_of_day, format: formatTime, on_change: ( v ) => { view.time_of_day = v; } } );
	addSlider( preview, { label: 'Sun heading', min: -180, max: 180, step: 1, value: view.sun_heading, format: ( v ) => Math.round( v ) + ' deg', on_change: ( v ) => { view.sun_heading = v; } } );
	addSlider( preview, { label: 'Exposure', min: -3, max: 3, step: 0.05, value: view.exposure_ev, format: ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV', on_change: ( v ) => { view.exposure_ev = v; } } );
}

function refreshAll( state ) {
	refreshPlant( state );
	refreshLevels( state );
	refreshMaterial( state );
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

function refreshPlant( state ) {
	const section = state.ui.plant;
	const plant = state.plant;
	section.innerHTML = '';
	const amount = ( v ) => v.toFixed( 2 );
	numberSlider( state, section, 'Seed', plant, 'seed', 1, 200, 1, ( v ) => String( v ) );
	const tree = hasImpostor( plant );
	addSelect( section, {
		label: 'Size class',
		options: PLANT_FORMS,
		value: plant.form,
		on_change: ( v ) => {
			plant.form = v;
			noteChange( state );
			refreshPlant( state );
		},
	} );
	numberSlider( state, section, tree ? 'Trunk sway' : 'Sway', plant.sway, 'amount', 0, 3, 0.01, amount );
	if ( tree ) {
		numberSlider( state, section, 'Limb sway', plant.sway, 'limb_sway', 0, 4, 0.01, amount );
		numberSlider( state, section, 'Limb bend (fronds)', plant.sway, 'limb_bend', 0, 1, 0.01, amount );
		numberSlider( state, section, 'Branch sway', plant.sway, 'branch_sway', 0, 4, 0.01, amount );
	}
	numberSlider( state, section, tree ? 'Leaf sway' : 'Blade sway', plant.sway, 'blade_sway', 0, 4, 0.01, amount );
	numberSlider( state, section, tree ? 'Leaf lag' : 'Blade lag', plant.sway, 'blade_lag', 0, 3, 0.01, ( v ) => v.toFixed( 2 ) + ' s' );
	numberSlider( state, section, 'Flutter', plant.sway, 'flutter', 0, 6, 0.01, amount );
	numberSlider( state, section, 'Flutter speed', plant.sway, 'flutter_speed', 0, 5, 0.01, amount );
	numberSlider( state, section, 'Soft normals', plant.shading, 'soft_normals', 0, 1, 0.01, amount );
	numberSlider( state, section, 'Base shading', plant.shading, 'base_shade', 0, 1, 0.01, amount );
	if ( tree ) {
		numberSlider( state, section, 'Blob normals', plant.shading, 'blob_normals', 0, 1, 0.01, amount );
		numberSlider( state, section, 'Upward normals', plant.shading, 'up_normals', 0, 1, 0.01, amount );
		numberSlider( state, section, 'Leaf normal strength', plant.shading, 'leaf_normals', 0, 2, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
		numberSlider( state, section, 'Sheen (top side)', plant.shading, 'sheen', 0, 2, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
		numberSlider( state, section, 'Blob size', plant.shading, 'blob_size', 0.3, 4, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
		numberSlider( state, section, 'Crown shade', plant.shading, 'crown_shade', 0, 1, 0.01, amount );
	}
}

// The levels list, and the selected level's controls (tube or blade ones by its type).
function refreshLevels( state ) {
	const section = state.ui.levels;
	const plant = state.plant;
	const levels = plant.levels;
	section.innerHTML = '';
	state.selected_level = Math.min( state.selected_level, levels.length - 1 );
	addItemList( section, {
		items: levels,
		selected: state.selected_level,
		name: ( level ) => `${ levels.indexOf( level ) }: ${ level.name } (${ level.type })`,
		on_select: ( i ) => {
			state.selected_level = i;
			refreshLevels( state );
			refreshMaterial( state );
		},
		on_rename: ( i, name ) => {
			levels[ i ].name = name;
			noteChange( state );
			refreshLevels( state );
		},
		on_add: () => {
			if ( levels.length >= MAX_LEVELS ) {
				return;
			}
			const material = levels.length > 0 ? levels[ levels.length - 1 ].material : ( state.material_files[ 0 ] || 'new_material.json' );
			levels.push( createPlantLevel( 'blade', material ) );
			state.selected_level = levels.length - 1;
			noteChange( state );
			refreshAll( state );
		},
		on_duplicate: ( i ) => {
			if ( levels.length >= MAX_LEVELS ) {
				return;
			}
			levels.splice( i + 1, 0, JSON.parse( JSON.stringify( levels[ i ] ) ) );
			state.selected_level = i + 1;
			noteChange( state );
			refreshAll( state );
		},
		on_remove: ( i ) => {
			if ( levels.length <= 1 ) {
				return;
			}
			levels.splice( i, 1 );
			noteChange( state );
			refreshAll( state );
		},
		on_move: ( i, direction ) => {
			const target = i + direction;
			if ( target < 0 || target >= levels.length ) {
				return;
			}
			const [ moving ] = levels.splice( i, 1 );
			levels.splice( target, 0, moving );
			state.selected_level = target;
			noteChange( state );
			refreshAll( state );
		},
	} );
	const level = levels[ state.selected_level ];
	if ( !level ) {
		return;
	}
	const is_root = state.selected_level === 0;
	const is_tube = level.type === 'tube';
	const is_card = level.type === 'card';
	const amount = ( v ) => v.toFixed( 2 );
	const metres = ( v ) => v.toFixed( 3 ) + ' m';
	const degrees = ( v ) => Math.round( v ) + ' deg';
	const whole = ( v ) => String( Math.round( v ) );
	addSelect( section, {
		label: 'Type',
		options: LEVEL_TYPES,
		value: level.type,
		on_change: ( v ) => {
			level.type = v;
			if ( v === 'card' ) {
				state.plant.form = 'tree';
			}
			noteChange( state );
			refreshAll( state );
		},
	} );
	materialSelect( state, section, 'Material', level, 'material' );
	if ( is_card ) {
		addSelect( section, {
			label: 'Spray (a plant)',
			options: [ '' ].concat( state.plant_files ),
			value: level.spray,
			on_change: async ( v ) => {
				level.spray = v;
				await loadSpray( state );
				noteChange( state );
			},
		} );
		addButton( section, { label: 'Reload spray (after editing it)', on_click: () => loadSpray( state, true ) } );
	}

	const grow = addFrame( section, 'Growth' );
	numberSlider( state, grow, is_root ? 'Count (from the root)' : 'Count (per parent)', level, 'count', 1, 500, 1, whole );
	if ( is_root ) {
		numberSlider( state, grow, 'Root spread', level, 'base_spread', 0, 2, 0.005, metres );
	} else {
		numberSlider( state, grow, 'Along parent from', level, 'from', 0, 1, 0.01, amount );
		numberSlider( state, grow, 'Along parent to', level, 'to', 0, 1, 0.01, amount );
		addSelect( grow, {
			label: 'Arrangement',
			options: ARRANGEMENTS,
			value: level.arrangement,
			on_change: ( v ) => {
				level.arrangement = v;
				noteChange( state );
				refreshLevels( state );
			},
		} );
	}
	numberSlider( state, grow, 'Length', level, 'length', 0.02, 40, 0.01, ( v ) => v.toFixed( 2 ) + ' m' );
	numberSlider( state, grow, 'Length random', level, 'length_random', 0, 1, 0.01, amount );
	if ( !is_root ) {
		numberSlider( state, grow, 'Shorter toward tip', level, 'length_falloff', 0, 1, 0.01, amount );
		numberSlider( state, grow, 'Longest at', level, 'length_peak', 0, 1, 0.01, amount );
		numberSlider( state, grow, 'Gather at the end', level, 'gather', 0, 1, 0.01, amount );
	}
	numberSlider( state, grow, 'Angle', level, 'angle', 0, 120, 1, degrees );
	numberSlider( state, grow, 'Angle random', level, 'angle_random', 0, 60, 1, degrees );
	if ( is_card || ( !is_tube && !is_root ) ) {
		numberSlider( state, grow, 'Face sun', level, 'face_sun', 0, 1, 0.01, amount );
	}

	if ( !is_root ) {
		numberSlider( state, grow, 'Angle less toward tip', level, 'angle_falloff', 0, 1, 0.01, amount );
		if ( level.arrangement === 'feather' ) {
			numberSlider( state, grow, 'Raised into a V', level, 'lift', -90, 90, 1, degrees );
			numberSlider( state, grow, 'Raised at the tip', level, 'lift_tip', -90, 90, 1, degrees );
		}
	}

	const shape = addFrame( section, 'Shape' );
	if ( !is_root ) {
		numberSlider( state, shape, 'Sink into parent', level, 'sink', 0, 1, 0.01, amount );
	}
	if ( is_tube ) {
		numberSlider( state, shape, 'Radius', level, 'radius', 0.001, 0.5, 0.001, metres );
		numberSlider( state, shape, 'Tip radius (x base)', level, 'taper', 0, 1.6, 0.01, amount );
		numberSlider( state, shape, 'Thicker at the join', level, 'flare', 0, 4, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
		numberSlider( state, shape, 'Join size', level, 'flare_size', 0.02, 1, 0.01, amount );
		numberSlider( state, shape, 'Lumps', level, 'lumps', 0, 1, 0.01, amount );
		numberSlider( state, shape, 'Lump size', level, 'lump_size', 0.03, 3, 0.01, ( v ) => v.toFixed( 2 ) + ' m' );
		numberSlider( state, shape, 'Bulge', level, 'bulge', -0.8, 4, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
		numberSlider( state, shape, 'Bulge at', level, 'bulge_at', 0, 1, 0.01, amount );
		numberSlider( state, shape, 'Bulge size', level, 'bulge_size', 0.02, 1, 0.01, amount );
		numberSlider( state, shape, 'Flatness', level, 'flatness', 0, 0.9, 0.01, amount );
		addCheckbox( shape, {
			label: 'Open top (sponge)',
			value: level.open_top,
			on_change: ( v ) => {
				level.open_top = v;
				noteChange( state );
			},
		} );
		numberSlider( state, shape, 'Strands', level, 'strands', 1, 5, 1, whole );
		numberSlider( state, shape, 'Strand turns', level, 'strand_twist', 0, 12, 0.1, amount );
		numberSlider( state, shape, 'Sides', level, 'sides', 3, 12, 1, whole );
	} else if ( is_card ) {
		numberSlider( state, shape, 'Subdivisions along', level, 'segments', 1, 12, 1, whole );
		numberSlider( state, shape, 'Subdivisions across', level, 'segments_across', 1, 12, 1, whole );
	} else {
		numberSlider( state, shape, 'Width', level, 'width', 0.001, 1, 0.001, metres );
		numberSlider( state, shape, 'Width at the base', level, 'base_width', 0, 1, 0.01, amount );
		numberSlider( state, shape, 'Widest at', level, 'width_peak', 0.05, 0.95, 0.01, amount );
		numberSlider( state, shape, 'Tears', level, 'tears', 0, 1, 0.01, amount );
		numberSlider( state, shape, 'Lobes at the base', level, 'lobes', 0, 0.8, 0.01, amount );
		numberSlider( state, shape, 'Ruffle', level, 'ruffle', 0, 0.1, 0.001, metres );
		numberSlider( state, shape, 'Ruffle size', level, 'ruffle_size', 1, 30, 0.5, ( v ) => v.toFixed( 1 ) + ' / m' );
	}
	if ( !is_card ) {
		numberSlider( state, shape, 'Segments', level, 'segments', 2, 80, 1, whole );
	}
	if ( !is_card && !is_tube ) {
		numberSlider( state, shape, 'Subdivisions across', level, 'segments_across', 1, 12, 1, whole );
	}

	const bend = addFrame( section, 'Bending' );
	if ( !is_tube ) {
		numberSlider( state, bend, 'Bend across', level, 'bend_width', -180, 180, 1, degrees );
		numberSlider( state, bend, 'Bend along', level, 'bend_length', -180, 180, 1, degrees );
	}
	numberSlider( state, bend, 'Gravity (- floats)', level, 'gravity', -1, 1, 0.01, amount );
	numberSlider( state, bend, 'Crooked', level, 'crooked', 0, 90, 1, degrees );
	numberSlider( state, bend, 'Crooked size', level, 'crooked_size', 0.02, 4, 0.01, ( v ) => v.toFixed( 2 ) + ' m' );
	numberSlider( state, bend, 'Wobble', level, 'wobble', 0, 90, 0.5, ( v ) => v.toFixed( 1 ) + ' deg/m' );
	numberSlider( state, bend, 'Twist', level, 'twist', -3, 3, 0.01, ( v ) => v.toFixed( 2 ) + ' turns' );
	if ( is_card || level.arrangement === 'feather' ) {
		numberSlider( state, bend, 'Roll random', level, 'roll_random', 0, 90, 1, degrees );
	}
	numberSlider( state, bend, 'Flutter', level, 'flutter', 0, 1, 0.01, amount );
}

// A material picker: the library's plant materials (and any new ones).
function materialSelect( state, section, label, object, key ) {
	addSelect( section, {
		label: label,
		options: state.material_files,
		value: object[ key ],
		on_change: async ( v ) => {
			object[ key ] = v;
			await loadMaterials( state );
			noteChange( state );
			refreshMaterial( state );
		},
	} );
}

// The selected level's material.
function refreshMaterial( state ) {
	const section = state.ui.material;
	section.innerHTML = '';
	const level = state.plant.levels[ state.selected_level ];
	if ( !level ) {
		return;
	}
	addButton( section, {
		label: 'New material for this level',
		on_click: () => {
			const name = prompt( 'Name of the new material?', 'new material' );
			if ( !name ) {
				return;
			}
			const file = assetFileName( name );
			if ( !state.materials[ file ] ) {
				// starts as a copy of the level's current material
				const copy = JSON.parse( JSON.stringify( state.materials[ level.material ] || createPlantMaterial( name ) ) );
				copy.name = name;
				state.materials[ file ] = copy;
			}
			if ( !state.material_files.includes( file ) ) {
				state.material_files.push( file );
			}
			level.material = file;
			noteMaterialChange( state, file );
			refreshAll( state );
		},
	} );
	const file = level.material;
	const material = state.materials[ file ];
	if ( !material ) {
		return;
	}
	const note = document.createElement( 'div' );
	note.className = 'panel-note';
	note.textContent = state.changed_materials.includes( file ) ? `${ file } (changed: saved with the plant)` : file;
	section.appendChild( note );
	const colour = ( label, key ) => addColour( section, {
		label: label,
		value: toHex( material[ key ] ),
		on_change: ( v ) => {
			material[ key ] = fromHex( v );
			noteMaterialChange( state, file );
		},
	} );
	const amount = ( v ) => v.toFixed( 2 );
	colour( 'Base colour', 'base' );
	colour( 'Tip colour', 'tip' );
	colour( 'Variation colour', 'variation' );
	numberSlider( state, section, 'Variation share', material, 'variation_share', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Translucency', material, 'translucency', 0, 1, 0.01, amount, file );
	colour( 'Light through', 'transmit' );
	numberSlider( state, section, 'Roughness', material, 'roughness', 0.05, 1, 0.01, amount, file );
	numberSlider( state, section, 'Dark edges', material, 'edge_dark', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Veins (- pale)', material, 'veins', -1, 1, 0.01, amount, file );
	numberSlider( state, section, 'Vein count', material, 'vein_count', 1, 16, 1, ( v ) => String( v ), file );
	numberSlider( state, section, 'Side veins (0 = along)', material, 'side_veins', 0, 30, 1, ( v ) => String( v ), file );
	numberSlider( state, section, 'Ribs', material, 'ribs', 0, 1, 0.01, amount, file );
	if ( level.type === 'blade' ) {
		const drying = addFrame( section, 'Dried tips' );
		const dry_colour = ( label, key ) => addColour( drying, { label: label, value: toHex( material[ key ] ), on_change: ( v ) => { material[ key ] = fromHex( v ); noteMaterialChange( state, file ); } } );
		numberSlider( state, drying, 'Amount', material, 'dry', 0, 1, 0.01, amount, file );
		dry_colour( 'Yellow', 'dry_yellow' );
		dry_colour( 'Brown', 'dry_brown' );
		numberSlider( state, drying, 'Older leaves first', material, 'dry_older', 0, 1, 0.01, amount, file );
		numberSlider( state, drying, 'Yellow ahead of brown', material, 'dry_ahead', 0, 1, 0.01, amount, file );
		numberSlider( state, drying, 'From the edges too', material, 'dry_edges', 0, 1, 0.01, amount, file );
		numberSlider( state, drying, 'More at frond end', material, 'dry_end', 0, 1, 0.01, amount, file );
		numberSlider( state, drying, 'Ragged', material, 'dry_ragged', 0, 1, 0.01, amount, file );
	}
	if ( level.type === 'tube' ) {
		const texture = addFrame( section, 'Texture' );
		addSelect( texture, {
			label: 'Material',
			options: [ 'none', ...state.texture_files ],
			value: material.texture || 'none',
			on_change: ( v ) => {
				material.texture = v === 'none' ? '' : v;
				noteMaterialChange( state, file );
			},
		} );
		numberSlider( state, texture, 'Size', material, 'texture_size', 0.1, 8, 0.05, ( v ) => v.toFixed( 2 ) + ' x', file );
		numberSlider( state, texture, 'Colour', material, 'texture_colour', 0, 1, 0.01, amount, file );
		numberSlider( state, texture, 'Bumps', material, 'texture_bump', 0, 2, 0.01, amount, file );
	}
	numberSlider( state, section, 'Glow', material, 'glow', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Bark', material, 'bark', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Trunk rings', material, 'rings', 0, 1, 0.01, amount, file );
	numberSlider( state, section, 'Rings per metre', material, 'ring_count', 1, 60, 0.5, ( v ) => v.toFixed( 1 ), file );
}

// Vertex and triangle counts of every LOD.
function refreshStats( state ) {
	const parts = [];
	const spray = state.spray ? state.spray.measured : null;
	const meshes = [];
	for ( let lod = 0; lod < PLANT_LOD_COUNT; lod++ ) {
		if ( hasImpostor( state.plant ) && lod === PLANT_LOD_COUNT - 1 ) {
			parts.push( `LOD ${ lod }: impostor` );
			continue;
		}
		const mesh = buildPlantMesh( state.plant, lod, spray );
		meshes.push( mesh );
		parts.push( `LOD ${ lod }: ${ ( mesh.index_count / 3 ).toLocaleString() } tris` );
	}
	const mesh = meshes[ 0 ];
	state.ui.stats.textContent = `${ mesh.height.toFixed( 2 ) } m tall, reaches ${ mesh.reach.toFixed( 2 ) } m. ` + parts.join( ' \u00b7 ' );
}

// ---- top bar ----

async function buildTopBar( state ) {
	const page = state.page;
	const buttons = page.buttons;
	page.name_input.addEventListener( 'change', () => {
		state.plant.name = page.name_input.value.trim() || 'untitled';
		noteChange( state );
	} );
	buttons.undo.addEventListener( 'click', () => undo( state ) );
	buttons.redo.addEventListener( 'click', () => redo( state ) );
	buttons.new.addEventListener( 'click', async () => {
		if ( confirm( 'Start a new plant? Unsaved changes will be lost.' ) ) {
			await setPlant( state, createPlant( 'new plant', state.material_files[ 0 ] || 'new_material.json' ) );
		}
	} );
	buttons.load.addEventListener( 'click', async () => {
		try {
			const plant = await openJsonFile();
			if ( plant ) {
				await setPlant( state, plant );
			}
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
	} );
	// Save: the plant into assets/plants/ (asks before replacing a file), then every material
	// changed since it was loaded into assets/plant_materials/; downloads when there is no server
	const save = async () => {
		const file_name = assetFileName( state.plant.name );
		let result = await saveAsset( 'plants', file_name, state.plant, false );
		if ( result === 'exists' ) {
			if ( !confirm( `${ file_name } already exists in the library. Overwrite it?` ) ) {
				setStatus( page, 'Not saved' );
				return;
			}
			result = await saveAsset( 'plants', file_name, state.plant, true );
		}
		for ( const file of state.changed_materials ) {
			await saveAsset( 'plant_materials', file, state.materials[ file ], true );
		}
		const materials_note = state.changed_materials.length > 0 ? ` and ${ state.changed_materials.length } material(s)` : '';
		state.changed_materials = [];
		refreshMaterial( state );
		if ( result === 'saved' ) {
			setStatus( page, `Saved assets/plants/${ file_name }${ materials_note }` );
			await refreshLibrary();
			state.plant_files = files;
		} else {
			setStatus( page, `Downloaded ${ file_name }${ materials_note } (no local server to save into the project)` );
		}
	};
	buttons.save.addEventListener( 'click', save );

	// library: the plant files in assets/plants/ (refreshed after every save)
	const select = page.library_select;
	let files = [];
	const refreshLibrary = async () => {
		files = await listLibrary( 'plants' );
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
			await setPlant( state, await loadLibraryFile( 'plants', select.value ) );
		} catch ( error ) {
			setStatus( page, error.message, true );
		}
		select.value = '';
	} );
	// start with the first library plant, if there is one
	if ( files.length > 0 ) {
		await setPlant( state, await loadLibraryFile( 'plants', files[ 0 ] ) );
	} else {
		await setPlant( state, createPlant( 'new plant', state.material_files[ 0 ] || 'new_material.json' ) );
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
