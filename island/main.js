// ---------------------------------------------------------------------------
// Island demo entry point.
// Runs the staged startup behind the loading screen (WebGPU, shaders, atmosphere
// tables, first frame), builds the settings panel, then runs the render loop.
//
// Current scene: the generated island, textured with Material Editor materials (with mask debug views), with rocks
// placed by the scatter generators, under the physically based sky, surrounded by a placeholder sea, plus a noise
// test viewer (press N).
//
// Frame order:
//	compute: atmosphere LUTs (only when haze changes), sky irradiance, scatter culling (visible rocks
//	         and LODs, and the rocks casting into each shadow cascade)
//	render:  shadow cascades (rocks, depth only), then terrain, rocks, volume outlines, then sky / sea
//	         behind it -> HDR target (with depth), then tone mapping -> canvas
//	         (or the noise viewer straight to the canvas)
// ---------------------------------------------------------------------------

import { initGpu } from '../shared/gpu/device.js';
import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { createCamera, attachCameraInput, updateCamera, setCameraView, getCameraMatrices } from '../shared/camera.js';
import { createLoadingScreen } from '../shared/loading.js';
import { createPanel, addTabs, addFrame, addItemList, addSlider, addCheckbox, addSelect, addButton, setPanelStats } from '../shared/panel.js';
import { HDR_FORMAT, DEPTH_FORMAT, createRenderer, resizeRenderTargets, markHazeChanged, writeFrameUniforms, encodeAtmosphere, beginScenePass, drawSkyBackground, encodeSceneCopy, beginOverlayPass, encodeTonemap, getSunDirection } from '../shared/renderer.js';
import { LENS_DEFAULTS, createLens, encodeLens } from '../shared/lens.js';
import { EYE_DEFAULTS, createEyeAdaptation, encodeEyeAdaptation } from '../shared/eye_adaptation.js';
import { TAA_DEFAULTS, createTaa, beginTaa, encodeTaa } from '../shared/taa.js';
import { createShadows, updateShadows } from './shadows.js';
import { CLOUD_DEFAULTS, CLOUD_QUALITY, SHAPE_NOISE_TYPES, DETAIL_NOISE_TYPES, createClouds, encodeCloudShadows, encodeClouds } from './clouds.js';
import { SEA_FOG_DEFAULTS, createSeaFog, encodeSeaFog } from './sea_fog.js';
import { OCEAN_DEFAULTS, SHORE_DEBUG_VIEWS, WATER_DETAIL, createOcean, loadOceanFoam, markShoreDirty, encodeOceanSimulation, encodeWaterLevel, drawOcean, encodeUnderwater } from './ocean.js';
import { resetShoreSim } from './shore_sim.js';
import { createReflections, updateReflections, markReflectionsDirty } from './reflections.js';
import { NOISE_BASE_TYPES, computeNoiseLayout, updateNoiseLabels } from './noise_viewer.js';
import { MASK_VIEWS, createTerrain, generateTerrain, showErodedTerrain, writeTerrainInfo, selectTerrainNodes, drawTerrain } from './terrain.js';
import { MAX_TERRAIN_MATERIALS, createTerrainMaterialSet, loadTerrainRules, buildTerrainMaterial, buildAllTerrainMaterials, createTerrainRule, writeTerrainMaterials } from './terrain_materials.js';
import { listLibrary, saveAsset, loadLibraryFile } from '../editors/framework/file_io.js';
import { createScatter, loadGenerators, loadPlacedObjects, buildScatterAssets, placeScatter, setPlantMotion, encodeScatterCull, drawShadowCasters, drawScatter, drawVolumeOutlines, pickTerrain } from './scatter.js';
import { SKY_VOXEL_DEFAULTS, SKY_VOXEL_VIEWS, updateSkyVoxels, advanceSkyVoxels, drawSkyVoxelView } from './sky_voxels.js';
import { GRASS_DEFAULTS, createGrass, loadGrass, encodeGrass, drawGrass } from './grass.js';
import { buildGrassPanel } from './grass_panel.js';
import { startQuality, addQualitySelect } from './quality.js';
import { SCALE_BOX_DEFAULTS, createScaleBox, drawScaleBox } from './scale_box.js';
import { FISH_DEFAULTS, createFish, setFishSpawners, encodeFish, drawFish } from './fish.js';
import { buildFishPanel } from './fish_panel.js';
import { upgradeFishSpawners } from '../shared/generators/fish_spawners.js';
import { createUnderwaterFx, encodeUnderwaterFx } from './underwater_fx.js';
import { buildScatterPanel, showScatterCount, placeAtPoint, selectedVolume, stopPlacing, placingLabel } from './scatter_panel.js';

// Startup stages shown on the loading screen, in order.
const STAGES = [
	'Starting WebGPU',
	'Compiling shaders',
	'Building atmosphere tables',
	'Building terrain materials',
	'Shaping the island',
	'Eroding terrain',
	'Building masks and lighting',
	'Placing rocks',
	'Preparing first frame',
];

// Loading stage index for each terrain generation stage.
const TERRAIN_STAGES = { shape: 4, erosion: 5, masks: 6 };

const NOISE_VIEW_FLOATS = 20;   // size of the NoiseView struct in debug/noise_view.wgsl

// The most pixels the finished picture may have (0 = no limit). A bigger window gets a smaller
// picture of its own shape, stretched over it.
const RESOLUTION_CAPS = {
	'900p': 1600 * 900,
	'1080p': 1920 * 1080,
	'1440p': 2560 * 1440,
	'Native': 0,
};

// All user-facing settings, as plain values (the panel edits these directly).
const settings = {
	ocean: Object.assign( {}, OCEAN_DEFAULTS ),   // wind, waves and water look (island/ocean.js)
	resolution_cap: '1440p',                      // the most pixels the picture may have (RESOLUTION_CAPS)
	render_scale: 0.8,                            // the scene is drawn this much smaller each way, TAA rebuilds it
	taa: Object.assign( {}, TAA_DEFAULTS ),       // steady edges and leaves (shared/taa.js)
	eye: Object.assign( {}, EYE_DEFAULTS ),       // the exposure follows the view (shared/eye_adaptation.js)
	lens: Object.assign( {}, LENS_DEFAULTS ),     // bloom, flare, vignette... (shared/lens.js)
	clouds: Object.assign( {}, CLOUD_DEFAULTS ),  // volumetric clouds (island/clouds.js)
	sea_fog: Object.assign( {}, SEA_FOG_DEFAULTS ),       // the fog bank on the horizon (island/sea_fog.js)
	scale_box: Object.assign( {}, SCALE_BOX_DEFAULTS ),   // person-sized reference box (island/scale_box.js)
	sky_voxels: Object.assign( {}, SKY_VOXEL_DEFAULTS ),  // light between the plants (island/sky_voxels.js)
	grass: Object.assign( {}, GRASS_DEFAULTS ),           // tufts around the camera (island/grass.js)
	fish: Object.assign( {}, FISH_DEFAULTS ),             // schools of fish (island/fish.js)
	plants: { current: 0.4, surge: 1, surge_period: 7 },  // how plants move under the water (plant/plant.wgsl)
	time_of_day: 9.5,         // hours
	sun_heading: -19,         // degrees
	sun_size: 0.75,           // sun disk diameter, degrees
	haze: 0.78,
	exposure_ev: 0,
	fov: 75,                  // vertical, degrees
	show_ocean: true,
	noise_view: false,
	noise_tiling: false,
	noise_base: 'Perlin',
	noise_scale: 8,
	noise_octaves: 6,
	noise_lacunarity: 2,
	noise_gain: 0.5,
	noise_seed: 1,
	noise_warp: 1.5,
	rock_lod_scale: 1,        // multiplies the distances where rocks switch to simpler LODs
	noise_jitter: 1,
	gabor_frequency: 3,
	gabor_angle: 30,          // degrees
	gabor_anisotropy: 1,
	// terrain shape
	terrain_resolution: '2048',
	terrain_seed: 99,
	island_radius: 160,       // metres
	peak_height: 32,          // metres
	hill_scale: 100,          // metres per noise cell
	ridge_amount: 0.55,
	coast_roughness: 1,
	coast_detail: 1,
	nearshore_depth: 2.4,     // metres (about 8 ft)
	shelf_depth: 4,           // metres
	shelf_width: 40,          // metres
	deep_depth: 24,           // metres
	// erosion
	erosion_iterations: 200,
	erosion_rain: 0.0012,     // metres of water per iteration
	erosion_strength: 0.126,
	erosion_deposit: 0.02,
	erosion_evaporation: 0.05,
	talus_angle: 35,          // degrees
	thermal_rate: 0.2,
	shore_blur_height: 2,     // metres above / below sea level
	shore_blur_radius: 1.2,   // metres
	cliff_coverage: 0.5,      // how much of the high coast becomes cliff (0 = none)
	cliff_min_height: 0,      // metres of land behind the face needed for a cliff (0 = anywhere)
	cliff_height: 7.2,        // metres: cliff tops are lifted to at least this
	cliff_steepness: 0.85,    // face width from 10 m (0) to 0.6 m (1)
	cliff_distance: 4.8,      // metres inland from the waterline to the face
	cliff_ledges: 0,          // steps across the face
	cliff_variation: 0.5,     // how much the face wanders along the coast
	// reef (terrain_gen.wgsl cs_reef): mounds in a ring out at sea, and the reef mask
	reef_coverage: 0.5,      // how much of the reef ring becomes reef (0 = none)
	reef_patch: 10,           // metres: size of the patches
	reef_breakup: 0.5,        // how much a finer noise breaks up their edges
	reef_height_min: 1,       // metres: mound height above the seabed, lowest patches
	reef_height_max: 3.5,     // metres: tallest patches
	reef_start: 40,           // metres out from the coast where the reef starts
	reef_end: 100,            // and where it ends
	reef_falloff: 15,         // metres: the height rises after the start and dies down before the end
	reef_depth_min: 2,        // metres below sea level: only seabed deeper than this
	reef_depth_max: 30,       // and shallower than this
	reef_lumps: 0.5,          // metres: height of the lumps (coral heads) on the mounds
	reef_lump_size: 2,        // metres between lumps
	reef_roundness: 0.5,      // 0 steep-sided mounds .. 1 broad rounded domes
	reef_blend: 0.5,          // how gradually the reef rises out of the seabed: 0 sharp edge .. 1 very soft
	reef_displacement: 1.5,   // metres: push in / out along the ground's normal on the reef (terrain_render.wgsl; live)
	reef_displacement_size: 2, // metres: size of that push's noise
	// terrain display
	show_eroded: true,
	terrain_shadows: true,
	object_shadows: true,      // rocks cast shadows (cascaded shadow maps)
	shadow_distance: 240,      // how far object shadows reach (m)
	mask_view: 'Shaded',
};

startQuality( settings );
start();

// Startup: runs each loading stage in order, then hands over to the render loop.
// Any failure stops here and is shown on the loading screen.
async function start() {
	const loading = createLoadingScreen( 'Island', STAGES );
	const canvas = document.getElementById( 'view' );
	try {
		// 1. WebGPU device and canvas
		loading.startStage( 0 );
		const gpu = await initGpu( canvas, ( message ) => loading.fail( message ) );
		const device = gpu.device;
		await nextFrame();

		// 2. compile the shaders: sky and tone mapping, the noise viewer, the terrain
		loading.startStage( 1 );
		const renderer = await createRenderer( device, gpu.format, ( fraction ) => loading.setProgress( fraction * 0.4 ) );
		// object shadow cascades, shared like the other renderer resources (terrain and rocks read them)
		renderer.shadows = await createShadows( device );
		const taa = await createTaa( device, renderer );
		const lens = await createLens( device, renderer );
		const eye = await createEyeAdaptation( device, renderer );
		const noise_module = await createResource( device, 'shader', { label: 'noise_view.wgsl', code: await loadShaderSource( 'debug/noise_view.wgsl' ) } );
		const noise_view = {};
		noise_view.pipeline = await createResource( device, 'render_pipeline', { label: 'noise view', module: noise_module, target_format: gpu.format } );
		noise_view.buffer = await createResource( device, 'buffer', {
			label: 'noise view uniforms',
			size: NOISE_VIEW_FLOATS * 4,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
		} );
		noise_view.group = await createResource( device, 'bind_group', { label: 'noise view', pipeline: noise_view.pipeline, bindings: { 0: noise_view.buffer } } );
		loading.setProgress( 0.5 );
		const material_set = await createTerrainMaterialSet( device );
		const terrain = await createTerrain( device, renderer, material_set, HDR_FORMAT, DEPTH_FORMAT );
		loading.setProgress( 0.8 );
		const scatter = await createScatter( device, renderer, terrain, renderer.shadows, HDR_FORMAT, DEPTH_FORMAT );
		const grass = await createGrass( device, renderer, terrain, scatter );
		const clouds = await createClouds( device, renderer );
		const sea_fog = await createSeaFog( device, renderer );
		const scale_box = await createScaleBox( device, renderer, terrain );
		const fish = await createFish( device, renderer, terrain );
		// the fish spawners (assets/terrain/fish_spawners.json; none when the file is missing)
		let fish_spawners = { spawners: [] };
		try {
			fish_spawners = upgradeFishSpawners( await loadLibraryFile( 'terrain', 'fish_spawners.json' ) );
		} catch ( error ) {
			console.warn( 'No fish spawners:', error.message );
		}
		await setFishSpawners( fish, fish_spawners );
		const reflections = await createReflections( device, renderer, terrain, material_set, clouds );
		const ocean = await createOcean( device, renderer, terrain, reflections );
		const underwater_fx = await createUnderwaterFx( device, renderer, ocean, terrain );
		await loadOceanFoam( ocean, 0, settings.ocean.foam_material, false );
		await loadOceanFoam( ocean, 1, settings.ocean.foam_web_material, false );
		loading.setProgress( 1 );
		await nextFrame();

		// 3. atmosphere: build the LUTs once
		loading.startStage( 2 );
		writeFrameUniforms( renderer, null, settings, 0 );
		const encoder = device.createCommandEncoder();
		encodeAtmosphere( encoder, renderer );
		device.queue.submit( [ encoder.finish() ] );
		await device.queue.onSubmittedWorkDone();
		loading.setProgress( 1 );
		await nextFrame();

		// 4. terrain materials: every material in the rules, built like the Material Editor builds them
		loading.startStage( 3 );
		const rules = await loadTerrainRules();
		terrain.rules = rules;   // read by writeTerrainInfo
		await buildAllTerrainMaterials( material_set, rules, ( fraction ) => loading.setProgress( fraction ) );
		await nextFrame();

		// 5 - 7. terrain: shape, erosion, masks (each reports its own loading stage)
		await generateTerrain( terrain, settings, async ( stage, fraction ) => {
			if ( fraction === 0 ) {
				loading.startStage( TERRAIN_STAGES[ stage ] );
			}
			loading.setProgress( fraction );
		} );
		await nextFrame();

		// 8. rocks: build the meshes and materials the generators use, then place them
		loading.startStage( 7 );
		const scatter_data = await loadGenerators();
		scatter_data.placed = ( await loadPlacedObjects() ).objects;   // saved in their own file
		await buildScatterAssets( scatter, scatter_data, ( fraction ) => loading.setProgress( fraction * 0.9 ) );
		await placeScatter( scatter, scatter_data );
		await loadGrass( grass, settings.grass );
		loading.setProgress( 1 );
		await nextFrame();

		// 9. panel, camera and the first frame, then fade the loading screen out
		loading.startStage( 8 );
		const state = {
			gpu: gpu,
			device: device,
			canvas: canvas,
			renderer: renderer,
			noise_view: noise_view,
			terrain: terrain,
			material_set: material_set,
			rules: rules,
			scatter: scatter,
			grass: grass,
			taa: taa,
			lens: lens,
			eye: eye,
			ocean: ocean,
			underwater_fx: underwater_fx,
			clouds: clouds,
			sea_fog: sea_fog,
			scale_box: scale_box,
			fish: fish,
			fish_spawners: fish_spawners,
			fish_spawners_dirty: false,
			fish_reload: false,
			reflections: reflections,
			reflection_key: '',
			scatter_data: scatter_data,
			scatter_place_dirty: false,     // set by the generator panel: place again
			scatter_assets_dirty: false,    // set by the generator panel: rebuild meshes / materials first
			scatter_busy: false,
			matrices: null,
			generating: false,
			camera: createCamera( { position: [ 0, 56, 280 ], yaw_degrees: 0, pitch_degrees: -10, fov_degrees: settings.fov } ),
			start_time: performance.now(),
			last_time: performance.now(),
			fps_frames: 0,
			fps_time: 0,
			noise_layout: null,
			labels: document.getElementById( 'noise-labels' ),
		};
		attachCameraInput( state.camera, canvas, () => !state.placing );   // placing objects needs the free mouse
		buildCameraWidget( state );
		attachVolumePlacing( state );
		buildPanel( state );
		renderFrame( state, performance.now() );
		await device.queue.onSubmittedWorkDone();
		loading.setProgress( 1 );
		loading.complete();
		requestAnimationFrame( ( now ) => frameLoop( state, now ) );
	} catch ( error ) {
		console.error( error );
		loading.fail( error.message );
	}
}

// Follows the canvas size; when it changes, the renderer rebuilds its targets and the noise viewer re-lays out.
async function resizeTargets( state ) {
	const changed = await resizeRenderTargets( state.renderer, state.canvas, settings.render_scale, RESOLUTION_CAPS[ settings.resolution_cap ] );
	if ( changed ) {
		const size = state.renderer.output_size;   // the noise viewer draws straight to the canvas
		state.noise_layout = computeNoiseLayout( size[ 0 ], size[ 1 ] );
		updateNoiseLabels( state.labels, state.noise_layout, size[ 0 ] / Math.max( state.canvas.clientWidth, 1 ) );   // canvas pixels per page pixel
	}
}

// Runs every animation frame: renders, then schedules the next frame.
async function frameLoop( state, now ) {
	if ( !state.generating ) {
		await renderFrame( state, now );
	} else {
		state.last_time = now;
	}
	requestAnimationFrame( ( next ) => frameLoop( state, next ) );
}

// Updates the camera, uniforms and stats, then records and submits all GPU work for one frame.
async function renderFrame( state, now ) {
	const device = state.device;
	const renderer = state.renderer;
	await resizeTargets( state );

	// time step (capped, so a stall does not throw the camera across the map)
	const dt = Math.min( ( now - state.last_time ) / 1000, 0.1 );
	state.last_time = now;
	updateCamera( state.camera, dt );
	state.camera.fov_degrees = settings.fov;
	const matrices = getCameraMatrices( state.camera, renderer.output_size[ 0 ] / renderer.output_size[ 1 ] );
	state.matrices = matrices;
	const forward = matrices.basis.forward;
	const position = state.camera.position;
	state.camera_target = [ position[ 0 ] + forward[ 0 ] * 60, position[ 1 ] + forward[ 1 ] * 60, position[ 2 ] + forward[ 2 ] * 60 ];
	const time = ( now - state.start_time ) / 1000;
	// (the clouds and the culling keep the steady matrices: the clouds smooth themselves over time)
	const drawn_matrices = beginTaa( state.taa, settings.taa, matrices, state.camera.position );
	writeFrameUniforms( renderer, { camera_position: state.camera.position, matrices: drawn_matrices }, settings, time );
	writeNoiseViewUniforms( device, state.noise_view.buffer, state.noise_layout, settings );
	writeTerrainInfo( state.terrain, settings );
	writeTerrainMaterials( state.material_set, state.rules );
	selectTerrainNodes( state.terrain, state.camera.position );
	if ( !state.scatter_busy && ( state.scatter_place_dirty || state.scatter_assets_dirty ) ) {
		updateScatter( state );   // runs alongside the frames, not awaited
	}

	// record the frame
	const encoder = device.createCommandEncoder( { label: 'frame' } );
	encodeAtmosphere( encoder, renderer );
	// the cloud shadow map (read by the terrain, rocks, water and spray)
	await encodeCloudShadows( encoder, state.clouds, settings.clouds, settings.ocean.wind_direction, dt );
	// the water's reflection cubemap: every face is redrawn when the sun or haze changed
	const reflection_key = [ settings.time_of_day, settings.sun_heading, settings.haze ].join( ',' );
	if ( reflection_key !== state.reflection_key ) {
		state.reflection_key = reflection_key;
		markReflectionsDirty( state.reflections );
	}
	if ( settings.show_ocean && !settings.noise_view ) {
		updateReflections( encoder, state.reflections, settings.ocean, state.camera.position );
	}
	const sun_dir = getSunDirection( settings.time_of_day, settings.sun_heading );
	updateSkyVoxels( encoder, state.scatter.sky_voxels, settings.sky_voxels, sun_dir );
	const object_shadows = settings.terrain_shadows && settings.object_shadows;
	updateShadows( renderer.shadows, state.camera.position, matrices.basis, state.camera.fov_degrees, renderer.output_size[ 0 ] / renderer.output_size[ 1 ], sun_dir, object_shadows, settings.shadow_distance );
	setPlantMotion( state.scatter, settings.plants.current, settings.plants.surge, settings.plants.surge_period, settings.ocean.wind_speed, settings.ocean.wind_direction );
	encodeScatterCull( encoder, state.scatter, state.camera.position, matrices, settings.rock_lod_scale );
	drawShadowCasters( encoder, state.scatter );
	await encodeGrass( encoder, state.grass, settings.grass, state.rules, state.camera.position );
	encodeOceanSimulation( encoder, state.ocean, settings.ocean, time, dt );
	// fish spawners changed in the panel (Reload fish loads the species again)
	if ( state.fish_spawners_dirty ) {
		state.fish_spawners_dirty = false;
		if ( state.fish_reload ) {
			state.fish_reload = false;
			state.fish.species_files = [];
		}
		await setFishSpawners( state.fish, state.fish_spawners );
	}
	await encodeFish( encoder, state.fish, settings.fish, state.camera.position, time, dt );
	await encodeWaterLevel( encoder, state.ocean );
	const canvas_view = state.gpu.context.getCurrentTexture().createView();
	if ( settings.noise_view ) {
		// noise viewer straight to the canvas
		const pass = encoder.beginRenderPass( {
			label: 'noise view',
			colorAttachments: [ { view: canvas_view, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ],
		} );
		pass.setPipeline( state.noise_view.pipeline );
		pass.setBindGroup( 0, state.noise_view.group );
		pass.draw( 3 );
		pass.end();
	} else {
		// scene into the HDR target: terrain first, then the sky / sea fills in behind it
		const scene_pass = beginScenePass( encoder, renderer );
		drawTerrain( scene_pass, state.terrain );
		drawScatter( scene_pass, state.scatter );
		drawGrass( scene_pass, state.grass );
		drawScaleBox( scene_pass, state.scale_box, settings.scale_box );
		drawFish( scene_pass, state.fish, settings.fish );
		if ( state.show_volumes && state.panel && !state.panel.root.classList.contains( 'hidden' ) ) {
			drawVolumeOutlines( scene_pass, state.scatter, state.scatter_data, selectedVolume( state ) );
		}
		drawSkyBackground( scene_pass, renderer );
		scene_pass.end();
		// the sea on top, looking through it at a copy of what was drawn
		if ( settings.show_ocean ) {
			encodeSceneCopy( encoder, renderer );
			const water_pass = beginOverlayPass( encoder, renderer );
			drawOcean( water_pass, state.ocean );
			water_pass.end();
			// the water between the camera and what it sees, when the camera is in it
			await encodeUnderwater( encoder, state.ocean, state.camera.position[ 1 ] );
			// specks and the distance blur under the water
			await encodeUnderwaterFx( encoder, state.underwater_fx, settings.ocean, state.camera.position[ 1 ], state.camera.fov_degrees );
		}
		// the clouds over everything (they stop at the land and water in front of them)
		await encodeClouds( encoder, state.clouds, settings.clouds, matrices, state.camera.position );
		// the fog bank that melts the sea's horizon into the sky
		await encodeSeaFog( encoder, state.sea_fog, settings.sea_fog );
		drawSkyVoxelView( encoder, state.scatter.sky_voxels );
		await encodeTaa( encoder, state.taa, settings.taa );
		await encodeEyeAdaptation( encoder, state.eye, settings.eye, dt );
		await encodeLens( encoder, state.lens, settings.lens );
		encodeTonemap( encoder, renderer, canvas_view );
	}
	device.queue.submit( [ encoder.finish() ] );
	advanceSkyVoxels( state.scatter.sky_voxels );

	// frame rate, averaged over half a second
	state.fps_frames += 1;
	state.fps_time += dt;
	if ( state.fps_time >= 0.5 && state.panel ) {
		const fps = state.fps_frames / state.fps_time;
		const position = state.camera.position;
		setPanelStats( state.panel, `${ fps.toFixed( 0 ) } fps  ${ ( 1000 / fps ).toFixed( 1 ) } ms  |  y ${ position[ 1 ].toFixed( 1 ) } m  |  ${ state.camera.speed.toFixed( 1 ) } m/s` );
		state.camera_widget.text.textContent = cameraText( state.camera );
		// the mouse wheel changes the speed too: keep its slider in step
		if ( state.shown_speed !== state.camera.speed ) {
			state.shown_speed = state.camera.speed;
			state.speed_slider.set( state.camera.speed );
		}
		state.quality_select.update();
		state.fps_frames = 0;
		state.fps_time = 0;
	}
}

// Packs the NoiseView struct (debug/noise_view.wgsl) and uploads it.
function writeNoiseViewUniforms( device, buffer, layout, values ) {
	if ( !layout ) {
		return;
	}
	const data = new Float32Array( NOISE_VIEW_FLOATS );
	data[ 0 ] = layout.origin[ 0 ];
	data[ 1 ] = layout.origin[ 1 ];
	data[ 2 ] = layout.size;
	data[ 3 ] = layout.gap;
	data[ 4 ] = layout.columns;
	data[ 5 ] = layout.count;
	data[ 6 ] = Math.max( 1, Math.round( values.noise_scale ) );
	data[ 7 ] = Math.max( 1, Math.round( values.noise_octaves ) );
	data[ 8 ] = values.noise_lacunarity;
	data[ 9 ] = values.noise_gain;
	data[ 10 ] = Math.max( 0, Math.round( values.noise_seed ) );
	data[ 11 ] = values.noise_warp;
	data[ 12 ] = NOISE_BASE_TYPES.indexOf( values.noise_base );
	data[ 13 ] = values.noise_jitter;
	data[ 14 ] = values.gabor_frequency;
	data[ 15 ] = values.gabor_angle * Math.PI / 180;
	data[ 16 ] = values.gabor_anisotropy;
	data[ 17 ] = values.noise_tiling ? 1 : 0;
	device.queue.writeBuffer( buffer, 0, data );
}

// A row of buttons that open the editors, each in a browser tab of its own.
function addEditorButtons( panel ) {
	const row = document.createElement( 'div' );
	row.className = 'button-row';
	for ( const name of [ 'Material', 'Plant', 'Rock', 'Fish' ] ) {
		const button = document.createElement( 'button' );
		button.textContent = name + ' Editor';
		button.addEventListener( 'click', () => {
			// an editor that is already open is only brought to the front (loading it again would lose
			// what is not saved yet)
			const tab = window.open( '', 'island_editor_' + name.toLowerCase() );
			if ( tab && tab.location.href === 'about:blank' ) {
				tab.location.href = new URL( `editors/${ name.toLowerCase() }/`, window.location.href ).href;
			}
			if ( tab ) {
				tab.focus();
			}
		} );
		row.appendChild( button );
	}
	panel.body.appendChild( row );
}

// Builds the settings panel. Every control writes straight into `settings`.
// The panel: four tabs of collapsible frames (shared/panel.js remembers which are open).
//	Scene     time of day, sun, camera
//	Terrain   shape, erosion, cliffs (one Regenerate button under them), terrain materials
//	Objects   generators, influence volumes, placed objects (island/scatter_panel.js)
//	Display   debug views, shadows, level of detail, the noise viewer
function buildPanel( state ) {
	const panel = createPanel( 'Island' );
	state.panel = panel;
	addEditorButtons( panel );
	const tabs = addTabs( panel, [ 'Scene', 'Terrain', 'Objects', 'Ocean', 'Clouds', 'Display' ] );

	// ---- Scene ----
	const sky = addFrame( tabs.Scene, 'Time of day' );
	addSlider( sky, { label: 'Time', min: 0, max: 24, step: 0.01, value: settings.time_of_day, format: formatTime, on_change: ( v ) => { settings.time_of_day = v; } } );
	addSlider( sky, { label: 'Sun heading', min: -180, max: 180, step: 1, value: settings.sun_heading, format: ( v ) => v + ' deg', on_change: ( v ) => { settings.sun_heading = v; } } );
	addSlider( sky, { label: 'Sun disk', min: 0.2, max: 5, step: 0.01, value: settings.sun_size, format: ( v ) => v.toFixed( 2 ) + ' deg', on_change: ( v ) => { settings.sun_size = v; } } );
	addSlider( sky, { label: 'Haze', min: 0, max: 5, step: 0.01, value: settings.haze, on_change: ( v ) => { settings.haze = v; markHazeChanged( state.renderer ); } } );
	const fog = settings.sea_fog;
	const fog_frame = addFrame( tabs.Scene, 'Sea fog' );
	const fog_slider = ( label, key, min, max, step, format ) => addSlider( fog_frame, { label: label, min: min, max: max, step: step, value: fog[ key ], format: format, on_change: ( v ) => { fog[ key ] = v; } } );
	addCheckbox( fog_frame, { label: 'Sea fog', value: fog.on, on_change: ( v ) => { fog.on = v; } } );
	fog_slider( 'Visibility', 'visibility', 100, 10000, 50, ( v ) => v + ' m' );
	fog_slider( 'Clear around the island', 'clear', 0, 3000, 10, ( v ) => v + ' m' );
	fog_slider( 'Height', 'height', 2, 300, 1, ( v ) => v + ' m' );
	fog_slider( 'Brightness', 'brightness', 0, 2, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
	const camera = state.camera;
	const view = addFrame( tabs.Scene, 'Camera' );
	const camera_slider = ( label, key, min, max, step, format ) => addSlider( view, { label: label, min: min, max: max, step: step, value: camera[ key ], format: format, on_change: ( v ) => { camera[ key ] = v; } } );
	state.speed_slider = camera_slider( 'Move speed', 'speed', 0.25, 30, 0.05, ( v ) => v.toFixed( 2 ) + ' m/s' );
	camera_slider( 'Mouse sensitivity', 'sensitivity', 0.05, 3, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
	camera_slider( 'Look smoothing', 'look_smoothing', 0, 2, 0.01, ( v ) => v.toFixed( 2 ) + ' s' );
	camera_slider( 'Move smoothing', 'move_smoothing', 0, 4, 0.01, ( v ) => v.toFixed( 2 ) + ' s' );
	addSlider( view, { label: 'FOV', min: 20, max: 110, step: 1, value: settings.fov, format: ( v ) => v + ' deg', on_change: ( v ) => { settings.fov = v; } } );
	addSlider( view, { label: 'Exposure', min: -3, max: 3, step: 0.05, value: settings.exposure_ev, format: ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV', on_change: ( v ) => { settings.exposure_ev = v; } } );
	const eye = settings.eye;
	const stops = ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV';
	const seconds = ( v ) => v.toFixed( 1 ) + ' s';
	const eye_frame = addFrame( tabs.Scene, 'Eye adaptation' );
	const eye_slider = ( label, key, min, max, step, format ) => addSlider( eye_frame, { label: label, min: min, max: max, step: step, value: eye[ key ], format: format, on_change: ( v ) => { eye[ key ] = v; } } );
	addCheckbox( eye_frame, { label: 'Eye adaptation', value: eye.on, on_change: ( v ) => { eye.on = v; } } );
	eye_slider( 'Strength', 'strength', 0, 1, 0.01 );
	eye_slider( 'Time to bright', 'seconds_to_bright', 0.1, 10, 0.1, seconds );
	eye_slider( 'Time to dark', 'seconds_to_dark', 0.1, 10, 0.1, seconds );
	eye_slider( 'Darkest', 'darkest', -4, 0, 0.1, stops );
	eye_slider( 'Brightest', 'brightest', 0, 4, 0.1, stops );
	const lens = settings.lens;
	const lens_frame = addFrame( tabs.Scene, 'Lens' );
	const lens_slider = ( label, key, min, max, step, parent = lens_frame ) => addSlider( parent, { label: label, min: min, max: max, step: step, value: lens[ key ], on_change: ( v ) => { lens[ key ] = v; } } );
	addCheckbox( lens_frame, { label: 'Lens effects', value: lens.on, on_change: ( v ) => { lens.on = v; } } );
	lens_slider( 'Bloom', 'bloom', 0, 1, 0.01 );
	lens_slider( 'Distortion', 'distortion', 0, 0.4, 0.005 );
	lens_slider( 'Chromatic aberration', 'aberration', 0, 2, 0.01 );
	lens_slider( 'Vignette', 'vignette', 0, 1, 0.01 );
	lens_slider( 'Contrast', 'contrast', 0.5, 2, 0.01 );
	lens_slider( 'Saturation', 'saturation', 0, 2, 0.01 );
	lens_slider( 'Desaturate the brights', 'desaturate_brights', 0, 1, 0.01 );
	lens_slider( 'Sharpen', 'sharpen', 0, 1, 0.01 );
	addCheckbox( lens_frame, { label: 'Letterbox 2.39:1', value: lens.letterbox, on_change: ( v ) => { lens.letterbox = v; } } );
	const flare_frame = addFrame( lens_frame, 'Lens flare' );
	lens_slider( 'Whole flare', 'flare', 0, 2, 0.01, flare_frame );
	lens_slider( 'Circles', 'flare_circles', 0, 20, 0.1, flare_frame );
	lens_slider( 'Starburst', 'flare_starburst', 0, 4, 0.01, flare_frame );
	lens_slider( 'Streak', 'flare_streak', 0, 4, 0.01, flare_frame );
	lens_slider( 'Edge flash', 'flare_edge', 0, 3, 0.01, flare_frame );
	lens_slider( 'Haze', 'flare_veil', 0, 4, 0.01, flare_frame );

	// ---- Terrain ----
	const shape = addFrame( tabs.Terrain, 'Shape' );
	addSelect( shape, { label: 'Resolution', options: [ '1024', '2048', '4096' ], value: settings.terrain_resolution, on_change: ( v ) => { settings.terrain_resolution = v; } } );
	addSlider( shape, { label: 'Seed', min: 0, max: 100, step: 1, value: settings.terrain_seed, on_change: ( v ) => { settings.terrain_seed = v; } } );
	addSlider( shape, { label: 'Island radius', min: 60, max: 240, step: 0.5, value: settings.island_radius, format: ( v ) => v + ' m', on_change: ( v ) => { settings.island_radius = v; } } );
	addSlider( shape, { label: 'Peak height', min: 4, max: 100, step: 0.5, value: settings.peak_height, format: ( v ) => v + ' m', on_change: ( v ) => { settings.peak_height = v; } } );
	addSlider( shape, { label: 'Hill scale', min: 16, max: 200, step: 0.5, value: settings.hill_scale, format: ( v ) => v + ' m', on_change: ( v ) => { settings.hill_scale = v; } } );
	addSlider( shape, { label: 'Ridges', min: 0, max: 1, step: 0.01, value: settings.ridge_amount, on_change: ( v ) => { settings.ridge_amount = v; } } );
	const coast = addFrame( shape, 'Coast and seabed', { open: false } );
	addSlider( coast, { label: 'Coast rough', min: 0, max: 2, step: 0.01, value: settings.coast_roughness, on_change: ( v ) => { settings.coast_roughness = v; } } );
	addSlider( coast, { label: 'Coast detail', min: 0, max: 2, step: 0.01, value: settings.coast_detail, on_change: ( v ) => { settings.coast_detail = v; } } );
	addSlider( coast, { label: 'Near-shore', min: 0.4, max: 8, step: 0.1, value: settings.nearshore_depth, format: ( v ) => v + ' m deep', on_change: ( v ) => { settings.nearshore_depth = v; } } );
	addSlider( coast, { label: 'Shelf depth', min: 0.4, max: 12, step: 0.1, value: settings.shelf_depth, format: ( v ) => v + ' m', on_change: ( v ) => { settings.shelf_depth = v; } } );
	addSlider( coast, { label: 'Shelf width', min: 8, max: 160, step: 0.5, value: settings.shelf_width, format: ( v ) => v + ' m', on_change: ( v ) => { settings.shelf_width = v; } } );
	addSlider( coast, { label: 'Deep depth', min: 4, max: 60, step: 0.5, value: settings.deep_depth, format: ( v ) => v + ' m', on_change: ( v ) => { settings.deep_depth = v; } } );

	const erosion = addFrame( tabs.Terrain, 'Erosion', { open: false } );
	addSlider( erosion, { label: 'Iterations', min: 0, max: 2000, step: 10, value: settings.erosion_iterations, on_change: ( v ) => { settings.erosion_iterations = v; } } );
	addSlider( erosion, { label: 'Rain', min: 0, max: 0.008, step: 0.0002, value: settings.erosion_rain, format: ( v ) => v.toFixed( 4 ), on_change: ( v ) => { settings.erosion_rain = v; } } );
	addSlider( erosion, { label: 'Strength', min: 0, max: 5, step: 0.01, value: settings.erosion_strength, on_change: ( v ) => { settings.erosion_strength = v; } } );
	addSlider( erosion, { label: 'Deposition', min: 0, max: 0.2, step: 0.001, value: settings.erosion_deposit, format: ( v ) => v.toFixed( 3 ), on_change: ( v ) => { settings.erosion_deposit = v; } } );
	addSlider( erosion, { label: 'Evaporation', min: 0, max: 0.1, step: 0.001, value: settings.erosion_evaporation, format: ( v ) => v.toFixed( 3 ), on_change: ( v ) => { settings.erosion_evaporation = v; } } );
	addSlider( erosion, { label: 'Talus angle', min: 10, max: 60, step: 1, value: settings.talus_angle, format: ( v ) => v + ' deg', on_change: ( v ) => { settings.talus_angle = v; } } );
	addSlider( erosion, { label: 'Slumping', min: 0, max: 0.5, step: 0.01, value: settings.thermal_rate, on_change: ( v ) => { settings.thermal_rate = v; } } );
	addSlider( erosion, { label: 'Shore blur', min: 0, max: 2, step: 0.05, value: settings.shore_blur_height, format: ( v ) => '+- ' + v + ' m', on_change: ( v ) => { settings.shore_blur_height = v; } } );
	addSlider( erosion, { label: 'Shore radius', min: 0.4, max: 12, step: 0.1, value: settings.shore_blur_radius, format: ( v ) => v + ' m', on_change: ( v ) => { settings.shore_blur_radius = v; } } );

	const cliffs = addFrame( tabs.Terrain, 'Cliffs', { open: false } );
	addSlider( cliffs, { label: 'Coverage', min: 0, max: 1, step: 0.01, value: settings.cliff_coverage, on_change: ( v ) => { settings.cliff_coverage = v; } } );
	addSlider( cliffs, { label: 'Cliff height', min: 0, max: 24, step: 0.2, value: settings.cliff_height, format: ( v ) => v + ' m', on_change: ( v ) => { settings.cliff_height = v; } } );
	addSlider( cliffs, { label: 'Min height', min: 0, max: 24, step: 0.2, value: settings.cliff_min_height, format: ( v ) => v + ' m', on_change: ( v ) => { settings.cliff_min_height = v; } } );
	addSlider( cliffs, { label: 'Steepness', min: 0, max: 1, step: 0.01, value: settings.cliff_steepness, on_change: ( v ) => { settings.cliff_steepness = v; } } );
	addSlider( cliffs, { label: 'Distance from shore', min: 0.4, max: 24, step: 0.2, value: settings.cliff_distance, format: ( v ) => v + ' m', on_change: ( v ) => { settings.cliff_distance = v; } } );
	addSlider( cliffs, { label: 'Ledges', min: 0, max: 6, step: 1, value: settings.cliff_ledges, on_change: ( v ) => { settings.cliff_ledges = v; } } );
	addSlider( cliffs, { label: 'Variation', min: 0, max: 1, step: 0.01, value: settings.cliff_variation, on_change: ( v ) => { settings.cliff_variation = v; } } );
	// the reef: mounds out at sea (applied by Regenerate) and the displacement of their sides (live)
	const reef = addFrame( tabs.Terrain, 'Reef', { open: false } );
	const reef_metres = ( v ) => v.toFixed( 1 ) + ' m';
	const reef_slider = ( label, key, min, max, step, format ) => addSlider( reef, { label: label, min: min, max: max, step: step, value: settings[ key ], format: format, on_change: ( v ) => { settings[ key ] = v; } } );
	reef_slider( 'Coverage', 'reef_coverage', 0, 1, 0.01 );
	reef_slider( 'Patch size', 'reef_patch', 2, 120, 0.5, reef_metres );
	reef_slider( 'Edge breakup', 'reef_breakup', 0, 1, 0.01 );
	reef_slider( 'Height min', 'reef_height_min', 0, 15, 0.1, reef_metres );
	reef_slider( 'Height max', 'reef_height_max', 0, 15, 0.1, reef_metres );
	reef_slider( 'Roundness', 'reef_roundness', 0, 1, 0.01 );
	reef_slider( 'Blend into seabed', 'reef_blend', 0, 1, 0.01 );
	reef_slider( 'Lumps', 'reef_lumps', 0, 3, 0.05, reef_metres );
	reef_slider( 'Lump size', 'reef_lump_size', 0.4, 12, 0.1, reef_metres );
	reef_slider( 'Reef start', 'reef_start', 0, 300, 1, reef_metres );
	reef_slider( 'Reef end', 'reef_end', 0, 300, 1, reef_metres );
	reef_slider( 'Start / end falloff', 'reef_falloff', 0, 100, 1, reef_metres );
	reef_slider( 'Depth from', 'reef_depth_min', 0, 40, 0.5, reef_metres );
	reef_slider( 'Depth to', 'reef_depth_max', 0, 40, 0.5, reef_metres );
	reef_slider( 'Displacement (live)', 'reef_displacement', 0, 5, 0.01, ( v ) => v.toFixed( 2 ) + ' m' );
	reef_slider( 'Displacement size (live)', 'reef_displacement_size', 0.2, 8, 0.1, reef_metres );

	// one Regenerate for everything above (shape, erosion and cliffs only apply when regenerating)
	const regenerate = addButton( tabs.Terrain, { label: 'Regenerate terrain', on_click: () => regenerateTerrain( state, regenerate ) } );
	const materials_frame = addFrame( tabs.Terrain, 'Materials', { open: false } );
	buildMaterialPanel( state, materials_frame );

	// ---- Objects ----
	buildScatterPanel( state, tabs.Objects );
	const grass_sliders = buildGrassPanel( tabs.Objects, state.grass, settings.grass, state.rules );
	// how plants move: under the water a current (along the wind) with a surge on the swell's
	// period; above it the wind (Ocean tab)
	const plants = settings.plants;
	const plant_motion = addFrame( tabs.Objects, 'Plant motion', { open: false } );
	addSlider( plant_motion, { label: 'Current', min: 0, max: 2, step: 0.01, value: plants.current, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { plants.current = v; } } );
	addSlider( plant_motion, { label: 'Surge', min: 0, max: 3, step: 0.01, value: plants.surge, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { plants.surge = v; } } );
	addSlider( plant_motion, { label: 'Surge period', min: 2, max: 16, step: 0.1, value: plants.surge_period, format: ( v ) => v.toFixed( 1 ) + ' s', on_change: ( v ) => { plants.surge_period = v; } } );
	buildFishPanel( state, tabs.Objects, settings.fish );

	// ---- Ocean ----
	const sea = settings.ocean;
	const wind = addFrame( tabs.Ocean, 'Wind' );
	addSlider( wind, { label: 'Wind speed', min: 0.5, max: 25, step: 0.1, value: sea.wind_speed, format: ( v ) => v.toFixed( 1 ) + ' m/s', on_change: ( v ) => { sea.wind_speed = v; } } );
	addSlider( wind, { label: 'Wind direction', min: -180, max: 180, step: 1, value: sea.wind_direction, format: ( v ) => v + ' deg', on_change: ( v ) => { sea.wind_direction = v; } } );
	addSlider( wind, { label: 'Along the wind', min: 0, max: 1, step: 0.01, value: sea.directional, on_change: ( v ) => { sea.directional = v; } } );
	const waves = addFrame( tabs.Ocean, 'Open sea waves' );
	addSlider( waves, { label: 'Wave height', min: 0, max: 3, step: 0.01, value: sea.wave_height, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.wave_height = v; } } );
	addSlider( waves, { label: 'Choppiness', min: 0, max: 2.5, step: 0.01, value: sea.choppiness, on_change: ( v ) => { sea.choppiness = v; } } );
	addSlider( waves, { label: 'Calm depth', min: 0.2, max: 12, step: 0.1, value: sea.calm_depth, format: ( v ) => v + ' m', on_change: ( v ) => { sea.calm_depth = v; } } );
	const foam = addFrame( tabs.Ocean, 'Open sea foam' );
	addSlider( foam, { label: 'Threshold', min: 0, max: 1, step: 0.01, value: sea.foam_threshold, on_change: ( v ) => { sea.foam_threshold = v; } } );
	addSlider( foam, { label: 'Amount', min: 0, max: 3, step: 0.01, value: sea.foam_amount, on_change: ( v ) => { sea.foam_amount = v; } } );
	addSlider( foam, { label: 'Fade', min: 0.05, max: 4, step: 0.05, value: sea.foam_fade, format: ( v ) => v.toFixed( 2 ) + ' / s', on_change: ( v ) => { sea.foam_fade = v; } } );
	addSlider( foam, { label: 'Opacity', min: 0, max: 1, step: 0.01, value: sea.foam_opacity, on_change: ( v ) => { sea.foam_opacity = v; } } );
	addSlider( foam, { label: 'Normal strength', min: 0, max: 3, step: 0.05, value: sea.foam_normal, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.foam_normal = v; } } );
	addSlider( foam, { label: 'Pattern scale', min: 0.1, max: 5, step: 0.05, value: sea.foam_scale, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.foam_scale = v; } } );
	addSlider( foam, { label: 'Edge sharpness', min: 0, max: 1, step: 0.01, value: sea.foam_sharpness, on_change: ( v ) => { sea.foam_sharpness = v; } } );
	addSlider( foam, { label: 'Pattern warp', min: 0, max: 2, step: 0.01, value: sea.foam_warp, on_change: ( v ) => { sea.foam_warp = v; } } );
	// the foam pattern: any Material Editor material (its height is used); Reload picks up edits
	const foam_box = document.createElement( 'div' );
	foam.appendChild( foam_box );
	listLibrary( 'materials' ).then( ( library ) => {
		addSelect( foam_box, { label: 'Pattern material', options: library, value: sea.foam_material, on_change: ( v ) => {
			sea.foam_material = v;
			loadOceanFoam( state.ocean, 0, v, false );
		} } );
		addSelect( foam_box, { label: 'Web foam material', options: library, value: sea.foam_web_material, on_change: ( v ) => {
			sea.foam_web_material = v;
			loadOceanFoam( state.ocean, 1, v, false );
		} } );
		// one after the other: both use the same material evaluator
		addButton( foam_box, { label: 'Reload patterns', on_click: async () => {
			await loadOceanFoam( state.ocean, 0, sea.foam_material, true );
			await loadOceanFoam( state.ocean, 1, sea.foam_web_material, true );
		} } );
	} );
	// the shore: a band along the coast simulated as shallow water, fed by the open sea and a swell along the wind
	const surf = addFrame( tabs.Ocean, 'Surf' );
	addCheckbox( surf, { label: 'Breaking waves', value: sea.shore_waves, on_change: ( v ) => { sea.shore_waves = v; } } );
	addSlider( surf, { label: 'Band width', min: 2, max: 32, step: 0.5, value: sea.shore_band, format: ( v ) => v + ' m', on_change: ( v ) => { sea.shore_band = v; } } );
	addSlider( surf, { label: 'Open sea blend', min: 0, max: 30, step: 0.5, value: sea.sea_blend, format: ( v ) => v + ' m', on_change: ( v ) => { sea.sea_blend = v; } } );
	addSlider( surf, { label: 'Sea drive strength', min: 0, max: 4, step: 0.05, value: sea.sea_drive, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.sea_drive = v; } } );
	addSlider( surf, { label: 'Wave spread', min: 0, max: 1, step: 0.01, value: sea.wave_spread, on_change: ( v ) => { sea.wave_spread = v; } } );
	addSlider( surf, { label: 'Lee side', min: 0, max: 1, step: 0.01, value: sea.lee_side, on_change: ( v ) => { sea.lee_side = v; } } );
	addSlider( surf, { label: 'Swell height', min: 0, max: 3, step: 0.05, value: sea.swell_height, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.swell_height = v; } } );
	addSlider( surf, { label: 'Crest shape', min: 1, max: 4, step: 0.05, value: sea.swell_crest, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.swell_crest = v; } } );
	addSlider( surf, { label: 'Swell period', min: 3, max: 20, step: 0.1, value: sea.shore_period, format: ( v ) => v.toFixed( 1 ) + ' s', on_change: ( v ) => { sea.shore_period = v; } } );
	addSlider( surf, { label: 'Waves per set', min: 1, max: 12, step: 1, value: sea.shore_set_waves, on_change: ( v ) => { sea.shore_set_waves = v; } } );
	addSlider( surf, { label: 'Set strength', min: 0, max: 1, step: 0.01, value: sea.shore_set_strength, on_change: ( v ) => { sea.shore_set_strength = v; } } );
	addSlider( surf, { label: 'Surf chop', min: 0, max: 2, step: 0.01, value: sea.surf_chop, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.surf_chop = v; } } );
	addSlider( surf, { label: 'Surf detail (shading)', min: 0, max: 1.5, step: 0.01, value: sea.surf_detail, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.surf_detail = v; } } );
	addSlider( surf, { label: 'Normal smoothing', min: 0.1, max: 4, step: 0.05, value: sea.surf_normal_smoothing, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.surf_normal_smoothing = v; } } );
	addSlider( surf, { label: 'Curl', min: 0, max: 3, step: 0.05, value: sea.shore_curl, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.shore_curl = v; } } );
	addSlider( surf, { label: 'Sim speed', min: 0.25, max: 4, step: 0.05, value: sea.sim_speed, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.sim_speed = v; } } );
	addSlider( surf, { label: 'Sim friction', min: 0, max: 3, step: 0.01, value: sea.sim_friction, on_change: ( v ) => { sea.sim_friction = v; } } );
	addSlider( surf, { label: 'Breaking damping', min: 0, max: 20, step: 0.1, value: sea.sim_break_damping, on_change: ( v ) => { sea.sim_break_damping = v; } } );
	addButton( surf, { label: 'Reset simulation', on_click: () => resetShoreSim( state.ocean.shore_sim ) } );
	const surf_foam = addFrame( tabs.Ocean, 'Surf foam' );
	addSlider( surf_foam, { label: 'Lip foam (solid)', min: 0, max: 3, step: 0.05, value: sea.shore_lip_foam, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.shore_lip_foam = v; } } );
	addSlider( surf_foam, { label: 'Web foam', min: 0, max: 3, step: 0.05, value: sea.shore_web_foam, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.shore_web_foam = v; } } );
	addSlider( surf_foam, { label: 'Crest falloff', min: 0.5, max: 8, step: 0.1, value: sea.foam_crest_falloff, format: ( v ) => v.toFixed( 1 ), on_change: ( v ) => { sea.foam_crest_falloff = v; } } );
	addSlider( surf_foam, { label: 'Foam made', min: 0, max: 20, step: 0.1, value: sea.sim_foam_emit, on_change: ( v ) => { sea.sim_foam_emit = v; } } );
	addSlider( surf_foam, { label: 'Fade before next wave', min: 0.1, max: 2, step: 0.01, value: sea.sim_foam_fade, format: ( v ) => Math.round( v * 100 ) + ' % of period', on_change: ( v ) => { sea.sim_foam_fade = v; } } );
	addSlider( surf_foam, { label: 'Backwash foam life', min: 0.1, max: 4, step: 0.05, value: sea.sim_backwash_life, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.sim_backwash_life = v; } } );
	addSlider( surf_foam, { label: 'Dissipate with speed', min: 0, max: 2, step: 0.01, value: sea.sim_foam_dissipate, on_change: ( v ) => { sea.sim_foam_dissipate = v; } } );
	addSlider( surf_foam, { label: 'Web in troughs', min: 0, max: 1, step: 0.01, value: sea.web_in_troughs, on_change: ( v ) => { sea.web_in_troughs = v; } } );
	addSlider( surf_foam, { label: 'Foam flow (with the water)', min: 0, max: 2, step: 0.01, value: sea.foam_flow, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.foam_flow = v; } } );
	addSlider( surf_foam, { label: 'Web foam breakup', min: 0, max: 1, step: 0.01, value: sea.web_breakup, on_change: ( v ) => { sea.web_breakup = v; } } );
	addSlider( surf_foam, { label: 'Web breakup size', min: 1, max: 60, step: 0.5, value: sea.web_breakup_size, format: ( v ) => v + ' m', on_change: ( v ) => { sea.web_breakup_size = v; } } );
	addSlider( surf_foam, { label: 'Breakup flow (with the water)', min: 0, max: 2, step: 0.01, value: sea.breakup_flow, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.breakup_flow = v; } } );
	addSlider( surf_foam, { label: 'Contact foam', min: 0, max: 2, step: 0.01, value: sea.contact_foam, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.contact_foam = v; } } );
	addSlider( surf_foam, { label: 'Contact foam width', min: 0.02, max: 2, step: 0.01, value: sea.contact_foam_width, format: ( v ) => v.toFixed( 2 ) + ' m deep', on_change: ( v ) => { sea.contact_foam_width = v; } } );
	addSlider( surf_foam, { label: 'Contact foam breakup', min: 0, max: 1, step: 0.01, value: sea.contact_foam_breakup, on_change: ( v ) => { sea.contact_foam_breakup = v; } } );
	addSlider( surf_foam, { label: 'Contact breakup size', min: 0.1, max: 8, step: 0.05, value: sea.contact_breakup_size, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.contact_breakup_size = v; } } );
	addSlider( surf_foam, { label: 'Edge foam', min: 0, max: 1, step: 0.01, value: sea.edge_foam, on_change: ( v ) => { sea.edge_foam = v; } } );
	addSlider( surf_foam, { label: 'Edge foam width', min: 0.02, max: 0.3, step: 0.005, value: sea.edge_foam_width, format: ( v ) => Math.round( v * 100 ) + ' cm', on_change: ( v ) => { sea.edge_foam_width = v; } } );
	addSlider( surf_foam, { label: 'Edge foam needs motion', min: 0, max: 1, step: 0.01, value: sea.edge_foam_motion, on_change: ( v ) => { sea.edge_foam_motion = v; } } );
	addSlider( surf_foam, { label: 'Edge foam breakup', min: 0, max: 1, step: 0.01, value: sea.edge_foam_breakup, on_change: ( v ) => { sea.edge_foam_breakup = v; } } );
	addSlider( surf_foam, { label: 'Edge breakup size', min: 0.1, max: 8, step: 0.05, value: sea.edge_breakup_size, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.edge_breakup_size = v; } } );
	addSlider( surf_foam, { label: 'Churned white water', min: 0, max: 1, step: 0.01, value: sea.churn, on_change: ( v ) => { sea.churn = v; } } );
	// spray thrown up by the breaking waves, and the mist blown off them (island/spray.js: one system, two sets of settings)
	addSprayFrame( tabs.Ocean, sea, 'spray', 'Spray' );
	addSprayFrame( tabs.Ocean, sea, 'mist', 'Mist' );
	// bubble clumps riding the water around the camera (island/surface_foam.js)
	const bits = addFrame( tabs.Ocean, 'Foam particles' );
	addCheckbox( bits, { label: 'Foam particles', value: sea.surface_foam, on_change: ( v ) => { sea.surface_foam = v; } } );
	addSlider( bits, { label: 'Count', min: 0, max: 256, step: 1, value: sea.surface_foam_count, format: ( v ) => v + ' k', on_change: ( v ) => { sea.surface_foam_count = v; } } );
	addSlider( bits, { label: 'Window radius', min: 10, max: 200, step: 1, value: sea.surface_foam_radius, format: ( v ) => v + ' m', on_change: ( v ) => { sea.surface_foam_radius = v; } } );
	addSlider( bits, { label: 'Density', min: 0.1, max: 20, step: 0.1, value: sea.surface_foam_density, on_change: ( v ) => { sea.surface_foam_density = v; } } );
	addSlider( bits, { label: 'Lifespan', min: 0.5, max: 30, step: 0.1, value: sea.surface_foam_life, format: ( v ) => v.toFixed( 1 ) + ' s', on_change: ( v ) => { sea.surface_foam_life = v; } } );
	addSlider( bits, { label: 'Size min', min: 0.02, max: 2, step: 0.01, value: sea.surface_foam_size_min, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.surface_foam_size_min = v; } } );
	addSlider( bits, { label: 'Size max', min: 0.02, max: 4, step: 0.01, value: sea.surface_foam_size_max, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.surface_foam_size_max = v; } } );
	addSlider( bits, { label: 'Follow the water', min: 0, max: 2, step: 0.01, value: sea.surface_foam_follow, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.surface_foam_follow = v; } } );
	addSlider( bits, { label: 'Opacity', min: 0, max: 1, step: 0.01, value: sea.surface_foam_opacity, on_change: ( v ) => { sea.surface_foam_opacity = v; } } );
	addSlider( bits, { label: 'Edge sharpness', min: 0, max: 1, step: 0.01, value: sea.surface_foam_sharpness, on_change: ( v ) => { sea.surface_foam_sharpness = v; } } );
	const mirror = addFrame( tabs.Ocean, 'Reflections' );
	addCheckbox( mirror, { label: 'Reflection cubemap (sky + terrain)', value: sea.reflection_cube, on_change: ( v ) => { sea.reflection_cube = v; markReflectionsDirty( state.reflections ); } } );
	addCheckbox( mirror, { label: 'Terrain shadows in the cube', value: sea.reflection_shadows, on_change: ( v ) => { sea.reflection_shadows = v; markReflectionsDirty( state.reflections ); } } );
	addCheckbox( mirror, { label: 'Screen-space reflections', value: sea.ssr, on_change: ( v ) => { sea.ssr = v; } } );
	addSlider( mirror, { label: 'SSR distance', min: 50, max: 3000, step: 10, value: sea.ssr_distance, format: ( v ) => v + ' m', on_change: ( v ) => { sea.ssr_distance = v; } } );
	addSlider( mirror, { label: 'SSR thickness', min: 0.25, max: 30, step: 0.25, value: sea.ssr_thickness, format: ( v ) => v + ' m', on_change: ( v ) => { sea.ssr_thickness = v; } } );
	addSlider( mirror, { label: 'SSR smoothness', min: 0, max: 1, step: 0.01, value: sea.ssr_smoothness, on_change: ( v ) => { sea.ssr_smoothness = v; } } );
	addSlider( mirror, { label: 'Glancing mirror', min: 0, max: 1, step: 0.01, value: sea.glancing_mirror, on_change: ( v ) => { sea.glancing_mirror = v; } } );
	addSlider( mirror, { label: 'SSR strength', min: 0, max: 1, step: 0.01, value: sea.ssr_strength, on_change: ( v ) => { sea.ssr_strength = v; } } );
	const look = addFrame( tabs.Ocean, 'Water look' );
	addSlider( look, { label: 'Clarity', min: 0.1, max: 4, step: 0.01, value: sea.clarity, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.clarity = v; } } );
	addSlider( look, { label: 'Swell refraction', min: 0, max: 5, step: 0.05, value: sea.refraction_big, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.refraction_big = v; } } );
	addSlider( look, { label: 'Edge refraction', min: 0, max: 20, step: 0.1, value: sea.refraction_edge, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.refraction_edge = v; } } );
	addSlider( look, { label: 'Ripple refraction', min: 0, max: 0.5, step: 0.005, value: sea.refraction, format: ( v ) => v.toFixed( 3 ), on_change: ( v ) => { sea.refraction = v; } } );
	addSlider( look, { label: 'Backlight', min: 0, max: 5, step: 0.05, value: sea.backlight, format: ( v ) => v.toFixed( 2 ), on_change: ( v ) => { sea.backlight = v; } } );
	addSlider( look, { label: 'Backlight sharpness', min: 1, max: 32, step: 0.5, value: sea.backlight_sharpness, on_change: ( v ) => { sea.backlight_sharpness = v; } } );
	addSlider( look, { label: 'Crest height range', min: 0.1, max: 5, step: 0.05, value: sea.backlight_crest, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.backlight_crest = v; } } );
	addSlider( look, { label: 'Backlight view angle', min: 5, max: 90, step: 1, value: sea.backlight_view_angle, format: ( v ) => v + ' deg', on_change: ( v ) => { sea.backlight_view_angle = v; } } );
	addSlider( look, { label: 'Ambient scatter', min: 0, max: 2, step: 0.01, value: sea.backlight_ambient, on_change: ( v ) => { sea.backlight_ambient = v; } } );
	const underwater = addFrame( tabs.Ocean, 'Underwater' );
	addSlider( underwater, { label: 'Fog', min: 0, max: 4, step: 0.01, value: sea.underwater_fog, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.underwater_fog = v; } } );
	addSlider( underwater, { label: 'Depth darkening', min: 0, max: 4, step: 0.01, value: sea.depth_darkening, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.depth_darkening = v; } } );
	addSlider( underwater, { label: 'Water glow', min: 0, max: 10, step: 0.01, value: sea.water_glow, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.water_glow = v; } } );
	addSlider( underwater, { label: 'Water glow (above)', min: 0, max: 10, step: 0.01, value: sea.water_glow_above, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.water_glow_above = v; } } );
	addSlider( underwater, { label: 'Fog (above)', min: 0, max: 4, step: 0.01, value: sea.fog_above, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.fog_above = v; } } );
	addSlider( underwater, { label: 'Saturation (above)', min: 0, max: 1.5, step: 0.01, value: sea.saturation_above, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.saturation_above = v; } } );
	addSlider( underwater, { label: 'Window brightness', min: 0, max: 1, step: 0.01, value: sea.window_brightness, on_change: ( v ) => { sea.window_brightness = v; } } );
	addSlider( underwater, { label: 'Caustics', min: 0, max: 2, step: 0.01, value: sea.caustics, on_change: ( v ) => { sea.caustics = v; } } );
	addSlider( underwater, { label: 'Caustics from above', min: 0, max: 1, step: 0.01, value: sea.caustics_above, on_change: ( v ) => { sea.caustics_above = v; } } );
	addSlider( underwater, { label: 'Caustic size from above', min: 0.1, max: 2, step: 0.01, value: sea.caustic_size_above, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.caustic_size_above = v; } } );
	addSlider( underwater, { label: 'Caustic focus', min: 0.2, max: 10, step: 0.05, value: sea.caustic_focus, format: ( v ) => v.toFixed( 2 ) + ' m deep', on_change: ( v ) => { sea.caustic_focus = v; } } );
	addSlider( underwater, { label: 'Caustic softness', min: 0, max: 3, step: 0.01, value: sea.caustic_softness, on_change: ( v ) => { sea.caustic_softness = v; } } );
	addSlider( underwater, { label: 'Caustic size', min: 1, max: 20, step: 0.1, value: sea.caustic_size, format: ( v ) => v.toFixed( 1 ) + ' m', on_change: ( v ) => { sea.caustic_size = v; } } );
	addSlider( underwater, { label: 'Caustic speed', min: 0, max: 10, step: 0.01, value: sea.caustic_speed, on_change: ( v ) => { sea.caustic_speed = v; } } );
	addSlider( underwater, { label: 'Caustic sharpness', min: 0, max: 1, step: 0.01, value: sea.caustic_sharpness, on_change: ( v ) => { sea.caustic_sharpness = v; } } );
	addSlider( underwater, { label: 'Caustic stretch', min: 1, max: 4, step: 0.01, value: sea.caustic_stretch, on_change: ( v ) => { sea.caustic_stretch = v; } } );
	addSlider( underwater, { label: 'Caustic drift', min: 0, max: 3, step: 0.01, value: sea.caustic_drift, format: ( v ) => v.toFixed( 2 ) + ' m/s', on_change: ( v ) => { sea.caustic_drift = v; } } );
	addSlider( underwater, { label: 'Caustic warble', min: 0, max: 1, step: 0.01, value: sea.caustic_warble, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.caustic_warble = v; } } );
	addSlider( underwater, { label: 'Warble size', min: 0.2, max: 5, step: 0.05, value: sea.caustic_warble_size, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { sea.caustic_warble_size = v; } } );
	addSlider( underwater, { label: 'Caustic radius', min: 2, max: 60, step: 0.5, value: sea.caustic_radius, format: ( v ) => v.toFixed( 1 ) + ' m', on_change: ( v ) => { sea.caustic_radius = v; } } );
	addSlider( underwater, { label: 'Colour fringes', min: 0, max: 4, step: 0.01, value: sea.caustic_aberration, on_change: ( v ) => { sea.caustic_aberration = v; } } );
	addSlider( underwater, { label: 'God rays', min: 0, max: 4, step: 0.01, value: sea.god_rays, on_change: ( v ) => { sea.god_rays = v; } } );
	addSlider( underwater, { label: 'God ray softness', min: 0, max: 6, step: 0.1, value: sea.god_ray_softness, on_change: ( v ) => { sea.god_ray_softness = v; } } );
	addSlider( underwater, { label: 'Specks', min: 0, max: 80000, step: 500, value: sea.specks, format: ( v ) => v.toFixed( 0 ), on_change: ( v ) => { sea.specks = v; } } );
	addSlider( underwater, { label: 'Speck size', min: 0.0005, max: 0.01, step: 0.0005, value: sea.speck_size, format: ( v ) => ( v * 1000 ).toFixed( 1 ) + ' mm', on_change: ( v ) => { sea.speck_size = v; } } );
	addSlider( underwater, { label: 'Speck rise', min: 0, max: 0.2, step: 0.005, value: sea.speck_rise, format: ( v ) => v.toFixed( 3 ) + ' m/s', on_change: ( v ) => { sea.speck_rise = v; } } );
	addSlider( underwater, { label: 'Speck drift', min: 0, max: 0.5, step: 0.005, value: sea.speck_drift, format: ( v ) => v.toFixed( 3 ) + ' m/s', on_change: ( v ) => { sea.speck_drift = v; } } );
	addSlider( underwater, { label: 'Distance blur', min: 0, max: 16, step: 0.5, value: sea.underwater_blur, format: ( v ) => v.toFixed( 1 ) + ' px', on_change: ( v ) => { sea.underwater_blur = v; } } );
	addSlider( underwater, { label: 'Blur start', min: 0, max: 40, step: 0.5, value: sea.blur_start, format: ( v ) => v.toFixed( 1 ) + ' m', on_change: ( v ) => { sea.blur_start = v; } } );
	addSlider( underwater, { label: 'Blur full', min: 1, max: 100, step: 0.5, value: sea.blur_full, format: ( v ) => v.toFixed( 1 ) + ' m', on_change: ( v ) => { sea.blur_full = v; } } );
	addSlider( underwater, { label: 'Edge wobble', min: 0, max: 30, step: 0.5, value: sea.edge_wobble, format: ( v ) => v.toFixed( 1 ) + ' px', on_change: ( v ) => { sea.edge_wobble = v; } } );
	addSlider( underwater, { label: 'Wobble size', min: 0.02, max: 1, step: 0.01, value: sea.wobble_size, on_change: ( v ) => { sea.wobble_size = v; } } );
	addSlider( underwater, { label: 'Wobble speed', min: 0, max: 3, step: 0.01, value: sea.wobble_speed, on_change: ( v ) => { sea.wobble_speed = v; } } );
	addSlider( underwater, { label: 'Wobble edge', min: 0, max: 0.95, step: 0.01, value: sea.wobble_edge, on_change: ( v ) => { sea.wobble_edge = v; } } );
	addSlider( underwater, { label: 'Exposure', min: -4, max: 4, step: 0.1, value: sea.underwater_exposure, format: ( v ) => ( v >= 0 ? '+' : '' ) + v.toFixed( 1 ) + ' EV', on_change: ( v ) => { sea.underwater_exposure = v; } } );
	const diving = addFrame( tabs.Ocean, 'Diving in and out', { open: false } );
	addSlider( diving, { label: 'Dive bubbles', min: 0, max: 20000, step: 100, value: sea.dive_bubbles, format: ( v ) => v.toFixed( 0 ), on_change: ( v ) => { sea.dive_bubbles = v; } } );
	addSlider( diving, { label: 'Bubbles last', min: 0.5, max: 15, step: 0.1, value: sea.dive_bubble_time, format: ( v ) => v.toFixed( 1 ) + ' s', on_change: ( v ) => { sea.dive_bubble_time = v; } } );
	addSlider( diving, { label: 'Biggest dive bubble', min: 0.005, max: 0.2, step: 0.001, value: sea.dive_bubble_size, format: ( v ) => ( v * 1000 ).toFixed( 0 ) + ' mm', on_change: ( v ) => { sea.dive_bubble_size = v; } } );
	addSlider( diving, { label: 'Water on the lens', min: 0, max: 2, step: 0.01, value: settings.lens.water, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { settings.lens.water = v; } } );
	addSlider( diving, { label: 'Lens dries in', min: 1, max: 30, step: 0.1, value: settings.lens.water_time, format: ( v ) => v.toFixed( 1 ) + ' s', on_change: ( v ) => { settings.lens.water_time = v; } } );
	const reef_bubbles = addFrame( tabs.Ocean, 'Reef bubbles', { open: false } );
	addSlider( reef_bubbles, { label: 'Vents', min: 0, max: 2000, step: 10, value: sea.bubble_vents, format: ( v ) => v.toFixed( 0 ), on_change: ( v ) => { sea.bubble_vents = v; } } );
	addSlider( reef_bubbles, { label: 'Reef needed', min: 0, max: 1, step: 0.01, value: sea.bubble_threshold, on_change: ( v ) => { sea.bubble_threshold = v; } } );
	addSlider( reef_bubbles, { label: 'Bursting vents', min: 0, max: 1, step: 0.01, value: sea.bubble_bursts, on_change: ( v ) => { sea.bubble_bursts = v; } } );
	addSlider( reef_bubbles, { label: 'Burping vents', min: 0, max: 1, step: 0.01, value: sea.bubble_burps, on_change: ( v ) => { sea.bubble_burps = v; } } );
	addSlider( reef_bubbles, { label: 'Smallest bubble', min: 0.001, max: 0.1, step: 0.001, value: sea.bubble_size_min, format: ( v ) => ( v * 1000 ).toFixed( 0 ) + ' mm', on_change: ( v ) => { sea.bubble_size_min = v; } } );
	addSlider( reef_bubbles, { label: 'Biggest bubble', min: 0.001, max: 0.1, step: 0.001, value: sea.bubble_size_max, format: ( v ) => ( v * 1000 ).toFixed( 0 ) + ' mm', on_change: ( v ) => { sea.bubble_size_max = v; } } );
	addSlider( reef_bubbles, { label: 'Rise speed', min: 0.1, max: 10, step: 0.01, value: sea.bubble_rise, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.bubble_rise = v; } } );
	addSlider( reef_bubbles, { label: 'Wobble', min: 0, max: 4, step: 0.01, value: sea.bubble_wobble, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.bubble_wobble = v; } } );
	addSlider( reef_bubbles, { label: 'Uneven shape', min: 0, max: 2, step: 0.01, value: sea.bubble_warp, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.bubble_warp = v; } } );
	addSlider( reef_bubbles, { label: 'Refraction', min: 0, max: 2, step: 0.01, value: sea.bubble_refraction, on_change: ( v ) => { sea.bubble_refraction = v; } } );
	addSlider( reef_bubbles, { label: 'Rim sharpness', min: 5, max: 200, step: 1, value: sea.bubble_rim_sharpness, on_change: ( v ) => { sea.bubble_rim_sharpness = v; } } );
	addSlider( reef_bubbles, { label: 'Highlight sharpness', min: 20, max: 3000, step: 10, value: sea.bubble_spot_sharpness, format: ( v ) => v.toFixed( 0 ), on_change: ( v ) => { sea.bubble_spot_sharpness = v; } } );
	addSlider( reef_bubbles, { label: 'Rim brightness', min: 0, max: 4, step: 0.01, value: sea.bubble_rim, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { sea.bubble_rim = v; } } );
	const advanced = addFrame( tabs.Ocean, 'Advanced', { open: false } );
	addSelect( advanced, { label: 'Debug view', options: SHORE_DEBUG_VIEWS, value: sea.shore_debug, on_change: ( v ) => { sea.shore_debug = v; } } );
	addSlider( advanced, { label: 'Sim steps per frame', min: 1, max: 16, step: 1, value: sea.sim_substeps, on_change: ( v ) => { sea.sim_substeps = v; } } );
	addSelect( advanced, { label: 'Cube size', options: [ '128', '256', '512' ], value: sea.reflection_size, on_change: ( v ) => { sea.reflection_size = v; } } );
	addSlider( advanced, { label: 'Faces per frame', min: 1, max: 6, step: 1, value: sea.reflection_faces, on_change: ( v ) => { sea.reflection_faces = v; } } );
	addSlider( advanced, { label: 'SSR steps', min: 8, max: 96, step: 1, value: sea.ssr_steps, on_change: ( v ) => { sea.ssr_steps = v; } } );
	addCheckbox( look, { label: 'Show ocean', value: settings.show_ocean, on_change: ( v ) => { settings.show_ocean = v; } } );

	// ---- Display ----
	// ---- Clouds (island/clouds.js) ----
	const sky_clouds = settings.clouds;
	const cloud_slider = ( frame, label, key, min, max, step, format ) => {
		addSlider( frame, { label: label, min: min, max: max, step: step, value: sky_clouds[ key ], format: format, on_change: ( v ) => { sky_clouds[ key ] = v; } } );
	};
	const km = ( v ) => v.toFixed( 2 ) + ' km';
	const cloud_frame = addFrame( tabs.Clouds, 'Clouds' );
	addCheckbox( cloud_frame, { label: 'Clouds', value: sky_clouds.enabled, on_change: ( v ) => { sky_clouds.enabled = v; } } );
	cloud_slider( cloud_frame, 'Coverage', 'coverage', 0, 1, 0.01 );
	cloud_slider( cloud_frame, 'Type', 'cloud_type', 0, 1, 0.01, ( v ) => v < 0.33 ? 'stratus' : v < 0.66 ? 'strato-cu' : 'cumulus' );
	cloud_slider( cloud_frame, 'Density', 'density', 0.01, 3, 0.01 );
	cloud_slider( cloud_frame, 'Detail', 'detail', 0, 1, 0.01 );
	cloud_slider( cloud_frame, 'Base altitude', 'base', 0.3, 4, 0.05, km );
	cloud_slider( cloud_frame, 'Thickness', 'thickness', 0.3, 6, 0.05, km );
	cloud_slider( cloud_frame, 'Wind', 'wind', 0, 80, 1, ( v ) => v + ' m/s' );
	cloud_slider( cloud_frame, 'Sharpness', 'sharpness', 0, 1, 0.01 );
	cloud_slider( cloud_frame, 'Turbulence', 'turbulence', 0, 1, 0.01 );
	const cloud_light = addFrame( tabs.Clouds, 'Lighting' );
	cloud_slider( cloud_light, 'Sunlight', 'sun_brightness', 0, 3, 0.01 );
	cloud_slider( cloud_light, 'Ambient', 'ambient', 0, 3, 0.01 );
	cloud_slider( cloud_light, 'Multi-scatter', 'multi_scatter', 0, 1, 0.01 );
	cloud_slider( cloud_light, 'Crease shade', 'crease', 0, 1, 0.01 );
	cloud_slider( cloud_light, 'Shadows on the ground', 'shadow_strength', 0, 1, 0.01 );
	cloud_slider( cloud_light, 'Sky dimming', 'sky_dimming', 0, 1, 0.01 );
	const cloud_shafts = addFrame( tabs.Clouds, 'Sun shafts' );
	addCheckbox( cloud_shafts, { label: 'Sun shafts', value: sky_clouds.sun_shafts, on_change: ( v ) => { sky_clouds.sun_shafts = v; } } );
	cloud_slider( cloud_shafts, 'Strength', 'shaft_strength', 0, 1, 0.01 );
	cloud_slider( cloud_shafts, 'Shaft haze', 'shaft_haze', 0, 10, 0.01 );
	const cloud_noise = addFrame( tabs.Clouds, 'Cloud noise', { open: false } );
	addSelect( cloud_noise, { label: 'Shape', options: SHAPE_NOISE_TYPES, value: sky_clouds.shape_noise, on_change: ( v ) => { sky_clouds.shape_noise = v; } } );
	addSelect( cloud_noise, { label: 'Detail', options: DETAIL_NOISE_TYPES, value: sky_clouds.detail_noise, on_change: ( v ) => { sky_clouds.detail_noise = v; } } );
	cloud_slider( cloud_noise, 'Shape size', 'shape_size', 0.5, 20, 0.1, km );
	cloud_slider( cloud_noise, 'Mid size', 'mid_size', 0.3, 8, 0.05, km );
	cloud_slider( cloud_noise, 'Mid amount', 'mid_amount', 0, 1, 0.01 );
	cloud_slider( cloud_noise, 'Fine size', 'fine_size', 0.1, 3, 0.01, km );
	cloud_slider( cloud_noise, 'Fine amount', 'fine_amount', 0, 1, 0.01 );
	cloud_slider( cloud_noise, 'Roughness', 'roughness', 0, 1, 0.01 );

	// the presets change these controls' settings, so the controls have to follow (filled in below)
	const quality_controls = { grass_density: grass_sliders.density, grass_distance: grass_sliders.distance };
	state.quality_select = addQualitySelect( tabs.Display, settings, quality_controls );
	const display = addFrame( tabs.Display, 'Terrain' );
	addSelect( display, { label: 'Mask view', options: MASK_VIEWS, value: settings.mask_view, on_change: ( v ) => { settings.mask_view = v; } } );
	addCheckbox( display, { label: 'Show erosion (off = before erosion)', value: settings.show_eroded, on_change: ( v ) => { settings.show_eroded = v; showErodedTerrain( state.terrain, settings ); } } );
	const shadows = addFrame( tabs.Display, 'Shadows' );
	addCheckbox( shadows, { label: 'Sun shadows', value: settings.terrain_shadows, on_change: ( v ) => { settings.terrain_shadows = v; } } );
	addCheckbox( shadows, { label: 'Object shadows', value: settings.object_shadows, on_change: ( v ) => { settings.object_shadows = v; } } );
	quality_controls.shadow_distance = addSlider( shadows, { label: 'Object shadow distance', min: 40, max: 800, step: 5, value: settings.shadow_distance, format: ( v ) => v + ' m', on_change: ( v ) => { settings.shadow_distance = v; } } );
	const voxels = settings.sky_voxels;
	const smooth = addFrame( tabs.Display, 'Resolution and anti-aliasing' );
	quality_controls.resolution_cap = addSelect( smooth, { label: 'Resolution cap', options: Object.keys( RESOLUTION_CAPS ), value: settings.resolution_cap, on_change: ( v ) => { settings.resolution_cap = v; } } );
	// (a new scale makes all the screen's textures again: wait until the slider rests)
	let scale_timer = 0;
	const set_scale = ( value ) => {
		clearTimeout( scale_timer );
		scale_timer = setTimeout( () => { settings.render_scale = value; }, 250 );
	};
	quality_controls.render_scale = addSlider( smooth, { label: 'Render scale', min: 0.5, max: 1, step: 0.01, value: settings.render_scale, format: ( v ) => Math.round( v * 100 ) + ' %', on_change: set_scale } );
	addCheckbox( smooth, { label: 'TAA', value: settings.taa.on, on_change: ( v ) => { settings.taa.on = v; } } );
	addSlider( smooth, { label: 'Steadiness', min: 0.5, max: 0.98, step: 0.01, value: settings.taa.keep, on_change: ( v ) => { settings.taa.keep = v; } } );
	addSlider( smooth, { label: 'Added sharpening', min: 0, max: 1.5, step: 0.01, value: settings.taa.sharpen, on_change: ( v ) => { settings.taa.sharpen = v; } } );
	const shade = addFrame( tabs.Display, 'Light between plants' );
	addSlider( shade, { label: 'Shade strength', min: 0, max: 3, step: 0.01, value: voxels.strength, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { voxels.strength = v; } } );
	addSlider( shade, { label: 'Darkest', min: 0, max: 1, step: 0.01, value: voxels.darkest, on_change: ( v ) => { voxels.darkest = v; } } );
	addSlider( shade, { label: 'Leaf density', min: 0, max: 4, step: 0.05, value: voxels.leaf_density, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { voxels.leaf_density = v; } } );
	addSlider( shade, { label: 'Bounced light', min: 0, max: 5, step: 0.05, value: voxels.bounce, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { voxels.bounce = v; } } );
	addSelect( shade, { label: 'Debug view', options: SKY_VOXEL_VIEWS, value: voxels.view, on_change: ( v ) => { voxels.view = v; } } );
	const box = settings.scale_box;
	const scale = addFrame( tabs.Display, 'Scale reference' );
	addCheckbox( scale, { label: 'Show person-sized box', value: box.show, on_change: ( v ) => { box.show = v; } } );
	addButton( scale, { label: 'Place in front of the camera', on_click: () => {
		// 3 m ahead along the view, facing the camera's way
		box.x = camera.position[ 0 ] + Math.sin( camera.yaw ) * 3;
		box.z = camera.position[ 2 ] - Math.cos( camera.yaw ) * 3;
		box.yaw = camera.yaw * 180 / Math.PI;
	} } );
	const metres = ( v ) => v.toFixed( 2 ) + ' m';
	addSlider( scale, { label: 'Width', min: 0.1, max: 3, step: 0.01, value: box.size_x, format: metres, on_change: ( v ) => { box.size_x = v; } } );
	addSlider( scale, { label: 'Height', min: 0.1, max: 6, step: 0.01, value: box.size_y, format: metres, on_change: ( v ) => { box.size_y = v; } } );
	addSlider( scale, { label: 'Depth', min: 0.1, max: 3, step: 0.01, value: box.size_z, format: metres, on_change: ( v ) => { box.size_z = v; } } );
	const all_settings = addFrame( tabs.Display, 'Settings' );
	const copy_button = addButton( all_settings, { label: 'Copy all settings', on_click: async () => {
		// every panel value (all tabs) as JSON text, ready to paste; the generators, placed objects
		// and terrain material rules live in their own files (their Save buttons)
		const text = JSON.stringify( settings, null, '\t' );
		try {
			await navigator.clipboard.writeText( text );
			copy_button.element.textContent = 'Copied';
		} catch ( error ) {
			console.error( error );
			copy_button.element.textContent = 'Copy failed (see console)';
		}
		setTimeout( () => { copy_button.element.textContent = 'Copy all settings'; }, 1500 );
	} } );
	const detail = addFrame( tabs.Display, 'Level of detail' );
	quality_controls.cloud_quality = addSelect( detail, { label: 'Cloud quality', options: Object.keys( CLOUD_QUALITY ), value: settings.clouds.quality, on_change: ( v ) => { settings.clouds.quality = v; } } );
	quality_controls.water_detail = addSelect( detail, { label: 'Water detail', options: Object.keys( WATER_DETAIL ), value: settings.ocean.water_detail, on_change: ( v ) => { settings.ocean.water_detail = v; } } );
	quality_controls.detail_distance = addSlider( detail, { label: 'Rock and plant detail distance', min: 0.25, max: 4, step: 0.05, value: settings.rock_lod_scale, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { settings.rock_lod_scale = v; } } );

	const noise = addFrame( tabs.Display, 'Noise viewer (N)', { open: false } );
	const show_toggle = addCheckbox( noise, { label: 'Show noise viewer', value: settings.noise_view, on_change: ( v ) => setNoiseView( state, v ) } );
	addCheckbox( noise, { label: 'Show tiling (2 x 2)', value: settings.noise_tiling, on_change: ( v ) => { settings.noise_tiling = v; } } );
	addSelect( noise, { label: 'Fractal base', options: NOISE_BASE_TYPES, value: settings.noise_base, on_change: ( v ) => { settings.noise_base = v; } } );
	addSlider( noise, { label: 'Scale', min: 1, max: 32, step: 1, value: settings.noise_scale, format: ( v ) => v + ' cells', on_change: ( v ) => { settings.noise_scale = v; } } );
	addSlider( noise, { label: 'Octaves', min: 1, max: 10, step: 1, value: settings.noise_octaves, on_change: ( v ) => { settings.noise_octaves = v; } } );
	addSlider( noise, { label: 'Lacunarity', min: 1, max: 4, step: 0.01, value: settings.noise_lacunarity, on_change: ( v ) => { settings.noise_lacunarity = v; } } );
	addSlider( noise, { label: 'Gain', min: 0, max: 1, step: 0.01, value: settings.noise_gain, on_change: ( v ) => { settings.noise_gain = v; } } );
	addSlider( noise, { label: 'Seed', min: 0, max: 100, step: 1, value: settings.noise_seed, on_change: ( v ) => { settings.noise_seed = v; } } );
	addSlider( noise, { label: 'Warp', min: 0, max: 4, step: 0.01, value: settings.noise_warp, format: ( v ) => v.toFixed( 2 ) + ' cells', on_change: ( v ) => { settings.noise_warp = v; } } );
	addSlider( noise, { label: 'Worley jitter', min: 0, max: 1, step: 0.01, value: settings.noise_jitter, on_change: ( v ) => { settings.noise_jitter = v; } } );
	addSlider( noise, { label: 'Gabor freq', min: 0.5, max: 8, step: 0.01, value: settings.gabor_frequency, on_change: ( v ) => { settings.gabor_frequency = v; } } );
	addSlider( noise, { label: 'Gabor angle', min: 0, max: 180, step: 1, value: settings.gabor_angle, format: ( v ) => v + ' deg', on_change: ( v ) => { settings.gabor_angle = v; } } );
	addSlider( noise, { label: 'Gabor aniso', min: 0, max: 1, step: 0.01, value: settings.gabor_anisotropy, on_change: ( v ) => { settings.gabor_anisotropy = v; } } );

	// N toggles the viewer (and keeps the checkbox in step)
	window.addEventListener( 'keydown', ( event ) => {
		const tag = event.target.tagName;
		if ( event.code === 'KeyN' && tag !== 'INPUT' && tag !== 'SELECT' ) {
			setNoiseView( state, !settings.noise_view );
			show_toggle.set( settings.noise_view );
		}
	} );
}

// The terrain materials frame: global look settings, the material slot list, and the rules of
// the selected slot in sub-frames. Rule edits show immediately (the rules are sent to the GPU
// every frame); changing a slot's material rebuilds just that material.
async function buildMaterialPanel( state, frame ) {
	const rules = state.rules;
	const look = addFrame( frame, 'Look', { open: false } );
	addSlider( look, { label: 'Macro variation', min: 0, max: 1, step: 0.01, value: rules.macro_variation, on_change: ( v ) => { rules.macro_variation = v; } } );
	addSlider( look, { label: 'Break-up size', min: 0.5, max: 30, step: 0.1, value: rules.breakup_size, format: ( v ) => v.toFixed( 1 ) + ' m', on_change: ( v ) => { rules.breakup_size = v; } } );
	addSlider( look, { label: 'Break-up blend', min: 0.01, max: 1, step: 0.01, value: rules.breakup_blend, on_change: ( v ) => { rules.breakup_blend = v; } } );
	addSlider( look, { label: 'Distance blend', min: 0, max: 1, step: 0.01, value: rules.distance_blend, on_change: ( v ) => { rules.distance_blend = v; } } );
	addSlider( look, { label: 'Triplanar from', min: 10, max: 80, step: 1, value: rules.triplanar_slope, format: ( v ) => v + ' deg', on_change: ( v ) => { rules.triplanar_slope = v; } } );
	addSlider( look, { label: 'Height blend', min: 0.01, max: 1, step: 0.01, value: rules.height_blend_depth, on_change: ( v ) => { rules.height_blend_depth = v; } } );

	addSlider( look, { label: 'Sand blend', min: 0, max: 5, step: 0.05, value: rules.sand_blend, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { rules.sand_blend = v; } } );

	// soil and grass climbing up the rock
	const overgrow = rules.overgrow;
	const overgrow_frame = addFrame( frame, 'Overgrown rock', { open: false } );
	const overgrow_slider = ( label, key, min, max, step, unit ) => addSlider( overgrow_frame, { label: label, min: min, max: max, step: step, value: overgrow[ key ], format: ( v ) => v + unit, on_change: ( v ) => { overgrow[ key ] = v; } } );
	overgrow_slider( 'Amount', 'amount', 0, 45, 0.5, ' deg' );
	overgrow_slider( 'From height', 'start', 0, 60, 0.5, ' m' );
	overgrow_slider( 'Full at height', 'full', 0, 100, 0.5, ' m' );
	overgrow_slider( 'Patches', 'patches', 0, 45, 0.5, ' deg' );
	overgrow_slider( 'Patch size', 'size', 0.5, 40, 0.5, ' m' );
	overgrow_slider( 'Gather on ledges', 'ledges', 0, 2, 0.01, '' );

	// wet ground by height, on the terrain and the rocks
	const wet = rules.wet;
	const wet_frame = addFrame( frame, 'Wet shore', { open: false } );
	const metres = ( v ) => v.toFixed( 2 ) + ' m';
	const wet_slider = ( label, key, min, max, format ) => addSlider( wet_frame, { label: label, min: min, max: max, step: 0.01, value: wet[ key ], format: format, on_change: ( v ) => { wet[ key ] = v; } } );
	addCheckbox( wet_frame, { label: 'Wet shore', value: wet.on, on_change: ( v ) => { wet.on = v; } } );
	wet_slider( 'Start height', 'start', -1, 4, metres );
	wet_slider( 'Wet height', 'full', -1, 4, metres );
	wet_slider( 'End height', 'end', -30, 0, metres );
	wet_slider( 'Edge variation', 'edge', 0, 1, metres );
	wet_slider( 'Darkening', 'darken', 0, 1 );
	wet_slider( 'Roughness', 'roughness', 0.03, 1 );

	let library = await listLibrary( 'materials' );
	let selected = 0;
	// the slot list and the selected slot's rules are redrawn together after any change
	const list_box = document.createElement( 'div' );
	frame.appendChild( list_box );
	const rule_box = document.createElement( 'div' );
	frame.appendChild( rule_box );

	// messages go to the bar at the top of the screen (the panel header shows the frame rate)
	const busy = document.getElementById( 'busy' );
	let hide_timer = 0;
	const status = ( text ) => {
		busy.textContent = text;
		busy.style.display = '';
		clearTimeout( hide_timer );
		hide_timer = setTimeout( () => { busy.style.display = 'none'; }, 3000 );
	};
	const rebuild = async ( index ) => {
		status( 'Building ' + rules.materials[ index ].name + '...' );
		try {
			await buildTerrainMaterial( state.material_set, index, rules.materials[ index ] );
			status( 'Built ' + rules.materials[ index ].name );
		} catch ( error ) {
			console.error( error );
			status( 'Material build failed: ' + error.message );
		}
	};
	const rebuildAll = async () => {
		status( 'Rebuilding materials...' );
		await buildAllTerrainMaterials( state.material_set, rules );
		status( 'Materials rebuilt' );
	};
	// Reload materials: also finds new files, and rebuilds the materials of the rocks and corals
	const reloadAll = async () => {
		library = await listLibrary( 'materials' );
		redraw();
		await rebuildAll();
		state.scatter.material_layers.length = 0;
		state.scatter.plant_textures.material_files.fill( null );
		state.scatter_assets_dirty = true;
	};

	function redraw() {
		list_box.innerHTML = '';
		addItemList( list_box, {
			items: rules.materials,
			selected: selected,
			name: ( rule ) => rule.name,
			is_enabled: ( rule ) => rule.enabled,
			on_select: ( index ) => { selected = index; redraw(); },
			on_toggle: ( index, enabled ) => { rules.materials[ index ].enabled = enabled; },
			on_add: async () => {
				if ( rules.materials.length >= MAX_TERRAIN_MATERIALS ) {
					status( `At most ${ MAX_TERRAIN_MATERIALS } terrain materials` );
					return;
				}
				rules.materials.push( createTerrainRule( library[ 0 ] ) );
				selected = rules.materials.length - 1;
				redraw();
				await rebuild( selected );
			},
			on_remove: async ( index ) => {
				if ( rules.materials.length <= 1 ) {
					return;
				}
				rules.materials.splice( index, 1 );
				selected = Math.min( selected, rules.materials.length - 1 );
				redraw();
				// slots after the removed one moved down a layer, so rebuild them all
				await rebuildAll();
			},
		} );
		showRule();
	}

	function showRule() {
		rule_box.innerHTML = '';
		const rule = rules.materials[ selected ];
		if ( !rule ) {
			return;
		}
		addSelect( rule_box, { label: 'Material', options: library, value: rule.material, on_change: async ( v ) => {
			rule.material = v;
			rule.name = v.replace( /\.json$/, '' );
			redraw();
			await rebuild( selected );
		} } );
		addSlider( rule_box, { label: 'Strength', min: 0, max: 5, step: 0.01, value: rule.strength, on_change: ( v ) => { rule.strength = v; } } );
		addSlider( rule_box, { label: 'Texture size', min: 0.25, max: 8, step: 0.05, value: rule.texture_scale || 1, format: ( v ) => v.toFixed( 2 ) + ' x', on_change: ( v ) => { rule.texture_scale = v; } } );
		const height = addFrame( rule_box, 'Height' );
		addSlider( height, { label: 'Min', min: -40, max: 100, step: 0.05, value: rule.height.min, format: ( v ) => v + ' m', on_change: ( v ) => { rule.height.min = v; } } );
		addSlider( height, { label: 'Max', min: -40, max: 100, step: 0.05, value: rule.height.max, format: ( v ) => v + ' m', on_change: ( v ) => { rule.height.max = v; } } );
		addSlider( height, { label: 'Fade', min: 0, max: 8, step: 0.05, value: rule.height.fade, format: ( v ) => v + ' m', on_change: ( v ) => { rule.height.fade = v; } } );
		const slope = addFrame( rule_box, 'Slope' );
		addSlider( slope, { label: 'Min', min: 0, max: 90, step: 0.5, value: rule.slope.min, format: ( v ) => v + ' deg', on_change: ( v ) => { rule.slope.min = v; } } );
		addSlider( slope, { label: 'Max', min: 0, max: 90, step: 0.5, value: rule.slope.max, format: ( v ) => v + ' deg', on_change: ( v ) => { rule.slope.max = v; } } );
		addSlider( slope, { label: 'Fade', min: 0, max: 30, step: 0.5, value: rule.slope.fade, format: ( v ) => v + ' deg', on_change: ( v ) => { rule.slope.fade = v; } } );
		const shore = addFrame( rule_box, 'Distance from shore', { open: false } );
		addSlider( shore, { label: 'Min', min: -200, max: 200, step: 0.5, value: rule.shore.min, format: ( v ) => v + ' m', on_change: ( v ) => { rule.shore.min = v; } } );
		addSlider( shore, { label: 'Max', min: -200, max: 200, step: 0.5, value: rule.shore.max, format: ( v ) => v + ' m', on_change: ( v ) => { rule.shore.max = v; } } );
		addSlider( shore, { label: 'Fade', min: 0, max: 40, step: 0.2, value: rule.shore.fade, format: ( v ) => v + ' m', on_change: ( v ) => { rule.shore.fade = v; } } );
		const displacement = addFrame( rule_box, 'Displacement', { open: false } );
		addSlider( displacement, { label: 'Amount', min: 0, max: 2, step: 0.01, value: rule.displacement || 0, format: ( v ) => v.toFixed( 2 ) + ' m', on_change: ( v ) => { rule.displacement = v; } } );
		addSlider( displacement, { label: 'Pattern size', min: 0.25, max: 16, step: 0.05, value: rule.displacement_scale || 4, format: ( v ) => v.toFixed( 2 ) + ' x tile', on_change: ( v ) => { rule.displacement_scale = v; } } );
		const masks = addFrame( rule_box, 'Masks and breakup', { open: false } );
		addSlider( masks, { label: 'Wetness', min: -2, max: 2, step: 0.01, value: rule.wetness, on_change: ( v ) => { rule.wetness = v; } } );
		addSlider( masks, { label: 'Water flow', min: -2, max: 2, step: 0.01, value: rule.flow, on_change: ( v ) => { rule.flow = v; } } );
		addSlider( masks, { label: 'Curvature', min: -2, max: 2, step: 0.01, value: rule.curvature, on_change: ( v ) => { rule.curvature = v; } } );
		addSlider( masks, { label: 'Reef', min: -1, max: 1, step: 0.01, value: rule.reef || 0, on_change: ( v ) => { rule.reef = v; } } );
		addSlider( masks, { label: 'Breakup', min: 0, max: 2, step: 0.01, value: rule.noise, on_change: ( v ) => { rule.noise = v; } } );
		addSlider( masks, { label: 'Breakup size', min: 0.4, max: 80, step: 0.2, value: rule.noise_scale, format: ( v ) => v + ' m', on_change: ( v ) => { rule.noise_scale = v; } } );
		const note = document.createElement( 'div' );
		note.className = 'panel-note';
		note.textContent = 'Shore: metres from the coast (+ inland, - at sea). Wetness / flow / curvature / reef raise (+) or lower (-) the weight where those masks are high (curvature: + on bumps, - in hollows; reef: + on the reef, - off it). Tip: Display > Mask view > Materials shows which material wins where.';
		masks.appendChild( note );
	}
	redraw();

	const buttons = document.createElement( 'div' );
	buttons.className = 'button-row';
	buttons.innerHTML = '<button data-action="reload">Reload materials</button><button data-action="save">Save rules</button>';
	buttons.querySelector( '[data-action=reload]' ).addEventListener( 'click', reloadAll );
	buttons.querySelector( '[data-action=save]' ).addEventListener( 'click', async () => {
		const result = await saveAsset( 'terrain', 'terrain_materials.json', rules, true );
		status( result === 'saved' ? 'Saved assets/terrain/terrain_materials.json' : 'Downloaded terrain_materials.json (no local server)' );
	} );
	frame.appendChild( buttons );
}

// Rebuilds the terrain with the current settings, showing progress at the top of the screen.
// Rendering pauses while the GPU is busy generating.
async function regenerateTerrain( state, button ) {
	if ( state.generating ) {
		return;
	}
	const busy = document.getElementById( 'busy' );
	const labels = { shape: 'Shaping the island', erosion: 'Eroding terrain', masks: 'Building masks and lighting' };
	state.generating = true;
	button.setEnabled( false );
	busy.style.display = '';
	const start = performance.now();
	try {
		// let a rock update that is already running finish first (it uses the terrain textures)
		while ( state.scatter_busy ) {
			await new Promise( ( resolve ) => setTimeout( resolve, 20 ) );
		}
		await generateTerrain( state.terrain, settings, ( stage, fraction ) => {
			busy.textContent = `${ labels[ stage ] }  ${ Math.round( fraction * 100 ) }%`;
		} );
		console.log( `Terrain generated in ${ ( ( performance.now() - start ) / 1000 ).toFixed( 2 ) } s` );
		markReflectionsDirty( state.reflections );   // the water's reflection of the island
		markShoreDirty( state.ocean );               // where the waves break
		// the rocks follow the new ground; placing also binds the terrain's new textures (a new
		// resolution makes new ones), so do it before rendering starts again
		busy.textContent = 'Placing rocks';
		state.scatter_place_dirty = false;
		showScatterCount( state, await placeScatter( state.scatter, state.scatter_data ) );
	} catch ( error ) {
		console.error( error );
		busy.textContent = 'Terrain generation failed: ' + error.message;
		await new Promise( ( resolve ) => setTimeout( resolve, 4000 ) );
	}
	busy.style.display = 'none';
	button.setEnabled( true );
	state.generating = false;
}

// Rebuilds the rock assets (when the pool changed) and places every generator again.
// Runs in the background; the panel's flags may be set again meanwhile, which starts another round.
async function updateScatter( state ) {
	state.scatter_busy = true;
	const busy = document.getElementById( 'busy' );
	try {
		if ( state.scatter_assets_dirty ) {
			state.scatter_assets_dirty = false;
			busy.style.display = '';
			await buildScatterAssets( state.scatter, state.scatter_data, ( fraction, text ) => {
				busy.textContent = `${ text }  ${ Math.round( fraction * 100 ) }%`;
			} );
			busy.style.display = 'none';
		}
		state.scatter_place_dirty = false;
		showScatterCount( state, await placeScatter( state.scatter, state.scatter_data ) );
	} catch ( error ) {
		console.error( error );
		busy.style.display = '';
		busy.textContent = 'Rocks: ' + error.message;
		setTimeout( () => { busy.style.display = 'none'; }, 5000 );
	}
	state.scatter_busy = false;
}

// While "Place with mouse" is on (state.placing), a click (not a drag) on the view moves the
// selected volume or placed object to the terrain point under the mouse. A banner over the view
// says what is being placed; Esc stops.
function attachVolumePlacing( state ) {
	const banner = document.createElement( 'div' );
	banner.id = 'placing-banner';
	document.body.appendChild( banner );
	let shown = '';
	const update = () => {
		const label = state.ui_scatter ? placingLabel( state ) : '';
		if ( label !== shown ) {
			shown = label;
			banner.textContent = 'Click the terrain to place the ' + label + '   (Esc to stop)';
			banner.style.display = label ? 'block' : 'none';
		}
		requestAnimationFrame( update );
	};
	requestAnimationFrame( update );
	window.addEventListener( 'keydown', ( event ) => {
		if ( event.key === 'Escape' && state.placing ) {
			stopPlacing( state );
		}
	} );
	let down = null;
	state.canvas.addEventListener( 'pointerdown', ( event ) => {
		down = [ event.clientX, event.clientY ];
	} );
	state.canvas.addEventListener( 'pointerup', async ( event ) => {
		if ( !down || !state.placing || !state.matrices ) {
			return;
		}
		const moved = Math.hypot( event.clientX - down[ 0 ], event.clientY - down[ 1 ] );
		down = null;
		if ( moved > 4 ) {
			return;
		}
		// ray through the mouse: a point on the near plane (z = 1 with reversed-Z), camera-relative
		const rect = state.canvas.getBoundingClientRect();
		const x = ( event.clientX - rect.left ) / rect.width * 2 - 1;
		const y = 1 - ( event.clientY - rect.top ) / rect.height * 2;
		const m = state.matrices.inv_view_proj;
		const clip = [ x, y, 1, 1 ];
		const p = [ 0, 0, 0, 0 ];
		for ( let row = 0; row < 4; row++ ) {
			for ( let col = 0; col < 4; col++ ) {
				p[ row ] += m[ col * 4 + row ] * clip[ col ];
			}
		}
		const length = Math.hypot( p[ 0 ] / p[ 3 ], p[ 1 ] / p[ 3 ], p[ 2 ] / p[ 3 ] );
		const ray_dir = [ p[ 0 ] / p[ 3 ] / length, p[ 1 ] / p[ 3 ] / length, p[ 2 ] / p[ 3 ] / length ];
		const hit = await pickTerrain( state.scatter, state.camera.position, state.matrices, ray_dir );
		if ( hit ) {
			placeAtPoint( state, hit );
		}
	} );
}

function setNoiseView( state, visible ) {
	settings.noise_view = visible;
	state.labels.style.display = visible ? '' : 'none';
}

function formatTime( hours ) {
	const h = Math.floor( hours ) % 24;
	const m = Math.floor( ( hours - Math.floor( hours ) ) * 60 );
	return String( h ).padStart( 2, '0' ) + ':' + String( m ).padStart( 2, '0' );
}

// Waits for the next animation frame, so the loading screen can redraw between stages.
function nextFrame() {
	return new Promise( ( resolve ) => requestAnimationFrame( () => resolve() ) );
}

// Camera widget (top right): the camera's position and rotation as one line of text,
// "cam=x,y,z,yaw,pitch" (metres, degrees), with Copy, and a box to paste such a line into to jump
// there. The same line works after the page address ( ...#cam=x,y,z,yaw,pitch ) to start there.
function buildCameraWidget( state ) {
	const box = document.createElement( 'div' );
	box.id = 'camera-widget';   // H hides it (ui.css)
	box.style.cssText = 'position: fixed; top: 8px; right: 8px; z-index: 20; display: flex; gap: 6px; align-items: center; padding: 4px 8px; border-radius: 4px; background: rgba( 10, 20, 30, 0.6 ); color: #cde; font: 11px monospace;';
	const text = document.createElement( 'span' );
	const copy = document.createElement( 'button' );
	copy.textContent = 'Copy';
	copy.addEventListener( 'click', () => {
		navigator.clipboard.writeText( cameraText( state.camera ) );
		copy.textContent = 'Copied';
		setTimeout( () => { copy.textContent = 'Copy'; }, 1000 );
	} );
	const paste = document.createElement( 'input' );
	paste.placeholder = 'paste cam=... and Enter';
	paste.style.cssText = 'width: 150px; font: 11px monospace;';
	paste.addEventListener( 'keydown', ( event ) => {
		event.stopPropagation();   // typing here does not move the camera
		if ( event.key === 'Enter' ) {
			applyCameraText( state.camera, paste.value );
			paste.value = '';
			paste.blur();
		}
	} );
	paste.addEventListener( 'keyup', ( event ) => event.stopPropagation() );
	box.append( text, copy, paste );
	document.body.appendChild( box );
	state.camera_widget = { box: box, text: text };
	text.textContent = cameraText( state.camera );
	// start where the page address says, if it has a cam= part
	if ( location.hash.includes( 'cam=' ) ) {
		applyCameraText( state.camera, location.hash );
	}
}

function cameraText( camera ) {
	const position = camera.position;
	const yaw = camera.yaw * 180 / Math.PI;
	const pitch = camera.pitch * 180 / Math.PI;
	return `cam=${ position[ 0 ].toFixed( 1 ) },${ position[ 1 ].toFixed( 1 ) },${ position[ 2 ].toFixed( 1 ) },${ yaw.toFixed( 1 ) },${ pitch.toFixed( 1 ) }`;
}

// Moves the camera to a "cam=x,y,z,yaw,pitch" line (anything before cam= is ignored).
function applyCameraText( camera, value ) {
	const start = value.indexOf( 'cam=' );
	if ( start < 0 ) {
		return;
	}
	const numbers = value.slice( start + 4 ).split( ',' ).map( ( part ) => parseFloat( part ) );
	if ( numbers.length < 5 || numbers.slice( 0, 5 ).some( ( number ) => !Number.isFinite( number ) ) ) {
		return;
	}
	setCameraView( camera, numbers.slice( 0, 3 ), numbers[ 3 ], numbers[ 4 ] );
}

// One frame of controls for a spray system (island/spray.js) whose settings are '<name>_<key>'
// in the ocean settings: the spray and the mist share it.
function addSprayFrame( parent, sea, name, title ) {
	const frame = addFrame( parent, title );
	const slider = ( label, key, min, max, step, format ) => {
		addSlider( frame, { label: label, min: min, max: max, step: step, value: sea[ `${ name }_${ key }` ], format: format, on_change: ( v ) => { sea[ `${ name }_${ key }` ] = v; } } );
	};
	addCheckbox( frame, { label: title, value: sea[ name ], on_change: ( v ) => { sea[ name ] = v; } } );
	slider( 'Max particles', 'count', 1, 256, 1, ( v ) => v + ' k' );
	slider( 'Emission', 'emission', 0, 5000, 10, ( v ) => v + ' k tries / s' );
	slider( 'Threshold', 'threshold', 0, 1, 0.01 );
	slider( 'Lifespan', 'life', 0.2, 12, 0.05, ( v ) => v.toFixed( 2 ) + ' s' );
	slider( 'Lifespan random', 'life_random', 0, 1, 0.01 );
	slider( 'Burst up', 'up', 0, 15, 0.1, ( v ) => v.toFixed( 1 ) + ' m/s' );
	slider( 'Follow the wave', 'follow', 0, 2, 0.01, ( v ) => v.toFixed( 2 ) + ' x' );
	slider( 'Stick to the water', 'stick', 0, 1, 0.01 );
	slider( 'Random speed', 'spread', 0, 8, 0.05, ( v ) => v.toFixed( 2 ) + ' m/s' );
	slider( 'Gravity (- rises)', 'gravity', -3, 15, 0.1, ( v ) => v.toFixed( 1 ) + ' m/s2' );
	slider( 'Air drag', 'drag', 0, 6, 0.05 );
	slider( 'Wind push', 'wind', 0, 10, 0.1, ( v ) => v.toFixed( 1 ) + ' m/s' );
	slider( 'Size min', 'size_min', 0.05, 12, 0.05, ( v ) => v.toFixed( 2 ) + ' m' );
	slider( 'Size max', 'size_max', 0.05, 16, 0.05, ( v ) => v.toFixed( 2 ) + ' m' );
	slider( 'Growth over life', 'growth', 0, 6, 0.05, ( v ) => v.toFixed( 2 ) + ' x' );
	slider( 'Spin', 'spin', 0, 6, 0.05, ( v ) => v.toFixed( 2 ) + ' rad/s' );
	slider( 'Opacity', 'opacity', 0, 1, 0.01 );
	slider( 'Softness', 'softness', 0.02, 2, 0.01, ( v ) => v.toFixed( 2 ) + ' m' );
	slider( 'Edge sharpness', 'sharpness', 0, 1, 0.01 );
	slider( 'Sphere shading', 'shading', 0, 1, 0.01 );
	slider( 'Wrap lighting', 'wrap', 0, 1, 0.01 );
	slider( 'Backlight glow', 'backlight', 0, 4, 0.05 );
}
