// ---------------------------------------------------------------------------
// Scatter in the island: generators place objects (rocks and plants) over the terrain,
// influence volumes change the generators locally. See shared/generators/scatter_generators.js
// for the data and scatter/scatter.wgsl for the GPU work.
//
// Three levels of work, each redone only when needed:
//	buildScatterAssets   the rock and plant meshes (every pool file x its variants, 6 LODs each) and
//	                     their materials. Slow-ish; when the pool or a rock / plant file changes.
//	placeScatter         every generator's placement pass, in list order. Fast; on any
//	                     control or volume change, and after the terrain is rebuilt.
//	encodeScatterCull    every frame: which instances to draw, at which LOD.
// Drawing is one indirect draw per bucket (one mesh at one LOD); see shaders/rock/rock_world.wgsl
// and, for plants, shaders/plant/plant.wgsl (plants sway, so they draw with their own shader; above
// the water they take the object shadows, but for now they cast none). The cards of trees show
// sprays, whose pictures are taken when the meshes are built (shared/generators/plant_spray.js).
//
// Usage:
//	const scatter = await createScatter( device, renderer, terrain );
//	const data = await loadGenerators();
//	data.placed = ( await loadPlacedObjects() ).objects;               // placed objects ride along
//	await buildScatterAssets( scatter, data, on_progress );
//	await placeScatter( scatter, data );
//	setPlantMotion( scatter, current, surge, surge_period, wind_speed, wind_direction );   // each frame
//	encodeScatterCull( encoder, scatter, camera_position, matrices );   // each frame
//	drawShadowCasters( encoder, scatter );                              // each frame, after the cull
//	drawScatter( pass, scatter );   drawVolumeOutlines( pass, scatter, data, selected_volume );
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { createMaterialArray, buildMaterialIntoArray, syncMaterialArray } from '../shared/generators/material_array.js';
import { upgradeRock, rockVariant } from '../shared/generators/rock_layers.js';
import { createRockMeshBuilder, createRockMeshSet, destroyRockMeshSet, buildRockMeshes, readRockMeshCounts, rockGridSize, ROCK_LOD_COUNT } from '../shared/generators/rock_mesh.js';
import { MAX_GENERATORS, MAX_POOL, MAX_VOLUMES, VOLUME_FLOATS, MAX_PLACED, PLACED_FLOATS, packGeneratorParams, packVolumes, packPlacedObjects, upgradeGenerators, upgradePlacedObjects, maxParamValue, poolKey } from '../shared/generators/scatter_generators.js';
import { upgradePlant, plantVariant, buildPlantMesh, plantMaterialFiles, plantSprayFile, hasImpostor, PLANT_LOD_COUNT, PLANT_VERTEX_FLOATS } from '../shared/generators/plant.js';
import { packPlantDraw, createPlantMaterial, plantTextureFiles, MAX_PLANT_TEXTURES, PLANT_TEXTURE_SIZE, PLANT_DRAW_BYTES } from '../shared/generators/plant_material.js';
import { measureSpray, bakeSpray, createBlankSpray, destroySpray } from '../shared/generators/plant_spray.js';
import { createImpostorBaker, bakeImpostor, destroyImpostor, IMPOSTOR_VERTICES, IMPOSTOR_BAKE_LOD } from '../shared/generators/plant_impostor.js';
import { loadLibraryFile } from '../editors/framework/file_io.js';
import { TERRAIN_SIZE } from './terrain.js';
import { SHADOW_CASCADES, SHADOW_FORMAT } from './shadows.js';
import { createSkyVoxels, buildSkyVoxels, gatherLeafPoints, plantTriangleShare, rockTriangleShare } from './sky_voxels.js';

const MAX_INSTANCES = 262144;
const MAX_MESHES = 80;                                // rock / plant file x variant combinations
const MAX_BUCKETS = MAX_MESHES * ROCK_LOD_COUNT;
const BUCKET_CAPACITY = 16384;                        // instances one bucket can draw per frame
const SHADOW_CAPACITY = 8192;                         // per bucket per shadow cascade, must match scatter.wgsl
const SHADOW_LOD_OFFSET = 2;                          // must match scatter.wgsl: casters use LOD + 2 (so 2 - 5)
const LEAF_POINTS_LOD = 1;                            // the mesh a plant's leaves are counted on, for the sky voxels
const ROCK_POINTS_LOD = 3;                            // the same for a rock's surface
const IMPOSTOR_LOD = PLANT_LOD_COUNT - 1;             // trees: the last LOD is their impostor
const INSTANCE_BYTES = 64;
const OCC_RES = 1024;                                 // must match scatter.wgsl
const MAX_CELLS = 3072;                               // placement grid cells per side (cells of 0.65 m or more)
const MAX_STRIDE = 8;                                 // placement rounds per side (64 rounds at most)
const SIZE_GAP = 0.7;                                 // must match scatter.wgsl
const PLACED_BIT = 0x80000000;                        // occupancy bit of placed objects, must match scatter.wgsl
const PLACED_SLOT = MAX_GENERATORS;                   // the extra generator uniform / bind group the placed objects use
const GEN_INFO_BYTES = 432;                           // GenInfo in scatter.wgsl
const DRAW_INFO_BYTES = 112;                          // DrawInfo in scatter.wgsl
const ROCK_DRAW_BYTES = 32;                           // RockDraw in rock_world.wgsl
const MATERIAL_SIZE = 512;                            // rock materials (smaller than the terrain's to save memory)
const MAX_ROCK_MATERIALS = 7;
const PLANT_MOTION_BYTES = 48;                        // PlantMotion in plant.wgsl
if ( PLANT_LOD_COUNT !== ROCK_LOD_COUNT ) {
	throw new Error( 'Plants and rocks must have the same number of LODs (they share the scatter buckets)' );
}

// Binding types of scatter.wgsl, in binding order.
const BINDINGS = [
	'uniform',                // 0 gen
	'uniform',                // 1 terrain info
	'unfilterable_texture',   // 2 height map (r32float)
	'texture',                // 3 mask a
	'texture',                // 4 mask b
	'read_only_storage',      // 5 volumes
	'storage',                // 6 instances
	'storage',                // 7 counters
	'storage',                // 8 occupancy
	'uniform',                // 9 draw info
	'storage',                // 10 draw args
	'storage',                // 11 visible
	'read_only_storage',      // 12 mesh counts
	'storage',                // 13 pick
	'storage',                // 14 cell instance (per placement cell)
	'uniform',                // 15 shadow info
	'storage',                // 16 shadow draw args
	'storage',                // 17 shadow visible
	'read_only_storage',      // 18 placed objects
	'read_only_storage',      // 19 mesh reach (culling size per mesh, 0 = use the instance's radius)
	'texture',                // 20 terrain AO (y = the reef mask)
];
// Two layouts, so neither has more than 8 storage buffers (see 'pipeline_layout' in resources.js).
const PLACE_ENTRIES = [ 'cs_clear', 'cs_place_fixed', 'cs_clear_cells', 'cs_advance', 'cs_place', 'cs_pick' ];
const PLACE_STORAGE = [ 5, 6, 7, 8, 13, 14, 18, 19 ];
const CULL_ENTRIES = [ 'cs_reset', 'cs_cull', 'cs_clamp' ];
const CULL_STORAGE = [ 6, 7, 10, 11, 12, 16, 17, 19 ];

export async function createScatter( device, renderer, terrain, shadows, hdr_format, depth_format ) {
	const scatter = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		shadows: shadows,
		pipelines: {},
		meshes: [],            // { key, source_json, plant, set, draw_buffer, groups: [ per LOD bind group ] }
		pool_meshes: {},       // pool key (poolKey) -> { first, variants, radius, bottom }
		material_layers: [],   // material file in each array layer
		bucket_count: 0,
		instance_count: 0,
		outline_count: 0,
	};
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
	const module = await createResource( device, 'shader', { label: 'scatter.wgsl', code: await loadShaderSource( 'scatter/scatter.wgsl' ) } );
	const place_layout = await createResource( device, 'pipeline_layout', { label: 'scatter placement', bindings: BINDINGS, storage: PLACE_STORAGE } );
	const cull_layout = await createResource( device, 'pipeline_layout', { label: 'scatter cull', bindings: BINDINGS, storage: CULL_STORAGE } );
	for ( const entry of PLACE_ENTRIES ) {
		scatter.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: module, entry: entry, layout: place_layout } );
	}
	for ( const entry of CULL_ENTRIES ) {
		scatter.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: module, entry: entry, layout: cull_layout } );
	}
	const rock_module = await createResource( device, 'shader', { label: 'rock_world.wgsl', code: await loadShaderSource( 'rock/rock_world.wgsl' ) } );
	scatter.rock_pipeline = await createResource( device, 'render_pipeline', {
		label: 'placed rocks',
		module: rock_module,
		vertex_entry: 'vs_world',
		fragment_entry: 'fs_world',
		target_format: hdr_format,
		depth_format: depth_format,
		depth_compare: 'greater',
		depth_write: true,
	} );
	const shadow_module = await createResource( device, 'shader', { label: 'rock_shadow.wgsl', code: await loadShaderSource( 'rock/rock_shadow.wgsl' ) } );
	scatter.shadow_pipeline = await createResource( device, 'render_pipeline', {
		label: 'rock shadow casters',
		module: shadow_module,
		vertex_entry: 'vs_shadow',
		fragment_entry: null,
		depth_format: SHADOW_FORMAT,
		depth_compare: 'less',
		depth_write: true,
		depth_bias_slope: 2,
	} );
	const plant_module = await createResource( device, 'shader', { label: 'plant.wgsl', code: await loadShaderSource( 'plant/plant.wgsl' ) } );
	scatter.plant_pipeline = await createResource( device, 'render_pipeline', {
		label: 'placed plants',
		module: plant_module,
		vertex_entry: 'vs_main',
		fragment_entry: 'fs_main',
		target_format: hdr_format,
		depth_format: depth_format,
		depth_compare: 'greater',
		depth_write: true,
	} );
	// trees cast shadows (the other plants do not), and far away they are impostors
	scatter.plant_shadow_pipeline = await createResource( device, 'render_pipeline', {
		label: 'tree shadow casters',
		module: plant_module,
		vertex_entry: 'vs_shadow',
		fragment_entry: 'fs_shadow',
		target_formats: [],
		depth_format: SHADOW_FORMAT,
		depth_compare: 'less',
		depth_write: true,
		depth_bias_slope: 2,
	} );
	const impostor_module = await createResource( device, 'shader', { label: 'impostor.wgsl', code: await loadShaderSource( 'plant/impostor.wgsl' ) } );
	scatter.impostor_pipeline = await createResource( device, 'render_pipeline', {
		label: 'tree impostors',
		module: impostor_module,
		target_format: hdr_format,
		depth_format: depth_format,
		depth_compare: 'greater',
		depth_write: true,
	} );
	scatter.impostor_shadow_pipeline = await createResource( device, 'render_pipeline', {
		label: 'tree impostor shadow casters',
		module: impostor_module,
		vertex_entry: 'vs_shadow',
		fragment_entry: 'fs_shadow',
		target_formats: [],
		depth_format: SHADOW_FORMAT,
		depth_compare: 'less',
		depth_write: true,
		depth_bias_slope: 2,
	} );
	scatter.impostor_baker = await createImpostorBaker( device );
	scatter.spray_sampler = await createResource( device, 'sampler', { label: 'spray sampler', filter: 'linear', address: 'clamp-to-edge', anisotropy: 8 } );
	scatter.blank_spray = await createBlankSpray( device );   // for plants without cards
	scatter.sprays = {};                                      // spray file -> { source_json, measured, pictures }
	scatter.plant_motion_buffer = await createResource( device, 'buffer', { label: 'plant motion', size: PLANT_MOTION_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	scatter.mesh_reach_buffer = await createResource( device, 'buffer', { label: 'scatter mesh reach', size: MAX_MESHES * 8, usage: storage } );
	const outline_module = await createResource( device, 'shader', { label: 'volume_outline.wgsl', code: await loadShaderSource( 'scatter/volume_outline.wgsl' ) } );
	scatter.outline_pipeline = await createResource( device, 'render_pipeline', {
		label: 'volume outlines',
		module: outline_module,
		vertex_entry: 'vs_outline',
		fragment_entry: 'fs_outline',
		target_format: hdr_format,
		depth_format: depth_format,
		depth_compare: 'greater',
		depth_write: false,
		topology: 'line-list',
		blend: 'alpha',
	} );

	// buffers (all fixed size, so the bind groups are made once)
	// one uniform per generator, plus one for the placed objects (PLACED_SLOT)
	scatter.gen_buffers = [];
	for ( let i = 0; i <= MAX_GENERATORS; i++ ) {
		scatter.gen_buffers.push( await createResource( device, 'buffer', { label: 'generator ' + i, size: GEN_INFO_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } ) );
	}
	scatter.placed_buffer = await createResource( device, 'buffer', { label: 'placed objects', size: MAX_PLACED * PLACED_FLOATS * 4, usage: storage } );
	scatter.volume_buffer = await createResource( device, 'buffer', { label: 'volumes', size: MAX_VOLUMES * VOLUME_FLOATS * 4, usage: storage } );
	scatter.instance_buffer = await createResource( device, 'buffer', { label: 'scatter instances', size: MAX_INSTANCES * INSTANCE_BYTES, usage: storage } );
	scatter.counter_buffer = await createResource( device, 'buffer', { label: 'scatter counters', size: 16, usage: storage } );
	scatter.counter_readback = await createResource( device, 'buffer', { label: 'scatter counters readback', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST } );
	scatter.occupancy_buffer = await createResource( device, 'buffer', { label: 'scatter occupancy', size: OCC_RES * OCC_RES * 4, usage: storage } );
	scatter.draw_info_buffer = await createResource( device, 'buffer', { label: 'scatter draw info', size: DRAW_INFO_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	scatter.args_buffer = await createResource( device, 'buffer', { label: 'scatter draw args', size: MAX_BUCKETS * 16, usage: storage | GPUBufferUsage.INDIRECT } );
	scatter.visible_buffer = await createResource( device, 'buffer', { label: 'scatter visible', size: MAX_BUCKETS * BUCKET_CAPACITY * 4, usage: storage } );
	scatter.mesh_count_buffer = await createResource( device, 'buffer', { label: 'scatter mesh index counts', size: MAX_BUCKETS * 4, usage: storage } );
	scatter.pick_buffer = await createResource( device, 'buffer', { label: 'scatter pick', size: 16, usage: storage } );
	scatter.shadow_args_buffer = await createResource( device, 'buffer', { label: 'scatter shadow args', size: MAX_BUCKETS * SHADOW_CASCADES * 16, usage: storage | GPUBufferUsage.INDIRECT } );
	scatter.shadow_visible_buffer = await createResource( device, 'buffer', { label: 'scatter shadow visible', size: MAX_BUCKETS * SHADOW_CASCADES * SHADOW_CAPACITY * 4, usage: storage } );
	scatter.cell_buffer = await createResource( device, 'buffer', { label: 'scatter placement cells', size: MAX_CELLS * MAX_CELLS * 4, usage: storage } );
	scatter.pick_readback = await createResource( device, 'buffer', { label: 'scatter pick readback', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST } );
	scatter.outline_buffer = await createResource( device, 'buffer', { label: 'volume outlines', size: MAX_VOLUMES * 48, usage: storage } );
	scatter.outline_group = await createResource( device, 'bind_group', {
		label: 'volume outlines',
		pipeline: scatter.outline_pipeline,
		bindings: { 0: renderer.frame_buffer, 1: scatter.outline_buffer },
	} );
	// the compute bind groups are made by the first placeScatter: the terrain has no textures yet
	scatter.compute_groups = null;   // placement: one per generator
	scatter.cull_group = null;
	scatter.terrain_textures = null;

	scatter.sky_voxels = await createSkyVoxels( device, renderer, terrain, scatter.instance_buffer, hdr_format );
	scatter.builder = await createRockMeshBuilder( device );
	scatter.materials = await createMaterialArray( device, { label: 'rock', layers: MAX_ROCK_MATERIALS, size: MATERIAL_SIZE } );
	// the textures of corals and sponges (plant materials that name a Material Editor material)
	scatter.plant_textures = await createMaterialArray( device, { label: 'plant', layers: MAX_PLANT_TEXTURES, size: PLANT_TEXTURE_SIZE, evaluator: scatter.materials.evaluator } );
	return scatter;
}

// The compute bind groups: one per generator uniform buffer for the placement, and one for the cull.
// Made by the first placement, and again when the terrain textures change (the terrain recreates
// them when its resolution changes).
async function makeComputeGroups( scatter ) {
	const terrain = scatter.terrain;
	const bindings = {
		0: scatter.gen_buffers[ 0 ],
		1: terrain.info_buffer,
		2: terrain.height_texture,
		3: terrain.mask_a,
		4: terrain.mask_b,
		5: scatter.volume_buffer,
		6: scatter.instance_buffer,
		7: scatter.counter_buffer,
		8: scatter.occupancy_buffer,
		9: scatter.draw_info_buffer,
		10: scatter.args_buffer,
		11: scatter.visible_buffer,
		12: scatter.mesh_count_buffer,
		13: scatter.pick_buffer,
		14: scatter.cell_buffer,
		15: scatter.shadows.info_buffer,
		16: scatter.shadow_args_buffer,
		17: scatter.shadow_visible_buffer,
		18: scatter.placed_buffer,
		19: scatter.mesh_reach_buffer,
		20: terrain.ao_texture,
	};
	scatter.compute_groups = [];
	for ( let i = 0; i <= MAX_GENERATORS; i++ ) {
		scatter.compute_groups.push( await createResource( scatter.device, 'bind_group', {
			label: 'scatter generator ' + i,
			pipeline: scatter.pipelines.cs_place,
			bindings: { ...bindings, 0: scatter.gen_buffers[ i ] },
			storage: PLACE_STORAGE,
		} ) );
	}
	scatter.cull_group = await createResource( scatter.device, 'bind_group', {
		label: 'scatter cull',
		pipeline: scatter.pipelines.cs_cull,
		bindings: bindings,
		storage: CULL_STORAGE,
	} );
	scatter.terrain_textures = scatter.terrain.height_texture;
}

// The draw bind groups of every bucket (they hold the mesh buffers, the visible list slice,
// the materials and the terrain height texture). Made after building, and again when the
// terrain textures change.
async function makeDrawGroups( scatter ) {
	const device = scatter.device;
	const meshes = scatter.meshes;
	for ( let m = 0; m < meshes.length; m++ ) {
		const mesh = meshes[ m ];
		mesh.groups = [];
		mesh.shadow_groups = null;
		if ( mesh.plant ) {
			// what a plant's meshes and a tree's impostor read, by LOD
			const own = [];
			const own_shadow = [];
			for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
				if ( mesh.impostor && lod === IMPOSTOR_LOD ) {
					const pictures = { 3: mesh.impostor.info_buffer, 14: mesh.impostor.colour, 15: mesh.impostor.normal, 16: mesh.impostor.detail, 21: scatter.spray_sampler };
					own.push( pictures );
					own_shadow.push( pictures );
				} else {
					own.push( {
						3: mesh.set[ lod ].vertices,
						4: mesh.set[ lod ].indices,
						14: mesh.pictures.colour_view,
						15: mesh.pictures.detail_view,
						16: scatter.spray_sampler,
						21: mesh.pivot_buffer,
						27: scatter.plant_textures.views.albedo,
						28: scatter.plant_textures.views.normal,
						29: scatter.plant_textures.views.orm,
						30: scatter.plant_textures.views.height,
						31: scatter.plant_textures.sampler,
					} );
					own_shadow.push( { 3: mesh.set[ lod ].vertices, 4: mesh.set[ lod ].indices, 14: mesh.pictures.colour_view, 16: scatter.spray_sampler, 21: mesh.pivot_buffer } );
				}
			}
			for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
				const bucket = m * ROCK_LOD_COUNT + lod;
				mesh.groups.push( await createResource( device, 'bind_group', {
					label: 'plant draw ' + mesh.key + ' lod ' + lod,
					pipeline: mesh.impostor && lod === IMPOSTOR_LOD ? scatter.impostor_pipeline : scatter.plant_pipeline,
					bindings: Object.assign( {
						0: scatter.renderer.frame_buffer,
						1: mesh.draw_buffer,
						2: scatter.plant_motion_buffer,
						5: scatter.instance_buffer,
						6: { buffer: scatter.visible_buffer, offset: bucket * BUCKET_CAPACITY * 4, size: BUCKET_CAPACITY * 4 },
						7: scatter.renderer.irradiance_buffer,
						8: scatter.renderer.transmittance_lut,
						9: scatter.renderer.lut_sampler,
						10: scatter.renderer.cloud_shadow_map,
						11: scatter.renderer.caustics_buffer,
						12: scatter.renderer.caustics_map,
						13: scatter.renderer.caustics_sampler,
						17: scatter.shadows.info_buffer,
						18: scatter.shadows.array_view,
						19: scatter.shadows.sampler,
						24: scatter.renderer.sky_voxel_buffer,
						25: scatter.renderer.sky_voxel_map,
						26: scatter.renderer.sky_ground_map,
					}, own[ lod ] ),
				} ) );
			}
			if ( !mesh.impostor ) {
				continue;
			}
			// trees cast shadows
			mesh.shadow_groups = [];
			for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
				const per_lod = [];
				for ( let lod = SHADOW_LOD_OFFSET; lod < ROCK_LOD_COUNT; lod++ ) {
					const shadow_bucket = k * scatter.bucket_count + m * ROCK_LOD_COUNT + lod;
					per_lod.push( await createResource( device, 'bind_group', {
						label: 'tree shadow ' + mesh.key + ' lod ' + lod + ' cascade ' + k,
						pipeline: lod === IMPOSTOR_LOD ? scatter.impostor_shadow_pipeline : scatter.plant_shadow_pipeline,
						bindings: Object.assign( {
							0: scatter.renderer.frame_buffer,
							1: mesh.draw_buffer,
							2: scatter.plant_motion_buffer,
							5: scatter.instance_buffer,
							6: { buffer: scatter.shadow_visible_buffer, offset: shadow_bucket * SHADOW_CAPACITY * 4, size: SHADOW_CAPACITY * 4 },
							17: scatter.shadows.info_buffer,
							20: scatter.shadows.cascade_buffers[ k ],
						}, own_shadow[ lod ] ),
					} ) );
				}
				mesh.shadow_groups.push( per_lod );
			}
			continue;
		}
		for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
			const bucket = m * ROCK_LOD_COUNT + lod;
			mesh.groups.push( await createResource( device, 'bind_group', {
				label: 'rock draw ' + mesh.key + ' lod ' + lod,
				pipeline: scatter.rock_pipeline,
				bindings: {
					0: scatter.renderer.frame_buffer,
					1: scatter.terrain.info_buffer,
					2: scatter.terrain.height_texture,
					3: mesh.draw_buffer,
					4: mesh.set[ lod ].vertices,
					5: mesh.set[ lod ].indices,
					6: scatter.instance_buffer,
					7: { buffer: scatter.visible_buffer, offset: bucket * BUCKET_CAPACITY * 4, size: BUCKET_CAPACITY * 4 },
					8: scatter.materials.views.albedo,
					9: scatter.materials.views.normal,
					10: scatter.materials.views.orm,
					11: scatter.materials.views.height,
					12: scatter.materials.sampler,
					13: scatter.renderer.transmittance_lut,
					14: scatter.renderer.multiscatter_lut,
					15: scatter.renderer.lut_sampler,
					16: scatter.renderer.irradiance_buffer,
					17: scatter.shadows.info_buffer,
					18: scatter.shadows.array_view,
					19: scatter.shadows.sampler,
					20: scatter.renderer.cloud_shadow_map,
					21: scatter.renderer.caustics_buffer,
					22: scatter.renderer.caustics_map,
					23: scatter.renderer.caustics_sampler,
					24: scatter.renderer.sky_voxel_buffer,
					25: scatter.renderer.sky_voxel_map,
					26: scatter.renderer.sky_ground_map,
				},
			} ) );
		}
		// shadow casters: the coarser LODs only, one bind group per cascade
		mesh.shadow_groups = [];
		for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
			const per_lod = [];
			for ( let lod = SHADOW_LOD_OFFSET; lod < ROCK_LOD_COUNT; lod++ ) {
				const shadow_bucket = k * scatter.bucket_count + m * ROCK_LOD_COUNT + lod;
				per_lod.push( await createResource( device, 'bind_group', {
					label: 'rock shadow ' + mesh.key + ' lod ' + lod + ' cascade ' + k,
					pipeline: scatter.shadow_pipeline,
					bindings: {
						0: scatter.shadows.info_buffer,
						1: scatter.shadows.cascade_buffers[ k ],
						2: mesh.set[ lod ].vertices,
						3: mesh.set[ lod ].indices,
						4: scatter.instance_buffer,
						5: { buffer: scatter.shadow_visible_buffer, offset: shadow_bucket * SHADOW_CAPACITY * 4, size: SHADOW_CAPACITY * 4 },
						6: scatter.renderer.frame_buffer,
					},
				} ) );
			}
			mesh.shadow_groups.push( per_lod );
		}
	}
}

export async function loadGenerators() {
	return upgradeGenerators( await loadLibraryFile( 'terrain', 'generators.json' ) );
}

// The placed objects file (assets/terrain/placed_objects.json); empty if there is none yet.
export async function loadPlacedObjects() {
	try {
		return upgradePlacedObjects( await loadLibraryFile( 'terrain', 'placed_objects.json' ) );
	} catch ( error ) {
		return upgradePlacedObjects( {} );
	}
}

// Builds the rock and plant meshes and the rock materials every enabled generator's pool needs.
// Meshes and materials that are already built (same rock / plant file content, same material file)
// are kept. on_progress( fraction, text ) after each mesh and material.
export async function buildScatterAssets( scatter, data, on_progress ) {
	const device = scatter.device;

	// 1. which rock and plant files, and how many variants of each (the most any generator asks for)
	const variants = {};
	const sources = {};   // pool key -> { type, file }
	for ( const generator of data.generators ) {
		if ( !generator.enabled ) {
			continue;
		}
		for ( const entry of generator.pool.slice( 0, MAX_POOL ) ) {
			const key = poolKey( generator, entry.file );
			variants[ key ] = Math.max( variants[ key ] || 0, Math.max( 1, generator.variants ) );
			sources[ key ] = { type: generator.type, file: entry.file };
		}
	}
	// placed objects use one version of their rock
	for ( const object of data.placed || [] ) {
		if ( object.enabled ) {
			variants[ object.file ] = Math.max( variants[ object.file ] || 0, 1 );
			sources[ object.file ] = { type: 'rock', file: object.file };
		}
	}
	const rocks = {};
	const plants = {};
	const plant_materials = {};   // plant material file -> material
	const sprays = {};            // spray file -> its plant, for the plants with cards
	const loadPlantMaterials = async ( plant ) => {
		for ( const file of plantMaterialFiles( plant ) ) {
			if ( !plant_materials[ file ] ) {
				try {
					plant_materials[ file ] = await loadLibraryFile( 'plant_materials', file );
				} catch ( error ) {
					console.warn( `Plant material ${ file } not found: using a default one` );
					plant_materials[ file ] = createPlantMaterial( 'missing' );
				}
			}
		}
	};
	for ( const [ key, source ] of Object.entries( sources ) ) {
		if ( source.type === 'plant' ) {
			const plant = upgradePlant( await loadLibraryFile( 'plants', source.file ) );
			plants[ key ] = plant;
			await loadPlantMaterials( plant );
			const spray_file = plantSprayFile( plant );
			if ( spray_file && !sprays[ spray_file ] ) {
				sprays[ spray_file ] = upgradePlant( await loadLibraryFile( 'plants', spray_file ) );
				await loadPlantMaterials( sprays[ spray_file ] );
			}
		} else {
			rocks[ key ] = upgradeRock( await loadLibraryFile( 'rocks', source.file ) );
		}
	}

	// 2. rock materials: every main and top material, one array layer each
	const material_files = [];
	for ( const rock of Object.values( rocks ) ) {
		for ( const file of [ rock.main_material, rock.top_material ] ) {
			if ( file && !material_files.includes( file ) ) {
				material_files.push( file );
			}
		}
	}
	if ( material_files.length > MAX_ROCK_MATERIALS ) {
		console.warn( `Rocks use ${ material_files.length } materials; only the first ${ MAX_ROCK_MATERIALS } are built` );
	}
	const wanted_materials = material_files.slice( 0, MAX_ROCK_MATERIALS );
	const meshes_wanted = [];
	for ( const [ key, count ] of Object.entries( variants ) ) {
		for ( let v = 0; v < count; v++ ) {
			meshes_wanted.push( { key: key, type: sources[ key ].type, variant: v } );
		}
	}
	if ( meshes_wanted.length > MAX_MESHES ) {
		throw new Error( `Generators need ${ meshes_wanted.length } meshes (rock and plant files x variants); the limit is ${ MAX_MESHES }` );
	}
	const steps = wanted_materials.length + meshes_wanted.length;
	let done = 0;
	for ( let i = 0; i < wanted_materials.length; i++ ) {
		if ( scatter.material_layers[ i ] !== wanted_materials[ i ] ) {
			if ( on_progress ) {
				on_progress( done / steps, 'Building rock material ' + wanted_materials[ i ] );
			}
			await buildMaterialIntoArray( scatter.materials, i, wanted_materials[ i ] );
			scatter.material_layers[ i ] = wanted_materials[ i ];
		}
		done++;
	}

	// the plants' textures; a plant is built again when its texture moved to another layer or changed size
	await syncMaterialArray( scatter.plant_textures, plantTextureFiles( plant_materials ) );
	const texture_layers = [ scatter.plant_textures.material_files, scatter.plant_textures.tile_sizes ];

	// the pictures of the sprays: keep the ones that are unchanged, take the rest. The old ones are
	// only thrown away at the end, when nothing draws with them any more
	const old_sprays = scatter.sprays;
	scatter.sprays = {};
	for ( const [ file, plant ] of Object.entries( sprays ) ) {
		const source_json = JSON.stringify( { plant: plant, materials: plantMaterialFiles( plant ).map( ( item ) => plant_materials[ item ] ) } );
		let spray = old_sprays[ file ];
		if ( !spray || spray.source_json !== source_json ) {
			const measured = measureSpray( plant );
			spray = { source_json: source_json, measured: measured, pictures: await bakeSpray( device, measured, plant_materials ) };
		}
		scatter.sprays[ file ] = spray;
	}

	// 3. meshes: keep the ones whose rock or plant is unchanged, build the rest
	const old_meshes = scatter.meshes;
	const meshes = [];
	const sizes = new Float32Array( MAX_MESHES * 2 );   // per mesh: reach (0 for rocks), size class (1 bush, 2 tree, 0 others)
	scatter.pool_meshes = {};
	for ( const want of meshes_wanted ) {
		const mesh_key = want.key + '#' + want.variant;
		let mesh = null;
		if ( want.type === 'plant' ) {
			// a plant: the mesh and its materials (a material edit rebuilds it too)
			const plant = plantVariant( plants[ want.key ], want.variant );
			const spray = scatter.sprays[ plantSprayFile( plant ) ] || null;
			const source_json = JSON.stringify( { plant: plant, materials: plant.levels.map( ( level ) => plant_materials[ level.material ] ), textures: texture_layers, spray: spray ? spray.source_json : '' } );
			mesh = old_meshes.find( ( item ) => item.key === mesh_key && item.source_json === source_json );
			if ( !mesh ) {
				if ( on_progress ) {
					on_progress( done / steps, `Building plant ${ sources[ want.key ].file } (variant ${ want.variant + 1 })` );
				}
				mesh = await createPlantMeshSet( scatter, plant, plant_materials, spray, mesh_key );
				mesh.pictures = spray ? spray.pictures : scatter.blank_spray;
				mesh.source_json = source_json;
			}
			sizes[ meshes.length * 2 ] = mesh.reach;
			sizes[ meshes.length * 2 + 1 ] = mesh.impostor ? ( plants[ want.key ].form === 'bush' ? 1 : 2 ) : 0;
		} else {
			const rock = rockVariant( rocks[ want.key ], want.variant );
			const source_json = JSON.stringify( rock );
			mesh = old_meshes.find( ( item ) => item.key === mesh_key && item.source_json === source_json );
			if ( !mesh ) {
				if ( on_progress ) {
					on_progress( done / steps, `Building rock ${ sources[ want.key ].file } (variant ${ want.variant + 1 })` );
				}
				mesh = { key: mesh_key, source_json: source_json, plant: false };
				mesh.set = await createRockMeshSet( scatter.builder, rockGridSize( rock ), mesh_key );
				await buildRockMeshes( scatter.builder, rock, mesh.set );
				const surface = mesh.set[ ROCK_POINTS_LOD ].built;
				mesh.leaf_points = surface ? gatherLeafPoints( surface.vertex_data, 8, surface.indices, rockTriangleShare ) : [];
				// its real size: where the bottom is (to stand it on the ground) and how far it reaches
				mesh.bounds = ( await readRockMeshCounts( scatter.builder, [ mesh.set[ 0 ] ] ) )[ 0 ];
				mesh.draw_buffer = await createResource( device, 'buffer', { label: 'rock draw ' + mesh_key, size: ROCK_DRAW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
			}
			// material layers can move when the set of materials changes, so always rewrite these
			const draw = new ArrayBuffer( ROCK_DRAW_BYTES );
			const as_int = new Int32Array( draw );
			const as_float = new Float32Array( draw );
			const main_layer = Math.max( 0, wanted_materials.indexOf( rock.main_material ) );
			const top_layer = rock.top_material ? wanted_materials.indexOf( rock.top_material ) : -1;
			as_int[ 0 ] = main_layer;
			as_int[ 1 ] = top_layer;
			as_float[ 2 ] = rock.top_amount;
			as_float[ 3 ] = rock.top_sharpness;
			as_float[ 4 ] = rock.top_noise;
			as_float[ 5 ] = scatter.materials.tile_sizes[ main_layer ];
			as_float[ 6 ] = top_layer >= 0 ? scatter.materials.tile_sizes[ top_layer ] : 1;
			device.queue.writeBuffer( mesh.draw_buffer, 0, draw );
		}
		// per pool key: its first mesh, and bounds covering every variant (the highest bottom, so
		// no variant floats; the largest radius, so spacing and culling never clip one)
		const entry = scatter.pool_meshes[ want.key ];
		if ( !entry ) {
			scatter.pool_meshes[ want.key ] = { first: meshes.length, variants: variants[ want.key ], radius: mesh.bounds.radius, bottom: mesh.bounds.bottom };
		} else {
			entry.radius = Math.max( entry.radius, mesh.bounds.radius );
			entry.bottom = Math.max( entry.bottom, mesh.bounds.bottom );
		}
		meshes.push( mesh );
		done++;
	}
	for ( const mesh of old_meshes ) {
		if ( !meshes.includes( mesh ) ) {
			destroyMesh( mesh );
		}
	}
	scatter.meshes = meshes;
	scatter.bucket_count = meshes.length * ROCK_LOD_COUNT;
	device.queue.writeBuffer( scatter.mesh_reach_buffer, 0, sizes );

	// 4. index count of every bucket (for the per-frame reset), then the draw bind groups
	const encoder = device.createCommandEncoder( { label: 'scatter mesh counts' } );
	meshes.forEach( ( mesh, m ) => {
		for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
			encoder.copyBufferToBuffer( mesh.set[ lod ].counters, 0, scatter.mesh_count_buffer, ( m * ROCK_LOD_COUNT + lod ) * 4, 4 );
		}
	} );
	device.queue.submit( [ encoder.finish() ] );
	await makeDrawGroups( scatter );
	await device.queue.onSubmittedWorkDone();
	for ( const [ file, spray ] of Object.entries( old_sprays ) ) {
		if ( scatter.sprays[ file ] !== spray ) {
			destroySpray( spray.pictures );
		}
	}
	if ( on_progress ) {
		on_progress( 1, 'Rocks and plants built' );
	}
}

// A plant's meshes, one per LOD, in buffers shaped like a rock mesh set (vertices, indices, and
// counters holding the index count), plus its draw uniform (materials and sway).
// bounds.radius is its footprint (spacing between plants), reach its size for culling and LODs.
// A tree's last LOD is its impostor: pictures taken of one of its other LODs.
async function createPlantMeshSet( scatter, plant, plant_materials, spray, key ) {
	const device = scatter.device;
	const tree = hasImpostor( plant ) && ( spray !== null || plantSprayFile( plant ) === '' );
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
	const set = [];
	let lod0 = null;
	let pictured = null;
	let leaf_points = [];
	for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
		if ( tree && lod === IMPOSTOR_LOD ) {
			// no mesh: only how many vertices its card has
			set.push( { vertices: null, indices: null, counters: await createResource( device, 'buffer', { label: 'impostor counts ' + key, size: 16, usage: storage, data: new Uint32Array( [ IMPOSTOR_VERTICES, 0, 0, 0 ] ) } ) } );
			continue;
		}
		const built = buildPlantMesh( plant, lod, spray ? spray.measured : null );
		if ( lod === 0 ) {
			lod0 = built;
		}
		if ( lod === IMPOSTOR_BAKE_LOD ) {
			pictured = built;
		}
		if ( lod === LEAF_POINTS_LOD ) {
			leaf_points = gatherLeafPoints( built.vertices, PLANT_VERTEX_FLOATS, built.indices, plantTriangleShare );
		}
		// an empty plant still gets one (unused) vertex and index, as buffers cannot be empty
		const vertex_data = built.vertices.length > 0 ? built.vertices : new Float32Array( PLANT_VERTEX_FLOATS );
		const index_data = built.indices.length > 0 ? built.indices : new Uint32Array( 4 );
		set.push( {
			vertices: await createResource( device, 'buffer', { label: 'plant vertices ' + key + ' lod ' + lod, size: vertex_data.byteLength, usage: storage, data: vertex_data } ),
			indices: await createResource( device, 'buffer', { label: 'plant indices ' + key + ' lod ' + lod, size: index_data.byteLength, usage: storage, data: index_data } ),
			counters: await createResource( device, 'buffer', { label: 'plant counts ' + key + ' lod ' + lod, size: 16, usage: storage, data: new Uint32Array( [ built.index_count, 0, 0, 0 ] ) } ),
		} );
	}
	const draw = packPlantDraw( plant, lod0, plant_materials, scatter.plant_textures );
	const draw_buffer = await createResource( device, 'buffer', { label: 'plant draw ' + key, size: PLANT_DRAW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data: draw } );
	const pivot_buffer = await createResource( device, 'buffer', { label: 'plant pivots ' + key, size: lod0.pivots.byteLength, usage: storage, data: lod0.pivots } );
	let impostor = null;
	if ( tree ) {
		const buffers = { draw: draw_buffer, vertices: set[ IMPOSTOR_BAKE_LOD ].vertices, indices: set[ IMPOSTOR_BAKE_LOD ].indices, pivots: pivot_buffer };
		impostor = await bakeImpostor( scatter.impostor_baker, scatter.renderer.frame_buffer, pictured, buffers, spray ? spray.pictures : scatter.blank_spray, plant );
	}
	return {
		key: key,
		plant: true,
		set: set,
		draw_buffer: draw_buffer,
		pivot_buffer: pivot_buffer,
		impostor: impostor,
		bounds: { radius: lod0.footprint, bottom: 0 },
		reach: lod0.reach,
		leaf_points: leaf_points,   // where its leaves are, for the sky voxels
	};
}

function destroyMesh( mesh ) {
	if ( mesh.plant ) {
		for ( const level of mesh.set ) {
			if ( level.vertices ) {
				level.vertices.destroy();
				level.indices.destroy();
			}
			level.counters.destroy();
		}
		mesh.pivot_buffer.destroy();
		if ( mesh.impostor ) {
			destroyImpostor( mesh.impostor );
		}
	} else {
		destroyRockMeshSet( mesh.set );
	}
	mesh.draw_buffer.destroy();
}

// The plant motion for this frame (plant/plant.wgsl): the current (along the wind), its surge
// and the surge's period under the water; the wind above it.
export function setPlantMotion( scatter, current, surge, surge_period, wind_speed, wind_direction ) {
	const angle = wind_direction * Math.PI / 180;
	const x = Math.cos( angle );
	const z = Math.sin( angle );
	scatter.device.queue.writeBuffer( scatter.plant_motion_buffer, 0, new Float32Array( [
		x, z, current, surge,
		x, z, wind_speed, surge_period,
		-1, 0, 0, 0,
	] ) );
}

// Runs every enabled generator's placement, in list order, then reads back how many were placed.
// Generators whose pool has no built mesh are skipped.
export async function placeScatter( scatter, data ) {
	const device = scatter.device;
	const terrain = scatter.terrain;
	// the terrain makes new textures when its resolution changes: bind the new ones
	if ( scatter.terrain_textures !== terrain.height_texture ) {
		await makeComputeGroups( scatter );
		await makeDrawGroups( scatter );
	}
	const names = data.generators.slice( 0, MAX_GENERATORS ).map( ( generator ) => generator.name );
	const volumes = packVolumes( data, names );
	device.queue.writeBuffer( scatter.volume_buffer, 0, volumes.data );
	const encoder = device.createCommandEncoder( { label: 'scatter placement' } );
	const pass = encoder.beginComputePass( { label: 'scatter placement' } );
	pass.setBindGroup( 0, scatter.compute_groups[ 0 ] );
	pass.setPipeline( scatter.pipelines.cs_clear );
	pass.dispatchWorkgroups( Math.ceil( OCC_RES * OCC_RES / 256 ) );
	// placed objects first, so every generator keeps out of their clear radius
	const placed_objects = packPlacedObjects( data.placed || [], scatter.pool_meshes );
	if ( placed_objects.count > 0 ) {
		device.queue.writeBuffer( scatter.placed_buffer, 0, placed_objects.data );
		const info = new Uint32Array( GEN_INFO_BYTES / 4 );
		info[ 0 ] = placed_objects.count;
		info[ 6 ] = MAX_INSTANCES;   // grid.z: the instance limit
		device.queue.writeBuffer( scatter.gen_buffers[ PLACED_SLOT ], 0, info );
		pass.setBindGroup( 0, scatter.compute_groups[ PLACED_SLOT ] );
		pass.setPipeline( scatter.pipelines.cs_place_fixed );
		pass.dispatchWorkgroups( Math.ceil( placed_objects.count / 64 ) );
	}
	data.generators.slice( 0, MAX_GENERATORS ).forEach( ( generator, index ) => {
		const pool = generator.pool.slice( 0, MAX_POOL ).filter( ( entry ) => scatter.pool_meshes[ poolKey( generator, entry.file ) ] );
		if ( !generator.enabled || pool.length === 0 ) {
			return;
		}
		// GenInfo: head, grid, grid_f, pool (8 vec4), params (16 vec4)
		const info = new ArrayBuffer( GEN_INFO_BYTES );
		const as_uint = new Uint32Array( info );
		const as_float = new Float32Array( info );
		// grid: one cell per object at the highest density this generator can reach (volumes included)
		const highest_density = Math.max( maxParamValue( data, generator, 'density' ), 1e-4 );
		const cells = Math.min( Math.ceil( TERRAIN_SIZE / Math.sqrt( 100 / highest_density ) ), MAX_CELLS );
		const cell_size = TERRAIN_SIZE / cells;
		// rounds: candidates deciding together must be further apart than the largest spacing check
		const largest_radius = Math.max( ...pool.map( ( entry ) => scatter.pool_meshes[ poolKey( generator, entry.file ) ].radius ) ) * maxParamValue( data, generator, 'scale_max' );
		const largest_check = maxParamValue( data, generator, 'min_spacing' ) + SIZE_GAP * 2 * largest_radius;
		const stride = Math.min( Math.ceil( largest_check / cell_size ) + 1, MAX_STRIDE );
		let exclude = PLACED_BIT;
		names.forEach( ( name, other ) => {
			if ( generator.excludes.includes( name ) && other !== index ) {
				exclude |= ( 1 << other );
			}
		} );
		as_uint.set( [ index, generator.seed >>> 0, pool.length, volumes.count ], 0 );
		as_uint.set( [ cells, exclude >>> 0, MAX_INSTANCES, stride ], 4 );
		as_float.set( [ cell_size, TERRAIN_SIZE, highest_density, largest_check ], 8 );
		pool.forEach( ( entry, i ) => {
			const meshes = scatter.pool_meshes[ poolKey( generator, entry.file ) ];
			as_float.set( [ meshes.first, Math.min( meshes.variants, Math.max( 1, generator.variants ) ), meshes.radius, meshes.bottom ], 12 + i * 4 );
		} );
		// params: the filtered pool may have dropped entries, so the weights are repacked to match
		const params = packGeneratorParams( { params: generator.params, pool: pool } );
		as_float.set( params, 12 + MAX_POOL * 4 );
		device.queue.writeBuffer( scatter.gen_buffers[ index ], 0, info );
		pass.setBindGroup( 0, scatter.compute_groups[ index ] );
		pass.setPipeline( scatter.pipelines.cs_clear_cells );
		pass.dispatchWorkgroups( Math.ceil( cells * cells / 256 ) );
		const groups = Math.ceil( Math.ceil( cells / stride ) / 8 );
		for ( let round = 0; round < stride * stride; round++ ) {
			pass.setPipeline( scatter.pipelines.cs_place );
			pass.dispatchWorkgroups( groups, groups );
			pass.setPipeline( scatter.pipelines.cs_advance );
			pass.dispatchWorkgroups( 1 );
		}
	} );
	pass.end();
	encoder.copyBufferToBuffer( scatter.counter_buffer, 0, scatter.counter_readback, 0, 16 );
	device.queue.submit( [ encoder.finish() ] );
	await scatter.counter_readback.mapAsync( GPUMapMode.READ );
	const placed = new Uint32Array( scatter.counter_readback.getMappedRange().slice( 0 ) )[ 0 ];
	scatter.counter_readback.unmap();
	scatter.instance_count = Math.min( placed, MAX_INSTANCES );
	scatter.overflow = placed > MAX_INSTANCES;
	await buildSkyVoxels( scatter.sky_voxels, scatter.meshes, scatter.instance_count );   // the shade between the plants
	return { placed: scatter.instance_count, overflow: scatter.overflow };
}

// Writes the per-frame DrawInfo (also used by picking for the ray).
function writeDrawInfo( scatter, camera_position, matrices, ray_origin, ray_dir, lod_scale ) {
	const data = new ArrayBuffer( DRAW_INFO_BYTES );
	const as_float = new Float32Array( data );
	const as_uint = new Uint32Array( data );
	as_float.set( matrices.view_proj, 0 );
	as_float.set( camera_position, 16 );
	as_uint[ 19 ] = scatter.bucket_count;
	as_float.set( ray_origin, 20 );
	as_uint[ 23 ] = BUCKET_CAPACITY;
	as_float.set( ray_dir, 24 );
	as_float[ 27 ] = lod_scale;
	scatter.device.queue.writeBuffer( scatter.draw_info_buffer, 0, data );
}

// Every frame, before the scene pass: picks the visible instances and their LODs.
export function encodeScatterCull( encoder, scatter, camera_position, matrices, lod_scale ) {
	if ( scatter.bucket_count === 0 || !texturesCurrent( scatter ) ) {
		return;
	}
	writeDrawInfo( scatter, camera_position, matrices, [ 0, 0, 0 ], [ 0, -1, 0 ], lod_scale );
	const pass = encoder.beginComputePass( { label: 'scatter cull' } );
	pass.setBindGroup( 0, scatter.cull_group );
	pass.setPipeline( scatter.pipelines.cs_reset );
	pass.dispatchWorkgroups( Math.ceil( scatter.bucket_count / 64 ) );
	if ( scatter.instance_count > 0 ) {
		pass.setPipeline( scatter.pipelines.cs_cull );
		pass.dispatchWorkgroups( Math.ceil( scatter.instance_count / 64 ) );
	}
	pass.setPipeline( scatter.pipelines.cs_clamp );
	pass.dispatchWorkgroups( Math.ceil( scatter.bucket_count / 64 ) );
	pass.end();
}

// Inside the scene pass: one indirect draw per bucket.
export function drawScatter( pass, scatter ) {
	if ( scatter.bucket_count === 0 || !texturesCurrent( scatter ) ) {
		return;
	}
	scatter.meshes.forEach( ( mesh, m ) => {
		if ( !mesh.groups ) {
			return;
		}
		pass.setPipeline( mesh.plant ? scatter.plant_pipeline : scatter.rock_pipeline );
		for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
			if ( mesh.impostor && lod === IMPOSTOR_LOD ) {
				pass.setPipeline( scatter.impostor_pipeline );
			}
			pass.setBindGroup( 0, mesh.groups[ lod ] );
			pass.drawIndirect( scatter.args_buffer, ( m * ROCK_LOD_COUNT + lod ) * 16 );
		}
	} );
}

// After the cull: one depth-only pass per shadow cascade, drawing the casters the cull picked
// (every pass clears its cascade, so with no casters the maps are simply empty).
export function drawShadowCasters( encoder, scatter ) {
	const shadows = scatter.shadows;
	const drawing = shadows.enabled && scatter.bucket_count > 0 && texturesCurrent( scatter );
	for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
		const pass = encoder.beginRenderPass( {
			label: 'shadow cascade ' + k,
			colorAttachments: [],
			depthStencilAttachment: { view: shadows.layer_views[ k ], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
		} );
		if ( drawing ) {
			scatter.meshes.forEach( ( mesh, m ) => {
				if ( !mesh.shadow_groups ) {
					return;
				}
				pass.setPipeline( mesh.plant ? scatter.plant_shadow_pipeline : scatter.shadow_pipeline );
				for ( let lod = SHADOW_LOD_OFFSET; lod < ROCK_LOD_COUNT; lod++ ) {
					if ( mesh.plant && lod === IMPOSTOR_LOD ) {
						pass.setPipeline( scatter.impostor_shadow_pipeline );
					}
					const shadow_bucket = k * scatter.bucket_count + m * ROCK_LOD_COUNT + lod;
					pass.setBindGroup( 0, mesh.shadow_groups[ k ][ lod - SHADOW_LOD_OFFSET ] );
					pass.drawIndirect( scatter.shadow_args_buffer, shadow_bucket * 16 );
				}
			} );
		}
		pass.end();
	}
}

// False while the bind groups still hold terrain textures the terrain has replaced (after a
// rebuild at a new resolution, until the next placement binds the new ones). Drawing with them
// would make the whole frame invalid, so the rocks skip those frames.
function texturesCurrent( scatter ) {
	return scatter.terrain_textures === scatter.terrain.height_texture;
}

// Inside the scene pass: outlines of the enabled volumes (the selected one brighter).
export function drawVolumeOutlines( pass, scatter, data, selected_index ) {
	const list = data.volumes.slice( 0, MAX_VOLUMES );
	if ( list.length === 0 ) {
		return;
	}
	const packed = new Float32Array( list.length * 12 );
	list.forEach( ( volume, i ) => {
		const colour = i === selected_index ? [ 1, 0.85, 0.2 ] : volume.enabled ? [ 0.3, 0.8, 1 ] : [ 0.4, 0.4, 0.45 ];
		const size = volume.shape === 'sphere' ? [ volume.size[ 0 ], volume.size[ 0 ], volume.size[ 0 ] ] : volume.size;
		packed.set( [ volume.position[ 0 ], volume.position[ 1 ], volume.position[ 2 ], volume.shape === 'sphere' ? 0 : 1 ], i * 12 );
		packed.set( [ size[ 0 ], size[ 1 ], size[ 2 ], volume.rotation * Math.PI / 180 ], i * 12 + 4 );
		packed.set( [ colour[ 0 ], colour[ 1 ], colour[ 2 ], 1 ], i * 12 + 8 );
	} );
	scatter.device.queue.writeBuffer( scatter.outline_buffer, 0, packed );
	pass.setPipeline( scatter.outline_pipeline );
	pass.setBindGroup( 0, scatter.outline_group );
	pass.draw( 288, list.length );
}

// Where a ray (from the camera through the mouse) meets the terrain, or null.
export async function pickTerrain( scatter, camera_position, matrices, ray_dir ) {
	const device = scatter.device;
	writeDrawInfo( scatter, camera_position, matrices, camera_position, ray_dir, 1 );
	const encoder = device.createCommandEncoder( { label: 'scatter pick' } );
	const pass = encoder.beginComputePass( { label: 'scatter pick' } );
	pass.setBindGroup( 0, scatter.compute_groups[ 0 ] );
	pass.setPipeline( scatter.pipelines.cs_pick );
	pass.dispatchWorkgroups( 1 );
	pass.end();
	encoder.copyBufferToBuffer( scatter.pick_buffer, 0, scatter.pick_readback, 0, 16 );
	device.queue.submit( [ encoder.finish() ] );
	await scatter.pick_readback.mapAsync( GPUMapMode.READ );
	const values = new Float32Array( scatter.pick_readback.getMappedRange().slice( 0 ) );
	scatter.pick_readback.unmap();
	return values[ 3 ] > 0.5 ? [ values[ 0 ], values[ 1 ], values[ 2 ] ] : null;
}
