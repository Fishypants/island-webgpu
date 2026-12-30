// ---------------------------------------------------------------------------
// Terrain: generation on the GPU and CDLOD rendering.
//
// Generation (shared/shaders/terrain/terrain_gen.wgsl), in order:
//	base shape -> erosion iterations -> shore smoothing -> shoreline distance (jump flood) -> cliffs
//	-> reef -> masks -> AO bake (and reef mask) -> height texture
// Rendering (shared/shaders/terrain/terrain_render.wgsl): a quadtree of square patches is
// chosen each frame around the camera; each patch is drawn as an instance of one grid.
//
// The terrain covers TERRAIN_SIZE x TERRAIN_SIZE metres centred on the origin, sampled at
// `resolution` x `resolution` cells (one setting, can be changed and regenerated live).
//
// Usage:
//	const terrain = await createTerrain( device, shared, material_set, hdr_format, depth_format );
//	await generateTerrain( terrain, settings, ( stage, fraction ) => {} );
//	selectTerrainNodes( terrain, camera_position );   // every frame
//	drawTerrain( pass, terrain );                     // inside the scene render pass
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';

export const TERRAIN_SIZE = 800;       // metres per side
const ROOT_NODE_SIZE = 819.2;          // metres: quadtree root (slightly larger than the terrain)
const LOD_LEVELS = 8;                  // node sizes 819.2 m down to 6.4 m (8 is all TerrainInfo.lod_ranges holds)
const INFO_FLOATS = 32;            // TerrainInfo in lib/terrain_common.wgsl
const PATCH_QUADS = 64;                // quads per patch side (0.1 m quads at the finest level)
const LEAF_RANGE = 19.2;               // metres: LOD 0 range; each coarser level doubles it
const MORPH_START = 0.7;               // morphing starts at 70% of a level's range
const HEIGHT_BOUNDS = [ -40, 100 ];    // metres: vertical extent used for node distance tests
const MAX_NODES = 2048;
// Erosion time step (s). The water flows under real gravity, so the step suits the cell size
// (about 0.4 m at 2048 cells): long enough for the water to cross the island in the iterations,
// short enough to stay stable.
const EROSION_DT = 0.0126;
const ITERATIONS_PER_SUBMIT = 10;      // erosion iterations per GPU submit (progress updates between)
const TERRAIN_PARAM_COUNT = 52;        // number of 4-byte fields in TerrainParams (terrain_gen.wgsl)

// Debug views, in the order the render shader numbers them (TerrainInfo.mask_view).
export const MASK_VIEWS = [
	'Shaded',
	'Slope',
	'Curvature',
	'Flow',
	'Sediment',
	'Wetness',
	'Cavity',
	'Talus',
	'Shoreline distance',
	'Altitude',
	'AO',
	'Materials',
	'Reef',
];

// Compute entry points in terrain_gen.wgsl.
const COMPUTE_ENTRIES = [
	'cs_generate',
	'cs_rain',
	'cs_flux',
	'cs_water',
	'cs_erode',
	'cs_transport',
	'cs_thermal',
	'cs_shore_blur',
	'cs_shore_blur_copy',
	'cs_cliffs',
	'cs_beach_height',
	'cs_reef',
	'cs_jfa_init',
	'cs_jfa_step_ab',
	'cs_jfa_step_ba',
	'cs_jfa_resolve',
	'cs_masks',
	'cs_ao',
	'cs_write_height',
];

// Binding types of terrain_gen.wgsl, in binding order (see the @binding lines there).
const GEN_BINDINGS = [
	'uniform',                         // 0 params
	'storage',                         // 1 terrain_a
	'storage',                         // 2 terrain_b
	'storage',                         // 3 water
	'storage',                         // 4 flux
	'storage',                         // 5 accum
	'storage',                         // 6 aux
	'storage',                         // 7 seeds_a
	'storage',                         // 8 seeds_b
	'uniform',                         // 9 jfa step
	'storage_texture:r32float',        // 10 height_out
	'storage_texture:rgba8unorm',      // 11 mask_a_out
	'storage_texture:rgba8unorm',      // 12 mask_b_out
	'storage_texture:rgba8unorm',      // 13 ao_out
];

// Compiles the terrain shaders and builds the pipelines. Resolution-dependent resources are
// made later by allocateTerrain. `shared` holds the frame uniforms and sky resources the
// render shader needs: { frame_buffer, transmittance_lut, multiscatter_lut, lut_sampler, irradiance_buffer }.
// material_set comes from createTerrainMaterialSet (terrain_materials.js).
export async function createTerrain( device, shared, material_set, hdr_format, depth_format ) {
	const terrain = {
		device: device,
		shared: shared,
		material_set: material_set,
		rules: null,            // the terrain material rules, set once they are loaded (island/main.js)
		pipelines: {},
		resolution: 0,
		node_count: 0,
	};
	// generation: one module, one explicit layout shared by every entry point
	const gen_code = await loadShaderSource( 'terrain/terrain_gen.wgsl' );
	const gen_module = await createResource( device, 'shader', { label: 'terrain_gen.wgsl', code: gen_code } );
	const gen_layout = await createResource( device, 'pipeline_layout', { label: 'terrain generation', bindings: GEN_BINDINGS } );
	for ( const entry of COMPUTE_ENTRIES ) {
		terrain.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: gen_module, entry: entry, layout: gen_layout } );
	}
	// rendering
	const render_code = await loadShaderSource( 'terrain/terrain_render.wgsl' );
	const render_module = await createResource( device, 'shader', { label: 'terrain_render.wgsl', code: render_code } );
	terrain.pipelines.render = await createResource( device, 'render_pipeline', {
		label: 'terrain',
		module: render_module,
		target_format: hdr_format,
		depth_format: depth_format,
		depth_compare: 'greater',
		depth_write: true,
	} );
	// buffers that do not depend on the resolution
	terrain.params_buffer = await createResource( device, 'buffer', {
		label: 'terrain params',
		size: TERRAIN_PARAM_COUNT * 4,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	} );
	terrain.info_buffer = await createResource( device, 'buffer', {
		label: 'terrain info',
		size: INFO_FLOATS * 4,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	} );
	terrain.node_buffer = await createResource( device, 'buffer', {
		label: 'terrain nodes',
		size: MAX_NODES * 16,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	} );
	return terrain;
}

// (Re)creates every resolution-dependent buffer, texture and bind group.
// Called by generateTerrain whenever the resolution changes.
async function allocateTerrain( terrain, resolution ) {
	const device = terrain.device;
	const cells = resolution * resolution;
	// free the old resources
	for ( const key of [ 'terrain_a', 'terrain_b', 'water', 'flux', 'accum', 'aux', 'seeds_a', 'seeds_b', 'height_texture', 'mask_a', 'mask_b', 'ao_texture' ] ) {
		if ( terrain[ key ] ) {
			terrain[ key ].destroy();
		}
	}
	for ( const buffer of terrain.jfa_buffers || [] ) {
		buffer.destroy();
	}
	// simulation buffers (bytes per cell: vec2f = 8, vec4f = 16, vec2i = 8)
	const storage = GPUBufferUsage.STORAGE;
	terrain.terrain_a = await createResource( device, 'buffer', { label: 'terrain a', size: cells * 8, usage: storage } );
	terrain.terrain_b = await createResource( device, 'buffer', { label: 'terrain b', size: cells * 8, usage: storage } );
	terrain.water = await createResource( device, 'buffer', { label: 'water', size: cells * 16, usage: storage } );
	terrain.flux = await createResource( device, 'buffer', { label: 'flux', size: cells * 16, usage: storage } );
	terrain.accum = await createResource( device, 'buffer', { label: 'accumulation', size: cells * 16, usage: storage } );
	terrain.aux = await createResource( device, 'buffer', { label: 'aux', size: cells * 16, usage: storage } );
	terrain.seeds_a = await createResource( device, 'buffer', { label: 'jfa seeds a', size: cells * 8, usage: storage } );
	terrain.seeds_b = await createResource( device, 'buffer', { label: 'jfa seeds b', size: cells * 8, usage: storage } );
	// textures read by the renderer
	const texture_usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
	terrain.height_texture = await createResource( device, 'texture', { label: 'terrain height', width: resolution, height: resolution, format: 'r32float', usage: texture_usage } );
	terrain.mask_a = await createResource( device, 'texture', { label: 'terrain mask a', width: resolution, height: resolution, format: 'rgba8unorm', usage: texture_usage } );
	terrain.mask_b = await createResource( device, 'texture', { label: 'terrain mask b', width: resolution, height: resolution, format: 'rgba8unorm', usage: texture_usage } );
	terrain.ao_texture = await createResource( device, 'texture', { label: 'terrain ao', width: resolution, height: resolution, format: 'rgba8unorm', usage: texture_usage } );

	// jump flood steps: resolution / 2, / 4, ... 1, then an extra 1-step for accuracy,
	// plus one more if needed so the count is even (the result then ends up in seeds_a)
	terrain.jfa_steps = [];
	for ( let step = resolution / 2; step >= 1; step = step / 2 ) {
		terrain.jfa_steps.push( step );
	}
	terrain.jfa_steps.push( 1 );
	if ( terrain.jfa_steps.length % 2 === 1 ) {
		terrain.jfa_steps.push( 1 );
	}
	// one small uniform buffer and one bind group per step (only the step size differs)
	terrain.jfa_buffers = [];
	terrain.gen_groups = [];
	for ( const step of terrain.jfa_steps ) {
		const buffer = await createResource( device, 'buffer', {
			label: 'jfa step ' + step,
			size: 16,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			data: new Int32Array( [ step, 0, 0, 0 ] ),
		} );
		terrain.jfa_buffers.push( buffer );
		terrain.gen_groups.push( await createResource( device, 'bind_group', {
			label: 'terrain generation',
			pipeline: terrain.pipelines.cs_generate,
			bindings: {
				0: terrain.params_buffer,
				1: terrain.terrain_a,
				2: terrain.terrain_b,
				3: terrain.water,
				4: terrain.flux,
				5: terrain.accum,
				6: terrain.aux,
				7: terrain.seeds_a,
				8: terrain.seeds_b,
				9: buffer,
				10: terrain.height_texture,
				11: terrain.mask_a,
				12: terrain.mask_b,
				13: terrain.ao_texture,
			},
		} ) );
	}

	// render bind group
	const shared = terrain.shared;
	terrain.render_group = await createResource( device, 'bind_group', {
		label: 'terrain render',
		pipeline: terrain.pipelines.render,
		bindings: {
			0: shared.frame_buffer,
			1: terrain.info_buffer,
			2: terrain.height_texture,
			3: terrain.mask_a,
			4: terrain.mask_b,
			5: terrain.ao_texture,
			6: terrain.node_buffer,
			7: shared.transmittance_lut,
			8: shared.multiscatter_lut,
			9: shared.lut_sampler,
			10: shared.irradiance_buffer,
			11: terrain.material_set.uniform_buffer,
			12: terrain.material_set.views.albedo,
			13: terrain.material_set.views.normal,
			14: terrain.material_set.views.orm,
			15: terrain.material_set.views.height,
			16: terrain.material_set.sampler,
			17: shared.shadows.info_buffer,
			18: shared.shadows.array_view,
			19: shared.shadows.sampler,
			20: shared.cloud_shadow_map,
			21: shared.caustics_buffer,
			22: shared.caustics_map,
			23: shared.caustics_sampler,
			24: shared.sky_voxel_buffer,
			25: shared.sky_voxel_map,
			26: shared.sky_ground_map,
		},
	} );
	terrain.resolution = resolution;
}

// Runs the whole terrain build with the given settings. on_progress( stage, fraction ) reports
// stage = 'shape', 'erosion' or 'masks', with fraction 0..1 within that stage.
export async function generateTerrain( terrain, values, on_progress ) {
	const device = terrain.device;
	const resolution = Number( values.terrain_resolution );
	// let any frame still on the GPU finish before buffers are rewritten or replaced
	await device.queue.onSubmittedWorkDone();
	if ( resolution !== terrain.resolution ) {
		await allocateTerrain( terrain, resolution );
	}
	writeTerrainParams( terrain, values );
	const groups = Math.ceil( resolution / 8 );
	const pipelines = terrain.pipelines;
	const base_group = terrain.gen_groups[ 0 ];

	// records one dispatch of an entry point over the whole map
	function dispatch( pass, entry, group ) {
		pass.setPipeline( pipelines[ entry ] );
		pass.setBindGroup( 0, group );
		pass.dispatchWorkgroups( groups, groups );
	}

	// 1. base shape
	on_progress( 'shape', 0 );
	let encoder = device.createCommandEncoder( { label: 'terrain shape' } );
	let pass = encoder.beginComputePass();
	dispatch( pass, 'cs_generate', base_group );
	pass.end();
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
	on_progress( 'shape', 1 );

	// 2. erosion, submitted in batches so progress can be shown
	const iterations = Math.max( 0, Math.round( values.erosion_iterations ) );
	on_progress( 'erosion', 0 );
	for ( let done = 0; done < iterations; ) {
		const batch = Math.min( ITERATIONS_PER_SUBMIT, iterations - done );
		encoder = device.createCommandEncoder( { label: 'terrain erosion' } );
		pass = encoder.beginComputePass();
		for ( let i = 0; i < batch; i++ ) {
			dispatch( pass, 'cs_rain', base_group );
			dispatch( pass, 'cs_flux', base_group );
			dispatch( pass, 'cs_water', base_group );
			dispatch( pass, 'cs_erode', base_group );
			dispatch( pass, 'cs_transport', base_group );
			dispatch( pass, 'cs_thermal', base_group );
		}
		pass.end();
		device.queue.submit( [ encoder.finish() ] );
		await device.queue.onSubmittedWorkDone();
		done += batch;
		on_progress( 'erosion', done / iterations );
	}
	on_progress( 'erosion', 1 );

	// 3. shoreline distance, masks, AO, height texture
	on_progress( 'masks', 0 );
	encoder = device.createCommandEncoder( { label: 'terrain masks' } );
	pass = encoder.beginComputePass();
	if ( values.shore_blur_height > 0 ) {
		dispatch( pass, 'cs_shore_blur', base_group );
		dispatch( pass, 'cs_shore_blur_copy', base_group );
	}
	dispatch( pass, 'cs_jfa_init', base_group );
	for ( let k = 0; k < terrain.jfa_steps.length; k++ ) {
		// steps alternate a -> b and b -> a; the step count is even, so the result ends in seeds_a
		dispatch( pass, k % 2 === 0 ? 'cs_jfa_step_ab' : 'cs_jfa_step_ba', terrain.gen_groups[ k ] );
	}
	dispatch( pass, 'cs_jfa_resolve', base_group );
	// cliffs need the shoreline distance; they write terrain_b, the copy brings it back to terrain_a
	dispatch( pass, 'cs_cliffs', base_group );
	dispatch( pass, 'cs_shore_blur_copy', base_group );
	// the height of the beach below them, for the blend of sand into rock (does not change the ground)
	dispatch( pass, 'cs_beach_height', base_group );
	// the reef also needs it, and writes terrain_b the same way
	dispatch( pass, 'cs_reef', base_group );
	dispatch( pass, 'cs_shore_blur_copy', base_group );
	dispatch( pass, 'cs_masks', base_group );
	dispatch( pass, 'cs_ao', base_group );
	dispatch( pass, 'cs_write_height', base_group );
	pass.end();
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
	// the info (size, resolution, cell size) must match the new textures before anything reads them:
	// the frame loop also writes it, but rock placement runs before the next frame
	writeTerrainInfo( terrain, values );
	on_progress( 'masks', 1 );
}

// Rewrites the render height texture from the eroded or the original heights (no regeneration).
export async function showErodedTerrain( terrain, values ) {
	const device = terrain.device;
	writeTerrainParams( terrain, values );
	const groups = Math.ceil( terrain.resolution / 8 );
	const encoder = device.createCommandEncoder( { label: 'terrain height' } );
	const pass = encoder.beginComputePass();
	pass.setPipeline( terrain.pipelines.cs_write_height );
	pass.setBindGroup( 0, terrain.gen_groups[ 0 ] );
	pass.dispatchWorkgroups( groups, groups );
	pass.end();
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
}

// Packs the TerrainParams struct (terrain_gen.wgsl). Field order must match the shader.
function writeTerrainParams( terrain, values ) {
	const resolution = Number( values.terrain_resolution );
	const data = new ArrayBuffer( TERRAIN_PARAM_COUNT * 4 );
	const as_uint = new Uint32Array( data );
	const as_float = new Float32Array( data );
	as_uint[ 0 ] = resolution;
	as_uint[ 1 ] = Math.max( 0, Math.round( values.terrain_seed ) );
	as_float[ 2 ] = values.erosion_iterations;
	as_float[ 3 ] = TERRAIN_SIZE / resolution;
	as_float[ 4 ] = TERRAIN_SIZE;
	as_float[ 5 ] = values.island_radius;
	as_float[ 6 ] = values.peak_height;
	as_float[ 7 ] = values.hill_scale;
	as_float[ 8 ] = values.ridge_amount;
	as_float[ 9 ] = values.coast_roughness;
	as_float[ 10 ] = values.coast_detail;
	as_float[ 11 ] = values.nearshore_depth;
	as_float[ 12 ] = values.shelf_depth;
	as_float[ 13 ] = values.shelf_width;
	as_float[ 14 ] = values.deep_depth;
	as_float[ 15 ] = EROSION_DT;            // erosion time step (s)
	as_float[ 16 ] = 9.81;                 // gravity
	as_float[ 17 ] = values.erosion_rain;
	as_float[ 18 ] = values.erosion_strength;
	as_float[ 19 ] = 0.02;                 // dissolve rate
	as_float[ 20 ] = values.erosion_deposit;
	as_float[ 21 ] = values.erosion_evaporation;
	as_float[ 22 ] = 0.05;                 // minimum tilt
	as_float[ 23 ] = Math.tan( values.talus_angle * Math.PI / 180 );
	as_float[ 24 ] = values.thermal_rate;
	as_float[ 25 ] = values.show_eroded ? 1 : 0;
	as_float[ 26 ] = values.shore_blur_height;
	as_float[ 27 ] = values.shore_blur_radius;
	as_float[ 28 ] = values.cliff_coverage;
	as_float[ 29 ] = values.cliff_min_height;
	as_float[ 30 ] = values.cliff_steepness;
	as_float[ 31 ] = values.cliff_distance;
	as_float[ 32 ] = values.cliff_ledges;
	as_float[ 33 ] = values.cliff_variation;
	as_float[ 34 ] = values.cliff_height;
	as_float[ 35 ] = values.reef_coverage;
	as_float[ 36 ] = values.reef_patch;
	as_float[ 37 ] = values.reef_breakup;
	as_float[ 38 ] = values.reef_height_min;
	as_float[ 39 ] = values.reef_height_max;
	as_float[ 40 ] = values.reef_start;
	as_float[ 41 ] = values.reef_end;
	as_float[ 42 ] = values.reef_falloff;
	as_float[ 43 ] = values.reef_depth_min;
	as_float[ 44 ] = values.reef_depth_max;
	as_float[ 45 ] = values.reef_lumps;
	as_float[ 46 ] = values.reef_lump_size;
	as_float[ 47 ] = values.reef_roundness;
	as_float[ 48 ] = values.reef_blend;
	terrain.device.queue.writeBuffer( terrain.params_buffer, 0, data );
}

// Packs the TerrainInfo struct (lib/terrain_common.wgsl) used by the render shader.
export function writeTerrainInfo( terrain, values ) {
	const rules = terrain.rules;   // the terrain material rules (island/terrain_materials.js)
	const wet = rules.wet;
	const data = new Float32Array( INFO_FLOATS );
	data[ 0 ] = TERRAIN_SIZE;
	data[ 1 ] = terrain.resolution;
	data[ 2 ] = TERRAIN_SIZE / terrain.resolution;
	data[ 3 ] = MASK_VIEWS.indexOf( values.mask_view );
	data[ 4 ] = PATCH_QUADS;
	data[ 5 ] = MORPH_START;
	data[ 6 ] = values.terrain_shadows ? 1 : 0;
	data[ 7 ] = ROOT_NODE_SIZE / Math.pow( 2, LOD_LEVELS - 1 ) / PATCH_QUADS;
	for ( let level = 0; level < 8; level++ ) {
		data[ 8 + level ] = LEAF_RANGE * Math.pow( 2, level );
	}
	data[ 16 ] = values.reef_displacement;
	data[ 17 ] = values.reef_displacement_size;
	data.set( [ wet.on ? wet.start : -1e4, wet.full, wet.end, wet.edge ], 20 );   // off: everything is above it
	data.set( [ wet.darken, wet.roughness ], 24 );
	data.set( [ rules.breakup_size, rules.breakup_blend ], 28 );
	terrain.device.queue.writeBuffer( terrain.info_buffer, 0, data );
}

// Chooses the quadtree patches for this frame. A node is split while the camera is within the
// range of the next finer level; otherwise it is drawn whole at its own level.
export function selectTerrainNodes( terrain, camera_position ) {
	const nodes = [];

	// true if a sphere around the camera touches the node's box
	function inRange( x0, z0, size, range ) {
		const cx = Math.max( x0, Math.min( camera_position[ 0 ], x0 + size ) );
		const cy = Math.max( HEIGHT_BOUNDS[ 0 ], Math.min( camera_position[ 1 ], HEIGHT_BOUNDS[ 1 ] ) );
		const cz = Math.max( z0, Math.min( camera_position[ 2 ], z0 + size ) );
		const dx = cx - camera_position[ 0 ];
		const dy = cy - camera_position[ 1 ];
		const dz = cz - camera_position[ 2 ];
		return dx * dx + dy * dy + dz * dz <= range * range;
	}

	function visit( x0, z0, size, level ) {
		if ( nodes.length / 4 >= MAX_NODES ) {
			return;
		}
		const finer_range = LEAF_RANGE * Math.pow( 2, level - 1 );
		if ( level === 0 || !inRange( x0, z0, size, finer_range ) ) {
			nodes.push( x0, z0, size, level );
			return;
		}
		const half = size / 2;
		visit( x0, z0, half, level - 1 );
		visit( x0 + half, z0, half, level - 1 );
		visit( x0, z0 + half, half, level - 1 );
		visit( x0 + half, z0 + half, half, level - 1 );
	}

	visit( -ROOT_NODE_SIZE / 2, -ROOT_NODE_SIZE / 2, ROOT_NODE_SIZE, LOD_LEVELS - 1 );
	terrain.node_count = nodes.length / 4;
	terrain.device.queue.writeBuffer( terrain.node_buffer, 0, new Float32Array( nodes ) );
}

// Draws the selected patches (call inside the scene render pass, with the depth buffer attached).
export function drawTerrain( pass, terrain ) {
	if ( terrain.node_count === 0 || !terrain.render_group ) {
		return;
	}
	pass.setPipeline( terrain.pipelines.render );
	pass.setBindGroup( 0, terrain.render_group );
	pass.draw( PATCH_QUADS * PATCH_QUADS * 6, terrain.node_count );
}
