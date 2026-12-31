// ---------------------------------------------------------------------------
// Fish (DESIGN.md 4.18): the fish spawners (assets/terrain/fish_spawners.json,
// shared/generators/fish_spawners.js) say where fish live and which species; the island loads
// the species their pools use (assets/fish/<name>.json) and the fish materials those use
// (assets/fish_materials/), builds their meshes (shared/generators/fish_body.js), runs the fish
// simulation every frame (shared/shaders/fish/fish_sim.wgsl: schools spawn around the camera by
// the spawners and are freed far away; the fish swim as boids, finding their neighbours through a
// grid) and draws each species with one indirect draw (shared/shaders/fish/fish.wgsl).
// Settings (Objects tab, Fish): show, max_fish, spawn_inner and spawn_outer (m: the shell around
// the camera where schools appear), despawn (m: past this a school is freed).
//
// Usage:
//	const fish = await createFish( device, renderer, terrain );
//	await setFishSpawners( fish, spawner_data );   // at the start and after the spawners change
//	encodeFish( encoder, fish, settings.fish, camera_position, time, dt )   // before the scene pass
//	drawFish( scene_pass, fish, settings.fish )
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, DEPTH_FORMAT } from '../shared/renderer.js';
import { loadLibraryFile } from '../editors/framework/file_io.js';
import { buildFishMesh, FISH_VERTEX_FLOATS } from '../shared/generators/fish_body.js';
import { packFishMaterials } from '../shared/generators/fish_material.js';
import { MAX_SPAWNERS, SPAWNER_STRIDE, fishSpawnerSpecies, packFishSpawners } from '../shared/generators/fish_spawners.js';

// as in shared/shaders/fish/fish_common.wgsl
const MAX_FISH = 16384;
const BLOCK_SIZE = 32;
const MAX_SPECIES = 16;
const SPECIES_STRIDE = 10;
const SLOT_STRIDE = 4;
const GRID_CELLS = 16384;

// the simulation's bindings
const SIM_BINDINGS = [
	'uniform',                // 0 simulation settings
	'read_only_storage',      // 1 species table
	'storage',                // 2 fish slots
	'storage',                // 3 schools
	'storage',                // 4 live fish per species
	'storage',                // 5 draw lists
	'storage',                // 6 draw args
	'uniform',                // 7 terrain info
	'unfilterable_texture',   // 8 height map (r32float)
	'storage',                // 9 fish per grid cell
	'storage',                // 10 where each cell's fish start
	'storage',                // 11 fish sorted by cell
	'storage',                // 12 each fish's cell
	'read_only_storage',      // 13 fish spawners
	'storage',                // 14 live schools per spawner
	'texture',                // 15 terrain masks b (alpha: distance from the coast)
];
// Three layouts, so none has more than 8 storage buffers (see 'pipeline_layout' in resources.js).
const SIM_STORAGE = {
	schools: [ 1, 2, 3, 4, 6, 9, 13, 14 ],   // clear, schools, draw args
	grid: [ 2, 9, 10, 11, 12 ],              // sorting the fish into the grid
	move: [ 1, 2, 3, 4, 5, 9, 10, 11 ],      // moving the fish
};

export const FISH_DEFAULTS = {
	show: true,
	max_fish: 4000,
	spawn_inner: 45,       // metres from the camera where schools start to appear
	spawn_outer: 60,       // metres from the camera where they stop
	despawn: 70,           // metres from the camera past which a school is freed
};

export async function createFish( device, renderer, terrain ) {
	const fish = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		species: [],
		species_files: [],     // the species files loaded, in species number order
		spawner_count: 0,
		frame: 0,
		fill_frames: 0,        // frames left of spawning anywhere near the camera (not only in the shell)
		last_camera: null,
		sim_groups: null,      // a bind group per SIM_STORAGE entry
		draw_groups: null,
		bound_height: null,
	};

	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	fish.species_buffer = await createResource( device, 'buffer', { label: 'fish species', size: MAX_SPECIES * SPECIES_STRIDE * 16, usage: storage } );
	fish.spawner_buffer = await createResource( device, 'buffer', { label: 'fish spawners', size: MAX_SPAWNERS * SPAWNER_STRIDE * 16, usage: storage } );
	fish.spawner_count_buffer = await createResource( device, 'buffer', { label: 'fish schools per spawner', size: MAX_SPAWNERS * 2 * 4, usage: storage } );
	fish.fish_buffer = await createResource( device, 'buffer', { label: 'fish slots', size: MAX_FISH * SLOT_STRIDE * 16, usage: storage } );
	fish.cell_count_buffer = await createResource( device, 'buffer', { label: 'fish per grid cell', size: GRID_CELLS * 4, usage: storage } );
	fish.cell_start_buffer = await createResource( device, 'buffer', { label: 'fish grid cell starts', size: GRID_CELLS * 4, usage: storage } );
	fish.sorted_buffer = await createResource( device, 'buffer', { label: 'fish sorted by cell', size: MAX_FISH * 2 * 16, usage: storage } );
	fish.fish_cell_buffer = await createResource( device, 'buffer', { label: 'fish cells', size: MAX_FISH * 2 * 4, usage: storage } );
	fish.school_buffer = await createResource( device, 'buffer', { label: 'fish schools', size: MAX_FISH / BLOCK_SIZE * 4 * 16, usage: storage } );
	fish.count_buffer = await createResource( device, 'buffer', { label: 'fish counts', size: MAX_SPECIES * 4, usage: storage } );
	fish.list_buffer = await createResource( device, 'buffer', { label: 'fish draw lists', size: MAX_SPECIES * MAX_FISH * 4, usage: storage } );
	fish.args_buffer = await createResource( device, 'buffer', { label: 'fish draw args', size: MAX_SPECIES * 16, usage: storage | GPUBufferUsage.INDIRECT } );
	fish.sim_buffer = await createResource( device, 'buffer', { label: 'fish simulation settings', size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );

	// the simulation passes
	const sim_module = await createResource( device, 'shader', { label: 'fish_sim.wgsl', code: await loadShaderSource( 'fish/fish_sim.wgsl' ) } );
	const schools_layout = await createResource( device, 'pipeline_layout', { label: 'fish schools', bindings: SIM_BINDINGS, storage: SIM_STORAGE.schools } );
	const grid_layout = await createResource( device, 'pipeline_layout', { label: 'fish grid', bindings: SIM_BINDINGS, storage: SIM_STORAGE.grid } );
	const move_layout = await createResource( device, 'pipeline_layout', { label: 'fish move', bindings: SIM_BINDINGS, storage: SIM_STORAGE.move } );
	fish.clear_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish clear', module: sim_module, entry: 'cs_clear', layout: schools_layout } );
	fish.schools_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish schools', module: sim_module, entry: 'cs_schools', layout: schools_layout } );
	fish.fish_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish move', module: sim_module, entry: 'cs_fish', layout: move_layout } );
	fish.count_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish grid count', module: sim_module, entry: 'cs_count', layout: grid_layout } );
	fish.offsets_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish grid offsets', module: sim_module, entry: 'cs_offsets', layout: grid_layout } );
	fish.sort_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish grid sort', module: sim_module, entry: 'cs_sort', layout: grid_layout } );
	fish.args_pipeline = await createResource( device, 'compute_pipeline', { label: 'fish draw args', module: sim_module, entry: 'cs_args', layout: schools_layout } );

	// drawing: one draw per species, each with a small buffer saying which species it is
	const draw_module = await createResource( device, 'shader', { label: 'fish.wgsl', code: await loadShaderSource( 'fish/fish.wgsl' ) } );
	fish.draw_pipeline = await createResource( device, 'render_pipeline', {
		label: 'fish',
		module: draw_module,
		target_format: HDR_FORMAT,
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: true,
	} );
	fish.draw_buffers = [];
	for ( let s = 0; s < MAX_SPECIES; s++ ) {
		fish.draw_buffers.push( await createResource( device, 'buffer', { label: 'fish draw species', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data: new Uint32Array( [ s, 0, 0, 0 ] ) } ) );
	}
	return fish;
}

// Takes the fish spawners. When their pools use a different set of species, those species are
// loaded (meshes, materials, the species table, a draw per species) and every school is freed so
// they spawn again; otherwise only the spawners' settings are updated.
export async function setFishSpawners( fish, data ) {
	const device = fish.device;
	const files = fishSpawnerSpecies( data ).slice( 0, MAX_SPECIES );
	if ( JSON.stringify( files ) !== JSON.stringify( fish.species_files ) ) {
		await loadFishSpecies( fish, files );
	}
	fish.spawner_count = Math.min( data.spawners.length, MAX_SPAWNERS );
	device.queue.writeBuffer( fish.spawner_buffer, 0, packFishSpawners( data, fish.species_files ) );
}

// Loads species files: their meshes (all in one buffer one after another), the materials of all
// of them in one list (each file once, each mesh vertex pointing into it), the species table and
// a draw per species. Frees every school and fish, as the species numbers have changed.
export async function loadFishSpecies( fish, files ) {
	const device = fish.device;
	const meshes = [];
	const material_files = [];
	const material_list = [];
	const species_list = [];
	let first_vertex = 0;
	const table = new Float32Array( MAX_SPECIES * SPECIES_STRIDE * 4 );
	for ( let s = 0; s < files.length; s++ ) {
		const species = await loadLibraryFile( 'fish', files[ s ] );
		const mesh = buildFishMesh( species );
		const slots = [];
		for ( const file of mesh.materials ) {
			if ( !material_files.includes( file ) ) {
				material_files.push( file );
				material_list.push( await loadLibraryFile( 'fish_materials', file ) );
			}
			slots.push( material_files.indexOf( file ) );
		}
		for ( let v = 0; v < mesh.vertex_count; v++ ) {
			const at = v * FISH_VERTEX_FLOATS + 8;
			mesh.data[ at ] = slots[ mesh.data[ at ] ];
		}
		const swim = species.swim;
		const behaviour = species.behaviour;
		const boids = species.boids;
		table.set( [
			0, 0, 0, 0,   // ( rows 0, 1 and 5 are not used: the look comes from the materials, where they spawn from the spawners )
			0, 0, 0, 0,
			behaviour.size[ 0 ], behaviour.size[ 1 ], behaviour.speed, swim.amplitude,
			swim.wave_length, swim.beats_per_length, behaviour.depth[ 0 ], behaviour.depth[ 1 ],
			behaviour.school_size[ 0 ], behaviour.school_size[ 1 ], behaviour.school_radius[ 0 ], behaviour.school_radius[ 1 ],
			0, 0, 0, 0,
			first_vertex, mesh.vertex_count, 0, 0,
			boids.sight, boids.space, boids.alignment, boids.cohesion,
			boids.separation, boids.goal, boids.turn_rate, boids.acceleration,
			boids.flee_distance, boids.flee_strength, 0, 0,
		], s * SPECIES_STRIDE * 4 );
		species_list.push( species );
		meshes.push( mesh.data );
		first_vertex += mesh.vertex_count;
	}
	const mesh_data = new Float32Array( Math.max( first_vertex, 1 ) * FISH_VERTEX_FLOATS );
	let offset = 0;
	for ( const data of meshes ) {
		mesh_data.set( data, offset );
		offset += data.length;
	}
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	if ( fish.mesh_buffer ) {
		fish.mesh_buffer.destroy();
		fish.material_buffer.destroy();
	}
	fish.mesh_buffer = await createResource( device, 'buffer', { label: 'fish meshes', size: mesh_data.byteLength, usage: storage, data: mesh_data } );
	const material_data = packFishMaterials( material_list );
	fish.material_buffer = await createResource( device, 'buffer', { label: 'fish materials', size: material_data.byteLength, usage: storage, data: material_data } );
	device.queue.writeBuffer( fish.species_buffer, 0, table );
	// every school and fish freed: they spawn again with the new species numbers
	device.queue.writeBuffer( fish.school_buffer, 0, new Float32Array( MAX_FISH / BLOCK_SIZE * 4 * 4 ) );
	device.queue.writeBuffer( fish.fish_buffer, 0, new Float32Array( MAX_FISH * SLOT_STRIDE * 4 ) );
	fish.fill_frames = 30;
	fish.species = species_list;
	fish.species_files = files.slice();

	fish.draw_groups = [];
	for ( let s = 0; s < species_list.length; s++ ) {
		fish.draw_groups.push( await createResource( device, 'bind_group', {
			label: 'fish draw',
			pipeline: fish.draw_pipeline,
			bindings: {
				0: fish.renderer.frame_buffer,
				1: fish.draw_buffers[ s ],
				2: fish.mesh_buffer,
				3: fish.species_buffer,
				4: fish.fish_buffer,
				5: fish.list_buffer,
				6: fish.renderer.irradiance_buffer,
				7: fish.renderer.transmittance_lut,
				8: fish.renderer.lut_sampler,
				9: fish.renderer.cloud_shadow_map,
				10: fish.renderer.caustics_buffer,
				11: fish.renderer.caustics_map,
				12: fish.renderer.caustics_sampler,
				13: fish.material_buffer,
			},
		} ) );
	}
}

// The simulation: schools freed and spawned around the camera, fish moved, draw lists made.
// Needs the terrain heights, so it waits until they exist (its bind group is made again when the
// terrain's height texture is replaced).
export async function encodeFish( encoder, fish, settings, camera_position, time, dt ) {
	const terrain = fish.terrain;
	if ( !terrain.height_texture || !fish.draw_groups ) {
		return;
	}
	if ( fish.bound_height !== terrain.height_texture ) {
		fish.bound_height = terrain.height_texture;
		const bindings = {
			0: fish.sim_buffer,
			1: fish.species_buffer,
			2: fish.fish_buffer,
			3: fish.school_buffer,
			4: fish.count_buffer,
			5: fish.list_buffer,
			6: fish.args_buffer,
			7: terrain.info_buffer,
			8: terrain.height_texture,
			9: fish.cell_count_buffer,
			10: fish.cell_start_buffer,
			11: fish.sorted_buffer,
			12: fish.fish_cell_buffer,
			13: fish.spawner_buffer,
			14: fish.spawner_count_buffer,
			15: terrain.mask_b,
		};
		fish.sim_groups = {
			schools: await createResource( fish.device, 'bind_group', { label: 'fish schools', pipeline: fish.schools_pipeline, bindings: bindings, storage: SIM_STORAGE.schools } ),
			grid: await createResource( fish.device, 'bind_group', { label: 'fish grid', pipeline: fish.count_pipeline, bindings: bindings, storage: SIM_STORAGE.grid } ),
			move: await createResource( fish.device, 'bind_group', { label: 'fish move', pipeline: fish.fish_pipeline, bindings: bindings, storage: SIM_STORAGE.move } ),
		};
	}
	fish.frame++;
	// at the start, and after the camera jumps (more than 20 m in a frame), schools may spawn
	// anywhere near the camera for a while, so the water there is not empty
	const last = fish.last_camera;
	if ( !last || Math.hypot( camera_position[ 0 ] - last[ 0 ], camera_position[ 2 ] - last[ 2 ] ) > 20 ) {
		fish.fill_frames = 30;
	}
	fish.last_camera = [ camera_position[ 0 ], camera_position[ 1 ], camera_position[ 2 ] ];
	const fill = fish.fill_frames > 0 ? 1 : 0;
	fish.fill_frames = Math.max( fish.fill_frames - 1, 0 );
	const max_fish = settings.show ? Math.min( settings.max_fish, MAX_FISH ) : 0;
	fish.device.queue.writeBuffer( fish.sim_buffer, 0, new Float32Array( [
		camera_position[ 0 ], camera_position[ 1 ], camera_position[ 2 ], Math.min( dt, 0.05 ),
		Math.floor( max_fish / BLOCK_SIZE ), settings.spawn_inner, settings.spawn_outer, settings.despawn,
		fish.species.length, fish.frame, time, fill,
		fish.spawner_count, fish.frame % 2, 0, 0,
	] ) );
	const pass = encoder.beginComputePass( { label: 'fish simulation' } );
	pass.setBindGroup( 0, fish.sim_groups.schools );
	pass.setPipeline( fish.clear_pipeline );
	pass.dispatchWorkgroups( GRID_CELLS / 64 );
	pass.setPipeline( fish.schools_pipeline );
	pass.dispatchWorkgroups( Math.ceil( MAX_FISH / BLOCK_SIZE / 64 ) );
	pass.setBindGroup( 0, fish.sim_groups.grid );
	pass.setPipeline( fish.count_pipeline );
	pass.dispatchWorkgroups( MAX_FISH / 64 );
	pass.setPipeline( fish.offsets_pipeline );
	pass.dispatchWorkgroups( 1 );
	pass.setPipeline( fish.sort_pipeline );
	pass.dispatchWorkgroups( MAX_FISH / 64 );
	pass.setBindGroup( 0, fish.sim_groups.move );
	pass.setPipeline( fish.fish_pipeline );
	pass.dispatchWorkgroups( Math.ceil( MAX_FISH / 64 ) );
	pass.setBindGroup( 0, fish.sim_groups.schools );
	pass.setPipeline( fish.args_pipeline );
	pass.dispatchWorkgroups( 1 );
	pass.end();
}

// Each species' live fish, one indirect draw each, in the scene pass.
export function drawFish( pass, fish, settings ) {
	if ( !settings.show || !fish.sim_groups || !fish.draw_groups ) {
		return;
	}
	pass.setPipeline( fish.draw_pipeline );
	for ( let s = 0; s < fish.species.length; s++ ) {
		pass.setBindGroup( 0, fish.draw_groups[ s ] );
		pass.drawIndirect( fish.args_buffer, s * 16 );
	}
}
