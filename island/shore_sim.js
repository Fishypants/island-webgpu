// ---------------------------------------------------------------------------
// Shore simulation: shallow water with momentum over the terrain square
// (shared/shaders/ocean/shore_sim.wgsl): a band along the coast fed by the open sea. Gives the
// bores, the swash up the sand and the backwash down it (following the real ground), and the foam
// the breaking water makes; the water surface reads its output and foam maps.
// Owned by the ocean (island/ocean.js): created with it, stepped in encodeOceanSimulation.
//
// The state (water depth per cell, velocity per cell face) is kept twice, A and B. Each step reads
// one copy and writes the other, then the next step goes the other way (ping-pong).
//
// Usage:
//	const sim = await createShoreSim( device, terrain, ocean );
//	resetShoreSim( sim )                                     // after the terrain changed: read the ground again
//	encodeShoreSim( encoder, sim, settings, frame_time )     // each frame
//	sim.output                                               // rgba16float: surface height, velocity x / z, depth
//	sim.foam_output                                          // rgba8unorm: foam amount, fresh foam, place on the wave
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { TERRAIN_SIZE } from './terrain.js';

export const SHORE_SIM_SIZE = 1024;      // cells per side (about 0.8 m each over the 800 m terrain)
const PARAM_FLOATS = 12;
const PASSES = [ 'cs_init', 'cs_foam', 'cs_advect', 'cs_height', 'cs_velocity', 'cs_output' ];
// Two layouts, so neither has more than 8 storage buffers (see 'pipeline_layout' in resources.js):
// cs_foam has its own, the other passes share one.
const WATER_STORAGE = [ 7, 8, 9, 10, 11, 12, 13, 18 ];
const FOAM_STORAGE = [ 7, 8, 10, 12, 17, 18 ];

export async function createShoreSim( device, terrain, ocean ) {
	const n = SHORE_SIM_SIZE;
	const sim = {
		device: device,
		terrain: terrain,
		ocean: ocean,
		size: n,
		groups: null,            // [ A -> B, B -> A ], each { water, foam }
		current: 0,              // which group the next step uses (0: read A, write B)
		bound_height: null,
		needs_reset: true,
	};
	const storage = async ( label, count ) => {
		return createResource( device, 'buffer', { label: 'shore sim ' + label, size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST } );
	};
	sim.params = await createResource( device, 'buffer', { label: 'shore sim params', size: PARAM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	sim.ground = await storage( 'ground', n * n );
	sim.depth = [ await storage( 'depth A', n * n ), await storage( 'depth B', n * n ) ];
	sim.vel_x = [ await storage( 'x velocity A', ( n + 1 ) * n ), await storage( 'x velocity B', ( n + 1 ) * n ) ];
	sim.vel_z = [ await storage( 'z velocity A', n * ( n + 1 ) ), await storage( 'z velocity B', n * ( n + 1 ) ) ];
	sim.foam = [ await storage( 'foam A', n * n * 4 ), await storage( 'foam B', n * n * 4 ) ];   // four floats per cell
	sim.foam_output = await createResource( device, 'texture', {
		label: 'shore sim foam',
		width: n,
		height: n,
		format: 'rgba8unorm',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
	} );
	sim.output = await createResource( device, 'texture', {
		label: 'shore sim output',
		width: n,
		height: n,
		format: 'rgba16float',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
	} );
	const module = await createResource( device, 'shader', { label: 'shore_sim.wgsl', code: await loadShaderSource( 'ocean/shore_sim.wgsl' ) } );
	const bindings = [
		'uniform', 'uniform', 'uniform', 'unfilterable_texture', 'texture', 'sampler', 'uniform',
		'storage', 'storage', 'storage', 'storage', 'storage', 'storage', 'storage',
		'storage_texture:rgba16float', 'texture:2d-array', 'sampler',
		'storage', 'storage', 'storage_texture:rgba8unorm',
	];
	const water_layout = await createResource( device, 'pipeline_layout', { label: 'shore sim water', bindings: bindings, storage: WATER_STORAGE } );
	const foam_layout = await createResource( device, 'pipeline_layout', { label: 'shore sim foam', bindings: bindings, storage: FOAM_STORAGE } );
	sim.pipelines = {};
	for ( const entry of PASSES ) {
		const layout = entry === 'cs_foam' ? foam_layout : water_layout;
		sim.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: 'shore sim ' + entry, module: module, entry: entry, layout: layout } );
	}
	return sim;
}

// Read the ground again and refill the sea (after the terrain was regenerated).
export function resetShoreSim( sim ) {
	sim.needs_reset = true;
}

// Steps the simulation for this frame. settings: sim_substeps, sim_friction, sim_speed, sim_break_damping,
// sim_foam_emit, sim_foam_fade, sim_backwash_life, sim_foam_dissipate
// (how fast the simulation runs compared with real time: above 1 it is quicker and snappier).
export function encodeShoreSim( encoder, sim, settings, frame_time ) {
	const terrain = sim.terrain;
	const ocean = sim.ocean;
	if ( !terrain.height_texture ) {
		return;
	}
	// the bind groups hold the terrain heights: build new ones when the terrain made new textures
	if ( sim.bound_height !== terrain.height_texture ) {
		sim.bound_height = terrain.height_texture;
		sim.groups = null;
		sim.needs_reset = true;
		const height_texture = terrain.height_texture;
		const make = async ( from, to ) => {
			const label = 'shore sim ' + ( from === 0 ? 'A -> B' : 'B -> A' );
			const bindings = {
				0: ocean.renderer.frame_buffer,
				1: ocean.render_buffer,
				2: terrain.info_buffer,
				3: height_texture,
				4: ocean.shore_map,
				5: ocean.renderer.lut_sampler,
				6: sim.params,
				7: sim.ground,
				8: sim.depth[ from ],
				9: sim.depth[ to ],
				10: sim.vel_x[ from ],
				11: sim.vel_x[ to ],
				12: sim.vel_z[ from ],
				13: sim.vel_z[ to ],
				14: sim.output,
				15: ocean.displacement,
				16: ocean.sampler,
				17: sim.foam[ from ],
				18: sim.foam[ to ],
				19: sim.foam_output,
			};
			return {
				water: await createResource( sim.device, 'bind_group', { label: label + ' water', pipeline: sim.pipelines.cs_advect, bindings: bindings, storage: WATER_STORAGE } ),
				foam: await createResource( sim.device, 'bind_group', { label: label + ' foam', pipeline: sim.pipelines.cs_foam, bindings: bindings, storage: FOAM_STORAGE } ),
			};
		};
		Promise.all( [ make( 0, 1 ), make( 1, 0 ) ] ).then( ( groups ) => {
			if ( sim.bound_height === height_texture ) {
				sim.groups = groups;
			}
		} );
	}
	if ( !sim.groups ) {
		return;
	}
	const substeps = Math.max( 1, Math.round( settings.sim_substeps ) );
	const dt = Math.min( frame_time, 1 / 30 ) * settings.sim_speed / substeps;
	const cell = TERRAIN_SIZE / SHORE_SIM_SIZE;
	const data = new ArrayBuffer( PARAM_FLOATS * 4 );
	new Uint32Array( data, 0, 1 )[ 0 ] = SHORE_SIM_SIZE;
	new Float32Array( data, 4, 8 ).set( [ cell, dt, settings.sim_friction, settings.sim_break_damping, settings.sim_foam_emit, settings.sim_foam_fade, settings.sim_backwash_life, settings.sim_foam_dissipate ] );
	sim.device.queue.writeBuffer( sim.params, 0, data );

	const cells = Math.ceil( SHORE_SIM_SIZE / 8 );           // one thread per cell
	const faces = Math.ceil( ( SHORE_SIM_SIZE + 1 ) / 8 );   // one thread per face (one more each way)
	if ( sim.needs_reset ) {
		// no foam (cs_init resets the rest)
		encoder.clearBuffer( sim.foam[ 0 ] );
		encoder.clearBuffer( sim.foam[ 1 ] );
	}
	const pass = encoder.beginComputePass( { label: 'shore simulation' } );
	if ( sim.needs_reset ) {
		pass.setBindGroup( 0, sim.groups[ 0 ].water );
		pass.setPipeline( sim.pipelines.cs_init );
		pass.dispatchWorkgroups( faces, faces );
		sim.current = 0;
		sim.needs_reset = false;
	}
	for ( let step = 0; step < substeps; step++ ) {
		pass.setBindGroup( 0, sim.groups[ sim.current ].foam );
		pass.setPipeline( sim.pipelines.cs_foam );
		pass.dispatchWorkgroups( cells, cells );
		pass.setBindGroup( 0, sim.groups[ sim.current ].water );
		pass.setPipeline( sim.pipelines.cs_advect );
		pass.dispatchWorkgroups( faces, faces );
		pass.setPipeline( sim.pipelines.cs_height );
		pass.dispatchWorkgroups( cells, cells );
		pass.setPipeline( sim.pipelines.cs_velocity );
		pass.dispatchWorkgroups( faces, faces );
		// the copy just written is read by the next step
		if ( step < substeps - 1 ) {
			sim.current = 1 - sim.current;
		}
	}
	// the map the water surface reads, from the copy written last
	pass.setPipeline( sim.pipelines.cs_output );
	pass.dispatchWorkgroups( cells, cells );
	pass.end();
	sim.current = 1 - sim.current;
}
