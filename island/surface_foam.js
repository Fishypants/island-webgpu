// ---------------------------------------------------------------------------
// Surface foam particles: small clumps of bubbles riding the water near the camera
// (shared/shaders/surface_foam/surface_foam_sim.wgsl, surface_foam_render.wgsl), on top of
// the foam patterns, for close-up detail. Owned by the ocean (island/ocean.js): created
// with it, stepped in encodeOceanSimulation and drawn in drawOcean, after the water.
//
// A fixed pool of SURFACE_FOAM_SLOTS particles that lives in a window around the camera: each
// is carried by the shore simulation's water and kept on its surface; when it dies or leaves
// the window it is placed again at a random spot near the camera, with a chance that follows
// the foam the simulation carries there. The count slider uses only the first slots.
// The look comes from a grayscale image of 2 x 2 bubble clumps (SURFACE_FOAM_TEXTURE).
//
// Usage:
//	const foam = await createSurfaceFoam( device, renderer, terrain, ocean );
//	encodeSurfaceFoam( encoder, foam, settings, frame_time )   // after the shore simulation
//	drawSurfaceFoam( pass, foam )                              // in the overlay pass, after the water
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, DEPTH_FORMAT } from '../shared/renderer.js';

export const SURFACE_FOAM_SLOTS = 262144;                   // the most particles the count slider allows
export const SURFACE_FOAM_TEXTURE = 'assets/textures/foam_bits.png';
const PARTICLE_BYTES = 32;                                  // surface_foam_params.wgsl FoamParticle
const PARAM_FLOATS = 12;                                    // surface_foam_params.wgsl SurfaceFoamParams

export async function createSurfaceFoam( device, renderer, terrain, ocean ) {
	const foam = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		ocean: ocean,
		enabled: false,
		count: 0,
		frame: 0,
		sim_group: null,
		render_group: null,
		bound_height: null,     // what the bind groups were made with (rebuilt when these change)
		bound_depth: null,
	};
	foam.particles = await createResource( device, 'buffer', { label: 'surface foam particles', size: SURFACE_FOAM_SLOTS * PARTICLE_BYTES, usage: GPUBufferUsage.STORAGE } );
	foam.params = await createResource( device, 'buffer', { label: 'surface foam params', size: PARAM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	foam.texture = await createResource( device, 'image_texture', { label: 'surface foam', url: SURFACE_FOAM_TEXTURE } );
	foam.sampler = await createResource( device, 'sampler', { label: 'surface foam', filter: 'linear', address: 'clamp-to-edge', anisotropy: 8 } );
	const sim_module = await createResource( device, 'shader', { label: 'surface_foam_sim.wgsl', code: await loadShaderSource( 'surface_foam/surface_foam_sim.wgsl' ) } );
	foam.update_pipeline = await createResource( device, 'compute_pipeline', { label: 'surface foam update', module: sim_module, entry: 'cs_update' } );
	// drawn with the depth test (wave crests in front hide them), without writing depth
	const render_module = await createResource( device, 'shader', { label: 'surface_foam_render.wgsl', code: await loadShaderSource( 'surface_foam/surface_foam_render.wgsl' ) } );
	foam.render_pipeline = await createResource( device, 'render_pipeline', {
		label: 'surface foam',
		module: render_module,
		target_format: HDR_FORMAT,
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: false,
		blend: 'premultiplied',
	} );
	return foam;
}

// Moves and places the particles for this frame. settings: the ocean settings (surface_foam_*
// values, shore_band); frame_time in seconds.
export function encodeSurfaceFoam( encoder, foam, settings, frame_time ) {
	foam.enabled = settings.surface_foam && settings.shore_waves;
	foam.count = Math.min( Math.round( settings.surface_foam_count * 1024 ), SURFACE_FOAM_SLOTS );
	if ( !foam.enabled || foam.count <= 0 ) {
		return;
	}
	const terrain = foam.terrain;
	const ocean = foam.ocean;
	const renderer = foam.renderer;
	if ( !terrain.height_texture ) {
		return;
	}
	// bind groups: made again when the terrain or the screen-sized depth copy were replaced
	if ( foam.bound_height !== terrain.height_texture || foam.bound_depth !== renderer.scene_depth_copy ) {
		foam.bound_height = terrain.height_texture;
		foam.bound_depth = renderer.scene_depth_copy;
		foam.sim_group = null;
		foam.render_group = null;
		const depth = renderer.scene_depth_copy;
		Promise.all( [
			createResource( foam.device, 'bind_group', {
				label: 'surface foam update',
				pipeline: foam.update_pipeline,
				bindings: {
					0: renderer.frame_buffer,
					1: foam.params,
					2: foam.particles,
					3: ocean.shore_sim.output,
					4: ocean.shore_sim.foam_output,
					5: renderer.lut_sampler,
					6: terrain.info_buffer,
					7: ocean.shore_map,
				},
			} ),
			createResource( foam.device, 'bind_group', {
				label: 'surface foam',
				pipeline: foam.render_pipeline,
				bindings: {
					0: renderer.frame_buffer,
					1: foam.params,
					2: foam.particles,
					3: foam.texture,
					4: foam.sampler,
					5: ocean.shore_sim.output,
					6: ocean.shore_sim.foam_output,
					7: renderer.lut_sampler,
					8: terrain.info_buffer,
					9: depth,
					10: renderer.transmittance_lut,
					11: renderer.irradiance_buffer,
				},
			} ),
		] ).then( ( groups ) => {
			if ( foam.bound_depth === depth ) {
				foam.sim_group = groups[ 0 ];
				foam.render_group = groups[ 1 ];
			}
		} );
	}
	if ( !foam.sim_group ) {
		return;
	}
	// settings (surface_foam_params.wgsl SurfaceFoamParams)
	foam.frame += 1;
	const data = new ArrayBuffer( PARAM_FLOATS * 4 );
	const floats = new Float32Array( data );
	const uints = new Uint32Array( data );
	floats[ 0 ] = Math.min( frame_time, 1 / 20 );
	uints[ 1 ] = foam.count;
	floats.set( [ settings.surface_foam_radius, settings.surface_foam_density, settings.surface_foam_life, settings.surface_foam_size_min ], 2 );
	floats.set( [ settings.surface_foam_size_max, settings.surface_foam_follow, settings.surface_foam_opacity, settings.surface_foam_sharpness ], 6 );
	floats[ 10 ] = settings.shore_band;
	uints[ 11 ] = foam.frame;
	foam.device.queue.writeBuffer( foam.params, 0, data );

	const pass = encoder.beginComputePass( { label: 'surface foam' } );
	pass.setBindGroup( 0, foam.sim_group );
	pass.setPipeline( foam.update_pipeline );
	pass.dispatchWorkgroups( Math.ceil( foam.count / 64 ) );
	pass.end();
}

// Draws the particles (in the overlay pass, after the water surface).
export function drawSurfaceFoam( pass, foam ) {
	if ( !foam.enabled || !foam.render_group || foam.count <= 0 ) {
		return;
	}
	pass.setPipeline( foam.render_pipeline );
	pass.setBindGroup( 0, foam.render_group );
	pass.draw( 6, foam.count );
}
