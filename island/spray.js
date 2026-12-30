// ---------------------------------------------------------------------------
// Spray particles thrown up where waves break on the shore
// (shared/shaders/spray/spray_sim.wgsl, spray_render.wgsl). Owned by the ocean
// (island/ocean.js): created with it, stepped in encodeOceanSimulation and drawn
// in drawOcean, right after the water surface.
//
// One system, used twice: the spray itself ('spray') and the fine mist blown up and off the
// waves ('mist'). Each instance has a name, which picks its settings ('<name>_life',
// '<name>_opacity', ... in the ocean settings) and its own texture, buffer and bind groups.
// Both emit from the same places (the same test and the same random points each frame).
//
// Particles live in one GPU buffer of SPRAY_SLOTS slots, the first <name>_count thousand of them
// used as a ring: new ones take the next slots (an atomic counter in the emit pass), so the oldest
// are reused first. Where to emit comes from the shore simulation: random points around the camera
// are tried each frame, and those on a steep, foamy wave front make particles centred on the water
// surface. The look comes from a grayscale image of 2 x 2 variants.
//
// Usage:
//	const spray = await createSpray( device, renderer, terrain, ocean, 'spray', 'assets/textures/spray.png' );
//	encodeSpray( encoder, spray, settings, frame_time )   // after the shore simulation
//	drawSpray( pass, spray )                              // in the overlay pass, after the water
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, DEPTH_FORMAT } from '../shared/renderer.js';

export const SPRAY_SLOTS = 262144;                     // the most particles the count slider allows
const PARTICLE_BYTES = 64;                             // spray_params.wgsl Particle
const PARAM_FLOATS = 28;                               // spray_params.wgsl SprayParams
const EMIT_RADIUS = 300;                               // metres around the camera where spray is made

export async function createSpray( device, renderer, terrain, ocean, name, texture_url ) {
	const spray = {
		name: name,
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
	spray.particles = await createResource( device, 'buffer', { label: `${ name } particles`, size: SPRAY_SLOTS * PARTICLE_BYTES, usage: GPUBufferUsage.STORAGE } );
	spray.counter = await createResource( device, 'buffer', { label: `${ name } next slot`, size: 4, usage: GPUBufferUsage.STORAGE } );
	spray.params = await createResource( device, 'buffer', { label: `${ name } params`, size: PARAM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	spray.texture = await createResource( device, 'image_texture', { label: name, url: texture_url } );
	spray.sampler = await createResource( device, 'sampler', { label: 'spray', filter: 'linear', address: 'clamp-to-edge', anisotropy: 4 } );

	// simulation: one layout shared by both passes, so one bind group serves them
	const sim_module = await createResource( device, 'shader', { label: 'spray_sim.wgsl', code: await loadShaderSource( 'spray/spray_sim.wgsl' ) } );
	const layout = await createResource( device, 'pipeline_layout', {
		label: 'spray sim',
		bindings: [
			'uniform', 'uniform', 'storage', 'storage', 'texture', 'texture', 'sampler', 'uniform', 'texture',
			'unfilterable_texture', 'uniform', 'depth_texture:2d-array', 'comparison_sampler', 'unfilterable_texture',
		],
	} );
	spray.emit_pipeline = await createResource( device, 'compute_pipeline', { label: 'spray emit', module: sim_module, entry: 'cs_emit', layout: layout } );
	spray.update_pipeline = await createResource( device, 'compute_pipeline', { label: 'spray update', module: sim_module, entry: 'cs_update', layout: layout } );

	// drawing: no depth test against the water (the particles fade into it themselves)
	const render_module = await createResource( device, 'shader', { label: 'spray_render.wgsl', code: await loadShaderSource( 'spray/spray_render.wgsl' ) } );
	spray.render_pipeline = await createResource( device, 'render_pipeline', {
		label: 'spray',
		module: render_module,
		target_format: HDR_FORMAT,
		depth_format: DEPTH_FORMAT,
		depth_compare: 'always',
		depth_write: false,
		blend: 'premultiplied',
	} );
	return spray;
}

// Emits and moves the particles for this frame. settings: the ocean settings (spray_* values,
// wind_direction); frame_time in seconds.
export function encodeSpray( encoder, spray, settings, frame_time ) {
	// this system's own settings: '<name>_<key>' (spray_life, mist_life, ...)
	const value = ( key ) => settings[ `${ spray.name }_${ key }` ];
	spray.enabled = settings[ spray.name ] && settings.shore_waves;
	spray.count = Math.max( 1024, Math.min( Math.round( value( 'count' ) * 1024 ), SPRAY_SLOTS ) );
	if ( !spray.enabled ) {
		return;
	}
	const terrain = spray.terrain;
	const ocean = spray.ocean;
	const renderer = spray.renderer;
	if ( !terrain.height_texture ) {
		return;
	}
	// bind groups: made again when the terrain or the screen-sized depth copy were replaced
	if ( spray.bound_height !== terrain.height_texture || spray.bound_depth !== renderer.scene_depth_copy ) {
		spray.bound_height = terrain.height_texture;
		spray.bound_depth = renderer.scene_depth_copy;
		spray.sim_group = null;
		spray.render_group = null;
		const depth = renderer.scene_depth_copy;
		Promise.all( [
			createResource( spray.device, 'bind_group', {
				label: 'spray sim',
				pipeline: spray.emit_pipeline,
				bindings: {
					0: renderer.frame_buffer,
					1: spray.params,
					2: spray.particles,
					3: spray.counter,
					4: ocean.shore_sim.output,
					5: ocean.shore_sim.foam_output,
					6: renderer.lut_sampler,
					7: terrain.info_buffer,
					8: ocean.shore_map,
					9: terrain.height_texture,
					10: renderer.shadows.info_buffer,
					11: renderer.shadows.array_view,
					12: renderer.shadows.sampler,
					13: renderer.cloud_shadow_map,
				},
			} ),
			createResource( spray.device, 'bind_group', {
				label: 'spray',
				pipeline: spray.render_pipeline,
				bindings: {
					0: renderer.frame_buffer,
					1: spray.params,
					2: spray.particles,
					3: spray.texture,
					4: spray.sampler,
					5: ocean.shore_sim.output,
					6: renderer.lut_sampler,
					7: terrain.info_buffer,
					8: depth,
					9: renderer.transmittance_lut,
					10: renderer.irradiance_buffer,
				},
			} ),
		] ).then( ( groups ) => {
			if ( spray.bound_depth === depth ) {
				spray.sim_group = groups[ 0 ];
				spray.render_group = groups[ 1 ];
			}
		} );
	}
	if ( !spray.sim_group ) {
		return;
	}
	// settings (spray_params.wgsl SprayParams)
	const dt = Math.min( frame_time, 1 / 20 );
	const tries = Math.round( value( 'emission' ) * 1000 * dt );
	const wind_angle = settings.wind_direction * Math.PI / 180;
	spray.frame += 1;
	const data = new ArrayBuffer( PARAM_FLOATS * 4 );
	const floats = new Float32Array( data );
	const uints = new Uint32Array( data );
	floats[ 0 ] = dt;
	uints[ 1 ] = spray.count;
	uints[ 2 ] = tries;
	floats[ 3 ] = EMIT_RADIUS;
	floats.set( [ value( 'threshold' ), value( 'life' ), value( 'life_random' ), value( 'up' ) ], 4 );
	floats.set( [ value( 'follow' ), value( 'spread' ), value( 'gravity' ), value( 'drag' ) ], 8 );
	floats.set( [ value( 'size_min' ), value( 'size_max' ), value( 'growth' ), value( 'spin' ) ], 12 );
	floats.set( [ value( 'opacity' ), value( 'softness' ), value( 'wind' ) ], 16 );
	uints[ 19 ] = spray.frame;
	floats.set( [ Math.cos( wind_angle ), Math.sin( wind_angle ), value( 'backlight' ), value( 'stick' ) ], 20 );
	floats.set( [ settings.shore_band, value( 'sharpness' ), value( 'shading' ), value( 'wrap' ) ], 24 );
	spray.device.queue.writeBuffer( spray.params, 0, data );

	const pass = encoder.beginComputePass( { label: 'spray' } );
	pass.setBindGroup( 0, spray.sim_group );
	pass.setPipeline( spray.update_pipeline );
	pass.dispatchWorkgroups( Math.ceil( spray.count / 64 ) );
	if ( tries > 0 ) {
		pass.setPipeline( spray.emit_pipeline );
		pass.dispatchWorkgroups( Math.ceil( tries / 64 ) );
	}
	pass.end();
}

// Draws the particles (in the overlay pass, after the water surface).
export function drawSpray( pass, spray ) {
	if ( !spray.enabled || !spray.render_group ) {
		return;
	}
	pass.setPipeline( spray.render_pipeline );
	pass.setBindGroup( 0, spray.render_group );
	pass.draw( 6, spray.count );
}
