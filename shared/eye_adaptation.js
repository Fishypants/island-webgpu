// ---------------------------------------------------------------------------
// Eye adaptation (shaders/post/eye_adaptation.wgsl): the exposure slowly follows how bright the view
// is. It opens up in the shade of the trees, and closes a little when looking at the glitter on the sea.
// The result is an offset in stops in renderer.eye_buffer, which the final pass adds to its own
// exposure (time of day, depth under the water, the Exposure slider). Zero, as in the editors: no change.
//
// Usage:
//	const eye = await createEyeAdaptation( device, renderer );
//	await encodeEyeAdaptation( encoder, eye, settings.eye, dt );   // after the TAA, before the final pass
// ---------------------------------------------------------------------------

import { createResource } from './gpu/resources.js';
import { loadShaderSource } from './gpu/shader_loader.js';

export const EYE_DEFAULTS = {
	on: true,
	strength: 1,              // 0 = none .. 1 = every view ends up equally bright, within the limits
	seconds_to_bright: 2,     // time to get used to a brighter view
	seconds_to_dark: 2,       // and to a darker one
	darkest: -1.0,            // limits, in stops: how far it may darken the picture
	brightest: 1.5,           // and brighten it
};

export async function createEyeAdaptation( device, renderer ) {
	const module = await createResource( device, 'shader', { label: 'eye_adaptation.wgsl', code: await loadShaderSource( 'post/eye_adaptation.wgsl' ) } );
	return {
		device: device,
		renderer: renderer,
		pipeline: await createResource( device, 'compute_pipeline', { label: 'eye adaptation', module: module, entry: 'cs_adapt' } ),
		buffer: await createResource( device, 'buffer', { label: 'eye adaptation settings', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } ),
		group: null,
		picture: null,     // the picture the group was made for
		was_on: false,
	};
}

export async function encodeEyeAdaptation( encoder, eye, settings, dt ) {
	const device = eye.device;
	const renderer = eye.renderer;
	if ( !settings.on ) {
		// back to the plain exposure, once
		if ( eye.was_on ) {
			device.queue.writeBuffer( renderer.eye_buffer, 0, new Float32Array( 4 ) );
			eye.was_on = false;
		}
		return;
	}
	eye.was_on = true;
	if ( eye.picture !== renderer.picture ) {
		eye.picture = renderer.picture;
		eye.group = await createResource( device, 'bind_group', {
			label: 'eye adaptation',
			pipeline: eye.pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: eye.buffer,
				2: renderer.picture,
				3: renderer.irradiance_buffer,
				4: renderer.transmittance_lut,
				5: renderer.lut_sampler,
				6: renderer.water_level,
				7: renderer.eye_buffer,
			},
		} );
	}
	// how much of the way to go this frame: 95 % is done after the set time, at any frame rate
	const part = ( seconds ) => 1 - Math.exp( -3 * dt / Math.max( seconds, 0.01 ) );
	// Eye in eye_adaptation.wgsl
	device.queue.writeBuffer( eye.buffer, 0, new Float32Array( [
		settings.strength, settings.darkest, settings.brightest, part( settings.seconds_to_bright ),
		part( settings.seconds_to_dark ), 0, 0, 0,
	] ) );
	const pass = encoder.beginComputePass( { label: 'eye adaptation' } );
	pass.setPipeline( eye.pipeline );
	pass.setBindGroup( 0, eye.group );
	pass.dispatchWorkgroups( 1 );
	pass.end();
}
