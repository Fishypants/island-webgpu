// ---------------------------------------------------------------------------
// The lens flare of the sun (shaders/post/flare.wgsl): drawn into a picture of half the screen's size,
// which the final pass adds to the scene. Used by shared/lens.js.
//
// Usage:
//	const flare = await createLensFlare( device, renderer );
//	await makeLensFlareTargets( flare );                 // when the screen's size changed; sets renderer.flare_map
//	encodeLensFlare( encoder, flare, settings );         // each frame, after the scene
// ---------------------------------------------------------------------------

import { createResource } from './gpu/resources.js';
import { loadShaderSource } from './gpu/shader_loader.js';
import { HDR_FORMAT } from './renderer.js';

export async function createLensFlare( device, renderer ) {
	const flare = {
		device: device,
		renderer: renderer,
		texture: null,
		view: null,
		sun_group: null,
		draw_group: null,
	};
	const module = await createResource( device, 'shader', { label: 'flare.wgsl', code: await loadShaderSource( 'post/flare.wgsl' ) } );
	flare.sun_pipeline = await createResource( device, 'compute_pipeline', { label: 'flare sun', module: module, entry: 'cs_sun' } );
	flare.draw_pipeline = await createResource( device, 'render_pipeline', { label: 'lens flare', module: module, target_format: HDR_FORMAT } );
	flare.settings_buffer = await createResource( device, 'buffer', { label: 'flare settings', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	flare.sun_buffer = await createResource( device, 'buffer', { label: 'flare sun', size: 48, usage: GPUBufferUsage.STORAGE } );
	flare.draw_group = await createResource( device, 'bind_group', { label: 'lens flare', pipeline: flare.draw_pipeline, bindings: { 0: renderer.frame_buffer, 1: flare.settings_buffer, 3: flare.sun_buffer } } );
	return flare;
}

export async function makeLensFlareTargets( flare ) {
	const renderer = flare.renderer;
	const old = flare.texture;
	const width = Math.max( 1, renderer.output_size[ 0 ] >> 1 );
	const height = Math.max( 1, renderer.output_size[ 1 ] >> 1 );
	flare.texture = await createResource( flare.device, 'texture', { label: 'lens flare', width: width, height: height, format: HDR_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING } );
	flare.view = flare.texture.createView();
	flare.sun_group = await createResource( flare.device, 'bind_group', {
		label: 'flare sun',
		pipeline: flare.sun_pipeline,
		bindings: {
			0: renderer.frame_buffer,
			1: flare.settings_buffer,
			2: flare.sun_buffer,
			4: renderer.depth_target,
			5: renderer.cloud_shadow_map,
			6: renderer.transmittance_lut,
			7: renderer.lut_sampler,
			8: renderer.water_level,
		},
	} );
	renderer.flare_map = flare.texture;
	if ( old ) {
		old.destroy();
	}
}

export function encodeLensFlare( encoder, flare, settings ) {
	// FlareSettings in flare.wgsl
	flare.device.queue.writeBuffer( flare.settings_buffer, 0, new Float32Array( [
		settings.flare, settings.flare_circles, settings.flare_streak, settings.flare_starburst,
		settings.flare_edge, settings.flare_veil, flare.renderer.jitter[ 0 ], flare.renderer.jitter[ 1 ],
	] ) );
	const sun_pass = encoder.beginComputePass( { label: 'flare sun' } );
	sun_pass.setPipeline( flare.sun_pipeline );
	sun_pass.setBindGroup( 0, flare.sun_group );
	sun_pass.dispatchWorkgroups( 1 );
	sun_pass.end();
	// (the shader leaves the picture empty while the sun is hidden)
	const pass = encoder.beginRenderPass( { label: 'lens flare', colorAttachments: [ { view: flare.view, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ] } ] } );
	pass.setPipeline( flare.draw_pipeline );
	pass.setBindGroup( 0, flare.draw_group );
	pass.draw( 3 );
	pass.end();
}
