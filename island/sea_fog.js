// ---------------------------------------------------------------------------
// Sea fog: a low fog bank out on the water that melts the horizon into the sky
// (shared/shaders/sky/sea_fog.wgsl). The haze is the air everywhere; this lies on the sea only.
// Settings (Scene tab, Sea fog): on, visibility (metres into the fog until almost nothing is left to
// see), clear (metres: radius of the circle around the island that is free of it), height (metres: how fast it thins out going up),
// brightness (x the colour of the sky at the horizon).
//
// Usage:
//	const sea_fog = await createSeaFog( device, renderer );
//	await encodeSeaFog( encoder, sea_fog, settings.sea_fog )   // after the clouds
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT } from '../shared/renderer.js';

export const SEA_FOG_DEFAULTS = {
	on: true,
	visibility: 5000,
	clear: 340,
	height: 200,
	brightness: 1.5,
};

export async function createSeaFog( device, renderer ) {
	const module = await createResource( device, 'shader', { label: 'sea_fog.wgsl', code: await loadShaderSource( 'sky/sea_fog.wgsl' ) } );
	return {
		device: device,
		renderer: renderer,
		pipeline: await createResource( device, 'render_pipeline', { label: 'sea fog', module: module, target_format: HDR_FORMAT, blend: 'premultiplied' } ),
		buffer: await createResource( device, 'buffer', { label: 'sea fog', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } ),
		group: null,
		bound_depth: null,   // the depth texture the bind group holds (a new one after a resize)
	};
}

// Blends the fog over the scene.
export async function encodeSeaFog( encoder, sea_fog, settings ) {
	if ( !settings.on ) {
		return;
	}
	const renderer = sea_fog.renderer;
	if ( sea_fog.bound_depth !== renderer.depth_target ) {
		sea_fog.bound_depth = renderer.depth_target;
		sea_fog.group = await createResource( sea_fog.device, 'bind_group', {
			label: 'sea fog',
			pipeline: sea_fog.pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: sea_fog.buffer,
				2: renderer.transmittance_lut,
				3: renderer.multiscatter_lut,
				4: renderer.lut_sampler,
				5: renderer.depth_target,
				6: renderer.water_level,
			},
		} );
	}
	// 5 % of the light is left after the visibility distance: exp( -3 )
	sea_fog.device.queue.writeBuffer( sea_fog.buffer, 0, new Float32Array( [ 3 / settings.visibility, settings.clear, settings.height, settings.brightness ] ) );
	const pass = encoder.beginRenderPass( {
		label: 'sea fog',
		colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
	} );
	pass.setPipeline( sea_fog.pipeline );
	pass.setBindGroup( 0, sea_fog.group );
	pass.draw( 3 );
	pass.end();
}
