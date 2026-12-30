// ---------------------------------------------------------------------------
// Scale reference box: a yellow box standing on the terrain, to judge the size of things against
// a person (shared/shaders/debug/scale_box.wgsl). The world is in metres; the default box is a
// person's size (1 x 6 x 2 feet: 0.30 x 1.83 x 0.61 m). Settings (Display tab, Scale reference):
// show, x, z, yaw (degrees, as the camera's), size_x, size_y (height), size_z (metres).
//
// Usage:
//	const scale_box = await createScaleBox( device, renderer, terrain );
//	drawScaleBox( scene_pass, scale_box, settings.scale_box )   // in the scene pass
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, DEPTH_FORMAT } from '../shared/renderer.js';

const FEET = 0.3048;

export const SCALE_BOX_DEFAULTS = {
	show: false,
	x: -18.8,
	z: 128.0,
	yaw: -506.6,
	size_x: 1 * FEET,
	size_y: 6 * FEET,
	size_z: 2 * FEET,
};

export async function createScaleBox( device, renderer, terrain ) {
	const module = await createResource( device, 'shader', { label: 'scale_box.wgsl', code: await loadShaderSource( 'debug/scale_box.wgsl' ) } );
	const scale_box = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		group: null,
		bound_height: null,
	};
	scale_box.pipeline = await createResource( device, 'render_pipeline', {
		label: 'scale box',
		module: module,
		target_format: HDR_FORMAT,
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: true,
	} );
	scale_box.buffer = await createResource( device, 'buffer', { label: 'scale box', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	return scale_box;
}

// Draws the box (when shown) into the scene pass. The bind group holds the terrain heights, so it
// is made again when the terrain's height texture is replaced (and skipped until ready).
export function drawScaleBox( pass, scale_box, settings ) {
	const terrain = scale_box.terrain;
	if ( !settings.show || !terrain.height_texture ) {
		return;
	}
	if ( scale_box.bound_height !== terrain.height_texture ) {
		scale_box.bound_height = terrain.height_texture;
		scale_box.group = null;
		createResource( scale_box.device, 'bind_group', {
			label: 'scale box',
			pipeline: scale_box.pipeline,
			bindings: {
				0: scale_box.renderer.frame_buffer,
				1: scale_box.buffer,
				2: terrain.info_buffer,
				3: terrain.height_texture,
				4: scale_box.renderer.irradiance_buffer,
			},
		} ).then( ( group ) => {
			if ( scale_box.bound_height === terrain.height_texture ) {
				scale_box.group = group;
			}
		} );
	}
	if ( !scale_box.group ) {
		return;
	}
	const data = new Float32Array( [ settings.x, settings.z, settings.yaw * Math.PI / 180, 0, settings.size_x, settings.size_y, settings.size_z, 0 ] );
	scale_box.device.queue.writeBuffer( scale_box.buffer, 0, data );
	pass.setPipeline( scale_box.pipeline );
	pass.setBindGroup( 0, scale_box.group );
	pass.draw( 36 );
}
