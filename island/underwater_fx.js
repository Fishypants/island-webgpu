// ---------------------------------------------------------------------------
// Extras for when the camera is under the water, after the underwater fog (island/ocean.js):
//	- specks hanging in the water (shared/shaders/ocean/specks.wgsl); made up on the GPU from
//	  the instance number, nothing is stored
//	- bubbles rising from vents on the reef (shared/shaders/ocean/bubbles.wgsl), made up the same
//	  way, drawn last (after the blur); they bend the scene behind them, so a copy of the scene
//	  is taken first (into the blur's temporary texture, free again once the blur is done)
//	  The same shader draws the swarm of bubbles dragged under when the camera dives in (when that
//	  was, the GPU knows by itself: ocean/water_level.wgsl)
//	- a blur that softens what is far away, and a slow wobble toward the edges of the screen
//	  (shared/shaders/ocean/underwater_blur.wgsl): across into a temporary texture, then down back
//	  into the scene
// Pixels whose view starts above the water are left alone by both.
// Settings (in the Ocean settings, Underwater frame): specks (count), speck_size (m), speck_rise
// (m/s upward), speck_drift (m/s along the wind), underwater_blur (pixels), blur_start (m), blur_full (m),
// edge_wobble (pixels), wobble_size (fraction of the screen height), wobble_speed, wobble_edge (0..1),
// bubble_vents (vent spots around the camera), bubble_threshold (reef mask 0..1), bubble_bursts and
// bubble_burps (shares of vents), bubble_size_min and bubble_size_max (m across), bubble_rise, bubble_wobble, bubble_refraction,
// bubble_rim, bubble_rim_sharpness, bubble_spot_sharpness, bubble_warp (how far they are pulled out of shape);
// dive_bubbles (how many), dive_bubble_time (s), dive_bubble_size (m, the biggest).
//
// Usage:
//	const underwater_fx = await createUnderwaterFx( device, renderer, ocean, terrain );
//	await encodeUnderwaterFx( encoder, underwater_fx, settings.ocean, camera_height, fov_degrees )   // after encodeUnderwater
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, DEPTH_FORMAT } from '../shared/renderer.js';

const UNDERWATER_CHECK_HEIGHT = 15;    // metres: above this the camera cannot be in the water (as island/ocean.js)

export async function createUnderwaterFx( device, renderer, ocean, terrain ) {
	const fx = {
		device: device,
		renderer: renderer,
		ocean: ocean,
		terrain: terrain,
		bubbles_group: null,
		bubbles_height_texture: null,   // the terrain texture the bubbles' bind group was made with
		specks_group: null,
		blur_temp: null,
		blur_groups: null,
		targets_version: -1,
	};
	// specks: see-through quads over the scene, behind what is in front of them
	const specks_module = await createResource( device, 'shader', { label: 'specks.wgsl', code: await loadShaderSource( 'ocean/specks.wgsl' ) } );
	fx.specks_pipeline = await createResource( device, 'render_pipeline', {
		label: 'specks',
		module: specks_module,
		target_format: HDR_FORMAT,
		blend: 'premultiplied',
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: false,
	} );
	fx.specks_buffer = await createResource( device, 'buffer', { label: 'specks settings', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	fx.specks_group = await createResource( device, 'bind_group', {
		label: 'specks',
		pipeline: fx.specks_pipeline,
		bindings: {
			0: renderer.frame_buffer,
			1: ocean.render_buffer,
			2: fx.specks_buffer,
			3: renderer.water_level,
			4: renderer.irradiance_buffer,
			5: renderer.transmittance_lut,
			6: renderer.lut_sampler,
			7: renderer.cloud_shadow_map,
			8: renderer.caustics_buffer,
			9: renderer.caustics_map,
			10: renderer.caustics_sampler,
		},
	} );
	// bubbles: lenses over the scene (reading a copy of it), behind what is in front of them
	const bubbles_module = await createResource( device, 'shader', { label: 'bubbles.wgsl', code: await loadShaderSource( 'ocean/bubbles.wgsl' ) } );
	fx.bubbles_pipeline = await createResource( device, 'render_pipeline', {
		label: 'bubbles',
		module: bubbles_module,
		target_format: HDR_FORMAT,
		blend: 'premultiplied',
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: false,
	} );
	fx.bubbles_buffer = await createResource( device, 'buffer', { label: 'bubbles settings', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	// the blur: two full screen passes
	const blur_module = await createResource( device, 'shader', { label: 'underwater_blur.wgsl', code: await loadShaderSource( 'ocean/underwater_blur.wgsl' ) } );
	fx.blur_across_pipeline = await createResource( device, 'render_pipeline', { label: 'underwater blur across', module: blur_module, fragment_entry: 'fs_across', target_format: HDR_FORMAT } );
	fx.blur_down_pipeline = await createResource( device, 'render_pipeline', { label: 'underwater blur down', module: blur_module, fragment_entry: 'fs_down', target_format: HDR_FORMAT } );
	fx.blur_buffer = await createResource( device, 'buffer', { label: 'underwater blur settings', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	return fx;
}

// Specks, then the blur, while the camera is low enough to be in the water.
export async function encodeUnderwaterFx( encoder, fx, settings, camera_height, fov_degrees ) {
	if ( camera_height > UNDERWATER_CHECK_HEIGHT ) {
		return;
	}
	const device = fx.device;
	const renderer = fx.renderer;

	// the blur's temporary texture and bind groups: made again when the screen size changes
	if ( fx.targets_version !== renderer.targets_version ) {
		fx.targets_version = renderer.targets_version;
		if ( fx.blur_temp ) {
			fx.blur_temp.destroy();
		}
		fx.blur_temp = await createResource( device, 'texture', {
			label: 'underwater blur temp',
			width: renderer.size[ 0 ],
			height: renderer.size[ 1 ],
			format: HDR_FORMAT,
			usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
		} );
		fx.bubbles_height_texture = null;   // its bind group reads blur_temp: made again below
		const blur_bindings = ( source ) => ( { 0: renderer.frame_buffer, 1: fx.blur_buffer, 2: source, 3: renderer.depth_target, 4: renderer.water_level, 5: renderer.lut_sampler } );
		fx.blur_groups = {
			across: await createResource( device, 'bind_group', { label: 'underwater blur across', pipeline: fx.blur_across_pipeline, bindings: blur_bindings( renderer.hdr_target ) } ),
			down: await createResource( device, 'bind_group', { label: 'underwater blur down', pipeline: fx.blur_down_pipeline, bindings: blur_bindings( fx.blur_temp ) } ),
		};
	}

	// specks
	const specks = Math.round( settings.specks );
	if ( specks > 0 ) {
		const pixel_angle = 2 * Math.tan( fov_degrees * Math.PI / 360 ) / renderer.size[ 1 ];
		device.queue.writeBuffer( fx.specks_buffer, 0, new Float32Array( [ settings.speck_size, settings.speck_rise, settings.speck_drift, pixel_angle ] ) );
		const pass = encoder.beginRenderPass( {
			label: 'specks',
			colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
			depthStencilAttachment: { view: renderer.depth_target.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
		} );
		pass.setPipeline( fx.specks_pipeline );
		pass.setBindGroup( 0, fx.specks_group );
		pass.draw( 6, specks );
		pass.end();
	}

	// the distance blur: across into the temporary texture, then down back into the scene
	if ( settings.underwater_blur > 0 || settings.edge_wobble > 0 ) {
		device.queue.writeBuffer( fx.blur_buffer, 0, new Float32Array( [
			settings.underwater_blur * renderer.render_scale,   // (pixels of the scene)
			settings.blur_start,
			settings.blur_full,
			settings.edge_wobble * renderer.render_scale,
			settings.wobble_size,
			settings.wobble_speed,
			settings.wobble_edge,
			0,
		] ) );
		const blur_pass = ( label, pipeline, group, target ) => {
			const pass = encoder.beginRenderPass( {
				label: label,
				colorAttachments: [ { view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ],
			} );
			pass.setPipeline( pipeline );
			pass.setBindGroup( 0, group );
			pass.draw( 3 );
			pass.end();
		};
		blur_pass( 'underwater blur across', fx.blur_across_pipeline, fx.blur_groups.across, fx.blur_temp );
		blur_pass( 'underwater blur down', fx.blur_down_pipeline, fx.blur_groups.down, renderer.hdr_target );
	}

	// bubbles, after the blur so their thin rims and highlights stay sharp (their refraction
	// shows the blurred scene, as it would be seen). The bind group is made again when the
	// screen size or the terrain's textures change
	const vents = Math.round( settings.bubble_vents );
	const dive_bubbles = Math.round( settings.dive_bubbles );
	if ( vents + dive_bubbles > 0 ) {
		const terrain = fx.terrain;
		if ( fx.bubbles_height_texture !== terrain.height_texture ) {
			fx.bubbles_height_texture = terrain.height_texture;
			fx.bubbles_group = await createResource( device, 'bind_group', {
				label: 'bubbles',
				pipeline: fx.bubbles_pipeline,
				bindings: {
					0: renderer.frame_buffer,
					1: fx.ocean.render_buffer,
					2: fx.bubbles_buffer,
					3: renderer.water_level,
					4: renderer.irradiance_buffer,
					5: renderer.transmittance_lut,
					6: renderer.lut_sampler,
					7: renderer.cloud_shadow_map,
					8: renderer.caustics_buffer,
					9: renderer.caustics_map,
					10: renderer.caustics_sampler,
					11: terrain.info_buffer,
					12: terrain.height_texture,
					13: terrain.ao_texture,
					14: fx.blur_temp,
				},
			} );
		}
		const pixel_angle = 2 * Math.tan( fov_degrees * Math.PI / 360 ) / renderer.size[ 1 ];
		device.queue.writeBuffer( fx.bubbles_buffer, 0, new Float32Array( [
			vents,
			settings.bubble_threshold,
			settings.bubble_bursts,
			settings.bubble_burps,
			settings.bubble_size_min,
			settings.bubble_rise,
			settings.bubble_wobble,
			settings.bubble_refraction,
			settings.bubble_rim,
			pixel_angle,
			Math.max( settings.bubble_size_max, settings.bubble_size_min ),
			settings.bubble_rim_sharpness,
			settings.bubble_spot_sharpness,
			settings.bubble_warp,
			dive_bubbles,
			settings.dive_bubble_time,
			settings.dive_bubble_size,
			0,
			0,
			0,
		] ) );
		// the scene so far, for the bubbles to bend
		encoder.copyTextureToTexture( { texture: renderer.hdr_target }, { texture: fx.blur_temp }, [ renderer.size[ 0 ], renderer.size[ 1 ] ] );
		const pass = encoder.beginRenderPass( {
			label: 'bubbles',
			colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
			depthStencilAttachment: { view: renderer.depth_target.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
		} );
		pass.setPipeline( fx.bubbles_pipeline );
		pass.setBindGroup( 0, fx.bubbles_group );
		pass.draw( 6, dive_bubbles + vents * 32 );   // 32 bubbles per vent (BUBBLES_PER_VENT in bubbles.wgsl)
		pass.end();
	}
}
