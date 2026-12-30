// ---------------------------------------------------------------------------
// Shared scene renderer pieces, used by the island and every editor viewport:
//	- per-frame uniforms (the Frame struct in lib/common.wgsl)
//	- the atmosphere: LUT builds and sky irradiance (compute)
//	- HDR colour + depth render targets that follow the canvas size
//	- the sky / placeholder-sea background and the tone-mapping pass
// Each page draws its own geometry between beginScenePass and drawSkyBackground.
//
// Usage:
//	const renderer = await createRenderer( device, canvas_format, ( fraction ) => {} );
//	await resizeRenderTargets( renderer, canvas );               // or with a render scale and a pixel limit
//	writeFrameUniforms( renderer, { camera_position, matrices }, settings, time );
//	encodeAtmosphere( encoder, renderer );
//	const pass = beginScenePass( encoder, renderer );  ...draw...  drawSkyBackground( pass, renderer ); pass.end();
//	encodeTonemap( encoder, renderer, context.getCurrentTexture().createView() );
// Call markHazeChanged( renderer ) when the haze setting changes (rebuilds the atmosphere LUTs).
// ---------------------------------------------------------------------------

import { createResource } from './gpu/resources.js';
import { loadShaderSource } from './gpu/shader_loader.js';
import { vec3Normalize } from './math.js';

export const HDR_FORMAT = 'rgba16float';
export const DEPTH_FORMAT = 'depth32float';   // reversed-Z: cleared to 0 (far), larger is nearer
const SUN_ILLUMINANCE = [ 10, 9.8, 9.4 ];     // same as Cloudscape
export const CAUSTICS_SIZE = 256;             // caustics texture texels per side (ocean/caustics.wgsl)
export const CAUSTICS_MIPS = 9;               // 256 down to 1
export const CLOUD_SHADOW_SIZE = 1024;      // cloud shadow map texels per side (lib/cloud_shadow.wgsl)
export const SKY_VOXEL_CELLS = 256;           // sky visibility grid: columns per side (lib/sky_voxels.wgsl)
export const SKY_VOXEL_LAYERS = 16;           // and layers above the ground
export const SKY_VOXEL_BLOCKS = 3;            // sky, bounced light, the side it comes from: 16 layers each
const FRAME_FLOATS = 48;                      // size of the Frame struct in lib/common.wgsl, in floats

// Compiles the sky shaders and creates the size-independent resources.
// on_progress( fraction ) reports shader compile progress (0..1).
export async function createRenderer( device, canvas_format, on_progress ) {
	const renderer = {
		device: device,
		canvas_format: canvas_format,
		size: [ 0, 0 ],           // of the scene, in pixels
		output_size: [ 0, 0 ],    // of the canvas; the same unless the scene is drawn smaller
		render_scale: 1,
		hdr_target: null,
		depth_target: null,
		picture: null,
		jitter: [ 0, 0 ],     // the small camera move of TAA this frame, in clip space (shared/taa.js)
		added_sharpen: 0,     // sharpening TAA asks for, added to the lens's
		tonemap_group: null,
		luts_dirty: true,
		pipelines: {},
	};
	const report = on_progress || ( () => {} );

	// shaders and pipelines
	const luts_module = await createResource( device, 'shader', { label: 'atmosphere_luts.wgsl', code: await loadShaderSource( 'sky/atmosphere_luts.wgsl' ) } );
	report( 0.25 );
	const scene_module = await createResource( device, 'shader', { label: 'placeholder_scene.wgsl', code: await loadShaderSource( 'sky/placeholder_scene.wgsl' ) } );
	report( 0.5 );
	const tonemap_module = await createResource( device, 'shader', { label: 'tonemap.wgsl', code: await loadShaderSource( 'post/tonemap.wgsl' ) } );
	report( 0.6 );
	const pipelines = renderer.pipelines;
	pipelines.transmittance = await createResource( device, 'compute_pipeline', { label: 'transmittance', module: luts_module, entry: 'cs_transmittance' } );
	pipelines.multiscatter = await createResource( device, 'compute_pipeline', { label: 'multiscatter', module: luts_module, entry: 'cs_multiscatter' } );
	pipelines.irradiance = await createResource( device, 'compute_pipeline', { label: 'irradiance', module: luts_module, entry: 'cs_irradiance' } );
	report( 0.8 );
	// background: a fullscreen triangle at the far plane, only drawn where nothing else was
	pipelines.background = await createResource( device, 'render_pipeline', {
		label: 'sky background',
		module: scene_module,
		target_format: HDR_FORMAT,
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater-equal',
		depth_write: false,
	} );
	pipelines.tonemap = await createResource( device, 'render_pipeline', { label: 'tonemap', module: tonemap_module, target_format: canvas_format } );
	report( 1 );

	// buffers, LUT textures and sampler
	renderer.frame_buffer = await createResource( device, 'buffer', {
		label: 'frame uniforms',
		size: FRAME_FLOATS * 4,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	} );
	// (tree pictures are baked before the first frame: their textures must not be read with a scale of 0)
	device.queue.writeBuffer( renderer.frame_buffer, 47 * 4, new Float32Array( [ 1 ] ) );
	renderer.irradiance_buffer = await createResource( device, 'buffer', {
		label: 'sky irradiance',
		size: 2 * 16,
		usage: GPUBufferUsage.STORAGE,
	} );
	renderer.transmittance_lut = await createResource( device, 'texture', {
		label: 'transmittance LUT',
		width: 256,
		height: 64,
		format: 'rgba16float',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
	} );
	renderer.multiscatter_lut = await createResource( device, 'texture', {
		label: 'multi-scattering LUT',
		width: 32,
		height: 32,
		format: 'rgba16float',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
	} );
	renderer.lut_sampler = await createResource( device, 'sampler', { label: 'linear clamp sampler', filter: 'linear', address: 'clamp-to-edge' } );

	// bind groups: binding numbers match the @binding() lines in each shader
	renderer.transmittance_group = await createResource( device, 'bind_group', {
		label: 'transmittance',
		pipeline: pipelines.transmittance,
		bindings: { 0: renderer.frame_buffer, 1: renderer.transmittance_lut },
	} );
	renderer.multiscatter_group = await createResource( device, 'bind_group', {
		label: 'multiscatter',
		pipeline: pipelines.multiscatter,
		bindings: { 0: renderer.frame_buffer, 2: renderer.multiscatter_lut, 3: renderer.transmittance_lut, 5: renderer.lut_sampler },
	} );
	renderer.irradiance_group = await createResource( device, 'bind_group', {
		label: 'irradiance',
		pipeline: pipelines.irradiance,
		bindings: { 0: renderer.frame_buffer, 3: renderer.transmittance_lut, 4: renderer.multiscatter_lut, 5: renderer.lut_sampler, 6: renderer.irradiance_buffer },
	} );
	renderer.background_group = await createResource( device, 'bind_group', {
		label: 'sky background',
		pipeline: pipelines.background,
		bindings: { 0: renderer.frame_buffer, 1: renderer.transmittance_lut, 2: renderer.multiscatter_lut, 3: renderer.lut_sampler, 4: renderer.irradiance_buffer },
	} );
	// the cloud shadow map (made by island/clouds.js every frame; read through lib/cloud_shadow.wgsl by
	// everything the sun lights). Starts out clear (1 everywhere) until the clouds write it.
	renderer.cloud_shadow_map = await createResource( device, 'texture', {
		label: 'cloud shadow map',
		width: CLOUD_SHADOW_SIZE,
		height: CLOUD_SHADOW_SIZE,
		format: 'rgba16float',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
	} );
	const clear = new Uint16Array( CLOUD_SHADOW_SIZE * CLOUD_SHADOW_SIZE * 4 ).fill( 0x3c00 );   // half-float 1.0
	device.queue.writeTexture( { texture: renderer.cloud_shadow_map }, clear, { bytesPerRow: CLOUD_SHADOW_SIZE * 8 }, [ CLOUD_SHADOW_SIZE, CLOUD_SHADOW_SIZE ] );
	// the water surface at the camera (written by island/ocean.js, ocean_render.wgsl cs_water_level):
	// anything that must know whether a pixel looks out from under the water reads it
	// (ocean/water_level.wgsl). Starts all zero: not valid, so nothing is under water.
	renderer.water_level = await createResource( device, 'buffer', { label: 'water level', size: 64, usage: GPUBufferUsage.STORAGE } );
	// caustics: the light net the waves focus under the water (made by island/ocean.js from the
	// waves each frame, shown by lib/caustics.wgsl on the seabed and rocks), with its settings
	renderer.caustics_map = await createResource( device, 'texture', {
		label: 'caustics',
		width: CAUSTICS_SIZE,
		height: CAUSTICS_SIZE,
		format: 'rgba16float',
		usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
		mip_levels: CAUSTICS_MIPS,
	} );
	renderer.caustics_buffer = await createResource( device, 'buffer', { label: 'caustics settings', size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	// how much of the sky each place on the island sees past the plants, and the sunlight bounced
	// to it (made by island/sky_voxels.js,
	// read through lib/sky_voxels.wgsl). The settings start all zero: off
	const voxel_usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
	renderer.sky_voxel_map = await createResource( device, 'texture', { label: 'sky visibility', width: SKY_VOXEL_CELLS, height: SKY_VOXEL_CELLS, depth: SKY_VOXEL_LAYERS * SKY_VOXEL_BLOCKS, format: 'rgba16float', usage: voxel_usage } );
	renderer.sky_ground_map = await createResource( device, 'texture', { label: 'sky voxel ground', width: SKY_VOXEL_CELLS, height: SKY_VOXEL_CELLS, format: 'rgba16float', usage: voxel_usage } );
	renderer.sky_voxel_buffer = await createResource( device, 'buffer', { label: 'sky voxel settings', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	// the lens effects of the final pass (shared/lens.js). The settings start all zero: off
	renderer.lens_buffer = await createResource( device, 'buffer', { label: 'lens settings', size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	// what the eye adaptation adds to the exposure (shared/eye_adaptation.js). Starts zero: nothing.
	// (COPY_SRC: to read it back when looking for a problem)
	renderer.eye_buffer = await createResource( device, 'buffer', { label: 'eye adaptation state', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC } );
	renderer.no_bloom = await createResource( device, 'texture', { label: 'no bloom', width: 1, height: 1, format: HDR_FORMAT, usage: GPUTextureUsage.TEXTURE_BINDING } );
	renderer.bloom_map = renderer.no_bloom;
	renderer.flare_map = renderer.no_bloom;
	renderer.caustics_sampler = await createResource( device, 'sampler', { label: 'caustics sampler', filter: 'linear', address: 'repeat' } );
	return renderer;
}

// Matches the canvas to its on-screen size (device pixels) and rebuilds the HDR and depth targets
// when it changes. Returns true if the size changed.
// max_pixels: the canvas gets at most this many pixels (0 = no limit), in the window's own shape,
// and the browser stretches it over the window.
// render_scale: the scene is drawn this much smaller each way, and stretched to the canvas by TAA
// (shared/taa.js), or simply by the final pass without it.
export async function resizeRenderTargets( renderer, canvas, render_scale = 1, max_pixels = 0 ) {
	const device = renderer.device;
	const pixel_ratio = window.devicePixelRatio || 1;
	const max_size = device.limits.maxTextureDimension2D;
	const window_width = canvas.clientWidth * pixel_ratio;
	const window_height = canvas.clientHeight * pixel_ratio;
	// both sides shrink by the same amount, so the shape stays the window's
	let shrink = 1;
	if ( max_pixels > 0 && window_width * window_height > max_pixels ) {
		shrink = Math.sqrt( max_pixels / ( window_width * window_height ) );
	}
	const canvas_width = Math.max( 1, Math.min( Math.round( window_width * shrink ), max_size ) );
	const canvas_height = Math.max( 1, Math.min( Math.round( window_height * shrink ), max_size ) );
	const width = Math.max( 1, Math.round( canvas_width * render_scale ) );
	const height = Math.max( 1, Math.round( canvas_height * render_scale ) );
	const same_canvas = canvas_width === renderer.output_size[ 0 ] && canvas_height === renderer.output_size[ 1 ];
	if ( same_canvas && width === renderer.size[ 0 ] && height === renderer.size[ 1 ] ) {
		return false;
	}
	if ( !same_canvas ) {
		canvas.width = canvas_width;
		canvas.height = canvas_height;
	}
	renderer.output_size = [ canvas_width, canvas_height ];
	renderer.size = [ width, height ];
	renderer.render_scale = render_scale;
	if ( renderer.hdr_target ) {
		renderer.hdr_target.destroy();
		renderer.depth_target.destroy();
		renderer.scene_colour_copy.destroy();
		renderer.scene_depth_copy.destroy();
	}
	renderer.depth_target = await createResource( device, 'texture', {
		label: 'scene depth',
		width: width,
		height: height,
		format: DEPTH_FORMAT,
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,   // read by the clouds
	} );
	renderer.hdr_target = await createResource( device, 'texture', {
		label: 'HDR scene',
		width: width,
		height: height,
		format: HDR_FORMAT,
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
	} );
	// copies of the scene under the water, read by the water for refraction
	renderer.scene_colour_copy = await createResource( device, 'texture', {
		label: 'scene colour copy',
		width: width,
		height: height,
		format: HDR_FORMAT,
		usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
	} );
	renderer.scene_depth_copy = await createResource( device, 'texture', {
		label: 'scene depth copy',
		width: width,
		height: height,
		format: DEPTH_FORMAT,
		usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
	} );
	renderer.targets_version = ( renderer.targets_version || 0 ) + 1;
	renderer.picture = renderer.hdr_target;   // what the lens and the final pass read (shared/taa.js sets its own)
	renderer.bloom_map = renderer.no_bloom;   // the old ones had the old size (shared/lens.js makes new ones)
	renderer.flare_map = renderer.no_bloom;
	await makeTonemapGroup( renderer );
	return true;
}

// The bind group of the final pass, for the current targets and bloom.
export async function makeTonemapGroup( renderer ) {
	renderer.tonemap_group = await createResource( renderer.device, 'bind_group', {
		label: 'tonemap',
		pipeline: renderer.pipelines.tonemap,
		bindings: {
			0: renderer.frame_buffer,
			1: renderer.picture,
			2: renderer.irradiance_buffer,
			3: renderer.transmittance_lut,
			4: renderer.lut_sampler,
			5: renderer.water_level,
			6: renderer.lens_buffer,
			7: renderer.bloom_map,
			8: renderer.flare_map,
			9: renderer.eye_buffer,
		},
	} );
}

export function markHazeChanged( renderer ) {
	renderer.luts_dirty = true;
}

// Sun direction from the time of day and heading (same path as Cloudscape:
// rises in the east at 6:00, peaks at 62 degrees elevation at noon, sets at 18:00).
export function getSunDirection( time_of_day, heading_degrees ) {
	const theta = ( time_of_day - 6 ) / 12 * Math.PI;
	const max_elevation = 62 * Math.PI / 180;
	const heading = heading_degrees * Math.PI / 180;
	const x = -Math.cos( theta );
	const y = Math.sin( theta ) * Math.sin( max_elevation );
	const z = Math.sin( theta ) * Math.cos( max_elevation );
	return vec3Normalize( [ x * Math.cos( heading ) - z * Math.sin( heading ), y, x * Math.sin( heading ) + z * Math.cos( heading ) ] );
}

// Packs the Frame struct (lib/common.wgsl) and uploads it.
// view = { camera_position, matrices } (matrices from getCameraMatrices / getOrbitMatrices), or null.
// values needs: time_of_day, sun_heading, sun_size, haze, exposure_ev.
export function writeFrameUniforms( renderer, view, values, time ) {
	const data = new Float32Array( FRAME_FLOATS );
	if ( view ) {
		data.set( view.matrices.view_proj, 0 );
		data.set( view.matrices.inv_view_proj, 16 );
		data.set( view.camera_position, 32 );
	}
	data[ 35 ] = time;
	data.set( getSunDirection( values.time_of_day, values.sun_heading ), 36 );
	data[ 39 ] = values.exposure_ev;
	data.set( SUN_ILLUMINANCE, 40 );
	data[ 43 ] = values.haze;
	data[ 44 ] = Math.max( renderer.size[ 0 ], 1 );
	data[ 45 ] = Math.max( renderer.size[ 1 ], 1 );
	data[ 46 ] = values.sun_size * 0.5 * Math.PI / 180;
	data[ 47 ] = renderer.render_scale;
	renderer.device.queue.writeBuffer( renderer.frame_buffer, 0, data );
}

// Compute work for the sky: the two LUTs (only when the haze changed) and the sky irradiance (every frame).
export function encodeAtmosphere( encoder, renderer ) {
	const pipelines = renderer.pipelines;
	const pass = encoder.beginComputePass( { label: 'atmosphere' } );
	if ( renderer.luts_dirty ) {
		pass.setPipeline( pipelines.transmittance );
		pass.setBindGroup( 0, renderer.transmittance_group );
		pass.dispatchWorkgroups( 256 / 8, 64 / 8 );
		pass.setPipeline( pipelines.multiscatter );
		pass.setBindGroup( 0, renderer.multiscatter_group );
		pass.dispatchWorkgroups( 32 / 8, 32 / 8 );
		renderer.luts_dirty = false;
	}
	pass.setPipeline( pipelines.irradiance );
	pass.setBindGroup( 0, renderer.irradiance_group );
	pass.dispatchWorkgroups( 1 );
	pass.end();
}

// Starts the HDR scene pass (colour + depth cleared). Draw geometry, then drawSkyBackground, then end().
export function beginScenePass( encoder, renderer ) {
	return encoder.beginRenderPass( {
		label: 'scene',
		colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ],
		depthStencilAttachment: { view: renderer.depth_target.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 },
	} );
}

// Sky and placeholder sea, wherever no geometry was drawn.
export function drawSkyBackground( pass, renderer ) {
	pass.setPipeline( renderer.pipelines.background );
	pass.setBindGroup( 0, renderer.background_group );
	pass.draw( 3 );
}

// Copies the scene colour and depth so the water can see what lies under it.
export function encodeSceneCopy( encoder, renderer ) {
	const size = [ renderer.size[ 0 ], renderer.size[ 1 ] ];
	encoder.copyTextureToTexture( { texture: renderer.hdr_target }, { texture: renderer.scene_colour_copy }, size );
	encoder.copyTextureToTexture( { texture: renderer.depth_target }, { texture: renderer.scene_depth_copy }, size );
}

// Second scene pass, keeping what is already drawn (for the water and anything see-through).
export function beginOverlayPass( encoder, renderer ) {
	return encoder.beginRenderPass( {
		label: 'overlay',
		colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
		depthStencilAttachment: { view: renderer.depth_target.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
	} );
}

// Tone maps the HDR scene into the given canvas view.
export function encodeTonemap( encoder, renderer, canvas_view ) {
	const pass = encoder.beginRenderPass( {
		label: 'tonemap',
		colorAttachments: [ { view: canvas_view, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ],
	} );
	pass.setPipeline( renderer.pipelines.tonemap );
	pass.setBindGroup( 0, renderer.tonemap_group );
	pass.draw( 3 );
	pass.end();
}
