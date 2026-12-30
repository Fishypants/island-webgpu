// ---------------------------------------------------------------------------
// Lens effects, from Cloudscape: bloom, lens flare, distortion, chromatic aberration, vignette,
// sharpening, contrast and a letterbox; and saturation, and water on the lens after surfacing
// (shaders/post/lens_water.wgsl). All but the bloom happen in the renderer's final pass
// (shaders/post/tonemap.wgsl). The bloom needs smaller copies of the picture, made here; the lens flare
// has its own pass (shared/lens_flare.js). Pages that
// never call this (the editors) show the plain picture.
//
// Usage:
//	const lens = await createLens( device, renderer );
//	await encodeLens( encoder, lens, settings.lens );      // each frame, after the scene, before encodeTonemap
// ---------------------------------------------------------------------------

import { createResource } from './gpu/resources.js';
import { loadShaderSource } from './gpu/shader_loader.js';
import { HDR_FORMAT, makeTonemapGroup } from './renderer.js';
import { createLensFlare, makeLensFlareTargets, encodeLensFlare } from './lens_flare.js';

export const LENS_DEFAULTS = {
	on: true,
	bloom: 0.2,
	flare: 1,               // not under the water
	flare_circles: 4,       // the parts of the flare, x their brightness
	flare_streak: 1,
	flare_starburst: 1,
	flare_edge: 1,          // the flash when the sun is near the edge of the picture
	flare_veil: 1,          // stray light all over the picture
	distortion: 0,          // above 0 the picture is read between its pixels, which costs some sharpness
	aberration: 0.5,
	vignette: 0.8,
	contrast: 1.1,
	saturation: 1,          // 1 = unchanged
	desaturate_brights: 0.1,   // takes colour out of the bright parts: 0 = none .. 1 = the brightest turn grey
	sharpen: 0.2,
	letterbox: false,
	water: 0.5,             // water on the lens after coming up out of the sea: 0 = none .. 2 = drenched
	water_time: 7,          // seconds until it is gone
};
const BLOOM_LEVELS = 6;   // half the screen's size, then half of that, and so on

export async function createLens( device, renderer ) {
	const lens = {
		device: device,
		renderer: renderer,
		flare: await createLensFlare( device, renderer ),
		pipelines: {},
		levels: [],             // the copies: { texture, view, down_group, up_group }
		targets_version: -1,    // the renderer's targets they were made for
		picture: null,          // and the picture they are made from
	};
	const module = await createResource( device, 'shader', { label: 'bloom.wgsl', code: await loadShaderSource( 'post/bloom.wgsl' ) } );
	for ( const entry of [ 'fs_first', 'fs_down', 'fs_up' ] ) {
		lens.pipelines[ entry ] = await createResource( device, 'render_pipeline', {
			label: 'bloom ' + entry,
			module: module,
			fragment_entry: entry,
			target_format: HDR_FORMAT,
			blend: entry === 'fs_up' ? 'premultiplied' : undefined,
		} );
	}
	return lens;
}

// Makes the smaller copies for the current screen size, and gives the largest to the final pass.
async function makeLevels( lens ) {
	const device = lens.device;
	const renderer = lens.renderer;
	const old = lens.levels;
	lens.levels = [];
	let width = renderer.picture.width;
	let height = renderer.picture.height;
	let source = renderer.picture;
	for ( let i = 0; i < BLOOM_LEVELS; i++ ) {
		width = Math.max( 1, width >> 1 );
		height = Math.max( 1, height >> 1 );
		const texture = await createResource( device, 'texture', { label: 'bloom ' + i, width: width, height: height, format: HDR_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING } );
		const down_group = await createResource( device, 'bind_group', { label: 'bloom down ' + i, pipeline: i === 0 ? lens.pipelines.fs_first : lens.pipelines.fs_down, bindings: { 0: source, 1: renderer.lut_sampler } } );
		// adds this level onto the one above it
		const up_group = i === 0 ? null : await createResource( device, 'bind_group', { label: 'bloom up ' + i, pipeline: lens.pipelines.fs_up, bindings: { 0: texture, 1: renderer.lut_sampler } } );
		lens.levels.push( { texture: texture, view: texture.createView(), down_group: down_group, up_group: up_group } );
		source = texture;
	}
	renderer.bloom_map = lens.levels[ 0 ].texture;
	await makeLensFlareTargets( lens.flare );
	await makeTonemapGroup( renderer );
	lens.targets_version = renderer.targets_version;
	lens.picture = renderer.picture;
	old.forEach( ( level ) => level.texture.destroy() );
}

export async function encodeLens( encoder, lens, settings ) {
	if ( lens.targets_version !== lens.renderer.targets_version || lens.picture !== lens.renderer.picture ) {
		await makeLevels( lens );
	}
	// Lens in tonemap.wgsl
	lens.device.queue.writeBuffer( lens.renderer.lens_buffer, 0, new Float32Array( [
		settings.on ? 1 : 0, settings.bloom, settings.flare, settings.distortion,
		settings.aberration, settings.vignette, settings.contrast, settings.sharpen + lens.renderer.added_sharpen,
		settings.letterbox ? 1 : 0, settings.saturation, settings.desaturate_brights, settings.water,
		settings.water_time, 0, 0, 0,
	] ) );
	if ( settings.on && settings.flare > 0 ) {
		encodeLensFlare( encoder, lens.flare, settings );
	}
	if ( !settings.on || settings.bloom <= 0 ) {
		return;
	}
	const draw = ( label, pipeline, group, view, load ) => {
		const pass = encoder.beginRenderPass( { label: label, colorAttachments: [ { view: view, loadOp: load, storeOp: 'store', clearValue: [ 0, 0, 0, 0 ] } ] } );
		pass.setPipeline( pipeline );
		pass.setBindGroup( 0, group );
		pass.draw( 3 );
		pass.end();
	};
	const levels = lens.levels;
	levels.forEach( ( level, i ) => draw( 'bloom down ' + i, i === 0 ? lens.pipelines.fs_first : lens.pipelines.fs_down, level.down_group, level.view, 'clear' ) );
	for ( let i = levels.length - 1; i > 0; i-- ) {
		draw( 'bloom up ' + i, lens.pipelines.fs_up, levels[ i ].up_group, levels[ i - 1 ].view, 'load' );
	}
}
