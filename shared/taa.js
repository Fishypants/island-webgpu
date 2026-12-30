// ---------------------------------------------------------------------------
// Temporal anti-aliasing (shaders/post/taa.wgsl): every frame the camera is moved by a part of a
// pixel, and the frames are blended into one steady picture. That picture becomes renderer.picture,
// which the lens and the final pass read; without TAA it is the scene itself.
//
// The scene can be drawn smaller than the canvas (renderer.render_scale): the picture is always the
// canvas's size.
//
// Only the camera's motion is followed. Leaves, fish and waves rely on the shader's check of colours.
//
// Usage:
//	const taa = await createTaa( device, renderer );
//	const drawn = beginTaa( taa, settings.taa, matrices, camera_position );   // the matrices to draw the scene with
//	await encodeTaa( encoder, taa, settings.taa );                            // after the scene, before the lens
// ---------------------------------------------------------------------------

import { createResource } from './gpu/resources.js';
import { loadShaderSource } from './gpu/shader_loader.js';
import { HDR_FORMAT } from './renderer.js';

export const TAA_DEFAULTS = {
	on: true,
	keep: 0.92,     // how much of the last picture stays each frame: more = steadier, but softer in motion
	sharpen: 0.4,   // added to the lens's sharpening, to bring back what the blending softens
};
const TAA_FLOATS = 56;            // Taa in taa.wgsl
const JITTER_COUNT = 8;           // different small camera moves before they repeat (at full size; more below it)
const JUMP_METRES = 15;           // a camera step longer than this is a jump: start again

// The usual evenly spread sequence (Halton), 0 .. 1.
function halton( index, base ) {
	let result = 0;
	let part = 1 / base;
	while ( index > 0 ) {
		result += ( index % base ) * part;
		index = Math.floor( index / base );
		part /= base;
	}
	return result;
}

export async function createTaa( device, renderer ) {
	const module = await createResource( device, 'shader', { label: 'taa.wgsl', code: await loadShaderSource( 'post/taa.wgsl' ) } );
	return {
		device: device,
		renderer: renderer,
		pipeline: await createResource( device, 'render_pipeline', { label: 'taa', module: module, target_format: HDR_FORMAT } ),
		buffer: await createResource( device, 'buffer', { label: 'taa settings', size: TAA_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } ),
		output: null,              // the finished picture
		history: null,             // a copy of it for the next frame
		group: null,
		targets_version: -1,       // the renderer's targets they were made for
		has_history: false,
		frame: 0,
		last: null,                // the last frame's camera: { view_proj, position }
		now: null,                 // this frame's: { view_proj, inv_view_proj (moved), position, jitter }
	};
}

// Picks this frame's small camera move. Returns the matrices to draw the scene with.
export function beginTaa( taa, settings, matrices, camera_position ) {
	const renderer = taa.renderer;
	if ( !settings.on ) {
		renderer.jitter = [ 0, 0 ];
		renderer.added_sharpen = 0;
		taa.now = null;
		return matrices;
	}
	const scale = renderer.render_scale;
	taa.frame = ( taa.frame + 1 ) % Math.ceil( JITTER_COUNT / ( scale * scale ) );
	// -0.5 .. 0.5 pixel, y down
	const jitter = [ halton( taa.frame + 1, 2 ) - 0.5, halton( taa.frame + 1, 3 ) - 0.5 ];
	const x = jitter[ 0 ] * 2 / renderer.size[ 0 ];
	const y = -jitter[ 1 ] * 2 / renderer.size[ 1 ];
	renderer.jitter = [ x, y ];
	renderer.added_sharpen = settings.sharpen;
	// move everything on the screen by ( x, y ): add that much of w to x and y
	const view_proj = Float32Array.from( matrices.view_proj );
	const inv_view_proj = Float32Array.from( matrices.inv_view_proj );
	for ( let i = 0; i < 4; i++ ) {
		view_proj[ i * 4 ] += x * view_proj[ i * 4 + 3 ];
		view_proj[ i * 4 + 1 ] += y * view_proj[ i * 4 + 3 ];
		// and the other way round for the inverse
		inv_view_proj[ 12 + i ] -= x * inv_view_proj[ i ] + y * inv_view_proj[ 4 + i ];
	}
	taa.now = {
		view_proj: Float32Array.from( matrices.view_proj ),
		inv_view_proj: inv_view_proj,
		position: Array.from( camera_position ),
		jitter: jitter,
	};
	return Object.assign( {}, matrices, { view_proj: view_proj, inv_view_proj: inv_view_proj } );
}

async function makeTargets( taa ) {
	const device = taa.device;
	const renderer = taa.renderer;
	const old = [ taa.output, taa.history ];
	const size = { width: renderer.output_size[ 0 ], height: renderer.output_size[ 1 ], format: HDR_FORMAT };
	taa.output = await createResource( device, 'texture', Object.assign( { label: 'taa picture', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC }, size ) );
	taa.history = await createResource( device, 'texture', Object.assign( { label: 'taa last picture', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }, size ) );
	taa.group = await createResource( device, 'bind_group', {
		label: 'taa',
		pipeline: taa.pipeline,
		bindings: { 0: taa.buffer, 1: renderer.hdr_target, 2: renderer.depth_target, 3: taa.history, 4: renderer.lut_sampler },
	} );
	taa.targets_version = renderer.targets_version;
	taa.has_history = false;
	old.forEach( ( texture ) => texture && texture.destroy() );
}

export async function encodeTaa( encoder, taa, settings ) {
	const renderer = taa.renderer;
	const now = taa.now;
	if ( !now ) {
		renderer.picture = renderer.hdr_target;
		taa.has_history = false;
		return;
	}
	if ( taa.targets_version !== renderer.targets_version ) {
		await makeTargets( taa );
	}
	const last = taa.has_history ? taa.last : now;
	const step = now.position.map( ( value, i ) => value - last.position[ i ] );
	const jumped = Math.hypot( step[ 0 ], step[ 1 ], step[ 2 ] ) > JUMP_METRES;
	const data = new Float32Array( TAA_FLOATS );
	data.set( now.inv_view_proj, 0 );
	data.set( last.view_proj, 16 );
	data.set( now.view_proj, 32 );
	data.set( step, 48 );
	data[ 51 ] = taa.has_history && !jumped ? settings.keep : 0;
	data.set( now.jitter, 52 );
	taa.device.queue.writeBuffer( taa.buffer, 0, data );
	const pass = encoder.beginRenderPass( { label: 'taa', colorAttachments: [ { view: taa.output.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ] } );
	pass.setPipeline( taa.pipeline );
	pass.setBindGroup( 0, taa.group );
	pass.draw( 3 );
	pass.end();
	encoder.copyTextureToTexture( { texture: taa.output }, { texture: taa.history }, [ renderer.output_size[ 0 ], renderer.output_size[ 1 ] ] );
	renderer.picture = taa.output;
	taa.last = now;
	taa.has_history = true;
}
