// ---------------------------------------------------------------------------
// Reflection cubemap: a small HDR cube around the camera with the sky and the
// terrain (no rocks or other objects), for the water's reflections wherever
// screen-space reflections find nothing (shared/shaders/ocean/ocean_render.wgsl).
//
// A few faces are drawn each frame (shared/shaders/reflection/reflection_capture.wgsl),
// so a full refresh is spread over several frames; all six are redrawn at once when the
// sun, haze or terrain changed, or the camera moved far. After drawing, the mip chain is
// rebuilt (each level a 2 x 2 average of the one above): rough water reads blurrier levels.
//
// Usage:
//	const reflections = await createReflections( device, renderer, terrain, material_set, clouds );   // clouds: island/clouds.js
//	updateReflections( encoder, reflections, settings, camera_position )   // each frame, before the water
//	reflections.cube_view                                                  // texture_cube for the water
//	markReflectionsDirty( reflections )                                    // redraw every face next frame
//
// Settings: reflection_cube (on / off), reflection_size (128, 256 or 512), reflection_faces
// (faces drawn per frame, 1..6), reflection_shadows (terrain sun shadows in the reflection).
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT } from '../shared/renderer.js';

const FACES = 6;
const CAPTURE_FLOATS = 8;
const MOVE_REFRESH = 60;       // metres the camera can move before every face is redrawn at once

export async function createReflections( device, renderer, terrain, material_set, clouds ) {
	const reflections = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		material_set: material_set,
		clouds: clouds,
		size: 0,
		next_face: 0,
		dirty: true,
		capture_position: [ 0, 0, 0 ],
		capture_groups: null,
		bound_height: null,
	};
	const module = await createResource( device, 'shader', { label: 'reflection_capture.wgsl', code: await loadShaderSource( 'reflection/reflection_capture.wgsl' ) } );
	reflections.capture_pipeline = await createResource( device, 'render_pipeline', {
		label: 'reflection capture',
		module: module,
		target_format: HDR_FORMAT,
	} );
	const layout = await createResource( device, 'pipeline_layout', {
		label: 'reflection blur levels',
		bindings: [ null, null, null, null, null, null, null, null, null, null, null, null, null, 'texture:2d-array', 'storage_texture:rgba16float:2d-array' ],
	} );
	reflections.downsample_pipeline = await createResource( device, 'compute_pipeline', { label: 'reflection blur levels', module: module, entry: 'cs_downsample', layout: layout } );
	// one small uniform per face, so several faces can be drawn in one frame
	reflections.capture_buffers = [];
	for ( let face = 0; face < FACES; face++ ) {
		reflections.capture_buffers.push( await createResource( device, 'buffer', { label: 'reflection face ' + face, size: CAPTURE_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } ) );
	}
	await resizeReflections( reflections, 256 );
	return reflections;
}

// (Re)creates the cube at a new face size, with its views and blur level bind groups.
async function resizeReflections( reflections, size ) {
	const device = reflections.device;
	const mip_levels = Math.log2( size ) + 1;
	const texture = await createResource( device, 'texture', {
		label: 'reflection cube',
		width: size,
		height: size,
		layers: FACES,
		format: 'rgba16float',
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
		mip_levels: mip_levels,
	} );
	const face_views = [];
	for ( let face = 0; face < FACES; face++ ) {
		face_views.push( texture.createView( { dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 } ) );
	}
	const level_view = ( level ) => texture.createView( { dimension: '2d-array', baseMipLevel: level, mipLevelCount: 1 } );
	const downsample_groups = [];
	for ( let level = 1; level < mip_levels; level++ ) {
		downsample_groups.push( {
			size: size >> level,
			group: await createResource( device, 'bind_group', {
				label: 'reflection blur level ' + level,
				pipeline: reflections.downsample_pipeline,
				bindings: { 13: level_view( level - 1 ), 14: level_view( level ) },
			} ),
		} );
	}
	// swap in the new cube, then free the old one (the water rebuilds its bind group when
	// it sees the new cube view, and skips drawing until then)
	const old_texture = reflections.texture;
	reflections.texture = texture;
	reflections.size = size;
	reflections.mip_levels = mip_levels;
	reflections.cube_view = texture.createView( { dimension: 'cube' } );
	reflections.face_views = face_views;
	reflections.downsample_groups = downsample_groups;
	reflections.dirty = true;
	if ( old_texture ) {
		old_texture.destroy();
	}
}

// Redraw every face next frame (sun, haze or terrain changed).
export function markReflectionsDirty( reflections ) {
	reflections.dirty = true;
}

// Draws this frame's faces and rebuilds the blur levels. Call after encodeAtmosphere.
export function updateReflections( encoder, reflections, settings, camera_position ) {
	if ( !settings.reflection_cube ) {
		return;
	}
	const size = Number( settings.reflection_size );
	if ( size !== reflections.size && !reflections.resizing ) {
		// a new size: build the new cube, then carry on (skips drawing until it is ready)
		reflections.resizing = true;
		resizeReflections( reflections, size ).then( () => {
			reflections.resizing = false;
		} );
	}
	if ( reflections.resizing ) {
		return;
	}
	const terrain = reflections.terrain;
	if ( !terrain.height_texture ) {
		return;
	}
	// the capture bind groups hold the terrain textures: rebuild when the terrain was regenerated
	if ( reflections.bound_height !== terrain.height_texture ) {
		reflections.bound_height = terrain.height_texture;
		reflections.capture_groups = null;
		reflections.dirty = true;
		buildCaptureGroups( reflections, terrain.height_texture );
	}
	if ( !reflections.capture_groups ) {
		return;
	}

	// which faces to draw: all of them when something changed, otherwise the next few in turn.
	// A new round of faces starts from the camera's current position.
	const moved = Math.hypot( camera_position[ 0 ] - reflections.capture_position[ 0 ], camera_position[ 1 ] - reflections.capture_position[ 1 ], camera_position[ 2 ] - reflections.capture_position[ 2 ] );
	let faces = [];
	if ( reflections.dirty || moved > MOVE_REFRESH ) {
		reflections.capture_position = [ camera_position[ 0 ], Math.max( camera_position[ 1 ], 1 ), camera_position[ 2 ] ];
		faces = [ 0, 1, 2, 3, 4, 5 ];
		reflections.next_face = 0;
		reflections.dirty = false;
	} else {
		const count = Math.max( 1, Math.min( FACES, settings.reflection_faces ) );
		for ( let k = 0; k < count; k++ ) {
			if ( reflections.next_face === 0 ) {
				reflections.capture_position = [ camera_position[ 0 ], Math.max( camera_position[ 1 ], 1 ), camera_position[ 2 ] ];
			}
			faces.push( reflections.next_face );
			reflections.next_face = ( reflections.next_face + 1 ) % FACES;
		}
	}

	const device = reflections.device;
	const position = reflections.capture_position;
	for ( const face of faces ) {
		device.queue.writeBuffer( reflections.capture_buffers[ face ], 0, new Float32Array( [ position[ 0 ], position[ 1 ], position[ 2 ], face, reflections.size, settings.reflection_shadows ? 1 : 0, 0, 0 ] ) );
		const pass = encoder.beginRenderPass( {
			label: 'reflection face ' + face,
			colorAttachments: [ { view: reflections.face_views[ face ], loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 1 ] } ],
		} );
		pass.setPipeline( reflections.capture_pipeline );
		pass.setBindGroup( 0, reflections.capture_groups[ face ] );
		pass.draw( 3 );
		pass.end();
	}

	// blur levels for all six faces
	const pass = encoder.beginComputePass( { label: 'reflection blur levels' } );
	pass.setPipeline( reflections.downsample_pipeline );
	for ( const step of reflections.downsample_groups ) {
		pass.setBindGroup( 0, step.group );
		pass.dispatchWorkgroups( Math.ceil( step.size / 8 ), Math.ceil( step.size / 8 ), FACES );
	}
	pass.end();
}

// One capture bind group per face (they differ only in the face's uniform).
async function buildCaptureGroups( reflections, height_texture ) {
	const renderer = reflections.renderer;
	const terrain = reflections.terrain;
	const material_set = reflections.material_set;
	const groups = [];
	for ( let face = 0; face < FACES; face++ ) {
		groups.push( await createResource( reflections.device, 'bind_group', {
			label: 'reflection capture face ' + face,
			pipeline: reflections.capture_pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: terrain.info_buffer,
				2: terrain.height_texture,
				3: terrain.mask_a,
				4: terrain.mask_b,
				5: renderer.transmittance_lut,
				6: renderer.multiscatter_lut,
				7: renderer.lut_sampler,
				8: renderer.irradiance_buffer,
				9: material_set.uniform_buffer,
				10: material_set.views.albedo,
				11: material_set.sampler,
				12: reflections.capture_buffers[ face ],
				15: reflections.clouds.params,
				16: reflections.clouds.shape_noise,
				17: reflections.clouds.detail_noise,
				18: reflections.clouds.weather_map,
				20: reflections.clouds.noise_sampler,
				21: renderer.cloud_shadow_map,
			},
		} ) );
	}
	// only use them if the terrain was not replaced again in the meantime
	if ( reflections.bound_height === height_texture ) {
		reflections.capture_groups = groups;
	}
}
