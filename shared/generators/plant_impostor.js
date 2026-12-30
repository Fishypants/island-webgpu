// ---------------------------------------------------------------------------
// Tree impostors (DESIGN.md 4.10): the last LOD of a tree is a flat card showing pictures of it.
// The pictures are taken once, when the tree is built: IMPOSTOR_GRID x IMPOSTOR_GRID directions
// over the half sphere above the ground, side by side in one atlas, in three textures (colour,
// normal, detail; see shaders/plant/impostor.wgsl). They hold no lighting, so the sun can move.
// Each picture is drawn IMPOSTOR_OVERSAMPLE times larger, then averaged down into the mip levels.
//
// Usage:
//	const baker = await createImpostorBaker( device );
//	const impostor = await bakeImpostor( baker, renderer.frame_buffer, mesh, { draw, vertices, indices, pivots }, spray_pictures, plant );
//	// mesh: from buildPlantMesh, the others: its GPU buffers. Draw IMPOSTOR_VERTICES vertices with
//	// impostor.info_buffer, impostor.colour, impostor.normal, impostor.detail
//	destroyImpostor( impostor );
// ---------------------------------------------------------------------------

import { createResource } from '../gpu/resources.js';
import { loadShaderSource } from '../gpu/shader_loader.js';
import { PLANT_VERTEX_FLOATS } from './plant.js';

export const IMPOSTOR_VERTICES = 6;
export const IMPOSTOR_BAKE_LOD = 1;     // the mesh the pictures are taken of
const IMPOSTOR_GRID = 8;                // must match impostor_grid.wgsl
const TREE_CELL = 192;                  // texels per side of one picture (about 38 MB for the whole tree)
const BUSH_SELF_SHADE = 1.4;            // how fast sunlight fades on its way through the leaves (plant/impostor.wgsl)
const TREE_SELF_SHADE = 0.5;            // less: far trees still cast shadows on themselves
const BUSH_CELL = 64;                   // bushes are small on screen and come in many sorts (about 4 MB each)
const IMPOSTOR_OVERSAMPLE = 2;
const IMPOSTOR_MIPS = 5;                // down to 12 (4) texels per picture; smaller ones would run together
const BORDER = 0.05;                    // empty edge round the tree (share of the picture)
const COLOUR_FORMAT = 'rgba8unorm-srgb';
const DATA_FORMAT = 'rgba8unorm';
const FORMATS = [ COLOUR_FORMAT, DATA_FORMAT, DATA_FORMAT ];
const BAKE_DEPTH_FORMAT = 'depth32float';

export async function createImpostorBaker( device ) {
	const plant_module = await createResource( device, 'shader', { label: 'plant.wgsl', code: await loadShaderSource( 'plant/plant.wgsl' ) } );
	const shrink_module = await createResource( device, 'shader', { label: 'impostor_shrink.wgsl', code: await loadShaderSource( 'plant/impostor_shrink.wgsl' ) } );
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
	return {
		device: device,
		draw_pipeline: await createResource( device, 'render_pipeline', {
			label: 'impostor picture',
			module: plant_module,
			vertex_entry: 'vs_bake',
			fragment_entry: 'fs_bake',
			target_formats: FORMATS,
			depth_format: BAKE_DEPTH_FORMAT,
			depth_compare: 'greater',
			depth_write: true,
		} ),
		shrink_pipeline: await createResource( device, 'render_pipeline', {
			label: 'impostor mip levels',
			module: shrink_module,
			vertex_entry: 'vs_shrink',
			fragment_entry: 'fs_shrink',
			target_formats: FORMATS,
		} ),
		// one tree at the origin, above the water, in no wind
		instance_buffer: await createResource( device, 'buffer', { label: 'impostor instance', size: 64, usage: storage, data: new Float32Array( [ 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0 ] ) } ),
		visible_buffer: await createResource( device, 'buffer', { label: 'impostor visible', size: 16, usage: storage, data: new Uint32Array( 4 ) } ),
		motion_buffer: await createResource( device, 'buffer', { label: 'impostor motion', size: 48, usage: uniform, data: new Float32Array( [ 1, 0, 0, 0, 1, 0, 0, 7, 1, 0, 0, 0 ] ) } ),
		sampler: await createResource( device, 'sampler', { label: 'impostor bake sampler', filter: 'linear', address: 'clamp-to-edge' } ),
	};
}

export async function bakeImpostor( baker, frame_buffer, mesh, buffers, spray_pictures, plant ) {
	const device = baker.device;
	const is_bush = plant.form === 'bush';
	const cell_size = is_bush ? BUSH_CELL : TREE_CELL;
	const self_shade = is_bush ? BUSH_SELF_SHADE : TREE_SELF_SHADE;

	// 1. the ball around the tree: the middle of its box, and the furthest vertex from there
	const vertices = mesh.vertices;
	const low = [ Infinity, Infinity, Infinity ];
	const high = [ -Infinity, -Infinity, -Infinity ];
	for ( let o = 0; o < vertices.length; o += PLANT_VERTEX_FLOATS ) {
		for ( let k = 0; k < 3; k++ ) {
			low[ k ] = Math.min( low[ k ], vertices[ o + k ] );
			high[ k ] = Math.max( high[ k ], vertices[ o + k ] );
		}
	}
	const centre = [ 0, 1, 2 ].map( ( k ) => ( low[ k ] + high[ k ] ) * 0.5 );
	let radius = 0.01;
	let leaf_material = 0;
	for ( let o = 0; o < vertices.length; o += PLANT_VERTEX_FLOATS ) {
		radius = Math.max( radius, Math.hypot( vertices[ o ] - centre[ 0 ], vertices[ o + 1 ] - centre[ 1 ], vertices[ o + 2 ] - centre[ 2 ] ) );
		// leaves (cards and blades) carry the way they face, tubes do not
		if ( vertices[ o + 12 ] !== 0 || vertices[ o + 13 ] !== 0 || vertices[ o + 14 ] !== 0 ) {
			leaf_material = vertices[ o + 3 ] % 4;
		}
	}
	radius *= 1 + BORDER;
	const info = new Float32Array( [ centre[ 0 ], centre[ 1 ], centre[ 2 ], radius, leaf_material, self_shade, 0, 0 ] );
	const info_buffer = await createResource( device, 'buffer', { label: 'impostor settings', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data: info } );

	// 2. the textures: large ones to draw into, and the ones to keep
	const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
	const names = [ 'colour', 'normal', 'detail' ];
	const size = IMPOSTOR_GRID * cell_size;
	const large = size * IMPOSTOR_OVERSAMPLE;
	const large_textures = [];
	const textures = [];
	for ( let i = 0; i < 3; i++ ) {
		large_textures.push( await createResource( device, 'texture', { label: 'impostor large ' + names[ i ], width: large, height: large, format: FORMATS[ i ], usage: usage } ) );
		textures.push( await createResource( device, 'texture', { label: 'impostor ' + names[ i ], width: size, height: size, format: FORMATS[ i ], usage: usage, mip_levels: IMPOSTOR_MIPS } ) );
	}
	const large_depth = await createResource( device, 'texture', { label: 'impostor large depth', width: large, height: large, format: BAKE_DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT } );

	// 3. the pictures, each in its own viewport
	const draw_group = await createResource( device, 'bind_group', {
		label: 'impostor pictures',
		pipeline: baker.draw_pipeline,
		bindings: {
			0: frame_buffer,
			1: buffers.draw,
			2: baker.motion_buffer,
			3: buffers.vertices,
			4: buffers.indices,
			5: baker.instance_buffer,
			6: baker.visible_buffer,
			14: spray_pictures.colour_view,
			15: spray_pictures.detail_view,
			16: baker.sampler,
			21: buffers.pivots,
			22: info_buffer,
		},
	} );
	const attachment = ( view ) => ( { view: view, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ] } );
	const encoder = device.createCommandEncoder( { label: 'impostor pictures' } );
	const pass = encoder.beginRenderPass( {
		label: 'impostor pictures',
		colorAttachments: large_textures.map( ( texture ) => attachment( texture.createView() ) ),
		depthStencilAttachment: { view: large_depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
	} );
	pass.setPipeline( baker.draw_pipeline );
	pass.setBindGroup( 0, draw_group );
	const cell = cell_size * IMPOSTOR_OVERSAMPLE;
	for ( let y = 0; y < IMPOSTOR_GRID; y++ ) {
		for ( let x = 0; x < IMPOSTOR_GRID; x++ ) {
			pass.setViewport( x * cell, y * cell, cell, cell, 0, 1 );
			pass.draw( mesh.index_count, 1, 0, y * IMPOSTOR_GRID + x );
		}
	}
	pass.end();

	// 4. the mip levels, each from the one before it, starting from the large pictures
	for ( let level = 0; level < IMPOSTOR_MIPS; level++ ) {
		const one = ( texture, mip ) => texture.createView( { baseMipLevel: mip, mipLevelCount: 1 } );
		const sources = level === 0 ? large_textures.map( ( texture ) => texture.createView() ) : textures.map( ( texture ) => one( texture, level - 1 ) );
		const shrink = encoder.beginRenderPass( { label: 'impostor mip level ' + level, colorAttachments: textures.map( ( texture ) => attachment( one( texture, level ) ) ) } );
		shrink.setPipeline( baker.shrink_pipeline );
		shrink.setBindGroup( 0, await createResource( device, 'bind_group', { label: 'impostor mip level', pipeline: baker.shrink_pipeline, bindings: { 0: sources[ 0 ], 1: sources[ 1 ], 2: sources[ 2 ] } } ) );
		shrink.draw( 3 );
		shrink.end();
	}
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
	for ( const texture of large_textures.concat( [ large_depth ] ) ) {
		texture.destroy();
	}
	return { info_buffer: info_buffer, colour: textures[ 0 ], normal: textures[ 1 ], detail: textures[ 2 ] };
}

export function destroyImpostor( impostor ) {
	impostor.info_buffer.destroy();
	impostor.colour.destroy();
	impostor.normal.destroy();
	impostor.detail.destroy();
}
