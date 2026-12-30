// ---------------------------------------------------------------------------
// Sprays: pictures of leafy twigs, for the cards of trees (DESIGN.md 4.10).
// A spray is an ordinary plant file, modelled with real leaves in the Plant Editor, growing
// straight up and mostly flat. Its picture is taken from the front (shaders/plant/spray_bake.wgsl)
// for SPRAY_PICTURES versions of it (different seeds), one layer each, into two texture arrays:
//	colour : leaf colour, and alpha = where there are leaves
//	detail : the leaves' normal (x, y), how much light passes through (0 on stems), and how open
//	         (leaves behind others are darker)
// Each picture is drawn SPRAY_OVERSAMPLE times larger, then averaged down into the mip levels.
// The leaves' outline is measured from the mesh, so the cards can be cut close to it.
//
// Usage:
//	const spray = measureSpray( upgradePlant( spray_plant ) );      // no GPU needed
//	const mesh = buildPlantMesh( tree, 0, spray );
//	const pictures = await bakeSpray( device, spray, materials );   // materials: file -> plant material
//	// pictures.colour, pictures.detail (textures), pictures.colour_view, pictures.detail_view
//	const blank = await createBlankSpray( device );                 // for plants without cards
// ---------------------------------------------------------------------------

import { createResource } from '../gpu/resources.js';
import { loadShaderSource } from '../gpu/shader_loader.js';
import { plantVariant, buildPlantMesh, PLANT_VERTEX_FLOATS } from './plant.js';
import { packPlantMaterials, createPlantMaterial, PLANT_MATERIALS_FLOATS } from './plant_material.js';

export const SPRAY_PICTURES = 4;        // versions of the spray (texture layers)
export const SPRAY_SIZE = 1024;         // texels from bottom to top of each picture, and across it (half that for narrow sprays)
const SPRAY_OVERSAMPLE = 2;
const OUTLINE_ROWS = 24;                // rows the outline is measured in
const BORDER = 0.02;                    // empty edge round the leaves (share of the picture)
const COLOUR_FORMAT = 'rgba8unorm-srgb';
const DETAIL_FORMAT = 'rgba8unorm';
const BAKE_DEPTH_FORMAT = 'depth32float';
const BAKE_BYTES = PLANT_MATERIALS_FLOATS * 4 + 32;   // SprayBake in spray_bake.wgsl

// The meshes of a spray's versions, turned to face the front, their shared size, and each one's
// outline: per row (bottom to top) the leftmost and rightmost leaf, -1 .. 1 of half_width.
export function measureSpray( plant ) {
	const meshes = [];
	let height = 0.01;
	let half_width = 0.01;
	for ( let k = 0; k < SPRAY_PICTURES; k++ ) {
		const mesh = buildPlantMesh( plantVariant( plant, k ), 0 );
		const vertices = mesh.vertices;
		// the plant faces a random way: find the direction it spreads the most (seen from above)
		// and turn that to x
		let xx = 0;
		let zz = 0;
		let xz = 0;
		for ( let o = 0; o < vertices.length; o += PLANT_VERTEX_FLOATS ) {
			xx += vertices[ o ] * vertices[ o ];
			zz += vertices[ o + 2 ] * vertices[ o + 2 ];
			xz += vertices[ o ] * vertices[ o + 2 ];
		}
		const angle = 0.5 * Math.atan2( 2 * xz, xx - zz );
		const c = Math.cos( angle );
		const s = Math.sin( angle );
		for ( let o = 0; o < vertices.length; o += PLANT_VERTEX_FLOATS ) {
			for ( const at of [ o, o + 4, o + 12 ] ) {   // position, normal, facing direction
				const x = vertices[ at ];
				const z = vertices[ at + 2 ];
				vertices[ at ] = x * c + z * s;
				vertices[ at + 2 ] = z * c - x * s;
			}
			height = Math.max( height, vertices[ o + 1 ] );
			half_width = Math.max( half_width, Math.abs( vertices[ o ] ) );
		}
		meshes.push( mesh );
	}
	height *= 1 + BORDER;
	half_width *= 1 + BORDER;

	// the outline: every triangle widens the rows it crosses
	const outlines = meshes.map( ( mesh ) => {
		const rows = [];
		for ( let row = 0; row < OUTLINE_ROWS; row++ ) {
			rows.push( [ 1, -1 ] );
		}
		for ( let i = 0; i < mesh.indices.length; i += 3 ) {
			let low = Infinity;
			let high = -Infinity;
			let left = 1;
			let right = -1;
			for ( let k = 0; k < 3; k++ ) {
				const o = mesh.indices[ i + k ] * PLANT_VERTEX_FLOATS;
				const x = mesh.vertices[ o ] / half_width;
				const y = mesh.vertices[ o + 1 ] / height;
				low = Math.min( low, y );
				high = Math.max( high, y );
				left = Math.min( left, x );
				right = Math.max( right, x );
			}
			const first = Math.max( 0, Math.floor( low * OUTLINE_ROWS ) );
			const last = Math.min( OUTLINE_ROWS - 1, Math.floor( high * OUTLINE_ROWS ) );
			for ( let row = first; row <= last; row++ ) {
				rows[ row ][ 0 ] = Math.min( rows[ row ][ 0 ], left - BORDER * 0.5 );
				rows[ row ][ 1 ] = Math.max( rows[ row ][ 1 ], right + BORDER * 0.5 );
			}
		}
		return rows;
	} );
	return { meshes: meshes, height: height, half_width: half_width, outlines: outlines };
}

// Takes the pictures of a measured spray.
export async function bakeSpray( device, spray, materials ) {
	const module = await createResource( device, 'shader', { label: 'spray_bake.wgsl', code: await loadShaderSource( 'plant/spray_bake.wgsl' ) } );
	const draw_pipeline = await createResource( device, 'render_pipeline', {
		label: 'spray picture',
		module: module,
		vertex_entry: 'vs_spray',
		fragment_entry: 'fs_spray',
		target_formats: [ COLOUR_FORMAT, DETAIL_FORMAT ],
		depth_format: BAKE_DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: true,
	} );
	const shrink_pipeline = await createResource( device, 'render_pipeline', {
		label: 'spray mip levels',
		module: module,
		vertex_entry: 'vs_shrink',
		fragment_entry: 'fs_shrink',
		target_formats: [ COLOUR_FORMAT, DETAIL_FORMAT ],
	} );
	const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
	// a narrow spray (the frond of a fern) needs only half the texels across
	const width = spray.half_width * 2 < spray.height * 0.6 ? SPRAY_SIZE / 2 : SPRAY_SIZE;
	const large_width = width * SPRAY_OVERSAMPLE;
	const large_height = SPRAY_SIZE * SPRAY_OVERSAMPLE;
	const large_colour = await createResource( device, 'texture', { label: 'spray large colour', width: large_width, height: large_height, format: COLOUR_FORMAT, usage: usage } );
	const large_detail = await createResource( device, 'texture', { label: 'spray large detail', width: large_width, height: large_height, format: DETAIL_FORMAT, usage: usage } );
	const large_depth = await createResource( device, 'texture', { label: 'spray large depth', width: large_width, height: large_height, format: BAKE_DEPTH_FORMAT, usage: usage } );
	const mip_levels = Math.log2( SPRAY_SIZE ) + 1;
	const pictures = {
		colour: await createResource( device, 'texture', { label: 'spray colour', width: width, height: SPRAY_SIZE, layers: SPRAY_PICTURES, format: COLOUR_FORMAT, usage: usage, mip_levels: mip_levels } ),
		detail: await createResource( device, 'texture', { label: 'spray detail', width: width, height: SPRAY_SIZE, layers: SPRAY_PICTURES, format: DETAIL_FORMAT, usage: usage, mip_levels: mip_levels } ),
	};

	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	const temporary = [ large_colour, large_detail, large_depth ];
	const encoder = device.createCommandEncoder( { label: 'spray pictures' } );
	for ( let k = 0; k < spray.meshes.length; k++ ) {
		const mesh = spray.meshes[ k ];
		// how deep the spray is, front to back (for the darkening of leaves behind others)
		let depth = 0.001;
		for ( let o = 0; o < mesh.vertices.length; o += PLANT_VERTEX_FLOATS ) {
			depth = Math.max( depth, Math.abs( mesh.vertices[ o + 2 ] ) );
		}
		const list = mesh.materials.map( ( file ) => materials[ file ] || createPlantMaterial( 'missing' ) );
		const data = new Float32Array( BAKE_BYTES / 4 );
		data.set( packPlantMaterials( list ).slice( 0, PLANT_MATERIALS_FLOATS ), 0 );
		data.set( [ spray.half_width, spray.height, depth, 0 ], PLANT_MATERIALS_FLOATS );
		// the empty part of the picture gets a leaf colour too, so no dark fringe bleeds into the edges
		const leaf = list[ list.length - 1 ];
		const empty = [ 0, 1, 2 ].map( ( i ) => ( leaf.base[ i ] + leaf.tip[ i ] ) * 0.5 );
		const info = await createResource( device, 'buffer', { label: 'spray settings', size: BAKE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data: data } );
		const vertices = await createResource( device, 'buffer', { label: 'spray vertices', size: mesh.vertices.byteLength, usage: storage, data: mesh.vertices } );
		const indices = await createResource( device, 'buffer', { label: 'spray indices', size: mesh.indices.byteLength, usage: storage, data: mesh.indices } );
		temporary.push( info, vertices, indices );
		const pass = encoder.beginRenderPass( {
			label: 'spray picture',
			colorAttachments: [
				{ view: large_colour.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [ empty[ 0 ], empty[ 1 ], empty[ 2 ], 0 ] },
				{ view: large_detail.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [ 0.5, 0.5, 1, 1 ] },
			],
			depthStencilAttachment: { view: large_depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
		} );
		pass.setPipeline( draw_pipeline );
		pass.setBindGroup( 0, await createResource( device, 'bind_group', { label: 'spray picture', pipeline: draw_pipeline, bindings: { 0: info, 1: vertices, 2: indices } } ) );
		pass.draw( mesh.index_count );
		pass.end();
		// each level is the one before it at half size, starting from the large picture
		for ( let level = 0; level < mip_levels; level++ ) {
			const one = ( texture, mip ) => texture.createView( { dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1, baseMipLevel: mip, mipLevelCount: 1 } );
			const source_colour = level === 0 ? large_colour.createView() : one( pictures.colour, level - 1 );
			const source_detail = level === 0 ? large_detail.createView() : one( pictures.detail, level - 1 );
			const shrink = encoder.beginRenderPass( {
				label: 'spray mip level ' + level,
				colorAttachments: [
					{ view: one( pictures.colour, level ), loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ] },
					{ view: one( pictures.detail, level ), loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ] },
				],
			} );
			shrink.setPipeline( shrink_pipeline );
			shrink.setBindGroup( 0, await createResource( device, 'bind_group', { label: 'spray mip level', pipeline: shrink_pipeline, bindings: { 3: source_colour, 4: source_detail } } ) );
			shrink.draw( 3 );
			shrink.end();
		}
	}
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
	for ( const item of temporary ) {
		item.destroy();
	}
	addViews( pictures );
	return pictures;
}

// One empty texel per texture: what plants without cards bind.
export async function createBlankSpray( device ) {
	const usage = GPUTextureUsage.TEXTURE_BINDING;
	const pictures = {
		colour: await createResource( device, 'texture', { label: 'blank spray colour', width: 1, height: 1, format: COLOUR_FORMAT, usage: usage } ),
		detail: await createResource( device, 'texture', { label: 'blank spray detail', width: 1, height: 1, format: DETAIL_FORMAT, usage: usage } ),
	};
	addViews( pictures );
	return pictures;
}

export function destroySpray( pictures ) {
	pictures.colour.destroy();
	pictures.detail.destroy();
}

function addViews( pictures ) {
	pictures.colour_view = pictures.colour.createView( { dimension: '2d-array' } );
	pictures.detail_view = pictures.detail.createView( { dimension: '2d-array' } );
}
