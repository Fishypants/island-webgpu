// ---------------------------------------------------------------------------
// Material evaluator: turns a material definition (see material_layers.js) into
// GPU textures, one per stack, plus a packed ORM texture, all with full mip chains.
// Shared by the Material Editor and the island, so both produce exactly the same result.
//
// Building one list of layers (a stack, or a group inside a stack):
//	start from a value (the stack's clear value; black for a group), then for each enabled layer:
//		value  = the layer computed (cs_layer), or for a group, its own layers built the same way
//		value  = the layer's adjustments applied, if any (cs_adjust: warp, levels, invert, then blur)
//		result = value blended over the result so far (cs_blend: blend mode, opacity, mask)
// Two textures take turns as "result so far" and "new result"; each nesting depth of groups
// has its own set of scratch textures. Stacks are built in dependency order, so Stack Input
// layers and masks always read finished stacks.
//
// Mip levels: every finished stack gets a mip chain (2 x 2 averages). The ORM texture's
// roughness is widened on smaller levels by how bumpy the normal map was underneath
// (Toksvig), so distant bumpy surfaces look matte instead of shiny.
//
// Usage:
//	const evaluator = await createMaterialEvaluator( device );
//	const result = await evaluateMaterial( evaluator, material, 1024 );
//	result.textures.albedo, result.textures.normal, ..., result.orm   (rgba16float, mipmapped)
// The textures belong to the evaluator and are reused by its next evaluation.
// ---------------------------------------------------------------------------

import { createResource } from '../gpu/resources.js';
import { loadShaderSource } from '../gpu/shader_loader.js';
import { LAYER_TYPES, BLEND_MODES, sortStacks, stackClearValue, hexToLinear, isNeutralAdjust } from './material_layers.js';

const FORMAT = 'rgba16float';
const PARAM_SLOTS = 24;
const USE_INPUT_SLOT = 23;         // 1 when a layer has an input stack
const LAYER_PARAM_BYTES = 208;   // size of LayerParams in material_layer.wgsl
const MAX_GROUP_DEPTH = 6;

// Binding types of material_layer.wgsl, in binding order.
const BINDINGS = [
	'uniform',                       // 0 layer params
	'texture',                       // 1 source (result so far)
	'texture',                       // 2 input_tex
	'texture',                       // 3 mask_tex
	'storage_texture:rgba16float',   // 4 layer_out
	'texture',                       // 5 layer_tex
	'storage_texture:rgba16float',   // 6 acc_out
];

const ENTRIES = [ 'cs_layer', 'cs_adjust', 'cs_blend', 'cs_pack_orm', 'cs_downsample', 'cs_downsample_orm' ];

export async function createMaterialEvaluator( device ) {
	const code = await loadShaderSource( 'material/material_layer.wgsl' );
	const module = await createResource( device, 'shader', { label: 'material_layer.wgsl', code: code } );
	const layout = await createResource( device, 'pipeline_layout', { label: 'material layers', bindings: BINDINGS } );
	const evaluator = {
		device: device,
		resolution: 0,
		pipelines: {},
		textures: {},       // stack name -> finished stack texture (mipmapped)
		orm: null,
		scratch: [],        // per group depth: { a, b, value, adjusted }
		param_buffers: [],  // one uniform buffer per dispatch in an evaluation, reused
	};
	for ( const entry of ENTRIES ) {
		evaluator.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: module, entry: entry, layout: layout } );
	}
	// 1 x 1 stand-ins for bindings a pass does not use
	const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
	evaluator.dummy_read = await createResource( device, 'texture', { label: 'material dummy read', width: 1, height: 1, format: FORMAT, usage: usage } );
	evaluator.dummy_write = await createResource( device, 'texture', { label: 'material dummy write', width: 1, height: 1, format: FORMAT, usage: usage } );
	return evaluator;
}

// Makes a texture of the evaluator's resolution (with a full mip chain when mipmapped is true).
function makeTexture( evaluator, label, mipmapped ) {
	return createResource( evaluator.device, 'texture', {
		label: label,
		width: evaluator.resolution,
		height: evaluator.resolution,
		format: FORMAT,
		usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
		mip_levels: mipmapped ? mipCount( evaluator.resolution ) : 1,
	} );
}

function mipCount( size ) {
	return Math.floor( Math.log2( size ) ) + 1;
}

// A view of one mip level.
function mipView( texture, level ) {
	return texture.createView( { baseMipLevel: level, mipLevelCount: 1 } );
}

// Builds every stack of the material at the given resolution and returns the textures.
// Throws (before touching the GPU) if stacks refer to each other in a circle or to a missing stack.
export async function evaluateMaterial( evaluator, material, resolution ) {
	const device = evaluator.device;
	const order = sortStacks( material );

	// (re)create textures when the resolution changes or new stacks appear
	if ( resolution !== evaluator.resolution ) {
		for ( const texture of Object.values( evaluator.textures ) ) {
			texture.destroy();
		}
		for ( const set of evaluator.scratch ) {
			for ( const texture of Object.values( set ) ) {
				texture.destroy();
			}
		}
		if ( evaluator.orm ) {
			evaluator.orm.destroy();
		}
		evaluator.textures = {};
		evaluator.scratch = [];
		evaluator.resolution = resolution;
		evaluator.orm = await makeTexture( evaluator, 'orm', true );
	}
	for ( const name of order ) {
		if ( !evaluator.textures[ name ] ) {
			evaluator.textures[ name ] = await makeTexture( evaluator, 'stack ' + name, true );
		}
	}

	const encoder = device.createCommandEncoder( { label: 'material ' + material.name } );
	let dispatch_count = 0;

	// one compute dispatch over a size x size area: packs the parameters into the next pooled
	// uniform buffer and binds the textures (texture views may be given for single mip levels)
	async function dispatch( entry, params, textures, size ) {
		if ( dispatch_count >= evaluator.param_buffers.length ) {
			evaluator.param_buffers.push( await createResource( device, 'buffer', {
				label: 'material layer params',
				size: LAYER_PARAM_BYTES,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			} ) );
		}
		const buffer = evaluator.param_buffers[ dispatch_count ];
		dispatch_count += 1;
		device.queue.writeBuffer( buffer, 0, params );
		const pipeline = evaluator.pipelines[ entry ];
		const group = await createResource( device, 'bind_group', {
			label: entry,
			pipeline: pipeline,
			bindings: {
				0: buffer,
				1: textures.source || evaluator.dummy_read,
				2: textures.input || evaluator.dummy_read,
				3: textures.mask || evaluator.dummy_read,
				4: textures.layer_out || evaluator.dummy_write,
				5: textures.layer || evaluator.dummy_read,
				6: textures.acc_out || evaluator.dummy_write,
			},
		} );
		const pass = encoder.beginComputePass( { label: entry } );
		pass.setPipeline( pipeline );
		pass.setBindGroup( 0, group );
		const groups = Math.ceil( size / 8 );
		pass.dispatchWorkgroups( groups, groups );
		pass.end();
	}

	// scratch textures for one group depth (made on first use)
	async function scratchAt( depth ) {
		if ( !evaluator.scratch[ depth ] ) {
			evaluator.scratch[ depth ] = {
				a: await makeTexture( evaluator, `scratch ${ depth } a`, false ),
				b: await makeTexture( evaluator, `scratch ${ depth } b`, false ),
				value: await makeTexture( evaluator, `scratch ${ depth } value`, false ),
				adjusted: await makeTexture( evaluator, `scratch ${ depth } adjusted`, false ),
			};
		}
		return evaluator.scratch[ depth ];
	}

	// builds a list of layers starting from start_value; returns the texture holding the result
	async function buildLayers( layers, start_value, depth, linear_colours ) {
		if ( depth >= MAX_GROUP_DEPTH ) {
			throw new Error( `Groups are nested more than ${ MAX_GROUP_DEPTH } deep` );
		}
		const scratch = await scratchAt( depth );
		await dispatch( 'cs_layer', packSolid( resolution, start_value ), { layer_out: scratch.a }, resolution );
		let current = scratch.a;
		let next = scratch.b;
		for ( let index = 0; index < layers.length; index++ ) {
			let layer = layers[ index ];
			if ( !layer.enabled ) {
				continue;
			}
			// Shape info: repeats the scatter layer it reads, with the same shapes and the same warp
			let seed = layerSeed( layer, index + depth * 101 );
			let shapes = null;
			if ( layer.type === 'scatter_info' ) {
				shapes = findScatter( material, layer.input );
				if ( !shapes ) {
					continue;
				}
				seed = shapes.seed;
				const own_adjust = layer.adjust || {};
				const shapes_adjust = shapes.layer.adjust || {};
				const adjust = Object.assign( {}, own_adjust, { warp: shapes_adjust.warp, warp_scale: shapes_adjust.warp_scale } );
				layer = Object.assign( {}, layer, { adjust: adjust } );
			}
			const colour_a = linear_colours ? hexToLinear( layer.colour_a ) : greyOf( layer.colour_a );
			const colour_b = linear_colours ? hexToLinear( layer.colour_b ) : greyOf( layer.colour_b );
			const params = packLayer( layer, resolution, seed, colour_a, colour_b, shapes ? shapes.layer : null );
			// the layer's value
			let value = scratch.value;
			if ( layer.type === 'group' ) {
				value = await buildLayers( layer.layers, [ 0, 0, 0 ], depth + 1, linear_colours );
			} else {
				const input = layer.input ? evaluator.textures[ layer.input ] : null;
				await dispatch( 'cs_layer', params, { source: current, input: input, layer_out: scratch.value }, resolution );
			}
			// its own adjustments
			if ( !isNeutralAdjust( layer.adjust ) ) {
				await dispatch( 'cs_adjust', params, { layer: value, layer_out: scratch.adjusted }, resolution );
				value = scratch.adjusted;
			}
			// blended over the result so far
			const mask = layer.mask ? evaluator.textures[ layer.mask ] : null;
			await dispatch( 'cs_blend', params, { source: current, mask: mask, layer: value, acc_out: next }, resolution );
			const swap = current;
			current = next;
			next = swap;
		}
		return current;
	}

	// every stack, in dependency order, copied into its own mipmapped texture
	for ( const stack_name of order ) {
		const result = await buildLayers( material.stacks[ stack_name ].layers, stackClearValue( stack_name ), 0, stack_name === 'albedo' );
		encoder.copyTextureToTexture( { texture: result }, { texture: evaluator.textures[ stack_name ] }, [ resolution, resolution ] );
	}

	// mip chains: plain 2 x 2 averages for every stack (normal maps are not re-normalised)
	const levels = mipCount( resolution );
	for ( const stack_name of order ) {
		const texture = evaluator.textures[ stack_name ];
		for ( let level = 1; level < levels; level++ ) {
			const size = resolution >> level;
			await dispatch( 'cs_downsample', packSolid( size, [ 0, 0, 0 ] ), { source: mipView( texture, level - 1 ), layer_out: mipView( texture, level ) }, size );
		}
	}

	// packed AO / roughness / metallic, with roughness widened on the smaller levels by the normal map
	const textures = evaluator.textures;
	if ( textures.ao && textures.roughness && textures.metallic ) {
		await dispatch( 'cs_pack_orm', packSolid( resolution, [ 0, 0, 0 ] ), {
			source: mipView( textures.ao, 0 ),
			input: mipView( textures.roughness, 0 ),
			mask: mipView( textures.metallic, 0 ),
			layer_out: mipView( evaluator.orm, 0 ),
		}, resolution );
		for ( let level = 1; level < levels; level++ ) {
			const size = resolution >> level;
			await dispatch( 'cs_downsample_orm', packSolid( size, [ 0, 0, 0 ] ), {
				source: mipView( evaluator.orm, level - 1 ),
				input: textures.normal ? mipView( textures.normal, level ) : null,
				layer_out: mipView( evaluator.orm, level ),
			}, size );
		}
	}
	device.queue.submit( [ encoder.finish() ] );
	return { textures: evaluator.textures, orm: evaluator.orm, order: order };
}

// Packs the LayerParams struct (material_layer.wgsl). Field order must match the shader.
// shapes: for Shape info, the scatter layer it reads; that layer's settings fill the first slots.
function packLayer( layer, resolution, seed, colour_a, colour_b, shapes ) {
	const info = LAYER_TYPES[ layer.type ];
	const data = new ArrayBuffer( LAYER_PARAM_BYTES );
	const as_uint = new Uint32Array( data );
	const as_float = new Float32Array( data );
	as_uint[ 0 ] = info.id;
	as_uint[ 1 ] = Math.max( 0, BLEND_MODES.indexOf( layer.blend || 'normal' ) );
	as_float[ 2 ] = layer.opacity === undefined ? 1 : layer.opacity;
	as_float[ 3 ] = resolution;
	as_uint[ 4 ] = seed;
	as_uint[ 5 ] = layer.mask ? 1 : 0;
	as_uint[ 6 ] = layer.mask_invert ? 1 : 0;
	as_float.set( [ colour_a[ 0 ], colour_a[ 1 ], colour_a[ 2 ], 1 ], 8 );
	as_float.set( [ colour_b[ 0 ], colour_b[ 1 ], colour_b[ 2 ], 1 ], 12 );
	let first_slot = 0;
	if ( shapes ) {
		first_slot = packParams( as_float, shapes, first_slot );
	}
	packParams( as_float, layer, first_slot );
	as_float[ 16 + USE_INPUT_SLOT ] = layer.input ? 1 : 0;
	const adjust = layer.adjust || {};
	as_float.set( [ adjust.in_low ?? 0, adjust.in_high ?? 1, adjust.gamma ?? 1, adjust.blur ?? 0 ], 40 );
	as_float.set( [ adjust.out_low ?? 0, adjust.out_high ?? 1, adjust.invert ? 1 : 0, 0 ], 44 );
	as_float.set( [ adjust.warp ?? 0, adjust.warp_scale ?? 6, 0, 0 ], 48 );
	return data;
}

// Writes a layer's own parameters from the given slot on; returns the slot after them.
function packParams( as_float, layer, first_slot ) {
	const params = LAYER_TYPES[ layer.type ].params;
	for ( let i = 0; i < params.length; i++ ) {
		const param = params[ i ];
		const value = layer.params[ param[ 0 ] ];
		as_float[ 16 + first_slot + i ] = value === undefined ? param[ 5 ] : value;
	}
	return first_slot + params.length;
}

// Each layer gets its own seed from its position plus its own seed setting.
function layerSeed( layer, index ) {
	return ( index + 1 ) * 7717 + ( layer.seed || 0 ) * 131;
}

// The bottom scatter layer of a stack (not inside a group) and its seed; null if there is none.
function findScatter( material, stack_name ) {
	const stack = material.stacks[ stack_name ];
	if ( !stack ) {
		return null;
	}
	for ( let index = 0; index < stack.layers.length; index++ ) {
		const layer = stack.layers[ index ];
		if ( layer.type === 'scatter' && layer.enabled ) {
			return { layer: layer, seed: layerSeed( layer, index ) };
		}
	}
	return null;
}

// Parameters for a plain solid fill (stack start values) or a resolution-only pass (mips, ORM).
function packSolid( resolution, value ) {
	return packLayer( { type: 'solid', params: {} }, resolution, 0, value, value );
}

// For grey stacks (height, roughness, ...) a colour picker value is used as-is: '#808080' = 0.5.
function greyOf( hex ) {
	const value = parseInt( hex.slice( 1 ), 16 );
	return [ ( ( value >> 16 ) & 255 ) / 255, ( ( value >> 8 ) & 255 ) / 255, ( value & 255 ) / 255 ];
}
