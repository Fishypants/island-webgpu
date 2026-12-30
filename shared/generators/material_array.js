// ---------------------------------------------------------------------------
// Material arrays: Material Editor materials baked into texture arrays, one layer
// per material. Shared by the terrain and the rocks, so there is one place that
// turns a material file into GPU textures for the world.
//
// Each array set has four rgba16float 2d-array textures (albedo, normal, orm, height)
// with full mip chains, a linear repeat sampler with 16x anisotropy, and the tile
// size (metres per tile) of each layer.
//
// Usage:
//	const array = await createMaterialArray( device, { label: 'rock', layers: 2, size: 1024 } );
//	await buildMaterialIntoArray( array, 0, 'limestone.json' );
//	array.views.albedo, array.views.normal, array.views.orm, array.views.height, array.sampler
//	array.tile_sizes[ 0 ]
//	await syncMaterialArray( array, [ 'coral_polyps.json' ] );   // or let it find layers for a list of files
// ---------------------------------------------------------------------------

import { createResource } from '../gpu/resources.js';
import { createMaterialEvaluator, evaluateMaterial } from './material_eval.js';
import { upgradeMaterial } from './material_layers.js';
import { loadLibraryFile } from '../../editors/framework/file_io.js';

export const MATERIAL_ARRAY_NAMES = [ 'albedo', 'normal', 'orm', 'height' ];
const FORMAT = 'rgba16float';

// Creates the arrays. The material evaluator can be shared between arrays (pass one in),
// otherwise a new one is made.
export async function createMaterialArray( device, { label, layers, size, evaluator = null } ) {
	const array = {
		device: device,
		label: label,
		size: size,
		layer_count: layers,
		mip_levels: Math.floor( Math.log2( size ) ) + 1,
		evaluator: evaluator || await createMaterialEvaluator( device ),
		textures: {},
		views: {},
		tile_sizes: new Array( layers ).fill( 2 ),
		material_files: new Array( layers ).fill( null ),
	};
	for ( const name of MATERIAL_ARRAY_NAMES ) {
		array.textures[ name ] = await createResource( device, 'texture', {
			label: label + ' ' + name + ' array',
			width: size,
			height: size,
			layers: layers,
			format: FORMAT,
			usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
			mip_levels: array.mip_levels,
		} );
		array.views[ name ] = array.textures[ name ].createView( { dimension: '2d-array' } );
	}
	array.sampler = await createResource( device, 'sampler', { label: label + ' material sampler', filter: 'linear', address: 'repeat', anisotropy: 16 } );
	return array;
}

// Makes sure every file in the list has a layer: builds the missing ones into layers the list does
// not use. array.material_files then tells which layer each is in (a file set to null there is built
// again). Files that find no room are left out, with a warning.
export async function syncMaterialArray( array, files ) {
	for ( const file of files ) {
		if ( array.material_files.includes( file ) ) {
			continue;
		}
		const layer = array.material_files.findIndex( ( item ) => !files.includes( item ) );
		if ( layer < 0 ) {
			console.warn( `No room for the ${ array.label } material ${ file }: at most ${ array.layer_count }` );
			continue;
		}
		try {
			await buildMaterialIntoArray( array, layer, file );
		} catch ( error ) {
			console.warn( `Could not build the ${ array.label } material ${ file }`, error );
		}
	}
}

// Loads a material file from assets/materials, evaluates it and copies every mip level
// of its outputs into layer `index`. Waits for the GPU so the evaluator is free afterwards.
export async function buildMaterialIntoArray( array, index, material_file ) {
	const device = array.device;
	const material = upgradeMaterial( await loadLibraryFile( 'materials', material_file ) );
	const result = await evaluateMaterial( array.evaluator, material, array.size );
	array.tile_sizes[ index ] = material.tile_size || 2;
	array.material_files[ index ] = material_file;
	const sources = {
		albedo: result.textures.albedo,
		normal: result.textures.normal,
		orm: result.orm,
		height: result.textures.height,
	};
	const encoder = device.createCommandEncoder( { label: array.label + ' material ' + material_file } );
	for ( const name of MATERIAL_ARRAY_NAMES ) {
		for ( let level = 0; level < array.mip_levels; level++ ) {
			const size = array.size >> level;
			encoder.copyTextureToTexture(
				{ texture: sources[ name ], mipLevel: level },
				{ texture: array.textures[ name ], mipLevel: level, origin: { x: 0, y: 0, z: index } },
				[ size, size, 1 ],
			);
		}
	}
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
}
