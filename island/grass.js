// ---------------------------------------------------------------------------
// Grass: small tufts that cover the ground around the camera, wherever the terrain shows its grass
// material. There would be far too many for the scatter to store, so they are grown on the GPU every
// frame (shaders/grass/grass_grow.wgsl): each spot always grows the same tuft.
//
// The tuft is an ordinary plant (assets/plants/grass.json: a few bent cards with the picture of
// grass_blades.json), so it can be changed in the Plant Editor, and it is drawn by the plant shader:
// same wind, light and shade as the other plants. It casts no shadows and is not in the leaf voxels.
//
// Usage:
//	const grass = await createGrass( device, renderer, terrain, scatter );
//	await loadGrass( grass, settings.grass );                                         // again after editing the plant
//	await encodeGrass( encoder, grass, settings.grass, rules, camera_position );      // each frame, before the scene
//	drawGrass( scene_pass, grass );                                                   // in the scene pass
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { upgradePlant, buildPlantMesh, plantMaterialFiles, plantSprayFile } from '../shared/generators/plant.js';
import { packPlantDraw, PLANT_DRAW_BYTES } from '../shared/generators/plant_material.js';
import { measureSpray, bakeSpray, destroySpray } from '../shared/generators/plant_spray.js';
import { loadLibraryFile } from '../editors/framework/file_io.js';

export const GRASS_DEFAULTS = {
	show: true,
	plant: 'grass.json',          // the tuft (assets/plants)
	grows_on: 'grass_moss.json',  // the terrain material it grows on
	density: 12,                  // tufts per square metre where it is thickest
	height_min: 0.4,              // metres
	height_max: 0.6,
	big_clumps: 0.06,             // share of tufts that are 1.7 x as large
	patchy: 1,                    // 0 = even .. 1 = patches with gaps between them
	spread: 0.62,                 // how far it thins out onto the soil around the grass
	distance: 45,                 // metres
	ground_blend: 0.35,           // how much of the ground's colour it takes on
	dry: 0.08,                    // share of tufts that are dry, straw-coloured
	hue: 6,                       // variation, degrees
	saturation: 1,
	saturation_variation: 0.15,
	brightness: 0.15,             // variation
};
const MESH_LODS = [ 0, 1, 3, 4 ];     // the plant LODs used: all cards, fewer subdivisions, half the cards, a quarter
const LIST_SIZE = 65536;              // tufts drawn per LOD, as grass_grow.wgsl
const SLOTS = 384;                    // cells in reach per side, at most
const INSTANCE_BYTES = 64;
const INFO_BYTES = 112;               // GrassInfo in grass_grow.wgsl
const BINDINGS = [
	'uniform',                // 0 grass info
	'uniform',                // 1 frame
	'uniform',                // 2 terrain info
	'unfilterable_texture',   // 3 height map
	'texture',                // 4 mask a
	'texture',                // 5 mask b
	'texture',                // 6 ambient occlusion and reef
	'texture:2d-array',       // 7 terrain material colours
	'uniform',                // 8 terrain material rules
	'sampler',                // 9
	'texture:2d-array',       // 10 the picture of the blades
	'storage',                // 11 instances
	'storage',                // 12 visible lists
	'storage',                // 13 draw arguments
];

export async function createGrass( device, renderer, terrain, scatter ) {
	const grass = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		scatter: scatter,          // the plant pipeline, the plants' motion and the shadows are shared
		pipelines: {},
		tuft: null,                // its meshes and picture, from loadGrass
		grow_group: null,
		terrain_texture: null,     // the height map grow_group holds
	};
	const module = await createResource( device, 'shader', { label: 'grass_grow.wgsl', code: await loadShaderSource( 'grass/grass_grow.wgsl' ) } );
	const layout = await createResource( device, 'pipeline_layout', { label: 'grass', bindings: BINDINGS } );
	for ( const entry of [ 'cs_reset', 'cs_grow', 'cs_limit' ] ) {
		grass.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: 'grass ' + entry, module: module, entry: entry, layout: layout } );
	}
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	grass.info_buffer = await createResource( device, 'buffer', { label: 'grass info', size: INFO_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	grass.instance_buffer = await createResource( device, 'buffer', { label: 'grass instances', size: SLOTS * SLOTS * INSTANCE_BYTES, usage: storage } );
	grass.visible_buffer = await createResource( device, 'buffer', { label: 'grass visible', size: MESH_LODS.length * LIST_SIZE * 4, usage: storage } );
	grass.args_buffer = await createResource( device, 'buffer', { label: 'grass draw args', size: MESH_LODS.length * 16, usage: storage | GPUBufferUsage.INDIRECT } );
	return grass;
}

// Loads the tuft's plant, builds its meshes and takes the picture of its blades.
export async function loadGrass( grass, settings ) {
	const device = grass.device;
	const renderer = grass.renderer;
	const scatter = grass.scatter;
	const plant = upgradePlant( await loadLibraryFile( 'plants', settings.plant ) );
	const spray_file = plantSprayFile( plant );
	if ( !spray_file ) {
		throw new Error( `${ settings.plant } has no cards with a picture: the grass needs them` );
	}
	const spray_plant = upgradePlant( await loadLibraryFile( 'plants', spray_file ) );
	const materials = {};
	for ( const file of [ ...plantMaterialFiles( plant ), ...plantMaterialFiles( spray_plant ) ] ) {
		materials[ file ] = await loadLibraryFile( 'plant_materials', file );
	}
	const measured = measureSpray( spray_plant );
	const pictures = await bakeSpray( device, measured, materials );
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
	const first = buildPlantMesh( plant, MESH_LODS[ 0 ], measured );
	const tuft = {
		pictures: pictures,
		reach: first.reach,
		height: first.height,
		leaf_tint: materials[ plantMaterialFiles( plant )[ 0 ] ].tip,
		index_counts: [],
		groups: [],
		buffers: [],
	};
	const draw_buffer = await createResource( device, 'buffer', { label: 'grass draw', size: PLANT_DRAW_BYTES, usage: uniform, data: packPlantDraw( plant, first, materials ) } );
	const pivot_buffer = await createResource( device, 'buffer', { label: 'grass pivots', size: first.pivots.byteLength, usage: storage, data: first.pivots } );
	tuft.buffers.push( draw_buffer, pivot_buffer );
	for ( let i = 0; i < MESH_LODS.length; i++ ) {
		const mesh = buildPlantMesh( plant, MESH_LODS[ i ], measured );
		const vertices = await createResource( device, 'buffer', { label: 'grass vertices ' + i, size: mesh.vertices.byteLength, usage: storage, data: mesh.vertices } );
		const indices = await createResource( device, 'buffer', { label: 'grass indices ' + i, size: mesh.indices.byteLength, usage: storage, data: mesh.indices } );
		tuft.buffers.push( vertices, indices );
		tuft.index_counts.push( mesh.index_count );
		tuft.groups.push( await createResource( device, 'bind_group', {
			label: 'grass draw lod ' + i,
			pipeline: scatter.plant_pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: draw_buffer,
				2: scatter.plant_motion_buffer,
				3: vertices,
				4: indices,
				5: grass.instance_buffer,
				6: { buffer: grass.visible_buffer, offset: i * LIST_SIZE * 4, size: LIST_SIZE * 4 },
				7: renderer.irradiance_buffer,
				8: renderer.transmittance_lut,
				9: renderer.lut_sampler,
				10: renderer.cloud_shadow_map,
				11: renderer.caustics_buffer,
				12: renderer.caustics_map,
				13: renderer.caustics_sampler,
				14: pictures.colour_view,
				15: pictures.detail_view,
				16: scatter.spray_sampler,
				17: scatter.shadows.info_buffer,
				18: scatter.shadows.array_view,
				19: scatter.shadows.sampler,
				21: pivot_buffer,
				24: renderer.sky_voxel_buffer,
				25: renderer.sky_voxel_map,
				26: renderer.sky_ground_map,
				27: scatter.plant_textures.views.albedo,
				28: scatter.plant_textures.views.normal,
				29: scatter.plant_textures.views.orm,
				30: scatter.plant_textures.views.height,
				31: scatter.plant_textures.sampler,
			},
		} ) );
	}
	// the old tuft goes only when no frame draws with it any more
	const old = grass.tuft;
	grass.tuft = tuft;
	grass.grow_group = null;
	if ( old ) {
		await device.queue.onSubmittedWorkDone();
		old.buffers.forEach( ( buffer ) => buffer.destroy() );
		destroySpray( old.pictures );
	}
}

// Every frame, before the scene pass: grows the tufts in reach and in view.
// rules: the terrain material rules, to find the material the grass grows on.
export async function encodeGrass( encoder, grass, settings, rules, camera_position ) {
	const terrain = grass.terrain;
	const material = rules.materials.findIndex( ( rule ) => rule.material === settings.grows_on && rule.enabled );
	grass.growing = settings.show && grass.tuft !== null && material >= 0 && settings.density > 0;
	if ( !grass.growing ) {
		return;
	}
	const tuft = grass.tuft;
	// the terrain makes new textures when its resolution changes: bind the new ones
	if ( !grass.grow_group || grass.terrain_texture !== terrain.height_texture ) {
		grass.terrain_texture = terrain.height_texture;
		grass.grow_group = await createResource( grass.device, 'bind_group', {
			label: 'grass',
			pipeline: grass.pipelines.cs_grow,
			bindings: {
				0: grass.info_buffer,
				1: grass.renderer.frame_buffer,
				2: terrain.info_buffer,
				3: terrain.height_texture,
				4: terrain.mask_a,
				5: terrain.mask_b,
				6: terrain.ao_texture,
				7: terrain.material_set.views.albedo,
				8: terrain.material_set.uniform_buffer,
				9: grass.renderer.lut_sampler,
				10: tuft.pictures.colour_view,
				11: grass.instance_buffer,
				12: grass.visible_buffer,
				13: grass.args_buffer,
			},
		} );
	}
	// one cell per tuft; very dense grass over a very long distance is thinned to fit the buffer
	const cell_size = Math.max( 1 / Math.sqrt( settings.density ), 2 * settings.distance / ( SLOTS - 2 ) );
	const cells = Math.ceil( 2 * settings.distance / cell_size ) + 1;
	const info = new ArrayBuffer( INFO_BYTES );
	const as_int = new Int32Array( info );
	const as_uint = new Uint32Array( info );
	const as_float = new Float32Array( info );
	as_int[ 0 ] = Math.floor( ( camera_position[ 0 ] - settings.distance ) / cell_size );
	as_int[ 1 ] = Math.floor( ( camera_position[ 2 ] - settings.distance ) / cell_size );
	as_uint[ 2 ] = cells;
	as_uint[ 3 ] = SLOTS;
	as_float.set( [ cell_size, settings.distance, 1, tuft.reach ], 4 );
	as_float.set( [ settings.height_min / tuft.height, settings.height_max / tuft.height, settings.big_clumps, settings.spread ], 8 );
	as_uint[ 12 ] = material;
	as_float.set( [ settings.ground_blend, settings.hue, settings.saturation_variation ], 13 );
	as_float.set( [ settings.saturation, settings.brightness, settings.patchy, tuft.height ], 16 );
	as_float.set( tuft.leaf_tint, 20 );
	as_float[ 23 ] = settings.dry;
	as_uint.set( tuft.index_counts, 24 );
	grass.device.queue.writeBuffer( grass.info_buffer, 0, info );

	const pass = encoder.beginComputePass( { label: 'grass' } );
	pass.setBindGroup( 0, grass.grow_group );
	pass.setPipeline( grass.pipelines.cs_reset );
	pass.dispatchWorkgroups( 1 );
	pass.setPipeline( grass.pipelines.cs_grow );
	pass.dispatchWorkgroups( Math.ceil( cells / 8 ), Math.ceil( cells / 8 ) );
	pass.setPipeline( grass.pipelines.cs_limit );
	pass.dispatchWorkgroups( 1 );
	pass.end();
}

export function drawGrass( pass, grass ) {
	if ( !grass.growing ) {
		return;
	}
	pass.setPipeline( grass.scatter.plant_pipeline );
	grass.tuft.groups.forEach( ( group, i ) => {
		pass.setBindGroup( 0, group );
		pass.drawIndirect( grass.args_buffer, i * 16 );
	} );
}
