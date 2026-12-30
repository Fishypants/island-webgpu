// ---------------------------------------------------------------------------
// Leaf voxels: a coarse 3D grid over the island that knows how many leaves are where, and from that
// how much of the sky every place sees. The terrain, rocks and plants multiply it into the light of
// the sky (shaders/lib/sky_voxels.wgsl), so it gets darker where plants stand close together.
//
// It also works out how much sun gets where, and the light the sunny leaves and ground throw onto
// what is around them (one bounce): green under the plants, warm off the sand.
//
// The sky is only worked out after a placement (plants stay where they are) or when the leaf density
// setting changes, the sun also when it moved; drawing just reads one 3D texture. That texture, the ground heights under the grid and
// the settings are shared renderer resources (shared/renderer.js), as the shaders of every page
// that shows plants bind them. Strength 0, their start value, means off.
//
// Usage:
//	const voxels = await createSkyVoxels( device, renderer, terrain, instance_buffer, HDR_FORMAT );
//	mesh.leaf_points = gatherLeafPoints( vertices, 20, indices, plantTriangleShare );   // per mesh
//	await buildSkyVoxels( voxels, meshes, instance_count );              // after placing
//	updateSkyVoxels( encoder, voxels, settings.sky_voxels, sun_dir );    // each frame
//	advanceSkyVoxels( voxels );                                          // after submitting it
//	drawSkyVoxelView( encoder, voxels );                                 // debug view, after the frame
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { SKY_VOXEL_CELLS, SKY_VOXEL_LAYERS } from '../shared/renderer.js';

export const SKY_VOXEL_VIEWS = [ 'Off', 'Leaf voxels', 'Sky visibility', 'Sunlight', 'Bounced light' ];
export const SKY_VOXEL_DEFAULTS = {
	strength: 1,          // how dark it gets (0 = off)
	darkest: 0.15,        // the sky light left in the deepest shade (0 .. 1)
	leaf_density: 1,      // x how much light the leaves stop
	bounce: 2,            // x the sunlight thrown back by leaves and ground (0 = off). Only one bounce
	                      // is worked out; above 1 makes up for the ones after it
	view: 'Off',
};
const MAX_MESHES = 80;          // as scatter.js
const MAX_POINTS = 32768;       // leaf points of all meshes together
const SMALLEST_LUMP = 0.9;      // metres: leaves closer than this are gathered into one point
const LUMPS_ACROSS = 6;         // and into about this many lumps from the middle to the edge of a large plant
const BUILD_BINDINGS = [
	'uniform',                          // 0 settings
	'read_only_storage',                // 1 instances
	'read_only_storage',                // 2 mesh points: first, count
	'read_only_storage',                // 3 points
	'storage',                          // 4 density
	'uniform',                          // 5 terrain info
	'unfilterable_texture',             // 6 height map
	'storage',                          // 7 ground heights
	'storage_texture:rgba16float',      // 8 ground heights, as a texture
	'storage_texture:rgba16float:3d',   // 9 visibility
	'storage',                          // 10 the rock part of the density
];
const LIGHT_BINDINGS = [
	'uniform',                          // 0 settings
	'uniform',                          // 1 frame (the sun)
	'read_only_storage',                // 2 density
	'read_only_storage',                // 3 the rock part of it
	'read_only_storage',                // 4 ground heights
	'storage',                          // 5 sunlight per cell
	'storage',                          // 6 light of the ground per column
	'storage_texture:rgba16float:3d',   // 7 bounced light
	'uniform',                          // 8 terrain info
	'texture',                          // 9 mask a
	'texture',                          // 10 mask b
	'texture',                          // 11 ambient occlusion and reef
	'texture:2d-array',                 // 12 terrain material colours
	'uniform',                          // 13 terrain material rules
	'sampler',                          // 14
];

export async function createSkyVoxels( device, renderer, terrain, instance_buffer, hdr_format ) {
	const voxels = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		instance_buffer: instance_buffer,
		pipelines: {},
		light_layer: SKY_VOXEL_LAYERS,        // the layer whose bounced light is next (all done)
		next_light_layer: SKY_VOXEL_LAYERS,
		light_key: '',             // the sun and leaf density it was worked out for
		build_group: null,         // made by the first build: the terrain has no textures before
		terrain_texture: null,     // the height map build_group holds
		instance_count: 0,
		settings: Object.assign( {}, SKY_VOXEL_DEFAULTS, { strength: 0 } ),
		built_density: -1,         // the leaf density the visibility was worked out with
	};
	const module = await createResource( device, 'shader', { label: 'sky_voxels_build.wgsl', code: await loadShaderSource( 'sky_voxels/sky_voxels_build.wgsl' ) } );
	const layout = await createResource( device, 'pipeline_layout', { label: 'sky voxels', bindings: BUILD_BINDINGS } );
	for ( const entry of [ 'cs_ground', 'cs_clear', 'cs_stamp', 'cs_visibility' ] ) {
		voxels.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: module, entry: entry, layout: layout } );
	}
	const light_module = await createResource( device, 'shader', { label: 'sky_voxels_light.wgsl', code: await loadShaderSource( 'sky_voxels/sky_voxels_light.wgsl' ) } );
	const light_layout = await createResource( device, 'pipeline_layout', { label: 'sky voxel light', bindings: LIGHT_BINDINGS } );
	for ( const entry of [ 'cs_sun', 'cs_ground_light', 'cs_bounce' ] ) {
		voxels.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: light_module, entry: entry, layout: light_layout } );
	}
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	const columns = SKY_VOXEL_CELLS * SKY_VOXEL_CELLS;
	voxels.mesh_points_buffer = await createResource( device, 'buffer', { label: 'sky voxel mesh points', size: MAX_MESHES * 16, usage: storage } );
	voxels.points_buffer = await createResource( device, 'buffer', { label: 'sky voxel points', size: MAX_POINTS * 16, usage: storage } );
	voxels.density_buffer = await createResource( device, 'buffer', { label: 'sky voxel density', size: columns * SKY_VOXEL_LAYERS * 4, usage: storage } );
	voxels.solid_buffer = await createResource( device, 'buffer', { label: 'sky voxel rocks', size: columns * SKY_VOXEL_LAYERS * 4, usage: storage } );
	voxels.sunlight_buffer = await createResource( device, 'buffer', { label: 'sky voxel sunlight', size: columns * SKY_VOXEL_LAYERS * 4, usage: storage } );
	voxels.ground_light_buffer = await createResource( device, 'buffer', { label: 'sky voxel ground light', size: columns * 16, usage: storage } );
	voxels.ground_buffer = await createResource( device, 'buffer', { label: 'sky voxel ground', size: columns * 4, usage: storage } );

	// the debug view, drawn over the finished frame
	const view_module = await createResource( device, 'shader', { label: 'sky_voxels_view.wgsl', code: await loadShaderSource( 'sky_voxels/sky_voxels_view.wgsl' ) } );
	voxels.view_pipeline = await createResource( device, 'render_pipeline', { label: 'sky voxel view', module: view_module, target_format: hdr_format } );
	voxels.view_group = await createResource( device, 'bind_group', {
		label: 'sky voxel view',
		pipeline: voxels.view_pipeline,
		bindings: {
			0: renderer.frame_buffer,
			1: renderer.sky_voxel_buffer,
			2: renderer.sky_voxel_map,
			3: renderer.sky_ground_map,
			4: renderer.lut_sampler,
			5: voxels.density_buffer,
			6: renderer.irradiance_buffer,
		},
	} );
	return voxels;
}

// A mesh's leaves as a short list of points: [ x, y, z, leaf area ] each, in the mesh's own space.
// Triangles near each other are gathered into one point in their middle. stride: floats per vertex
// (the position comes first). share( vertices, offset ): how much of a triangle's area stops
// light, from its first vertex.
export function gatherLeafPoints( vertices, stride, indices, share ) {
	let reach = 0;
	for ( let o = 0; o < vertices.length; o += stride ) {
		reach = Math.max( reach, Math.abs( vertices[ o ] ), Math.abs( vertices[ o + 1 ] ), Math.abs( vertices[ o + 2 ] ) );
	}
	const lump_size = Math.max( SMALLEST_LUMP, reach / LUMPS_ACROSS );
	const lumps = new Map();
	for ( let i = 0; i < indices.length; i += 3 ) {
		const a = indices[ i ] * stride;
		const b = indices[ i + 1 ] * stride;
		const c = indices[ i + 2 ] * stride;
		const ab = [ vertices[ b ] - vertices[ a ], vertices[ b + 1 ] - vertices[ a + 1 ], vertices[ b + 2 ] - vertices[ a + 2 ] ];
		const ac = [ vertices[ c ] - vertices[ a ], vertices[ c + 1 ] - vertices[ a + 1 ], vertices[ c + 2 ] - vertices[ a + 2 ] ];
		const area = 0.5 * Math.hypot( ab[ 1 ] * ac[ 2 ] - ab[ 2 ] * ac[ 1 ], ab[ 2 ] * ac[ 0 ] - ab[ 0 ] * ac[ 2 ], ab[ 0 ] * ac[ 1 ] - ab[ 1 ] * ac[ 0 ] ) * share( vertices, a );
		if ( !( area > 0 ) ) {
			continue;
		}
		const middle = [ 0, 1, 2 ].map( ( axis ) => ( vertices[ a + axis ] + vertices[ b + axis ] + vertices[ c + axis ] ) / 3 );
		const key = middle.map( ( value ) => Math.floor( value / lump_size + 0.5 ) ).join( ',' );
		let lump = lumps.get( key );
		if ( !lump ) {
			lump = [ 0, 0, 0, 0 ];
			lumps.set( key, lump );
		}
		lump[ 0 ] += middle[ 0 ] * area;
		lump[ 1 ] += middle[ 1 ] * area;
		lump[ 2 ] += middle[ 2 ] * area;
		lump[ 3 ] += area;
	}
	return [ ...lumps.values() ].map( ( lump ) => [ lump[ 0 ] / lump[ 3 ], lump[ 1 ] / lump[ 3 ], lump[ 2 ] / lump[ 3 ], lump[ 3 ] ] );
}

// share for gatherLeafPoints. Leaves count in full. Half of a card is gaps between its leaves, and
// a tube is round: half its surface is behind the other half. (Vertex layout: shared/generators/plant.js)
export function plantTriangleShare( vertices, offset ) {
	const is_card = vertices[ offset + 3 ] % 256 >= 32;
	const is_tube = Math.hypot( vertices[ offset + 12 ], vertices[ offset + 13 ], vertices[ offset + 14 ] ) < 0.5;
	return is_card || is_tube ? 0.5 : 1;
}

// Rocks are solid: their surface alone has to stop the light.
export function rockTriangleShare() {
	return 6;
}

// Fills the grid from the placed objects and works out the sky visibility.
// meshes: scatter's list, each with its leaf_points; instance.info.x is the number of its mesh.
export async function buildSkyVoxels( voxels, meshes, instance_count ) {
	const device = voxels.device;
	const terrain = voxels.terrain;
	voxels.instance_count = instance_count;
	if ( voxels.terrain_texture !== terrain.height_texture ) {
		voxels.terrain_texture = terrain.height_texture;
		voxels.build_group = await createResource( device, 'bind_group', {
			label: 'sky voxels',
			pipeline: voxels.pipelines.cs_ground,
			bindings: {
				0: voxels.renderer.sky_voxel_buffer,
				1: voxels.instance_buffer,
				2: voxels.mesh_points_buffer,
				3: voxels.points_buffer,
				4: voxels.density_buffer,
				5: terrain.info_buffer,
				6: terrain.height_texture,
				7: voxels.ground_buffer,
				8: voxels.renderer.sky_ground_map,
				9: voxels.renderer.sky_voxel_map,
				10: voxels.solid_buffer,
			},
		} );
		voxels.light_group = await createResource( device, 'bind_group', {
			label: 'sky voxel light',
			pipeline: voxels.pipelines.cs_sun,
			bindings: {
				0: voxels.renderer.sky_voxel_buffer,
				1: voxels.renderer.frame_buffer,
				2: voxels.density_buffer,
				3: voxels.solid_buffer,
				4: voxels.ground_buffer,
				5: voxels.sunlight_buffer,
				6: voxels.ground_light_buffer,
				7: voxels.renderer.sky_voxel_map,
				8: terrain.info_buffer,
				9: terrain.mask_a,
				10: terrain.mask_b,
				11: terrain.ao_texture,
				12: terrain.material_set.views.albedo,
				13: terrain.material_set.uniform_buffer,
				14: voxels.renderer.lut_sampler,
			},
		} );
	}
	// the points of every mesh, one after another
	const ranges = new Uint32Array( MAX_MESHES * 4 );
	const points = [];
	meshes.forEach( ( mesh, m ) => {
		if ( points.length + mesh.leaf_points.length > MAX_POINTS ) {
			console.warn( `Sky voxels: too many leaf points, ${ mesh.key } is left out` );
			return;
		}
		ranges.set( [ points.length, mesh.leaf_points.length, mesh.plant ? 0 : 1, 0 ], m * 4 );
		points.push( ...mesh.leaf_points );
	} );
	device.queue.writeBuffer( voxels.mesh_points_buffer, 0, ranges );
	if ( points.length > 0 ) {
		device.queue.writeBuffer( voxels.points_buffer, 0, new Float32Array( points.flat() ) );
	}
	uploadSettings( voxels );

	const encoder = device.createCommandEncoder( { label: 'sky voxels' } );
	const pass = encoder.beginComputePass( { label: 'sky voxels' } );
	pass.setBindGroup( 0, voxels.build_group );
	pass.setPipeline( voxels.pipelines.cs_ground );
	pass.dispatchWorkgroups( SKY_VOXEL_CELLS / 8, SKY_VOXEL_CELLS / 8 );
	pass.setPipeline( voxels.pipelines.cs_clear );
	pass.dispatchWorkgroups( SKY_VOXEL_CELLS, SKY_VOXEL_LAYERS );
	pass.setPipeline( voxels.pipelines.cs_stamp );
	pass.dispatchWorkgroups( Math.ceil( instance_count / 64 ) );
	pass.end();
	encodeVisibility( encoder, voxels );
	device.queue.submit( [ encoder.finish() ] );
	voxels.light_key = '';   // the next frames work out the sunlight again
	await device.queue.onSubmittedWorkDone();
}

function encodeVisibility( encoder, voxels ) {
	const pass = encoder.beginComputePass( { label: 'sky visibility' } );
	pass.setBindGroup( 0, voxels.build_group );
	pass.setPipeline( voxels.pipelines.cs_visibility );
	pass.dispatchWorkgroups( SKY_VOXEL_CELLS / 8, SKY_VOXEL_CELLS / 8, SKY_VOXEL_LAYERS );
	pass.end();
	voxels.built_density = voxels.settings.leaf_density;
}

// The settings the shaders read (SkyVoxels in lib/sky_voxels.wgsl).
function uploadSettings( voxels ) {
	const settings = voxels.settings;
	voxels.device.queue.writeBuffer( voxels.renderer.sky_voxel_buffer, 0, new Float32Array( [
		settings.strength, SKY_VOXEL_VIEWS.indexOf( settings.view ), settings.leaf_density, voxels.instance_count,
		settings.darkest, settings.bounce, voxels.light_layer, 0,
	] ) );
}

// Every frame, into its encoder. A new leaf density works the visibility out again (the voxels
// stay). After that, or when the sun moved or the plants changed, the sunlight and its bounce are
// worked out again: the sun and the ground at once, then one layer of the grid per frame.
export function updateSkyVoxels( encoder, voxels, settings, sun_dir ) {
	voxels.settings = settings;
	const ready = voxels.build_group && voxels.terrain_texture === voxels.terrain.height_texture;
	const light_wanted = settings.bounce > 0 || settings.view === 'Sunlight' || settings.view === 'Bounced light';
	const light_key = sun_dir.map( ( value ) => value.toFixed( 3 ) ).join( ',' ) + ',' + settings.leaf_density;
	const start_light = ready && light_wanted && voxels.light_layer === SKY_VOXEL_LAYERS && voxels.light_key !== light_key;
	if ( start_light ) {
		voxels.light_key = light_key;
		voxels.light_layer = 0;
	}
	uploadSettings( voxels );
	if ( !ready ) {
		return;
	}
	if ( voxels.built_density !== settings.leaf_density ) {
		encodeVisibility( encoder, voxels );
	}
	if ( voxels.light_layer === SKY_VOXEL_LAYERS ) {
		return;
	}
	const groups = SKY_VOXEL_CELLS / 8;
	const pass = encoder.beginComputePass( { label: 'sky voxel light' } );
	pass.setBindGroup( 0, voxels.light_group );
	if ( start_light ) {
		pass.setPipeline( voxels.pipelines.cs_sun );
		pass.dispatchWorkgroups( groups, groups, SKY_VOXEL_LAYERS );
		pass.setPipeline( voxels.pipelines.cs_ground_light );
		pass.dispatchWorkgroups( groups, groups );
	}
	pass.setPipeline( voxels.pipelines.cs_bounce );
	pass.dispatchWorkgroups( groups, groups );
	pass.end();
	voxels.next_light_layer = voxels.light_layer + 1;
}

// After the frame was submitted: the next one goes on with the layer above.
export function advanceSkyVoxels( voxels ) {
	voxels.light_layer = voxels.next_light_layer;
}

export function drawSkyVoxelView( encoder, voxels ) {
	if ( voxels.settings.view === 'Off' ) {
		return;
	}
	const pass = encoder.beginRenderPass( {
		label: 'sky voxel view',
		colorAttachments: [ { view: voxels.renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
	} );
	pass.setPipeline( voxels.view_pipeline );
	pass.setBindGroup( 0, voxels.view_group );
	pass.draw( 3 );
	pass.end();
}
