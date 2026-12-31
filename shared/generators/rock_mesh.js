// ---------------------------------------------------------------------------
// Rock mesh builder: turns a rock definition (see rock_layers.js) into GPU meshes,
// one per level of detail. Shared by the Rock Editor and the island.
//
// LOD 0: the compute passes in rock/rock_mesh.wgsl evaluate the rock's SDF on its grid
// (40 to 160 cells across, see ROCK_GRIDS) and mesh it with surface nets.
// LOD 1 - 5: LOD 0 read back and decimated (shared/generators/mesh_decimate.js) to the rock's
// lod_fractions of the LOD 0 triangle count, each from the one before.
// Normals: every LOD's normals come from its own triangles (area-weighted face normals), so the
// shading matches the shape actually drawn. (The SDF's gradient carries detail finer than the
// grid, which the mesh cannot show, and decimated LODs lose more; their lighting looked noisy.)
// So each LOD has its own vertex buffer: only the vertices it uses, with its own normals.
//
// Two-step layers (top level only, one of each per rock), done in layer order before the full build:
//	Facet    the layers below it are meshed and decimated to its triangle count; the full build
//	         measures the distance to that faceted mesh
//	Smooth   the layers below it are evaluated on the grid and blurred (3D Gaussian); the full
//	         build reads that blurred volume
//
// Per LOD:
//	vertices   storage buffer of RockVertex (position + AO, normal), 32 bytes each
//	indices    storage buffer of u32, three per triangle
//	counters   indirect draw arguments ( index count, 1, 0, 0 ), then the vertex count and,
//	           for LOD 0, the mesh bounds (see readRockMeshCounts)
// Drawing uses index pulling: a non-indexed indirect draw whose vertex shader reads
// indices[ vertex_index ] and then the vertex.
//
// Usage:
//	const builder = await createRockMeshBuilder( device );
//	const meshes = await buildRockMeshes( builder, rock );            // [ lod0 ... lod5 ], the builder's own set
//	const set = await createRockMeshSet( builder, rockGridSize( rock ) );
//	await buildRockMeshes( builder, rock, set );                       // into a set of your own (the island)
//	const counts = await readRockMeshCounts( builder, meshes );       // [ { vertices, triangles, ... } ]
//	pass.drawIndirect( meshes[ 0 ].counters, 0 );
// Without a set passed in, the meshes belong to the builder and are reused by its next build of the
// same grid size. The SDF scratch buffers are always shared, so build one rock at a time.
// ---------------------------------------------------------------------------

import { createResource } from '../gpu/resources.js';
import { loadShaderSource } from '../gpu/shader_loader.js';
import { ROCK_GRIDS, MAX_ROCK_INSTRUCTIONS, ROCK_INSTRUCTION_FLOATS, MAX_FACET_TRIANGLES, DEFAULT_LOD_FRACTIONS, packRockInstructions } from './rock_layers.js';
import { decimateMesh } from './mesh_decimate.js';

export const ROCK_LOD_COUNT = 6;
const VERTEX_BYTES = 32;
const ENTRIES = [ 'cs_sdf', 'cs_vertices', 'cs_quads', 'cs_finalize', 'cs_blur_x', 'cs_blur_y', 'cs_blur_z' ];
const INFO_BYTES = 48;   // RockInfo in rock_mesh.wgsl

// Binding types of rock_mesh.wgsl, in binding order.
const BINDINGS = [
	'uniform',             // 0 info
	'read_only_storage',   // 1 instructions
	'read_only_storage',   // 2 params
	'storage',             // 3 sdf
	'storage',             // 4 cell_vertex
	'storage',             // 5 vertices
	'storage',             // 6 indices
	'storage',             // 7 counters
	'read_only_storage',   // 8 facet triangles
	'storage',             // 9 smooth volume
];
// Two layouts, so neither has more than 8 storage buffers (see 'pipeline_layout' in resources.js):
// cs_quads, the only one that writes the indices, has its own.
const BUILD_STORAGE = [ 1, 2, 3, 4, 5, 7, 8, 9 ];
const QUADS_STORAGE = [ 3, 4, 6, 7 ];

export async function createRockMeshBuilder( device ) {
	const code = await loadShaderSource( 'rock/rock_mesh.wgsl' );
	const module = await createResource( device, 'shader', { label: 'rock_mesh.wgsl', code: code } );
	const build_layout = await createResource( device, 'pipeline_layout', { label: 'rock mesh', bindings: BINDINGS, storage: BUILD_STORAGE } );
	const quads_layout = await createResource( device, 'pipeline_layout', { label: 'rock mesh quads', bindings: BINDINGS, storage: QUADS_STORAGE } );
	const builder = {
		device: device,
		pipelines: {},
		meshes: {},    // grid size -> the builder's own mesh set (used when no set is passed in)
		scratch: {},   // grid size -> per LOD scratch buffers, shared by every mesh set
	};
	for ( const entry of ENTRIES ) {
		const layout = entry === 'cs_quads' ? quads_layout : build_layout;
		builder.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: entry, module: module, entry: entry, layout: layout } );
	}
	builder.instruction_buffer = await createResource( device, 'buffer', {
		label: 'rock instructions',
		size: MAX_ROCK_INSTRUCTIONS * ROCK_INSTRUCTION_FLOATS * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	} );
	builder.param_buffer = await createResource( device, 'buffer', {
		label: 'rock params',
		size: MAX_ROCK_INSTRUCTIONS * 8 * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	} );
	// corners of the faceted mesh for a Facet layer (three vec4 per triangle)
	builder.facet_buffer = await createResource( device, 'buffer', {
		label: 'rock facet triangles',
		size: MAX_FACET_TRIANGLES * 3 * 16,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	} );
	return builder;
}

// Scratch buffers for one grid size (the SDF values, the cell -> vertex table and the blurred volume).
// Shared by every mesh set of that grid size, since they are only needed while building.
async function getScratch( builder, grid ) {
	if ( builder.scratch[ grid ] ) {
		return builder.scratch[ grid ];
	}
	const device = builder.device;
	const points = grid + 1;
	builder.scratch[ grid ] = {
		sdf: await createResource( device, 'buffer', { label: 'rock sdf ' + grid, size: points * points * points * 4, usage: GPUBufferUsage.STORAGE } ),
		cell_vertex: await createResource( device, 'buffer', { label: 'rock cell vertex ' + grid, size: grid * grid * grid * 4, usage: GPUBufferUsage.STORAGE } ),
		smooth: await createResource( device, 'buffer', { label: 'rock smooth volume ' + grid, size: points * points * points * 4, usage: GPUBufferUsage.STORAGE } ),
	};
	return builder.scratch[ grid ];
}

// Makes the buffers of one rock mesh for a grid size: LOD 0's vertices, indices, counters and
// build bind group, and counters for the other LODs (their index buffers are made when built,
// at the size they need, and share LOD 0's vertices).
// Room for 3 vertices per grid column: plenty for rocks (a sphere uses about 0.5).
export async function createRockMeshSet( builder, grid, label = 'rock' ) {
	const device = builder.device;
	const scratch = await getScratch( builder, grid );
	const meshes = [];
	for ( let lod = 0; lod < ROCK_LOD_COUNT; lod++ ) {
		const name = label + ' lod ' + lod;
		const mesh = { lod: lod, grid: grid, vertices: null, vertex_capacity: 0, indices: null, index_capacity: 0 };
		mesh.counters = await createResource( device, 'buffer', {
			label: name + ' counters',
			size: 32,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
		} );
		mesh.readback = await createResource( device, 'buffer', { label: name + ' readback', size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST } );
		meshes.push( mesh );
	}
	const lod0 = meshes[ 0 ];
	lod0.max_vertices = grid * grid * 3;
	lod0.max_indices = lod0.max_vertices * 6;
	lod0.info_buffer = await createResource( device, 'buffer', { label: label + ' info', size: INFO_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	lod0.vertices = await createResource( device, 'buffer', { label: label + ' lod 0 vertices', size: lod0.max_vertices * VERTEX_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST } );
	lod0.vertex_capacity = lod0.max_vertices;
	lod0.indices = await createResource( device, 'buffer', { label: label + ' lod 0 indices', size: lod0.max_indices * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC } );
	lod0.index_capacity = lod0.max_indices;
	const bindings = {
		0: lod0.info_buffer,
		1: builder.instruction_buffer,
		2: builder.param_buffer,
		3: scratch.sdf,
		4: scratch.cell_vertex,
		5: lod0.vertices,
		6: lod0.indices,
		7: lod0.counters,
		8: builder.facet_buffer,
		9: scratch.smooth,
	};
	lod0.bind_group = await createResource( device, 'bind_group', { label: label + ' build', pipeline: builder.pipelines.cs_sdf, bindings: bindings, storage: BUILD_STORAGE } );
	lod0.quads_group = await createResource( device, 'bind_group', { label: label + ' quads', pipeline: builder.pipelines.cs_quads, bindings: bindings, storage: QUADS_STORAGE } );
	return meshes;
}

// Frees a mesh set's buffers.
export function destroyRockMeshSet( meshes ) {
	meshes[ 0 ].info_buffer.destroy();
	for ( const mesh of meshes ) {
		mesh.counters.destroy();
		mesh.readback.destroy();
		if ( mesh.vertices ) {
			mesh.vertices.destroy();
		}
		if ( mesh.indices ) {
			mesh.indices.destroy();
		}
	}
}

// Builds every LOD of the rock, into `meshes` (from createRockMeshSet, made for the rock's grid
// size) or, when meshes is null, into the builder's own set for that grid size (the editor's case).
// Throws (before touching the GPU) if the layers do not pack.
export async function buildRockMeshes( builder, rock, meshes = null ) {
	const device = builder.device;
	const packed = packRockInstructions( rock );
	const grid = rockGridSize( rock );
	if ( !meshes ) {
		if ( !builder.meshes[ grid ] ) {
			builder.meshes[ grid ] = await createRockMeshSet( builder, grid, 'editor rock' );
		}
		meshes = builder.meshes[ grid ];
	}
	const lod0 = meshes[ 0 ];
	device.queue.writeBuffer( builder.instruction_buffer, 0, packed.header );
	device.queue.writeBuffer( builder.param_buffer, 0, packed.params );

	// two-step layers, in layer order (a later one sees the earlier one's result)
	const state = { facet_count: 0, smooth_ready: 0, blur_cells: 0 };
	for ( const step of packed.steps ) {
		if ( step.type === 'facet' ) {
			// mesh the layers below, decimate to the facet's triangle count, hand the triangles over
			await runBuild( builder, rock.extent, lod0, step.index, state, 'mesh' );
			const below = await readMesh( device, lod0 );
			const target = Math.min( Math.max( Math.round( step.layer.params.triangles ), 4 ), MAX_FACET_TRIANGLES );
			const facet_indices = decimateMesh( below.positions, below.indices, target );
			const corners = new Float32Array( facet_indices.length * 4 );
			for ( let i = 0; i < facet_indices.length; i++ ) {
				const v = facet_indices[ i ];
				corners.set( [ below.positions[ v * 3 ], below.positions[ v * 3 + 1 ], below.positions[ v * 3 + 2 ], 0 ], i * 4 );
			}
			if ( corners.length > 0 ) {
				device.queue.writeBuffer( builder.facet_buffer, 0, corners );
			}
			state.facet_count = facet_indices.length / 3;
		} else {
			// evaluate the layers below on the grid and blur that volume
			state.blur_cells = step.layer.params.radius / ( 2 * rock.extent / lod0.grid );
			await runBuild( builder, rock.extent, lod0, step.index, state, 'smooth' );
			state.smooth_ready = 1;
		}
	}

	// LOD 0: the whole rock
	await runBuild( builder, rock.extent, lod0, packed.count, state, 'mesh' );

	// LOD 0: normals from its own triangles, written back over the SDF gradient normals
	const mesh0 = await readMesh( device, lod0 );
	if ( mesh0.indices.length > 0 ) {
		setMeshNormals( mesh0.vertex_data, mesh0.indices );
		device.queue.writeBuffer( lod0.vertices, 0, mesh0.vertex_data );
	}

	// LOD 1 - 5: decimated, each from the one before, then their own vertices and normals
	const fractions = rock.lod_fractions || DEFAULT_LOD_FRACTIONS;
	const base_triangles = mesh0.indices.length / 3;
	let previous = mesh0.indices;
	for ( let lod = 1; lod < ROCK_LOD_COUNT; lod++ ) {
		const mesh = meshes[ lod ];
		const target = Math.max( Math.round( base_triangles * fractions[ lod - 1 ] ), 8 );
		const decimated = decimateMesh( mesh0.positions, previous, target );
		previous = decimated;
		const own = compactMesh( mesh0.vertex_data, decimated );
		setMeshNormals( own.vertex_data, own.indices );
		const vertex_count = own.vertex_data.length / 8;
		// buffers grow when needed (never smaller than a few entries, so a bind group always has something)
		if ( vertex_count > mesh.vertex_capacity ) {
			if ( mesh.vertices ) {
				mesh.vertices.destroy();
			}
			mesh.vertex_capacity = Math.max( vertex_count, 16 );
			mesh.vertices = await createResource( device, 'buffer', { label: 'rock lod ' + lod + ' vertices', size: mesh.vertex_capacity * VERTEX_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST } );
		}
		if ( own.indices.length > mesh.index_capacity ) {
			if ( mesh.indices ) {
				mesh.indices.destroy();
			}
			mesh.index_capacity = Math.max( own.indices.length, 64 );
			mesh.indices = await createResource( device, 'buffer', { label: 'rock lod ' + lod + ' indices', size: mesh.index_capacity * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST } );
		}
		mesh.built = own;   // also kept here: where the rock is solid (island/sky_voxels.js)
		if ( own.indices.length > 0 ) {
			device.queue.writeBuffer( mesh.vertices, 0, own.vertex_data );
			device.queue.writeBuffer( mesh.indices, 0, own.indices );
		}
		device.queue.writeBuffer( mesh.counters, 0, new Uint32Array( [ own.indices.length, 1, 0, 0, vertex_count, 0, 0, 0 ] ) );
	}
	await device.queue.onSubmittedWorkDone();
	return meshes;
}

// Only the vertices an index list uses, in a new vertex array (8 floats each), with the indices
// renumbered to match. Returns { vertex_data: Float32Array, indices: Uint32Array }.
function compactMesh( vertex_data, indices ) {
	const remap = new Map();
	const out_indices = new Uint32Array( indices.length );
	for ( let i = 0; i < indices.length; i++ ) {
		const v = indices[ i ];
		if ( !remap.has( v ) ) {
			remap.set( v, remap.size );
		}
		out_indices[ i ] = remap.get( v );
	}
	const out_vertices = new Float32Array( remap.size * 8 );
	for ( const [ old_index, new_index ] of remap ) {
		out_vertices.set( vertex_data.subarray( old_index * 8, old_index * 8 + 8 ), new_index * 8 );
	}
	return { vertex_data: out_vertices, indices: out_indices };
}

// Sets every vertex's normal (floats 4 - 6 of its 8) to the area-weighted average of the
// normals of the triangles around it. Works whichever way the triangles are wound: each face
// normal is turned to agree with the vertex's old (SDF) normal, which always points outward.
function setMeshNormals( vertex_data, indices ) {
	const count = vertex_data.length / 8;
	const sums = new Float32Array( count * 3 );
	for ( let i = 0; i < indices.length; i += 3 ) {
		const a = indices[ i ] * 8;
		const b = indices[ i + 1 ] * 8;
		const c = indices[ i + 2 ] * 8;
		const e1x = vertex_data[ b ] - vertex_data[ a ];
		const e1y = vertex_data[ b + 1 ] - vertex_data[ a + 1 ];
		const e1z = vertex_data[ b + 2 ] - vertex_data[ a + 2 ];
		const e2x = vertex_data[ c ] - vertex_data[ a ];
		const e2y = vertex_data[ c + 1 ] - vertex_data[ a + 1 ];
		const e2z = vertex_data[ c + 2 ] - vertex_data[ a + 2 ];
		// cross product: its length is twice the area, so bigger triangles count for more
		let nx = e1y * e2z - e1z * e2y;
		let ny = e1z * e2x - e1x * e2z;
		let nz = e1x * e2y - e1y * e2x;
		// outward: agree with the SDF normals of the corners
		const old_x = vertex_data[ a + 4 ] + vertex_data[ b + 4 ] + vertex_data[ c + 4 ];
		const old_y = vertex_data[ a + 5 ] + vertex_data[ b + 5 ] + vertex_data[ c + 5 ];
		const old_z = vertex_data[ a + 6 ] + vertex_data[ b + 6 ] + vertex_data[ c + 6 ];
		if ( nx * old_x + ny * old_y + nz * old_z < 0 ) {
			nx = -nx;
			ny = -ny;
			nz = -nz;
		}
		for ( const v of [ indices[ i ], indices[ i + 1 ], indices[ i + 2 ] ] ) {
			sums[ v * 3 ] += nx;
			sums[ v * 3 + 1 ] += ny;
			sums[ v * 3 + 2 ] += nz;
		}
	}
	for ( let v = 0; v < count; v++ ) {
		const x = sums[ v * 3 ];
		const y = sums[ v * 3 + 1 ];
		const z = sums[ v * 3 + 2 ];
		const length = Math.hypot( x, y, z );
		if ( length > 1e-12 ) {
			vertex_data[ v * 8 + 4 ] = x / length;
			vertex_data[ v * 8 + 5 ] = y / length;
			vertex_data[ v * 8 + 6 ] = z / length;
		}
	}
}

// One build using the first `count` instructions. mode 'mesh': surface nets into LOD 0.
// mode 'smooth': only the SDF, then blurred into the smooth volume (for a Smooth layer).
// state: facet_count, smooth_ready, blur_cells (what the two-step layers have made so far).
async function runBuild( builder, extent, lod0, count, state, mode ) {
	const device = builder.device;
	// RockInfo: grid, count, max_vertices, max_indices, extent, cell_size, facet count, smooth ready, blur cells
	const info = new ArrayBuffer( INFO_BYTES );
	const as_uint = new Uint32Array( info );
	const as_float = new Float32Array( info );
	as_uint[ 0 ] = lod0.grid;
	as_uint[ 1 ] = count;
	as_uint[ 2 ] = lod0.max_vertices;
	as_uint[ 3 ] = lod0.max_indices;
	as_float[ 4 ] = extent;
	as_float[ 5 ] = 2 * extent / lod0.grid;
	as_uint[ 6 ] = state.facet_count;
	as_uint[ 7 ] = state.smooth_ready;
	as_float[ 8 ] = state.blur_cells;
	device.queue.writeBuffer( lod0.info_buffer, 0, info );
	// index count, instance count 1, 0, 0, vertex count, bounds: lowest y starts at the top of the range
	device.queue.writeBuffer( lod0.counters, 0, new Uint32Array( [ 0, 1, 0, 0, 0, 0xffffffff, 0, 0 ] ) );
	const encoder = device.createCommandEncoder( { label: 'rock mesh build' } );
	const pass = encoder.beginComputePass( { label: 'rock surface nets' } );
	pass.setBindGroup( 0, lod0.bind_group );
	const point_groups = Math.ceil( ( lod0.grid + 1 ) / 4 );
	const cell_groups = Math.ceil( lod0.grid / 4 );
	pass.setPipeline( builder.pipelines.cs_sdf );
	pass.dispatchWorkgroups( point_groups, point_groups, point_groups );
	if ( mode === 'smooth' ) {
		for ( const entry of [ 'cs_blur_x', 'cs_blur_y', 'cs_blur_z' ] ) {
			pass.setPipeline( builder.pipelines[ entry ] );
			pass.dispatchWorkgroups( point_groups, point_groups, point_groups );
		}
		pass.end();
		device.queue.submit( [ encoder.finish() ] );
		await device.queue.onSubmittedWorkDone();
		return;
	}
	pass.setPipeline( builder.pipelines.cs_vertices );
	pass.dispatchWorkgroups( cell_groups, cell_groups, cell_groups );
	pass.setBindGroup( 0, lod0.quads_group );
	pass.setPipeline( builder.pipelines.cs_quads );
	pass.dispatchWorkgroups( cell_groups, cell_groups, cell_groups );
	pass.setBindGroup( 0, lod0.bind_group );
	pass.setPipeline( builder.pipelines.cs_finalize );
	pass.dispatchWorkgroups( 1 );
	pass.end();
	device.queue.submit( [ encoder.finish() ] );
	await device.queue.onSubmittedWorkDone();
}

// Copies LOD 0's vertices and indices back to the CPU.
// Returns { vertex_data: Float32Array (8 floats per vertex), positions: Float32Array xyz per vertex, indices: Uint32Array }.
async function readMesh( device, lod0 ) {
	const counts = await readBuffer( device, lod0.counters, 32 );
	const as_uint = new Uint32Array( counts );
	const index_count = as_uint[ 0 ];
	const vertex_count = as_uint[ 4 ];
	if ( index_count === 0 || vertex_count === 0 ) {
		return { vertex_data: new Float32Array( 0 ), positions: new Float32Array( 0 ), indices: new Uint32Array( 0 ) };
	}
	const vertex_data = new Float32Array( await readBuffer( device, lod0.vertices, vertex_count * VERTEX_BYTES ) );
	const indices = new Uint32Array( await readBuffer( device, lod0.indices, index_count * 4 ) );
	const positions = new Float32Array( vertex_count * 3 );
	for ( let v = 0; v < vertex_count; v++ ) {
		positions[ v * 3 ] = vertex_data[ v * 8 ];
		positions[ v * 3 + 1 ] = vertex_data[ v * 8 + 1 ];
		positions[ v * 3 + 2 ] = vertex_data[ v * 8 + 2 ];
	}
	return { vertex_data: vertex_data, positions: positions, indices: indices };
}

// Reads `bytes` from the start of a GPU buffer (through a temporary mappable buffer).
async function readBuffer( device, buffer, bytes ) {
	const size = Math.ceil( bytes / 4 ) * 4;
	const staging = await createResource( device, 'buffer', { label: 'rock readback', size: size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST } );
	const encoder = device.createCommandEncoder( { label: 'rock readback' } );
	encoder.copyBufferToBuffer( buffer, 0, staging, 0, size );
	device.queue.submit( [ encoder.finish() ] );
	await staging.mapAsync( GPUMapMode.READ );
	const data = staging.getMappedRange().slice( 0 );
	staging.unmap();
	staging.destroy();
	return data;
}

// Reads back the vertex and triangle counts of each LOD, and for LOD 0 the bounds.
export async function readRockMeshCounts( builder, meshes ) {
	const device = builder.device;
	const encoder = device.createCommandEncoder( { label: 'rock counts readback' } );
	for ( const mesh of meshes ) {
		encoder.copyBufferToBuffer( mesh.counters, 0, mesh.readback, 0, 32 );
	}
	device.queue.submit( [ encoder.finish() ] );
	const counts = [];
	for ( const mesh of meshes ) {
		await mesh.readback.mapAsync( GPUMapMode.READ );
		const values = new Uint32Array( mesh.readback.getMappedRange().slice( 0 ) );
		mesh.readback.unmap();
		counts.push( {
			vertices: values[ 4 ],
			triangles: values[ 0 ] / 3,
			bottom: orderedToFloat( values[ 5 ] ),   // lowest point (rock space, metres), LOD 0 only
			top: orderedToFloat( values[ 6 ] ),
			radius: orderedToFloat( values[ 7 ] ),   // furthest point from the origin, LOD 0 only
		} );
	}
	return counts;
}

// Cells across the volume for a rock's grid setting.
export function rockGridSize( rock ) {
	return ROCK_GRIDS[ rock.grid ] || ROCK_GRIDS.medium;
}

// Turns float_to_ordered (rock_mesh.wgsl) back into a float. An empty mesh gives 0.
function orderedToFloat( bits ) {
	if ( bits === 0 || bits === 0xffffffff ) {
		return 0;
	}
	const raw = ( bits & 0x80000000 ) ? ( bits & 0x7fffffff ) : ( ~bits >>> 0 );
	return new Float32Array( new Uint32Array( [ raw ] ).buffer )[ 0 ];
}
