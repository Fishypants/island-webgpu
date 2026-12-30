// ---------------------------------------------------------------------------
// The reef (DESIGN.md 4.7, "Reef volume"): procedural underwater rock walls, overhangs, arches
// and tunnels in a ring around the island, which the heightfield cannot make.
//	1. footprint   per 0.5 m column (CPU, from the terrain read back): sparse noise patches,
//	               kept to a depth and coast-distance range: the ground, the top, the distance
//	               to the patch's edge
//	2. extrude     solid from under the ground to the patch's top        } on the GPU: rock_sdf in
//	3. erode       warp, crags, strata, undercut, tunnels                } volume mode
//	4. mesh        32 m chunks, surface nets (shared/generators/rock_mesh.js, buildVolumeMesh),
//	               one build per LOD at a coarser voxel (LOD 0 at the voxel setting);
//	               world-space vertices
// Drawn with the rock shader (rock/rock_world.wgsl) and rock materials, LOD by distance, and into
// the shadow cascades (rock/rock_shadow.wgsl) at a coarser LOD.
// Settings (REEF_DEFAULTS) live in assets/terrain/reef.json; rebuilt only by buildReef (the
// Reef frame's Rebuild button), as it takes a few seconds.
//
// Usage:
//	const reef = await createReef( device, scatter );
//	await buildReef( reef, settings.reef, on_progress );   // after the terrain and the scatter assets
//	drawReef( pass, reef, camera_position, lod_scale );     // in the scene pass
//	drawReefShadows( pass, reef, cascade, camera_position ); // in each shadow cascade pass
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { buildVolumeMesh } from '../shared/generators/rock_mesh.js';
import { TERRAIN_SIZE } from './terrain.js';
import { SHADOW_CASCADES } from './shadows.js';

export const REEF_DEFAULTS = {
	enabled: true,
	seed: 1,
	// where
	depth_min: 5,             // metres below sea level
	depth_max: 40,
	reef_start: 5,            // metres out from the coast where the reef starts
	reef_end: 100,            // and where it ends
	reef_falloff: 15,         // metres over which the reef's height rises from its start and dies down to its end
	// footprint
	coverage: 0.4,            // share of the allowed area that becomes rock
	patch_size: 20,           // metres
	edge_breakup: 0.35,
	// height
	height_min: 3,
	height_max: 15,
	// erosion
	warp: 3,                  // metres
	warp_size: 14,
	crags: 0.5,
	crag_size: 4,
	fine_crags: 0.2,
	fine_crag_size: 1.2,
	roughness: 0.5,           // fBm amount
	roughness_size: 2.5,
	strata: 0.1,
	strata_spacing: 6,
	undercut: 0.5,
	tunnels: 0.1,
	tunnel_size: 9,
	tunnel_width: 0.12,
	erosion_fade: 0.1,        // metres above the seabed before erosion is at full strength
	voxel: 1 / 2,             // metres per voxel at full detail (one of VOXEL_SIZES)
	// look
	material: 'reef_rock.json',
	top_material: 'grass_moss.json',
	top_amount: 0.35,
};

const CHUNK = 32;                           // metres per chunk side
// Voxel sizes a reef can be built at, finest first: each divides CHUNK and 4 m (so every chunk's
// lattice lines up with its neighbours'). LOD 0 uses the reef's voxel setting, each further LOD
// the next size up (the coarsest repeats).
export const VOXEL_SIZES = [ 1 / 3, 1 / 2, 2 / 3, 1, 4 / 3, 2, 4 ];
const LOD_COUNT = 6;
const MARGIN_CELLS = 2;                     // chunks overlap their neighbours by this many cells
const COLUMN_SPACING = 0.5;                 // metres between ground columns
const COLUMN_MARGIN = 10;                   // metres of columns around a chunk (the warp reads outside it)
const ROCK_DRAW_BYTES = 32;                 // RockDraw in rock_world.wgsl
const SHORE_MASK_RANGE = 400;               // as lib/terrain_common.wgsl
const LOD_DISTANCE = 70;                    // metres: LOD 1 from here, then each doubling the next

export async function createReef( device, scatter ) {
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	const reef = {
		device: device,
		scatter: scatter,
		chunks: [],          // { centre, radius, lods: [ { vertices, indices, index_count, group, shadow_groups } or null ] }
		triangles: 0,
	};
	// every chunk is in world space: one instance at the origin, unrotated, the only one on its list
	const instance = new Float32Array( 16 );
	instance.set( [ 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 6, 0, 0, 0, 0 ] );
	reef.instance_buffer = await createResource( device, 'buffer', { label: 'reef instance', size: 64, usage: storage, data: instance } );
	reef.visible_buffer = await createResource( device, 'buffer', { label: 'reef visible', size: 16, usage: storage, data: new Uint32Array( [ 0, 0, 0, 0 ] ) } );
	reef.draw_buffer = await createResource( device, 'buffer', { label: 'reef draw', size: ROCK_DRAW_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	return reef;
}

// The rock material files the reef needs (built into the scatter's material array with the rocks).
export function reefMaterialFiles( settings ) {
	return settings.enabled ? [ settings.material, settings.top_material ].filter( ( file ) => file ) : [];
}

// Builds the whole reef: reads the terrain back, works out the footprint per column, then meshes
// every chunk the footprint touches at every LOD. on_progress( fraction, text ).
// The frames keep drawing the old reef meanwhile: the new chunks are built into a list of their
// own, given their bind groups, and only then swapped in (and the old ones freed).
export async function buildReef( reef, settings, on_progress ) {
	const device = reef.device;
	const scatter = reef.scatter;
	const chunks = [];
	let triangles = 0;
	if ( !settings.enabled ) {
		swapChunks( reef, chunks, 0 );
		return;
	}
	const ground = await readTerrain( device, scatter.terrain );

	// 1. the footprint on a world-aligned column grid over the whole terrain. Per column: the
	// ground, the rock's top, and how far it is (sideways, metres) to the edge of the rock: negative
	// inside a patch. Erosion then eats into the walls and the top alike.
	const columns_per_side = Math.round( TERRAIN_SIZE / COLUMN_SPACING );
	const half = TERRAIN_SIZE / 2;
	const column_count = columns_per_side * columns_per_side;
	const heights = new Float32Array( column_count );
	const tops = new Float32Array( column_count );
	const edges = new Float32Array( column_count ).fill( 20 );
	const threshold = 1 - settings.coverage;
	const fade = 3;
	for ( let j = 0; j < columns_per_side; j++ ) {
		for ( let i = 0; i < columns_per_side; i++ ) {
			const x = -half + ( i + 0.5 ) * COLUMN_SPACING;
			const z = -half + ( j + 0.5 ) * COLUMN_SPACING;
			const sample = sampleTerrain( ground, x, z );
			const index = j * columns_per_side + i;
			heights[ index ] = sample.height;
			tops[ index ] = sample.height;
			// where: depth and distance out from the coast, each with a soft edge
			const depth = -sample.height;
			const out = -sample.shore;
			const inside = window( depth, settings.depth_min, settings.depth_max, fade ) * window( out, settings.reef_start, settings.reef_end, fade );
			if ( inside <= 0 ) {
				continue;
			}
			// the reef rises over the falloff after its start and dies down over the falloff before its end
			const falloff = Math.max( settings.reef_falloff, 0.1 );
			const rise = smoothstep( settings.reef_start, settings.reef_start + falloff, out ) * ( 1 - smoothstep( settings.reef_end - falloff, settings.reef_end, out ) );
			// patches: low-frequency noise, its edges broken up by a finer one; the noise's distance
			// past the threshold, times about how fast it changes, is roughly metres to the edge
			const n = fbm2( x / settings.patch_size, z / settings.patch_size, settings.seed )
				+ ( fbm2( x / settings.patch_size * 4, z / settings.patch_size * 4, settings.seed + 11 ) - 0.5 ) * settings.edge_breakup;
			const patch_edge = ( threshold - n ) * settings.patch_size * 0.8;
			const zone_edge = ( 0.5 - inside ) * fade * 2;
			edges[ index ] = Math.min( Math.max( patch_edge, zone_edge ), 20 );
			// height: varies patch to patch; never up to the surface (a metre and a half of water over it)
			const tall = fbm2( x / settings.patch_size * 0.6 + 7.3, z / settings.patch_size * 0.6 - 3.1, settings.seed + 23 );
			const height = ( settings.height_min + ( settings.height_max - settings.height_min ) * smoothstep( 0.25, 0.75, tall ) ) * rise;
			tops[ index ] = Math.min( sample.height + height, -1.5 );
		}
	}

	// 2. the chunks the footprint touches
	const wanted = [];
	const chunks_per_side = Math.ceil( TERRAIN_SIZE / CHUNK );
	const columns_per_chunk = CHUNK / COLUMN_SPACING;
	for ( let cz = 0; cz < chunks_per_side; cz++ ) {
		for ( let cx = 0; cx < chunks_per_side; cx++ ) {
			let lowest = Infinity;
			let highest = -Infinity;
			for ( let j = cz * columns_per_chunk; j < Math.min( ( cz + 1 ) * columns_per_chunk, columns_per_side ); j++ ) {
				for ( let i = cx * columns_per_chunk; i < Math.min( ( cx + 1 ) * columns_per_chunk, columns_per_side ); i++ ) {
					const index = j * columns_per_side + i;
					if ( edges[ index ] < 0 && tops[ index ] > heights[ index ] ) {
						lowest = Math.min( lowest, heights[ index ] );
						highest = Math.max( highest, tops[ index ] );
					}
				}
			}
			if ( highest > lowest ) {
				wanted.push( { cx: cx, cz: cz, lowest: lowest, highest: highest } );
			}
		}
	}

	// 3. mesh each chunk at every LOD
	const settings_block = new Float32Array( [
		settings.warp, settings.warp_size, settings.crags, settings.crag_size,
		settings.fine_crags, settings.fine_crag_size, settings.roughness, settings.roughness_size,
		settings.strata, settings.strata_spacing, settings.undercut, settings.tunnels,
		settings.tunnel_size, settings.tunnel_width, settings.seed, settings.erosion_fade,
	] );
	const reach = CHUNK / 2 + COLUMN_MARGIN;
	const count = Math.ceil( reach * 2 / COLUMN_SPACING );
	for ( let w = 0; w < wanted.length; w++ ) {
		const item = wanted[ w ];
		if ( on_progress ) {
			on_progress( w / wanted.length, `Building reef chunk ${ w + 1 } of ${ wanted.length }` );
		}
		const x0 = -half + item.cx * CHUNK;
		const z0 = -half + item.cz * CHUNK;
		// the chunk's ground columns (with a margin for the warp), packed after the settings
		const data = new Float32Array( ( 8 + count * count ) * 4 );
		data.set( settings_block, 0 );
		data.set( [ x0 + CHUNK / 2 - reach, z0 + CHUNK / 2 - reach, COLUMN_SPACING, count ], 16 );
		for ( let j = 0; j < count; j++ ) {
			for ( let i = 0; i < count; i++ ) {
				const x = x0 + CHUNK / 2 - reach + i * COLUMN_SPACING;
				const z = z0 + CHUNK / 2 - reach + j * COLUMN_SPACING;
				const gi = Math.min( Math.max( Math.floor( ( x + half ) / COLUMN_SPACING ), 0 ), columns_per_side - 1 );
				const gj = Math.min( Math.max( Math.floor( ( z + half ) / COLUMN_SPACING ), 0 ), columns_per_side - 1 );
				const index = gj * columns_per_side + gi;
				data.set( [ heights[ index ], tops[ index ], edges[ index ], 0 ], ( 8 + j * count + i ) * 4 );
			}
		}
		// the grid: the chunk plus a margin of cells, its bottom on a 4 m step (so every LOD's
		// lattice lines up with its neighbours')
		const bottom = Math.floor( ( item.lowest - 2.5 ) / 4 ) * 4;
		const chunk = { centre: [ x0 + CHUNK / 2, ( bottom + item.highest ) / 2, z0 + CHUNK / 2 ], radius: 0, lods: [] };
		const first_size = Math.max( 0, VOXEL_SIZES.findIndex( ( size ) => Math.abs( size - settings.voxel ) < 0.01 ) );
		for ( let lod = 0; lod < LOD_COUNT; lod++ ) {
			const size_index = Math.min( first_size + lod, VOXEL_SIZES.length - 1 );
			// past the coarsest size, the LOD is the one before it
			if ( lod > 0 && size_index === Math.min( first_size + lod - 1, VOXEL_SIZES.length - 1 ) ) {
				chunk.lods.push( chunk.lods[ lod - 1 ] );
				continue;
			}
			const cell = VOXEL_SIZES[ size_index ];
			const grid = Math.round( CHUNK / cell ) + MARGIN_CELLS * 2;
			const extent = grid * cell / 2;
			const centre = [ x0 + CHUNK / 2, bottom - MARGIN_CELLS * cell + extent, z0 + CHUNK / 2 ];
			const built = await buildVolumeMesh( scatter.builder, { grid: grid, extent: extent, centre: centre, reef_data: data }, `reef ${ item.cx },${ item.cz } lod ${ lod }` );
			if ( lod === 0 && !built ) {
				break;
			}
			chunk.lods.push( built );
			if ( built && lod === 0 ) {
				triangles += built.index_count / 3;
			}
		}
		if ( chunk.lods.length > 0 ) {
			chunk.radius = Math.hypot( CHUNK / 2, CHUNK / 2, ( item.highest - bottom ) / 2 );
			chunks.push( chunk );
		}
	}
	await makeReefGroups( reef, settings, chunks );
	swapChunks( reef, chunks, triangles );
	if ( on_progress ) {
		on_progress( 1, `Reef built: ${ reef.chunks.length } chunks, ${ Math.round( reef.triangles ).toLocaleString() } triangles` );
	}
}

// Puts newly built chunks in place of the old ones, then frees the old ones' buffers (the GPU
// keeps them alive until work already submitted with them is done).
function swapChunks( reef, chunks, triangles ) {
	const old_chunks = reef.chunks;
	reef.chunks = chunks;
	reef.triangles = triangles;
	for ( const chunk of old_chunks ) {
		destroyChunk( chunk );
	}
}

// The reef's material layers (they can move when the rock materials change) and the bind groups of
// every chunk (of `chunks`, by default the reef's own). Called by buildReef, and again after the
// scatter rebuilds its assets.
export async function makeReefGroups( reef, settings, chunks = reef.chunks ) {
	const scatter = reef.scatter;
	const device = reef.device;
	const draw = new ArrayBuffer( ROCK_DRAW_BYTES );
	const as_int = new Int32Array( draw );
	const as_float = new Float32Array( draw );
	const main_layer = Math.max( 0, scatter.material_layers.indexOf( settings.material ) );
	const top_layer = settings.top_material ? scatter.material_layers.indexOf( settings.top_material ) : -1;
	as_int[ 0 ] = main_layer;
	as_int[ 1 ] = top_layer;
	as_float[ 2 ] = settings.top_amount;
	as_float[ 3 ] = 4;      // top sharpness
	as_float[ 4 ] = 1;      // top noise
	as_float[ 5 ] = scatter.materials.tile_sizes[ main_layer ];
	as_float[ 6 ] = top_layer >= 0 ? scatter.materials.tile_sizes[ top_layer ] : 1;
	device.queue.writeBuffer( reef.draw_buffer, 0, draw );
	const renderer = scatter.renderer;
	const shadows = scatter.shadows;
	for ( const chunk of chunks ) {
		for ( const lod of chunk.lods ) {
			if ( !lod ) {
				continue;
			}
			lod.group = await createResource( device, 'bind_group', {
				label: 'reef draw',
				pipeline: scatter.rock_pipeline,
				bindings: {
					0: renderer.frame_buffer,
					1: scatter.terrain.info_buffer,
					2: scatter.terrain.height_texture,
					3: reef.draw_buffer,
					4: lod.vertices,
					5: lod.indices,
					6: reef.instance_buffer,
					7: reef.visible_buffer,
					8: scatter.materials.views.albedo,
					9: scatter.materials.views.normal,
					10: scatter.materials.views.orm,
					11: scatter.materials.views.height,
					12: scatter.materials.sampler,
					13: renderer.transmittance_lut,
					14: renderer.multiscatter_lut,
					15: renderer.lut_sampler,
					16: renderer.irradiance_buffer,
					17: shadows.info_buffer,
					18: shadows.array_view,
					19: shadows.sampler,
					20: renderer.cloud_shadow_map,
					21: renderer.caustics_buffer,
					22: renderer.caustics_map,
					23: renderer.caustics_sampler,
				},
			} );
			lod.shadow_groups = [];
			for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
				lod.shadow_groups.push( await createResource( device, 'bind_group', {
					label: 'reef shadow',
					pipeline: scatter.shadow_pipeline,
					bindings: {
						0: shadows.info_buffer,
						1: shadows.cascade_buffers[ k ],
						2: lod.vertices,
						3: lod.indices,
						4: reef.instance_buffer,
						5: reef.visible_buffer,
						6: renderer.frame_buffer,
					},
				} ) );
			}
		}
	}
	reef.terrain_textures = scatter.terrain.height_texture;
}

// In the scene pass: every chunk at the LOD its distance asks for.
export function drawReef( pass, reef, camera_position, lod_scale ) {
	if ( reef.chunks.length === 0 || reef.terrain_textures !== reef.scatter.terrain.height_texture ) {
		return;
	}
	pass.setPipeline( reef.scatter.rock_pipeline );
	for ( const chunk of reef.chunks ) {
		const lod = chunkLod( chunk, camera_position, lod_scale, 0 );
		if ( lod ) {
			pass.setBindGroup( 0, lod.group );
			pass.draw( lod.index_count, 1 );
		}
	}
}

// In a shadow cascade's pass: every chunk, two LODs coarser than it is drawn.
export function drawReefShadows( pass, reef, cascade, camera_position ) {
	if ( reef.chunks.length === 0 || reef.terrain_textures !== reef.scatter.terrain.height_texture ) {
		return;
	}
	pass.setPipeline( reef.scatter.shadow_pipeline );
	for ( const chunk of reef.chunks ) {
		const lod = chunkLod( chunk, camera_position, 1, 2 );
		if ( lod ) {
			pass.setBindGroup( 0, lod.shadow_groups[ cascade ] );
			pass.draw( lod.index_count, 1 );
		}
	}
}

// The built LOD for a chunk at its distance (LOD 1 past LOD_DISTANCE, then one more each time
// the distance doubles), `coarser` LODs further on; null if that LOD came out empty.
function chunkLod( chunk, camera_position, lod_scale, coarser ) {
	const distance = Math.max( 0, Math.hypot( chunk.centre[ 0 ] - camera_position[ 0 ], chunk.centre[ 1 ] - camera_position[ 1 ], chunk.centre[ 2 ] - camera_position[ 2 ] ) - chunk.radius );
	let level = 0;
	let reach = LOD_DISTANCE * Math.max( lod_scale, 0.1 );
	while ( level < chunk.lods.length - 1 && distance > reach ) {
		level++;
		reach *= 2;
	}
	level = Math.min( level + coarser, chunk.lods.length - 1 );
	return chunk.lods[ level ];
}

function destroyChunk( chunk ) {
	for ( const lod of new Set( chunk.lods ) ) {
		if ( lod ) {
			lod.vertices.destroy();
			lod.indices.destroy();
		}
	}
}

// Copies the terrain's height and mask b (its alpha: the distance to the coast) to the CPU.
async function readTerrain( device, terrain ) {
	const resolution = terrain.resolution;
	const heights = await readTexture( device, terrain.height_texture, resolution, 4 );
	const masks = await readTexture( device, terrain.mask_b, resolution, 4 );
	return {
		resolution: resolution,
		heights: new Float32Array( heights ),
		masks: new Uint8Array( masks ),
	};
}

async function readTexture( device, texture, resolution, bytes_per_texel ) {
	const row = resolution * bytes_per_texel;   // a multiple of 256 for the terrain's sizes
	const buffer = await createResource( device, 'buffer', { label: 'reef terrain readback', size: row * resolution, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST } );
	const encoder = device.createCommandEncoder( { label: 'reef terrain readback' } );
	encoder.copyTextureToBuffer( { texture: texture }, { buffer: buffer, bytesPerRow: row }, [ resolution, resolution ] );
	device.queue.submit( [ encoder.finish() ] );
	await buffer.mapAsync( GPUMapMode.READ );
	const data = buffer.getMappedRange().slice( 0 );
	buffer.unmap();
	buffer.destroy();
	return data;
}

// The ground height and the distance to the coast (+ inland, - at sea) at a point (nearest texel).
function sampleTerrain( ground, x, z ) {
	const resolution = ground.resolution;
	const i = Math.min( Math.max( Math.floor( ( x / TERRAIN_SIZE + 0.5 ) * resolution ), 0 ), resolution - 1 );
	const j = Math.min( Math.max( Math.floor( ( z / TERRAIN_SIZE + 0.5 ) * resolution ), 0 ), resolution - 1 );
	const index = j * resolution + i;
	return {
		height: ground.heights[ index ],
		shore: ( ground.masks[ index * 4 + 3 ] / 255 - 0.5 ) * SHORE_MASK_RANGE,
	};
}

// 1 inside [ low, high ], fading to 0 over `fade` outside it.
function window( value, low, high, fade ) {
	return smoothstep( low - fade, low, value ) * ( 1 - smoothstep( high, high + fade, value ) );
}

function smoothstep( a, b, x ) {
	const t = Math.min( Math.max( ( x - a ) / ( b - a ), 0 ), 1 );
	return t * t * ( 3 - 2 * t );
}

// Value noise fBm in 2D, about 0 .. 1 (4 octaves).
function fbm2( x, z, seed ) {
	let sum = 0;
	let amplitude = 0.5;
	let total = 0;
	for ( let octave = 0; octave < 4; octave++ ) {
		sum += valueNoise2( x, z, seed + octave * 101 ) * amplitude;
		total += amplitude;
		x *= 2.03;
		z *= 2.03;
		amplitude *= 0.5;
	}
	return sum / total;
}

function valueNoise2( x, z, seed ) {
	const xi = Math.floor( x );
	const zi = Math.floor( z );
	const fx = x - xi;
	const fz = z - zi;
	const ux = fx * fx * ( 3 - 2 * fx );
	const uz = fz * fz * ( 3 - 2 * fz );
	const a = hash2( xi, zi, seed );
	const b = hash2( xi + 1, zi, seed );
	const c = hash2( xi, zi + 1, seed );
	const d = hash2( xi + 1, zi + 1, seed );
	return ( a + ( b - a ) * ux ) + ( ( c + ( d - c ) * ux ) - ( a + ( b - a ) * ux ) ) * uz;
}

function hash2( x, z, seed ) {
	let h = ( Math.imul( x | 0, 0x27d4eb2d ) ^ Math.imul( z | 0, 0x165667b1 ) ^ Math.imul( seed | 0, 0x9e3779b1 ) ) >>> 0;
	h = Math.imul( h ^ ( h >>> 15 ), 0x85ebca6b );
	h = Math.imul( h ^ ( h >>> 13 ), 0xc2b2ae35 );
	return ( ( h ^ ( h >>> 16 ) ) >>> 0 ) / 4294967296;
}
