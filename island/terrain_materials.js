// ---------------------------------------------------------------------------
// Terrain materials: which Material Editor materials cover the terrain, and where.
//
// The rules live in assets/terrain/terrain_materials.json:
//	{
//		macro_variation, distance_blend, triplanar_slope, height_blend_depth, breakup_size, breakup_blend,
//		sand_material (file of the material that blends up into the cliffs), sand_blend,
//		wet: { on, start, full, end, edge, darken, roughness },
//		materials: [
//			{ name, material: 'sand.json', enabled, strength,
//			  height: { min, max, fade }, slope: { min, max, fade }, shore: { min, max, fade },
//			  wetness, flow, curvature, reef, noise, noise_scale, displacement, displacement_scale, texture_scale }
//		]
//	}
// height in metres, slope in degrees, shore = metres from the coast (+ inland, - at sea).
// wetness / flow / curvature / reef boost (or with negative values reduce) the weight where those
// masks are high; noise breaks the edges up at noise_scale metres. displacement (metres) pushes the
// ground up by the material's height map near the camera, its pattern displacement_scale times the
// material's tile size (large values give soft dunes rather than ripples). texture_scale makes the
// material's tile larger on the terrain only (cliffs), and leaves it as it is on the rocks.
//
// Each material is baked into one layer of a shared material array (albedo, normal, ORM and
// height texture arrays, see shared/generators/material_array.js). Layer i = material i in the list.
//
// Usage:
//	const set = await createTerrainMaterialSet( device );
//	const rules = await loadTerrainRules();
//	await buildAllTerrainMaterials( set, rules, ( fraction ) => {} );
//	writeTerrainMaterials( set, rules );   // every frame (cheap), so rule edits show at once
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { createMaterialArray, buildMaterialIntoArray } from '../shared/generators/material_array.js';
import { loadLibraryFile } from '../editors/framework/file_io.js';

export const MATERIAL_SIZE = 1024;
export const MAX_TERRAIN_MATERIALS = 8;
const RULE_FLOATS = 20;                                    // MaterialRule in terrain_rules.wgsl
const HEAD_FLOATS = 16;                                    // what comes before the rules in TerrainMaterials
const UNIFORM_FLOATS = HEAD_FLOATS + MAX_TERRAIN_MATERIALS * RULE_FLOATS;   // TerrainMaterials in terrain_render.wgsl

// The repeat of the materials is broken up by a second, moved copy that shows in noise patches
// (lib/material_sampling.wgsl). For the terrain and the rocks; used where the rules file has no value.
const LOOK_DEFAULTS = {
	breakup_size: 2.5,        // metres: size of the patches
	breakup_blend: 0.15,      // width of the blend between the copies
	sand_material: 'sand.json',   // the material that blends from the beach up into the cliffs
	sand_blend: 0.75,         // metres: how far up the cliffs it fades out
};

// Wet ground by height (lib/wetness.wgsl): dry above start, fully wet at full, dry again at end.
// For the terrain and the rocks.
const WET_DEFAULTS = {
	on: true,
	start: 0.5,               // metres above the sea
	full: 0.3,
	end: -4,
	edge: 0.15,               // metres: how far the line wanders up and down
	darken: 0.4,              // how much of the colour goes
	roughness: 0.25,          // of the wet surface, above the water
};

// Soil and grass climbing up the rock (terrain_rules.wgsl overgrown_slope): the higher up the island, the
// steeper the ground they still cover.
const OVERGROW_DEFAULTS = {
	amount: 16,               // degrees steeper than their own slope limits, at full height
	start: 3,                 // metres above the sea where it begins
	full: 14,                 // and where it is complete
	patches: 14,              // degrees: how much this varies from place to place
	size: 5,                  // metres: size of those patches
	ledges: 0.6,              // more of it where the rock's own bumps face up
};

// The set is a material array (shared/generators/material_array.js) plus the rules uniform.
export async function createTerrainMaterialSet( device ) {
	const set = await createMaterialArray( device, { label: 'terrain', layers: MAX_TERRAIN_MATERIALS, size: MATERIAL_SIZE } );
	set.uniform_buffer = await createResource( device, 'buffer', {
		label: 'terrain materials',
		size: UNIFORM_FLOATS * 4,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	} );
	return set;
}

export async function loadTerrainRules() {
	const saved = await loadLibraryFile( 'terrain', 'terrain_materials.json' );
	const rules = Object.assign( {}, LOOK_DEFAULTS, saved );
	rules.wet = Object.assign( {}, WET_DEFAULTS, saved.wet );
	rules.overgrow = Object.assign( {}, OVERGROW_DEFAULTS, saved.overgrow );
	return rules;
}

// Builds one material into layer `index` of the arrays.
export async function buildTerrainMaterial( set, index, rule ) {
	await buildMaterialIntoArray( set, index, rule.material );
}

// Builds every material in the rules. on_progress( fraction ) after each one.
export async function buildAllTerrainMaterials( set, rules, on_progress ) {
	const list = rules.materials.slice( 0, MAX_TERRAIN_MATERIALS );
	for ( let i = 0; i < list.length; i++ ) {
		await buildTerrainMaterial( set, i, list[ i ] );
		if ( on_progress ) {
			on_progress( ( i + 1 ) / list.length );
		}
	}
}

// A new rule entry with neutral settings (covers everything, weak).
export function createTerrainRule( material_file ) {
	return {
		name: material_file.replace( /\.json$/, '' ),
		material: material_file,
		enabled: true,
		strength: 1,
		height: { min: -40, max: 100, fade: 0.4 },
		slope: { min: 0, max: 90, fade: 1 },
		shore: { min: -800, max: 800, fade: 0.4 },
		wetness: 0,
		flow: 0,
		curvature: 0,
		reef: 0,
		displacement: 0,
		displacement_scale: 4,
		texture_scale: 1,
		noise: 0.5,
		noise_scale: 8,
	};
}

// Packs the TerrainMaterials uniform (terrain_render.wgsl). Field order must match the shader.
export function writeTerrainMaterials( set, rules ) {
	const data = new ArrayBuffer( UNIFORM_FLOATS * 4 );
	const as_uint = new Uint32Array( data );
	const as_float = new Float32Array( data );
	const list = rules.materials.slice( 0, MAX_TERRAIN_MATERIALS );
	as_uint[ 0 ] = list.length;
	as_float[ 1 ] = rules.macro_variation;
	as_float[ 2 ] = rules.distance_blend;
	as_float[ 3 ] = rules.triplanar_slope;
	as_float[ 4 ] = rules.height_blend_depth;
	as_float[ 5 ] = list.findIndex( ( rule ) => rule.enabled && rule.material === rules.sand_material );   // -1: none
	as_float[ 6 ] = rules.sand_blend;
	const overgrow = rules.overgrow;
	as_float[ 7 ] = overgrow.ledges;
	as_float.set( [ overgrow.amount, overgrow.start, overgrow.full, overgrow.patches ], 8 );
	as_float[ 12 ] = overgrow.size;
	for ( let i = 0; i < list.length; i++ ) {
		const rule = list[ i ];
		const height = rule.height;
		const slope = rule.slope;
		const shore = rule.shore;
		const base = HEAD_FLOATS + i * RULE_FLOATS;
		as_float.set( [ height.min, height.max, height.fade, rule.enabled ? rule.strength : 0 ], base );
		as_float.set( [ slope.min, slope.max, slope.fade, rule.noise ], base + 4 );
		as_float.set( [ shore.min, shore.max, shore.fade, rule.noise_scale ], base + 8 );
		as_float.set( [ rule.wetness, rule.flow, rule.curvature, set.tile_sizes[ i ] * ( rule.texture_scale || 1 ) ], base + 12 );
		as_float.set( [ rule.reef || 0, rule.displacement || 0, rule.displacement_scale || 4, 0 ], base + 16 );
	}
	set.device.queue.writeBuffer( set.uniform_buffer, 0, data );
}
