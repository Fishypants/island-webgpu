// ---------------------------------------------------------------------------
// Plant materials (assets/plant_materials/<name>.json): how a level of a plant looks. A plant's
// levels each name one, so a material can be shared by many plants.
//	base, tip         : colours at the start and the end of each part (blended along it)
//	variation         : a second colour, used on a share of the plants (e.g. brown kelp among green)
//	variation_share   : how many plants use it (0 .. 1)
//	translucency      : how much sunlight shows through from behind
//	transmit          : the colour of that light
//	roughness         : 0 glossy .. 1 matte
//	edge_dark         : darker toward a blade's edges
//	veins, vein_count : strength and number of lines along a blade (strength below 0: pale lines)
//	side_veins        : veins branch off a midrib instead, this many along the leaf (0 = lines along it)
//	ribs              : the leaf bulges up between its veins (blades), 0 .. 1
//	glow              : a faint fluorescent glow (as reef corals), 0 .. 1
//	bark              : cracks, patches and bumps along the wood (tubes), 0 .. 1
//	dry               : how dried out the leaves (blades) are, from the tip down: 0 none .. 1 most of them dead
//	dry_yellow        : the colour they turn first
//	dry_brown         : the colour of the dead part
//	dry_older         : 1: old, low fronds dry first, 0: any of them
//	dry_ahead         : how far the yellow runs ahead of the brown, 0 .. 1
//	dry_edges         : it also comes in from the leaf's edges, 0 .. 1
//	dry_end           : it gets farther toward the end of a frond, 0 .. 1
//	dry_ragged        : how uneven its front is, 0 .. 1
//	texture           : a Material Editor material on the tubes (corals, sponges), '' = none. Middle grey
//	                    (0.5) in its colours leaves the colours above as they are, darker and lighter tint them
//	texture_size      : x the material's own tile size
//	texture_colour    : how strongly its colours show, 0 .. 1
//	texture_bump      : how strongly its bumps show, 0 .. 2
//	rings, ring_count : scars of fallen leaves round a trunk (tubes): strength 0 .. 1, rings per metre
// On the cards of a tree the leaf colours come from the spray's picture; there base and tip tint it
// (deep inside the crown, and on its outside; white = unchanged), and so does the variation.
//
// On the GPU (plant/plant.wgsl) each material is PLANT_MATERIAL_STRIDE vec4s:
//	[ 0 ] base rgb, roughness       [ 1 ] tip rgb, translucency
//	[ 2 ] variation rgb, share      [ 3 ] transmit rgb, edge dark
//	[ 4 ] veins, vein count, glow, bark
//	[ 5 ] rings, ring count, ribs, side veins
//	[ 6 ] dry yellow rgb, dry       [ 7 ] dry brown rgb, older
//	[ 8 ] ahead, edges, end, ragged
//	[ 9 ] texture: layer (-1 = none), tile size (metres), colour, bump
//
// Usage:
//	const material = createPlantMaterial( 'kelp blade' );
//	const floats = packPlantMaterials( [ material_a, material_b ] );
//	const draw = packPlantDraw( plant, mesh, materials, textures );   // PLANT_DRAW_BYTES, for plant.wgsl
// ---------------------------------------------------------------------------

import { hasImpostor } from './plant.js';

export const PLANT_MATERIAL_STRIDE = 10;  // vec4s per material
export const PLANT_MATERIALS_FLOATS = 4 * PLANT_MATERIAL_STRIDE * 4;   // a plant's materials (up to 4)
export const PLANT_DRAW_BYTES = 704;      // PlantDraw in plant_types.wgsl

export function createPlantMaterial( name ) {
	return {
		name: name,
		base: [ 0.08, 0.1, 0.03 ],
		tip: [ 0.2, 0.22, 0.06 ],
		variation: [ 0.18, 0.11, 0.04 ],
		variation_share: 0.25,
		translucency: 0.6,
		transmit: [ 0.6, 0.7, 0.15 ],
		roughness: 0.6,
		edge_dark: 0.4,
		veins: 0.2,
		vein_count: 6,
		side_veins: 0,
		ribs: 0,
		glow: 0,
		bark: 0,
		dry: 0,
		dry_yellow: [ 0.34, 0.22, 0.025 ],
		dry_brown: [ 0.25, 0.14, 0.065 ],
		dry_older: 0.8,
		dry_ahead: 0.5,
		dry_edges: 0.3,
		dry_end: 0,
		dry_ragged: 0.5,
		texture: '',
		texture_size: 1,
		texture_colour: 1,
		texture_bump: 1,
		rings: 0,
		ring_count: 12,
	};
}

// The Material Editor materials a set of plant materials (file -> material) use as textures.
export const MAX_PLANT_TEXTURES = 4;       // layers of the array they are built into (material_array.js)
export const PLANT_TEXTURE_SIZE = 512;

export function plantTextureFiles( materials ) {
	const files = [];
	for ( const material of Object.values( materials ) ) {
		if ( material.texture && !files.includes( material.texture ) ) {
			files.push( material.texture );
		}
	}
	return files;
}

// Fills in anything missing with the defaults.
export function upgradePlantMaterial( material ) {
	return Object.assign( createPlantMaterial( material.name || 'material' ), material );
}

// The materials one after another, PLANT_MATERIAL_STRIDE vec4s each. textures: the material array
// their textures were built into, if there is one.
export function packPlantMaterials( materials, textures = null ) {
	const floats = new Float32Array( Math.max( materials.length, 1 ) * PLANT_MATERIAL_STRIDE * 4 );
	materials.forEach( ( material, index ) => {
		const m = upgradePlantMaterial( material );
		const layer = textures && m.texture ? textures.material_files.indexOf( m.texture ) : -1;
		const tile_size = layer >= 0 ? textures.tile_sizes[ layer ] * m.texture_size : 1;
		floats.set( [
			m.base[ 0 ], m.base[ 1 ], m.base[ 2 ], m.roughness,
			m.tip[ 0 ], m.tip[ 1 ], m.tip[ 2 ], m.translucency,
			m.variation[ 0 ], m.variation[ 1 ], m.variation[ 2 ], m.variation_share,
			m.transmit[ 0 ], m.transmit[ 1 ], m.transmit[ 2 ], m.edge_dark,
			m.veins, m.vein_count, m.glow, m.bark,
			m.rings, m.ring_count, m.ribs, m.side_veins,
			m.dry_yellow[ 0 ], m.dry_yellow[ 1 ], m.dry_yellow[ 2 ], m.dry,
			m.dry_brown[ 0 ], m.dry_brown[ 1 ], m.dry_brown[ 2 ], m.dry_older,
			m.dry_ahead, m.dry_edges, m.dry_end, m.dry_ragged,
			layer, tile_size, m.texture_colour, m.texture_bump,
		], index * PLANT_MATERIAL_STRIDE * 4 );
	} );
	return floats;
}

// The PlantDraw uniform (plant.wgsl) of a plant: its materials (file -> material), sway and shading.
// mesh is any LOD of it (for the material order and the height).
export function packPlantDraw( plant, mesh, materials, textures = null ) {
	const floats = new Float32Array( PLANT_DRAW_BYTES / 4 );
	const list = mesh.materials.map( ( file ) => materials[ file ] || createPlantMaterial( 'missing' ) );
	const sway = plant.sway;
	const shading = plant.shading;
	floats.set( packPlantMaterials( list, textures ).slice( 0, PLANT_MATERIALS_FLOATS ), 0 );
	const after = PLANT_MATERIALS_FLOATS;
	floats.set( [ sway.amount, sway.flutter, sway.limb_bend, sway.flutter_speed ], after );
	floats.set( [ sway.blade_sway, sway.blade_lag, shading.base_shade, shading.blob_normals ], after + 4 );
	// the height tells the shader it is a bush or tree (wind with gusts); 0 for small plants
	floats.set( [ shading.crown_shade, sway.limb_sway, sway.branch_sway, hasImpostor( plant ) ? mesh.height : 0 ], after + 8 );
	floats.set( [ shading.leaf_normals, shading.sheen, shading.up_normals, 0 ], after + 12 );
	return floats;
}
