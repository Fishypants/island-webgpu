// ---------------------------------------------------------------------------
// Fish materials (assets/fish_materials/<name>.json): how a fish's body or fins look. A species
// names one for its body and one for each fin, so one material can be shared by many fish.
//	back, belly   : colours on top and underneath (blended round the sides: countershading)
//	silver        : how much of the flanks is mirror-like (flashes as the fish turns to the light)
//	roughness     : 0 polished .. 1 matte
//	translucency  : how much light shows through from behind (for fins)
//	scales        : strength of a fine scale pattern
//	patterns      : up to MAX_PATTERNS layers painted over the colours, each:
//	                type (stripes along the body, bars across it, spots, mottle), colour, amount,
//	                scale (repeats per fish length), rotation (degrees), and the region it covers:
//	                along [ from, to ] (0 nose .. 1 tail) and height [ from, to ] (-1 belly .. 1 back)
//
// On the GPU (fish/fish.wgsl) each material is MATERIAL_STRIDE vec4s:
//	[ 0 ] back rgb, silver
//	[ 1 ] belly rgb, roughness
//	[ 2 ] translucency, scales, pattern count, -
//	[ 3 + 3 k ] pattern k: type, amount, scale, rotation (radians)
//	[ 4 + 3 k ] pattern k: colour rgb, -
//	[ 5 + 3 k ] pattern k: along from, along to, height from, height to
//
// Usage:
//	const material = createFishMaterial( 'silver flank' );
//	const pattern = createFishPattern( 'stripes' );
//	const floats = packFishMaterials( [ material_a, material_b ] );   // Float32Array for the GPU
// ---------------------------------------------------------------------------

export const MAX_PATTERNS = 4;
export const MATERIAL_STRIDE = 16;   // vec4s per material
export const PATTERN_TYPES = [ 'stripes', 'bars', 'spots', 'mottle' ];

export function createFishMaterial( name ) {
	return {
		name: name,
		back: [ 0.1, 0.18, 0.22 ],
		belly: [ 0.8, 0.82, 0.84 ],
		silver: 0.6,
		roughness: 0.35,
		translucency: 0.3,
		scales: 0.3,
		patterns: [],
	};
}

export function createFishPattern( pattern_type ) {
	return {
		type: pattern_type,
		colour: [ 0.05, 0.05, 0.05 ],
		amount: 1,
		scale: 8,
		rotation: 0,
		along: [ 0, 1 ],
		height: [ -1, 1 ],
	};
}

// All the materials one after another, MATERIAL_STRIDE vec4s each.
export function packFishMaterials( materials ) {
	const floats = new Float32Array( Math.max( materials.length, 1 ) * MATERIAL_STRIDE * 4 );
	materials.forEach( ( material, index ) => {
		const base = index * MATERIAL_STRIDE * 4;
		const patterns = ( material.patterns || [] ).slice( 0, MAX_PATTERNS );
		floats.set( [
			material.back[ 0 ], material.back[ 1 ], material.back[ 2 ], material.silver,
			material.belly[ 0 ], material.belly[ 1 ], material.belly[ 2 ], material.roughness,
			material.translucency, material.scales, patterns.length, 0,
		], base );
		patterns.forEach( ( pattern, k ) => {
			floats.set( [
				PATTERN_TYPES.indexOf( pattern.type ), pattern.amount, pattern.scale, pattern.rotation * Math.PI / 180,
				pattern.colour[ 0 ], pattern.colour[ 1 ], pattern.colour[ 2 ], 0,
				pattern.along[ 0 ], pattern.along[ 1 ], pattern.height[ 0 ], pattern.height[ 1 ],
			], base + ( 3 + 3 * k ) * 4 );
		} );
	} );
	return floats;
}
