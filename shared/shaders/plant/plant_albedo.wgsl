// ---------------------------------------------------------------------------
// The colour of a plant part from its plant material (shared/generators/plant_material.js),
// shared by the plants (plant/plant.wgsl) and the spray pictures (plant/spray_bake.wgsl).
// ---------------------------------------------------------------------------

// #include lib/noise3d.wgsl

const PLANT_MATERIAL_STRIDE : u32 = 10u;   // as shared/generators/plant_material.js

// The number in a vertex's random slot (packLeaf in shared/generators/plant.js): x = the part's random
// number, and on blades y = how old its frond or stem is (0 upright .. 1 level or hanging), z = a random
// number shared by the whole frond, w = its place along the frond.
fn leaf_facts( packed : f32 ) -> vec4f {
	let whole = u32( floor( packed ) );
	return vec4f( fract( packed ), f32( whole & 15u ) / 15.0, f32( ( whole >> 4u ) & 15u ) / 15.0, f32( ( whole >> 8u ) & 15u ) / 15.0 );
}

// How dried out a point of a leaf is: x = yellow, y = brown (0 .. 1 each). It starts at the tip and
// creeps down the leaf with a ragged front, brown behind yellow, farther on old fronds.
// yellow.w = amount, brown.w = how much age counts (against luck), shape = how far the yellow runs
// ahead of the brown, how much it also comes in from the edges, from the frond's end, how ragged.
fn leaf_drying( yellow : vec4f, brown : vec4f, shape : vec4f, facts : vec4f, along : f32, across : f32 ) -> vec2f {
	if ( yellow.w <= 0.0 ) {
		return vec2f( 0.0 );
	}
	let age = mix( facts.z, saturate( facts.y * 0.8 + facts.z * 0.3 ), brown.w );
	let dry = yellow.w * 1.7 * pow( age, 1.5 ) * ( 0.8 + 0.4 * facts.x );
	let own = facts.x * 40.0 + facts.z * 97.0;
	let ragged = noise_perlin3( vec3f( across * 2.5, along * 4.0, own ), 5u ) + 0.5 * noise_perlin3( vec3f( across * 8.0, along * 9.0, own ), 6u );
	let edge = pow( abs( across ), 3.0 );
	// fresh leaves dry at the very tip only
	let begun = saturate( dry * 3.0 );
	let reach = along + begun * ( shape.y * edge * 0.45 + shape.z * ( facts.w - 0.5 ) * 0.7 + shape.w * ragged * 0.35 );
	let past = reach - ( 1.05 - dry );
	return vec2f( smoothstep( -0.05 - 0.7 * shape.x, 0.0, past ) * saturate( dry * 4.0 ), smoothstep( 0.0, 0.05, past ) );
}

// The leaf's colour with the drying over it.
fn dried_albedo( albedo : vec3f, yellow : vec3f, brown : vec3f, dried : vec2f, random : f32 ) -> vec3f {
	let brightness = 0.8 + 0.4 * random;
	return mix( mix( albedo, yellow * brightness, dried.x ), brown * brightness, dried.y );
}

// Where a point is among the veins of a leaf: whole numbers are on a vein. count: veins along the
// leaf; side_veins (above 0): veins that branch off the midrib toward the tip instead, this many.
fn vein_place( along : f32, across : f32, count : f32, side_veins : f32 ) -> f32 {
	if ( side_veins > 0.0 ) {
		return ( along - 0.16 * abs( across ) ) * side_veins;
	}
	return across * count * 0.5;
}

// Base to tip along the part, a variation colour on a share of the plants (plant_random below the
// share), a little brightness change per part, darker blade edges and veins (blade: 1 on blades).
fn plant_albedo( base : vec4f, tip : vec4f, variation : vec4f, edge_dark : f32, veins : vec4f, side_veins : f32, along : f32, across : f32, random : f32, plant_random : f32, blade : f32 ) -> vec3f {
	var albedo = mix( base.rgb, tip.rgb, smoothstep( 0.0, 1.0, along ) );
	if ( plant_random < variation.w ) {
		albedo = mix( albedo, variation.rgb * ( albedo / max( tip.rgb, vec3f( 0.01 ) ) ), 0.8 );
	}
	albedo *= 0.85 + 0.3 * random;
	let edge = abs( across );
	var vein_line = 1.0 - smoothstep( 0.0, 0.25, abs( fract( vein_place( along, across, veins.y, side_veins ) + 0.5 ) - 0.5 ) * 2.0 );
	if ( side_veins > 0.0 ) {
		// and the midrib they branch off, thinner toward the tip
		vein_line = max( vein_line * 0.7, 1.0 - smoothstep( 0.025, 0.06, edge * ( 1.0 + along ) ) ) * 1.4;
	}
	albedo *= 1.0 - blade * ( edge_dark * smoothstep( 0.5, 1.0, edge ) * 0.6 + veins.x * vein_line * 0.4 );
	return albedo;
}
