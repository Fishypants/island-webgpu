// ---------------------------------------------------------------------------
// Wind on trees, shared by their meshes (plant/plant.wgsl) and impostors (plant/impostor.wgsl).
// Gusts are soft patches that travel with the wind over the island, so they roll through a forest.
// The layers, from slow and heavy to quick and light:
//	trunk    : leans with the gust and sways, more toward the top (tree_trunk_push)
//	limbs    : each swings from its joint on the trunk, with its own phase, slower when longer
//	branches : the same on their limb, quicker
//	leaves   : bend and flutter on their twig (in plant.wgsl)
//
// The including shader must have lib/noise3d.wgsl.
// ---------------------------------------------------------------------------

struct Pivot {
	joint : vec4f,      // where it swings from (on the plant), pivot number of the branch it grows on (0 = trunk)
	pointing : vec4f,   // the way it points, its length (m)
}

// How strong the gust is at a spot now, 0 .. 1. wind = direction x, z, speed (m/s).
fn wind_gust( xz : vec2f, wind : vec3f, time : f32 ) -> f32 {
	let moved = xz - wind.xy * wind.z * time;
	let along = dot( moved, wind.xy );
	let across = dot( moved, vec2f( -wind.y, wind.x ) );
	let large = noise_perlin3( vec3f( along / 45.0, across / 70.0, time * 0.03 ), 11u );
	let small = noise_perlin3( vec3f( along / 14.0, across / 20.0, time * 0.08 ), 12u );
	return saturate( 0.45 + large * 0.9 + small * 0.35 );
}

// How far the trunk is pushed sideways at a height (m) of a tree this tall.
fn tree_trunk_push( height : f32, tree_height : f32, gust : f32, wind : vec3f, amount : f32, phase : f32, time : f32 ) -> vec2f {
	let rate = 6.2832 * 0.9 / sqrt( max( tree_height, 1.0 ) );
	let swing = gust + 0.35 * ( 0.3 + gust ) * sin( time * rate + phase );
	let sideways = 0.15 * ( 0.3 + gust ) * sin( time * rate * 0.83 + phase * 2.3 );
	let bend = pow( saturate( height / tree_height ), 1.6 ) * tree_height * 0.03 * amount * wind.z / 10.0;
	return ( wind.xy * swing + vec2f( -wind.y, wind.x ) * sideways ) * bend;
}

// Swings a point round a joint. The swing grows from nothing at the joint (so nothing tears) to
// its full angle at the branch's end. bend: 0 = it swings stiffly, as wood; 1 = it bends along its
// whole length, the end a little behind the base, as the frond of a palm.
fn swing_branch( point : vec3f, joint : vec3f, pointing : vec3f, branch_length : f32, gust : f32, wind : vec3f, amount : f32, bend : f32, phase : f32, time : f32 ) -> vec3f {
	let offset = point - joint;
	let distance = length( offset );
	let along = distance / max( branch_length, 0.01 );
	let share = mix( min( along * 1.35 / ( along + 0.35 ), 1.0 ), min( along, 1.6 ), bend );
	let behind = bend * along * 1.4;
	let rate = 6.2832 * 0.95 / sqrt( max( branch_length, 0.3 ) );
	let strength = amount * wind.z / 10.0;
	let lean = strength * ( 0.07 * gust + 0.05 * ( 0.25 + gust ) * sin( time * rate + phase - behind ) );
	let bob = strength * 0.045 * ( 0.25 + gust ) * sin( time * rate * 1.27 + phase * 1.9 - behind * 1.27 );
	// turning about these axes carries the branch's end along the wind, and up and down
	let turn = ( cross( pointing, vec3f( wind.x, 0.0, wind.y ) ) * lean + cross( pointing, vec3f( 0.0, 1.0, 0.0 ) ) * bob ) * share;
	let angle = length( turn );
	if ( angle < 1e-5 ) {
		return point;
	}
	let axis = turn / angle;
	return joint + offset * cos( angle ) + cross( axis, offset ) * sin( angle ) + axis * dot( axis, offset ) * ( 1.0 - cos( angle ) );
}
