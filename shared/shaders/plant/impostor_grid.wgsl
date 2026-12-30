// ---------------------------------------------------------------------------
// Which way each picture of a tree impostor looks, shared by the shader that takes the pictures
// (vs_bake in plant/plant.wgsl) and the one that shows them (plant/impostor.wgsl).
// The pictures cover the half sphere above the ground, laid out as an octahedron folded flat (a
// "hemi-octahedral" map): neighbours in the atlas look from neighbouring directions, the edge of
// the atlas looks from the horizon and the middle from straight above.
// ---------------------------------------------------------------------------

const IMPOSTOR_GRID : u32 = 8u;   // pictures per side of the atlas, must match plant_impostor.js

struct ImpostorInfo {
	sphere : vec4f,   // the ball around the tree every picture shows: centre (on the plant), radius (m)
	card : vec4f,     // the leaves' material number, how much the leaves shade each other, -, -
}

// The direction (from the tree toward the viewer) of a picture. cell can be fractional.
fn impostor_direction( cell : vec2f ) -> vec3f {
	let e = cell / f32( IMPOSTOR_GRID - 1u ) * 2.0 - 1.0;
	let p = vec2f( e.x + e.y, e.x - e.y ) * 0.5;
	return normalize( vec3f( p.x, 1.0 - abs( p.x ) - abs( p.y ), p.y ) );
}

// The other way round: the (fractional) cell that looks along a direction. Directions from under
// the horizon use the horizon's pictures.
fn impostor_cell( toward_viewer : vec3f ) -> vec2f {
	let d = vec3f( toward_viewer.x, max( toward_viewer.y, 0.0 ), toward_viewer.z );
	let p = d.xz / max( abs( d.x ) + d.y + abs( d.z ), 1e-5 );
	return ( vec2f( p.x + p.y, p.x - p.y ) * 0.5 + 0.5 ) * f32( IMPOSTOR_GRID - 1u );
}

// A picture's right-hand direction; its up is cross( direction, right ).
fn impostor_right( direction : vec3f ) -> vec3f {
	return normalize( vec3f( direction.z, 0.0, -direction.x + 1e-5 ) );
}
