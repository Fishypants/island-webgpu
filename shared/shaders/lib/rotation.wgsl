// ---------------------------------------------------------------------------
// Making the rotations of placed objects, as unit quaternions ( xyz, w ). Used by the scatter and
// the grass.
// ---------------------------------------------------------------------------

// Rotation that turns +y onto direction `to` (unit), as a quaternion.
fn quat_from_up( to : vec3f ) -> vec4f {
	let d = to.y;
	if ( d > 0.9999 ) {
		return vec4f( 0.0, 0.0, 0.0, 1.0 );
	}
	if ( d < -0.9999 ) {
		return vec4f( 1.0, 0.0, 0.0, 0.0 );
	}
	let axis = vec3f( to.z, 0.0, -to.x );   // cross( +y, to )
	return normalize( vec4f( axis, 1.0 + d ) );
}

fn quat_axis_angle( axis : vec3f, angle : f32 ) -> vec4f {
	return vec4f( axis * sin( angle * 0.5 ), cos( angle * 0.5 ) );
}

fn quat_multiply( a : vec4f, b : vec4f ) -> vec4f {
	return vec4f( a.w * b.xyz + b.w * a.xyz + cross( a.xyz, b.xyz ), a.w * b.w - dot( a.xyz, b.xyz ) );
}
