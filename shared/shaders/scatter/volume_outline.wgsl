// ---------------------------------------------------------------------------
// Influence volume outlines for the island's generator panel: each volume drawn as
// lines (three circles for a sphere, twelve edges for a box), one instance per volume.
// The selected volume is drawn in a brighter colour (set per volume on the CPU).
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

struct OutlineOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) colour : vec3f,
}

struct VolumeOutline {
	position : vec4f,      // xyz, shape (0 sphere, 1 box)
	size : vec4f,          // half size xyz, rotation around y (radians)
	colour : vec4f,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<storage, read> outlines : array<VolumeOutline>;

const SPHERE_SEGMENTS : u32 = 48u;
const OUTLINE_VERTICES : u32 = 288u;   // 3 circles * 48 segments * 2 ends (a box uses the first 24)

@vertex
fn vs_outline( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> OutlineOut {
	let volume = outlines[ instance_index ];
	var local = vec3f( 0.0 );
	if ( volume.position.w < 0.5 ) {
		// sphere: three circles (around x, y and z)
		let circle = vertex_index / ( SPHERE_SEGMENTS * 2u );
		let k = vertex_index % ( SPHERE_SEGMENTS * 2u );
		let segment = k / 2u + k % 2u;
		let angle = f32( segment ) / f32( SPHERE_SEGMENTS ) * 6.2832;
		let c = cos( angle ) * volume.size.x;
		let s = sin( angle ) * volume.size.x;
		if ( circle == 0u ) {
			local = vec3f( c, 0.0, s );
		} else if ( circle == 1u ) {
			local = vec3f( c, s, 0.0 );
		} else {
			local = vec3f( 0.0, c, s );
		}
	} else {
		// box: twelve edges; vertices past the first 24 collapse onto the first corner
		let corners = array<vec3f, 24>(
			vec3f( -1, -1, -1 ), vec3f( 1, -1, -1 ), vec3f( 1, -1, -1 ), vec3f( 1, -1, 1 ),
			vec3f( 1, -1, 1 ), vec3f( -1, -1, 1 ), vec3f( -1, -1, 1 ), vec3f( -1, -1, -1 ),
			vec3f( -1, 1, -1 ), vec3f( 1, 1, -1 ), vec3f( 1, 1, -1 ), vec3f( 1, 1, 1 ),
			vec3f( 1, 1, 1 ), vec3f( -1, 1, 1 ), vec3f( -1, 1, 1 ), vec3f( -1, 1, -1 ),
			vec3f( -1, -1, -1 ), vec3f( -1, 1, -1 ), vec3f( 1, -1, -1 ), vec3f( 1, 1, -1 ),
			vec3f( 1, -1, 1 ), vec3f( 1, 1, 1 ), vec3f( -1, -1, 1 ), vec3f( -1, 1, 1 ),
		);
		let q = corners[ min( vertex_index, 23u ) ] * volume.size.xyz;
		let c = cos( volume.size.w );
		let s = sin( volume.size.w );
		// inverse of the rotation scatter.wgsl applies to points
		local = vec3f( c * q.x + s * q.z, q.y, -s * q.x + c * q.z );
	}
	let world = volume.position.xyz + local;
	var out : OutlineOut;
	out.position = frame.view_proj * vec4f( world - frame.cam_pos, 1.0 );
	out.colour = volume.colour.rgb;
	return out;
}

@fragment
fn fs_outline( in : OutlineOut ) -> @location( 0 ) vec4f {
	return vec4f( in.colour, 0.85 );
}
