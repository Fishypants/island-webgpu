// ---------------------------------------------------------------------------
// Placed rocks drawn into a shadow cascade (depth only). Same index pulling and
// instance transform as rock/rock_world.wgsl, but through the cascade's sun view.
// One indirect draw per bucket per cascade; the visible list slice and the cascade
// index come from the bind group (see drawShadowCasters in island/scatter.js).
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/shadow_info.wgsl

struct Instance {
	position_scale : vec4f,
	rotation : vec4f,      // quaternion
	tint_radius : vec4f,
	info : vec4u,
}

@group( 0 ) @binding( 0 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 1 ) var<uniform> cascade : vec4u;               // x = which cascade
@group( 0 ) @binding( 2 ) var<storage, read> vertices : array<vec4f>;  // two per vertex: position + ao, normal
@group( 0 ) @binding( 3 ) var<storage, read> indices : array<u32>;
@group( 0 ) @binding( 4 ) var<storage, read> instances : array<Instance>;
@group( 0 ) @binding( 5 ) var<storage, read> visible : array<u32>;    // this bucket's slice for this cascade
@group( 0 ) @binding( 6 ) var<uniform> frame : Frame;

// Rotates v by unit quaternion q.
fn quat_rotate( q : vec4f, v : vec3f ) -> vec3f {
	let t = 2.0 * cross( q.xyz, v );
	return v + q.w * t + cross( q.xyz, t );
}

@vertex
fn vs_shadow( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> @builtin( position ) vec4f {
	let instance = instances[ visible[ instance_index ] ];
	let index = indices[ vertex_index ];
	let local = vertices[ index * 2u ].xyz * instance.position_scale.w;
	let world = instance.position_scale.xyz + quat_rotate( instance.rotation, local );
	var clip = shadow_info.view_proj[ cascade.x ] * vec4f( world - frame.cam_pos, 1.0 );
	// casters between the sun and the cascade's depth range: pin them to the near edge so they
	// still cast (instead of being clipped away)
	clip.z = max( clip.z, 0.0 );
	return clip;
}
