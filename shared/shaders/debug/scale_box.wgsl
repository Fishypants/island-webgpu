// ---------------------------------------------------------------------------
// Scale reference box (island/scale_box.js): a plain yellow box standing on the terrain, to judge
// the size of things (a person is about 0.3 x 1.8 x 0.6 m). Its bottom sits on the terrain height
// under its centre. Lit by the sun and sky only (no shadows), drawn in the scene pass.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl

struct ScaleBox {
	place : vec4f,     // x, z (world, metres), yaw (radians, as the camera's: 0 faces -z), -
	size : vec4f,      // size along its own x, y (height), z (metres)
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> box : ScaleBox;
@group( 0 ) @binding( 2 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 3 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var<storage, read> irradiance : array<vec4f, 2>;

struct BoxOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) normal : vec3f,
}

// 6 faces x 2 triangles x 3 corners: the face (0..5) and the corner on it
@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> BoxOut {
	let face = vertex_index / 6u;
	let corner = array<vec2f, 6>( vec2f( -1.0, -1.0 ), vec2f( 1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, 1.0 ) )[ vertex_index % 6u ];
	// each face: its normal and two directions across it
	let normals = array<vec3f, 6>( vec3f( 1.0, 0.0, 0.0 ), vec3f( -1.0, 0.0, 0.0 ), vec3f( 0.0, 1.0, 0.0 ), vec3f( 0.0, -1.0, 0.0 ), vec3f( 0.0, 0.0, 1.0 ), vec3f( 0.0, 0.0, -1.0 ) );
	let across_a = array<vec3f, 6>( vec3f( 0.0, 0.0, 1.0 ), vec3f( 0.0, 0.0, -1.0 ), vec3f( 1.0, 0.0, 0.0 ), vec3f( -1.0, 0.0, 0.0 ), vec3f( 1.0, 0.0, 0.0 ), vec3f( -1.0, 0.0, 0.0 ) );
	let n = normals[ face ];
	let a = across_a[ face ];
	let b = cross( n, a );
	// unit box corner (-1..1), then sized, standing on its bottom face
	let unit = n + a * corner.x + b * corner.y;
	var local = unit * 0.5 * box.size.xyz;
	local.y += 0.5 * box.size.y;
	// turned to the yaw (the camera's convention: forward = ( sin yaw, 0, -cos yaw ))
	let c = cos( box.place.z );
	let s = sin( box.place.z );
	let turned = vec3f( c * local.x - s * local.z, local.y, s * local.x + c * local.z );
	let turned_n = vec3f( c * n.x - s * n.z, n.y, s * n.x + c * n.z );
	let ground = terrain_height( height_map, info, box.place.xy );
	let world = vec3f( box.place.x, ground, box.place.y ) + turned;
	var out : BoxOut;
	out.position = frame.view_proj * vec4f( world - frame.cam_pos, 1.0 );
	out.normal = turned_n;
	return out;
}

@fragment
fn fs_main( in : BoxOut ) -> @location( 0 ) vec4f {
	let albedo = vec3f( 0.85, 0.7, 0.05 );
	let n = normalize( in.normal );
	let light = frame.sun_illum * saturate( dot( n, frame.sun_dir ) ) * 0.8 + irradiance[ 0 ].rgb * PI;
	return vec4f( albedo * light / PI, 1.0 );
}
