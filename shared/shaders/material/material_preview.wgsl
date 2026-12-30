// ---------------------------------------------------------------------------
// Material preview for the Material Editor:
//	vs_mesh / fs_mesh: the material on a sphere, plane or rounded cube (built from the
//	                   vertex index), height-displaced, lit by the sun and sky with PBR
//	vs_flat / fs_flat: one texture shown flat, filling the view (optionally 2 x 2 to check tiling)
// The preview object sits at PREVIEW_CENTRE in world space, above the placeholder sea.
// ---------------------------------------------------------------------------

// #include lib/pbr.wgsl

const PREVIEW_CENTRE : vec3f = vec3f( 0.0, 1.5, 0.0 );

struct PreviewParams {
	shape : u32,             // 0 sphere, 1 plane, 2 rounded cube
	segments : u32,          // grid quads per side
	tiling : f32,            // texture repeats across the object
	displacement : f32,      // metres for a height of 1
	view_mode : u32,         // flat view: 0 colour, 1 grey (red channel), 2 normal map, 3 linear colour to sRGB
	show_tiling : u32,       // flat view: 1 = 2 x 2 repeats
	flat_zoom : f32,
	pad0 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> preview : PreviewParams;
@group( 0 ) @binding( 2 ) var albedo_map : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var normal_map : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var orm_map : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var repeat_sampler : sampler;
@group( 0 ) @binding( 7 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var lut_sampler : sampler;
@group( 0 ) @binding( 9 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 10 ) var flat_map : texture_2d<f32>;

struct MeshVertex {
	position : vec3f,   // object space, about -1..1
	normal : vec3f,
	tangent : vec3f,    // direction of increasing u
	uv : vec2f,
}

// Vertex (gx, gy) of the preview shape's grid, gx and gy in 0..segments.
fn shape_vertex( gx : f32, gy : f32, face : u32 ) -> MeshVertex {
	let segments = f32( preview.segments );
	let u = gx / segments;
	let v = gy / segments;
	var m : MeshVertex;
	if ( preview.shape == 0u ) {
		// UV sphere: u goes around (twice the texture across, so texels stay roughly square), v pole to pole.
		// u runs clockwise seen from above, so seen from outside u goes left to right like the other
		// shapes (the other way round the texture is mirrored and the normal map's up / down flips,
		// so bumps are lit like dents).
		let phi = -u * 2.0 * PI;
		let theta = v * PI;
		m.normal = vec3f( cos( phi ) * sin( theta ), cos( theta ), sin( phi ) * sin( theta ) );
		m.position = m.normal;
		m.tangent = vec3f( sin( phi ), 0.0, -cos( phi ) );
		m.uv = vec2f( u * 2.0, v );
	} else if ( preview.shape == 1u ) {
		// plane, 2 x 2 units, facing up
		m.position = vec3f( u * 2.0 - 1.0, 0.0, v * 2.0 - 1.0 );
		m.normal = vec3f( 0.0, 1.0, 0.0 );
		m.tangent = vec3f( 1.0, 0.0, 0.0 );
		m.uv = vec2f( u, v );
	} else {
		// rounded cube: one face of a cube, with the corners rounded off (radius 0.25)
		let a = u * 2.0 - 1.0;
		let b = v * 2.0 - 1.0;
		var p = vec3f( 0.0 );
		var face_normal = vec3f( 0.0 );
		var face_tangent = vec3f( 0.0 );
		switch face {
			case 0u: { p = vec3f( 1.0, -b, -a ); face_normal = vec3f( 1.0, 0.0, 0.0 ); face_tangent = vec3f( 0.0, 0.0, -1.0 ); }
			case 1u: { p = vec3f( -1.0, -b, a ); face_normal = vec3f( -1.0, 0.0, 0.0 ); face_tangent = vec3f( 0.0, 0.0, 1.0 ); }
			case 2u: { p = vec3f( a, 1.0, b ); face_normal = vec3f( 0.0, 1.0, 0.0 ); face_tangent = vec3f( 1.0, 0.0, 0.0 ); }
			case 3u: { p = vec3f( a, -1.0, -b ); face_normal = vec3f( 0.0, -1.0, 0.0 ); face_tangent = vec3f( 1.0, 0.0, 0.0 ); }
			case 4u: { p = vec3f( a, -b, 1.0 ); face_normal = vec3f( 0.0, 0.0, 1.0 ); face_tangent = vec3f( 1.0, 0.0, 0.0 ); }
			default: { p = vec3f( -a, -b, -1.0 ); face_normal = vec3f( 0.0, 0.0, -1.0 ); face_tangent = vec3f( -1.0, 0.0, 0.0 ); }
		}
		let inner = clamp( p, vec3f( -0.75 ), vec3f( 0.75 ) );
		let offset = p - inner;
		var n = face_normal;
		if ( length( offset ) > 1e-4 ) {
			n = normalize( offset );
		}
		m.position = inner + n * 0.25;
		m.normal = n;
		m.tangent = normalize( face_tangent - n * dot( face_tangent, n ) + vec3f( 1e-5 ) );
		m.uv = vec2f( u, v );
	}
	return m;
}

struct MeshOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) world : vec3f,
	@location( 1 ) normal : vec3f,
	@location( 2 ) tangent : vec3f,
	@location( 3 ) uv : vec2f,
}

@vertex
fn vs_mesh( @builtin( vertex_index ) vertex_index : u32 ) -> MeshOut {
	let segments = preview.segments;
	let per_face = segments * segments * 6u;
	let face = vertex_index / per_face;
	let local = vertex_index % per_face;
	let quad = local / 6u;
	let corner = local % 6u;
	let corners = array<vec2f, 6>( vec2f( 0.0, 0.0 ), vec2f( 1.0, 0.0 ), vec2f( 0.0, 1.0 ), vec2f( 1.0, 0.0 ), vec2f( 1.0, 1.0 ), vec2f( 0.0, 1.0 ) );
	let g = vec2f( f32( quad % segments ), f32( quad / segments ) ) + corners[ corner ];
	let m = shape_vertex( g.x, g.y, face );
	// displace along the normal by the height (0.5 = no change)
	let uv = m.uv * preview.tiling;
	// a smaller mip level: per-texel grain would make the silhouette spiky
	let height = textureSampleLevel( height_map, repeat_sampler, uv, 2.0 ).r;
	let world = PREVIEW_CENTRE + m.position + m.normal * ( height - 0.5 ) * preview.displacement;
	var out : MeshOut;
	out.position = frame.view_proj * vec4f( world - frame.cam_pos, 1.0 );
	out.world = world;
	out.normal = m.normal;
	out.tangent = m.tangent;
	out.uv = uv;
	return out;
}

@fragment
fn fs_mesh( in : MeshOut ) -> @location( 0 ) vec4f {
	// tangent-space normal map (+y up) to world space
	let n_geo = normalize( in.normal );
	let t = normalize( in.tangent - n_geo * dot( in.tangent, n_geo ) );
	let b = cross( n_geo, t );
	let tangent_normal = textureSample( normal_map, repeat_sampler, in.uv ).xyz * 2.0 - 1.0;
	var surface : Surface;
	surface.normal = normalize( t * tangent_normal.x + b * tangent_normal.y + n_geo * tangent_normal.z );
	surface.albedo = textureSample( albedo_map, repeat_sampler, in.uv ).rgb;
	let orm = textureSample( orm_map, repeat_sampler, in.uv ).rgb;
	surface.ao = orm.r;
	surface.roughness = clamp( orm.g, 0.02, 1.0 );
	surface.metallic = saturate( orm.b );
	// sun and sky
	let view_dir = normalize( frame.cam_pos - in.world );
	let P = vec3f( in.world.x * 0.001, in.world.y * 0.001 + ATMO_RG, in.world.z * 0.001 );
	let sun = frame.sun_illum * atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler );
	let colour = pbr_direct( surface, view_dir, frame.sun_dir, sun ) + pbr_ambient( surface, view_dir, irradiance[ 0 ].rgb * PI );
	return vec4f( colour, 1.0 );
}

// ---- flat texture view ----

struct FlatOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) uv : vec2f,
}

@vertex
fn vs_flat( @builtin( vertex_index ) vertex_index : u32 ) -> FlatOut {
	var out : FlatOut;
	out.position = fullscreen_position( vertex_index );
	out.uv = vec2f( out.position.x * 0.5 + 0.5, 0.5 - out.position.y * 0.5 );
	return out;
}

@fragment
fn fs_flat( in : FlatOut ) -> @location( 0 ) vec4f {
	// keep the texture square in the middle of the view
	let aspect = frame.resolution.x / frame.resolution.y;
	var uv = ( in.uv - 0.5 ) * vec2f( aspect, 1.0 ) / preview.flat_zoom + 0.5;
	if ( preview.show_tiling == 1u ) {
		uv = uv * 2.0;
	}
	let inside = all( uv >= vec2f( 0.0 ) ) && all( uv <= vec2f( select( 1.0, 2.0, preview.show_tiling == 1u ) ) );
	let texel = textureSample( flat_map, repeat_sampler, uv );
	if ( !inside ) {
		return vec4f( 0.06, 0.07, 0.09, 1.0 );
	}
	// these are written straight to the (non-sRGB) canvas
	switch preview.view_mode {
		case 1u: { return vec4f( vec3f( texel.r ), 1.0 ); }
		case 2u: { return vec4f( texel.rgb, 1.0 ); }
		case 3u: { return vec4f( linear_to_srgb( texel.rgb ), 1.0 ); }
		default: { return vec4f( texel.rgb, 1.0 ); }
	}
}
