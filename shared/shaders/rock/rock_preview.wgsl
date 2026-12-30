// ---------------------------------------------------------------------------
// Rock preview for the Rock Editor: draws a rock mesh built by rock/rock_mesh.wgsl.
//
// Index pulling: the draw is non-indexed (indirect, vertex count = index count) and the
// vertex shader reads indices[ vertex_index ] and then that vertex. Each triangle corner
// also gets a barycentric coordinate, so the wireframe can be drawn in the fragment shader.
//
// Shading: the main material (material array layer 0) triplanar everywhere, the optional
// top material (layer 1) on upward faces, chosen by the normal, a little 3D noise and the two
// materials' height maps; then PBR sun and sky with the mesh's baked ambient occlusion.
// View modes: 0 shaded, 1 normals, 2 ambient occlusion, 3 plain grey (shape only).
// ---------------------------------------------------------------------------

// #include lib/pbr.wgsl
// #include lib/noise3d.wgsl
// #include lib/material_sampling.wgsl

struct RockPreview {
	offset : vec3f,          // where the rock's origin sits in the world
	view_mode : u32,
	wireframe : u32,
	has_top : u32,
	top_amount : f32,        // 0 = no top material, 1 = all upward faces
	top_sharpness : f32,
	top_noise : f32,
	main_tile : f32,         // metres per tile of each material
	top_tile : f32,
	pad0 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> preview : RockPreview;
@group( 0 ) @binding( 2 ) var<storage, read> vertices : array<vec4f>;   // two per vertex: position + ao, normal
@group( 0 ) @binding( 3 ) var<storage, read> indices : array<u32>;
@group( 0 ) @binding( 4 ) var albedo_array : texture_2d_array<f32>;
@group( 0 ) @binding( 5 ) var normal_array : texture_2d_array<f32>;
@group( 0 ) @binding( 6 ) var orm_array : texture_2d_array<f32>;
@group( 0 ) @binding( 7 ) var height_array : texture_2d_array<f32>;
@group( 0 ) @binding( 8 ) var material_sampler : sampler;
@group( 0 ) @binding( 9 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 10 ) var lut_sampler : sampler;
@group( 0 ) @binding( 11 ) var<storage, read> irradiance : array<vec4f, 2>;

struct RockOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) world : vec3f,
	@location( 1 ) normal : vec3f,
	@location( 2 ) ao : f32,
	@location( 3 ) local : vec3f,
	@location( 4 ) bary : vec3f,
}

@vertex
fn vs_rock( @builtin( vertex_index ) vertex_index : u32 ) -> RockOut {
	let index = indices[ vertex_index ];
	let position_ao = vertices[ index * 2u ];
	let normal = vertices[ index * 2u + 1u ].xyz;
	let corner = vertex_index % 3u;
	let world = preview.offset + position_ao.xyz;
	var out : RockOut;
	out.position = frame.view_proj * vec4f( world - frame.cam_pos, 1.0 );
	out.world = world;
	out.normal = normal;
	out.ao = position_ao.w;
	out.local = position_ao.xyz;
	out.bary = vec3f( f32( corner == 0u ), f32( corner == 1u ), f32( corner == 2u ) );
	return out;
}

@fragment
fn fs_rock( in : RockOut ) -> @location( 0 ) vec4f {
	let n = normalize( in.normal );
	let dpx = dpdx( in.world );
	let dpy = dpdy( in.world );
	var surface : Surface;
	surface.normal = n;
	surface.albedo = vec3f( 0.45 );
	surface.roughness = 0.8;
	surface.metallic = 0.0;
	surface.ao = 1.0;
	if ( preview.view_mode == 0u ) {
		// main material, fully triplanar (rock space, so the texture stays on the rock)
		let main = sample_material_world( 0, preview.main_tile, 1.0, 1.0, in.local, n, dpx, dpy, 0.0 );
		var albedo = main.albedo;
		var normal = main.normal;
		var orm = main.orm;
		if ( preview.has_top == 1u && preview.top_amount > 0.0 ) {
			let top = sample_material_world( 1, preview.top_tile, 1.0, 1.0, in.local, n, dpx, dpy, 0.0 );
			// upward faces get the top material; noise and the height maps break up the edge
			let breakup = noise_perlin3( in.local * 1.5, 7u ) * preview.top_noise * 0.5;
			let level = n.y + breakup + ( top.height - main.height ) * 0.3;
			let start = 1.0 - preview.top_amount * 2.0;
			let w = saturate( ( level - start ) * preview.top_sharpness );
			albedo = mix( albedo, top.albedo, w );
			normal = mix( normal, top.normal, w );
			orm = mix( orm, top.orm, w );
		}
		surface.normal = normalize( normal + n * 1e-4 );
		surface.albedo = albedo;
		surface.ao = orm.r;
		surface.roughness = clamp( orm.g, 0.02, 1.0 );
		surface.metallic = saturate( orm.b );
	}
	var colour = vec3f( 0.0 );
	if ( preview.view_mode == 1u ) {
		colour = n * 0.5 + 0.5;
	} else if ( preview.view_mode == 2u ) {
		colour = vec3f( in.ao );
	} else {
		// sun and sky, with the mesh's baked ambient occlusion on the sky light
		surface.ao *= in.ao;
		let view_dir = normalize( frame.cam_pos - in.world );
		let P = vec3f( in.world.x * 0.001, in.world.y * 0.001 + ATMO_RG, in.world.z * 0.001 );
		let sun = frame.sun_illum * atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler );
		colour = pbr_direct( surface, view_dir, frame.sun_dir, sun ) + pbr_ambient( surface, view_dir, irradiance[ 0 ].rgb * PI );
	}
	// wireframe: darken near triangle edges (about one pixel wide)
	if ( preview.wireframe == 1u ) {
		let width = fwidth( in.bary );
		let edge = smoothstep( vec3f( 0.0 ), width * 1.2, in.bary );
		let line = 1.0 - min( edge.x, min( edge.y, edge.z ) );
		colour = mix( colour, vec3f( 0.02, 0.05, 0.08 ), line * 0.85 );
	}
	return vec4f( colour, 1.0 );
}
