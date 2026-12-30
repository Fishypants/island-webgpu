// ---------------------------------------------------------------------------
// Material sampling shared by the terrain and the rocks: planar sampling of a material
// array layer with the repeat broken up, and triplanar world-space sampling.
//
// The including shader must declare these bindings (any group / binding numbers):
//	albedo_array, normal_array, orm_array, height_array : texture_2d_array<f32>
//	material_sampler : sampler
// They come from a material array (shared/generators/material_array.js).
//
// Requires: lib/common.wgsl, lib/noise3d.wgsl
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/noise3d.wgsl

// ---- breaking up the repeat ----
// Every material is laid twice, the second time moved by part of a tile, and one large noise mask
// shows either the one or the other. Neither copy is turned, so ripples keep their direction.

const SECOND_COPY : vec2f = vec2f( 0.5, 0.37 );   // where the second copy is, in tiles

// How much of the second copy shows at a point, 0 .. 1. breakup: x = size of the patches (metres),
// y = width of the blend between them (0 = hard edge).
fn second_copy_amount( p : vec3f, breakup : vec4f ) -> f32 {
	let noise = noise_perlin3( p / max( breakup.x, 0.1 ), 471u );
	let width = max( breakup.y, 0.01 );
	return smoothstep( -width, width, noise );
}

struct MaterialSample {
	albedo : vec3f,
	normal : vec3f,   // tangent space (x along u, y along -v, z out of the surface)
	orm : vec3f,
	height : f32,
}

// One material on one planar projection. second = how much of the second copy (second_copy_amount):
// away from the blend only one copy is read.
// dx, dy = screen-space derivatives of uv (explicit, so this can run in any control flow).
fn sample_planar( layer : i32, uv : vec2f, dx : vec2f, dy : vec2f, far_mix : f32, second : f32 ) -> MaterialSample {
	var s : MaterialSample;
	s.albedo = vec3f( 0.0 );
	s.normal = vec3f( 0.0 );
	s.orm = vec3f( 0.0 );
	s.height = 0.0;
	for ( var k = 0; k < 2; k++ ) {
		let w = select( 1.0 - second, second, k == 1 );
		if ( w <= 0.0 ) {
			continue;
		}
		let uv_k = uv + SECOND_COPY * f32( k );
		s.albedo += textureSampleGrad( albedo_array, material_sampler, uv_k, layer, dx, dy ).rgb * w;
		s.orm += textureSampleGrad( orm_array, material_sampler, uv_k, layer, dx, dy ).rgb * w;
		s.height += textureSampleGrad( height_array, material_sampler, uv_k, layer, dx, dy ).r * w;
		s.normal += ( textureSampleGrad( normal_array, material_sampler, uv_k, layer, dx, dy ).xyz * 2.0 - 1.0 ) * w;
	}
	// far away, also blend in a copy at 1/5 scale so large-scale repeats do not show
	if ( far_mix > 0.0 ) {
		let far = textureSampleGrad( albedo_array, material_sampler, uv * 0.2 + 0.37, layer, dx * 0.2, dy * 0.2 ).rgb;
		s.albedo = mix( s.albedo, far, far_mix );
	}
	return s;
}

// World-space normal from a tangent-space one, for a projection whose u / v axes point along
// t_dir / v_dir in the world. The surface normal n keeps the result on the right side.
fn to_world( tangent_normal : vec3f, n : vec3f, t_dir : vec3f, v_dir : vec3f ) -> vec3f {
	let t = normalize( t_dir - n * dot( t_dir, n ) );
	let b = normalize( -v_dir + n * dot( v_dir, n ) );
	return t * tangent_normal.x + b * tangent_normal.y + n * tangent_normal.z;
}

struct WorldSample {
	albedo : vec3f,
	normal : vec3f,   // world space, not normalised
	orm : vec3f,
	height : f32,
}

// One material at a world position. tile_size = metres per tile. steep = how much triplanar
// to use: 0 = planar from above only (flat ground), 1 = full triplanar (cliffs, rocks).
// second = how much of the second copy shows (second_copy_amount).
fn sample_material_world( layer : i32, tile_size : f32, steep : f32, second : f32, world : vec3f, n : vec3f, dpx : vec3f, dpy : vec3f, far_mix : f32 ) -> WorldSample {
	let scale = 1.0 / max( tile_size, 0.05 );
	var axis = pow( abs( n ), vec3f( 4.0 ) );
	axis /= max( axis.x + axis.y + axis.z, 1e-5 );
	let w_top = mix( 1.0, axis.y, steep );
	let w_x = axis.x * steep;
	let w_z = axis.z * steep;
	var out : WorldSample;
	out.albedo = vec3f( 0.0 );
	out.normal = vec3f( 0.0 );
	out.orm = vec3f( 0.0 );
	out.height = 0.0;
	if ( w_top > 0.02 ) {
		let s = sample_planar( layer, world.xz * scale, dpx.xz * scale, dpy.xz * scale, far_mix, second );
		out.albedo += s.albedo * w_top;
		out.orm += s.orm * w_top;
		out.height += s.height * w_top;
		out.normal += to_world( s.normal, n, vec3f( 1.0, 0.0, 0.0 ), vec3f( 0.0, 0.0, 1.0 ) ) * w_top;
	}
	if ( w_x > 0.02 ) {
		let s = sample_planar( layer, world.zy * scale, dpx.zy * scale, dpy.zy * scale, far_mix, second );
		out.albedo += s.albedo * w_x;
		out.orm += s.orm * w_x;
		out.height += s.height * w_x;
		out.normal += to_world( s.normal, n, vec3f( 0.0, 0.0, 1.0 ), vec3f( 0.0, 1.0, 0.0 ) ) * w_x;
	}
	if ( w_z > 0.02 ) {
		let s = sample_planar( layer, world.xy * scale, dpx.xy * scale, dpy.xy * scale, far_mix, second );
		out.albedo += s.albedo * w_z;
		out.orm += s.orm * w_z;
		out.height += s.height * w_z;
		out.normal += to_world( s.normal, n, vec3f( 1.0, 0.0, 0.0 ), vec3f( 0.0, 1.0, 0.0 ) ) * w_z;
	}
	let total = max( w_top + w_x + w_z, 1e-5 );
	out.albedo /= total;
	out.orm /= total;
	out.height /= total;
	return out;
}
