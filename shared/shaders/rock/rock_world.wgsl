// ---------------------------------------------------------------------------
// Placed rocks in the island: one indirect draw per bucket (one rock mesh at one LOD).
// The vertex shader finds its instance through the bucket's visible list (filled by
// cs_cull in scatter/scatter.wgsl), then its vertex through index pulling (as in the
// Rock Editor preview), and moves it by the instance's position, rotation and scale.
//
// Shading matches the editor preview (main material triplanar in rock space, top material
// on upward faces), then: instance tint, wetness at the shore, darkening where the rock meets the ground,
// sun shadow (the darker of the terrain's heightfield shadow and the object shadow cascades), sky light with the baked AO,
// and aerial perspective, the same as the terrain (the sea is drawn over the scene afterwards).
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl
// #include lib/colour_vary.wgsl
// #include lib/pbr.wgsl
// #include lib/noise3d.wgsl
// #include lib/material_sampling.wgsl
// #include lib/wetness.wgsl
// #include sky/placeholder_water.wgsl
// #include lib/shadows.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl
// #include lib/sky_voxels.wgsl

struct RockDraw {
	main_layer : i32,      // material array layers
	top_layer : i32,       // -1 = no top material
	top_amount : f32,
	top_sharpness : f32,
	top_noise : f32,
	main_tile : f32,
	top_tile : f32,
	pad0 : f32,
}

struct Instance {
	position_scale : vec4f,
	rotation : vec4f,      // quaternion
	tint_radius : vec4f,
	info : vec4u,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 2 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var<uniform> rock : RockDraw;
@group( 0 ) @binding( 4 ) var<storage, read> vertices : array<vec4f>;   // two per vertex: position + ao, normal
@group( 0 ) @binding( 5 ) var<storage, read> indices : array<u32>;
@group( 0 ) @binding( 6 ) var<storage, read> instances : array<Instance>;
@group( 0 ) @binding( 7 ) var<storage, read> visible : array<u32>;      // this bucket's slice
@group( 0 ) @binding( 8 ) var albedo_array : texture_2d_array<f32>;
@group( 0 ) @binding( 9 ) var normal_array : texture_2d_array<f32>;
@group( 0 ) @binding( 10 ) var orm_array : texture_2d_array<f32>;
@group( 0 ) @binding( 11 ) var height_array : texture_2d_array<f32>;
@group( 0 ) @binding( 12 ) var material_sampler : sampler;
@group( 0 ) @binding( 13 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 14 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 15 ) var lut_sampler : sampler;
@group( 0 ) @binding( 16 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 17 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 18 ) var shadow_map : texture_depth_2d_array;
@group( 0 ) @binding( 19 ) var shadow_sampler : sampler_comparison;
@group( 0 ) @binding( 20 ) var cloud_shadow_map : texture_2d<f32>;   // island/clouds.js (lib/cloud_shadow.wgsl)
@group( 0 ) @binding( 21 ) var<uniform> caustics : CausticsParams;   // lib/caustics.wgsl
@group( 0 ) @binding( 22 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 23 ) var caustics_sampler : sampler;
@group( 0 ) @binding( 24 ) var<uniform> sky_voxels : SkyVoxels;         // lib/sky_voxels.wgsl
@group( 0 ) @binding( 25 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 26 ) var sky_ground_map : texture_2d<f32>;

struct RockOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) world : vec3f,
	@location( 1 ) normal : vec3f,
	@location( 2 ) ao : f32,
	@location( 3 ) local : vec3f,       // rock space, in metres (scaled)
	@location( 4 ) @interpolate( flat ) instance : u32,
}

// Rotates v by unit quaternion q.
fn quat_rotate( q : vec4f, v : vec3f ) -> vec3f {
	let t = 2.0 * cross( q.xyz, v );
	return v + q.w * t + cross( q.xyz, t );
}

@vertex
fn vs_world( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> RockOut {
	let instance_id = visible[ instance_index ];
	let instance = instances[ instance_id ];
	let index = indices[ vertex_index ];
	let position_ao = vertices[ index * 2u ];
	let normal = vertices[ index * 2u + 1u ].xyz;
	let scale = instance.position_scale.w;
	let local = position_ao.xyz * scale;
	let world = instance.position_scale.xyz + quat_rotate( instance.rotation, local );
	var out : RockOut;
	out.position = frame.view_proj * vec4f( world - frame.cam_pos, 1.0 );
	out.world = world;
	out.normal = quat_rotate( instance.rotation, normal );
	out.ao = position_ao.w;
	out.local = local;
	out.instance = instance_id;
	return out;
}

@fragment
fn fs_world( in : RockOut ) -> @location( 0 ) vec4f {
	let world = in.world;
	let to_point = world - frame.cam_pos;
	let distance = length( to_point );
	let rd = to_point / distance;
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, cam_km.y + ATMO_RG, cam_km.z );
	let P = vec3f( world.x * 0.001, world.y * 0.001 + ATMO_RG, world.z * 0.001 );
	let n = normalize( in.normal );
	// derivatives in rock space, taken here in uniform control flow
	let dpx = dpdx( in.local ) * frame.texture_scale;
	let dpy = dpdy( in.local ) * frame.texture_scale;
	let instance = instances[ in.instance ];

	// materials: main everywhere, top on upward faces (upward in the world, so tilted rocks
	// still collect moss on top), in rock space so the texture stays put on the rock
	let second = second_copy_amount( in.local, info.breakup );
	let main = sample_material_world( rock.main_layer, rock.main_tile, 1.0, second, in.local, n, dpx, dpy, 0.0 );
	var albedo = main.albedo;
	var normal = main.normal;
	var orm = main.orm;
	if ( rock.top_layer >= 0 && rock.top_amount > 0.0 ) {
		let top = sample_material_world( rock.top_layer, rock.top_tile, 1.0, second, in.local, n, dpx, dpy, 0.0 );
		let breakup = noise_perlin3( in.local * 1.5, 7u ) * rock.top_noise * 0.5;
		let level = n.y + breakup + ( top.height - main.height ) * 0.3;
		let start = 1.0 - rock.top_amount * 2.0;
		let w = saturate( ( level - start ) * rock.top_sharpness );
		albedo = mix( albedo, top.albedo, w );
		normal = mix( normal, top.normal, w );
		orm = mix( orm, top.orm, w );
	}
	albedo = vary_colour( albedo, instance.info.w ) * instance.tint_radius.rgb;

	// wet at the shore, on the same line as the ground
	let wet = wet_surface( albedo, normalize( normal + n * 1e-4 ), orm.g, n, world, info );
	albedo = wet.albedo;
	orm.g = wet.roughness;

	// where the rock meets the ground: darker (soil contact and occlusion)
	let ground = terrain_height( height_map, info, world.xz );
	let above = world.y - ground;
	let contact = smoothstep( 0.0, max( instance.tint_radius.w * 0.25, 0.06 ), above );

	var surface : Surface;
	surface.albedo = albedo;
	surface.normal = wet.normal;
	surface.roughness = clamp( orm.g, 0.03, 1.0 );
	surface.metallic = saturate( orm.b );
	surface.ao = orm.r * in.ao * mix( 0.45, 1.0, contact ) * sky_visibility( world, n );

	// lighting: sun (with the terrain's shadow) and sky
	let sun_t = atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler );
	var shadow = 1.0;
	if ( info.shadows > 0.5 && frame.sun_dir.y > 0.0 ) {
		shadow = terrain_shadow( height_map, info, world + n * ( 0.12 + distance * 0.002 ), frame.sun_dir );
		shadow = min( shadow, cascade_shadow( to_point, n, distance ) );
	}
	let clouds = cloud_shadow( world, frame.sun_dir );
	shadow *= clouds;
	let view_dir = -rd;
	// under the water: the waves' light net (caustics) on the direct sunlight
	var colour = pbr_direct( surface, view_dir, frame.sun_dir, frame.sun_illum * sun_t * shadow * caustics_light( world ) ) + pbr_ambient( surface, view_dir, irradiance[ 0 ].rgb * PI );
	// sunlight thrown back by the leaves and ground around
	colour += albedo * bounced_sun( world, n ) * frame.sun_illum * sun_t * clouds * orm.r * in.ao;

	// aerial perspective
	let sky = atmo_integrate( P0, rd, distance * 0.001, frame.sun_dir, frame.sun_illum, frame.haze, 12, transmittance_lut, multiscatter_lut, lut_sampler );
	colour = sky.radiance + sky.transmittance * colour;
	return vec4f( min( colour, vec3f( 6e4 ) ), 1.0 );
}
