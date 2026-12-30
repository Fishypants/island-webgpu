// ---------------------------------------------------------------------------
// Tree impostors: far away a tree is one flat card facing the viewer, showing pictures of itself
// taken from IMPOSTOR_GRID x IMPOSTOR_GRID directions (shared/generators/plant_impostor.js).
// Every pixel mixes the three pictures nearest to the view direction. The pictures hold depth, so
// each is looked up where the view ray really meets the tree (parallax), and the card writes that
// depth, so trees cut into each other and into the ground as solid things.
//
// The pictures hold colour, normals and ambient light, not lighting: that is done here every
// frame by the same function as on the mesh (plant/plant_lighting.wgsl), so the sun can move.
//	colour : albedo, coverage
//	normal : the crown's rounded normal, ao
//	detail : the leaves' own normal x how much light comes through, depth (1 = toward the viewer)
// All are multiplied by the coverage, so they mix correctly at the leaves' edges.
//
// vs_shadow / fs_shadow draw the same card facing the sun, into the shadow cascades.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/colour_vary.wgsl
// #include lib/pbr.wgsl
// #include sky/atmosphere.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl
// #include lib/shadows.wgsl
// #include lib/noise3d.wgsl
// #include plant/plant_albedo.wgsl
// #include plant/plant_types.wgsl
// #include plant/plant_wind.wgsl
// #include lib/sky_voxels.wgsl
// #include plant/plant_lighting.wgsl
// #include plant/impostor_grid.wgsl

const SEA_LEVEL : f32 = 0.0;
const COVERAGE_CUTOFF : f32 = 0.4;   // the tree is where the mixed coverage is above this
const SHEEN_SHARE : f32 = 0.5;       // of the leaves' waxy shine: one pixel holds many leaves, stems and gaps
const SHADOW_SETBACK : f32 = 0.06;   // how much deeper shadows start, as a share of the tree's radius

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> plant : PlantDraw;
@group( 0 ) @binding( 2 ) var<uniform> motion : PlantMotion;
@group( 0 ) @binding( 3 ) var<uniform> impostor : ImpostorInfo;
@group( 0 ) @binding( 5 ) var<storage, read> instances : array<Instance>;
@group( 0 ) @binding( 6 ) var<storage, read> visible : array<u32>;      // this bucket's slice
@group( 0 ) @binding( 7 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 8 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var lut_sampler : sampler;
@group( 0 ) @binding( 10 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 11 ) var<uniform> caustics : CausticsParams;
@group( 0 ) @binding( 12 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 13 ) var caustics_sampler : sampler;
@group( 0 ) @binding( 14 ) var picture_colour : texture_2d<f32>;
@group( 0 ) @binding( 15 ) var picture_normal : texture_2d<f32>;
@group( 0 ) @binding( 16 ) var picture_detail : texture_2d<f32>;
@group( 0 ) @binding( 17 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 18 ) var shadow_map : texture_depth_2d_array;
@group( 0 ) @binding( 19 ) var shadow_sampler : sampler_comparison;
@group( 0 ) @binding( 20 ) var<uniform> cascade : vec4u;               // vs_shadow: x = which cascade
@group( 0 ) @binding( 21 ) var picture_sampler : sampler;
@group( 0 ) @binding( 24 ) var<uniform> sky_voxels : SkyVoxels;         // lib/sky_voxels.wgsl
@group( 0 ) @binding( 25 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 26 ) var sky_ground_map : texture_2d<f32>;

struct ImpostorOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) point : vec3f,                              // on the card, from the ball's centre, before scale and rotation
	@location( 1 ) ray : vec3f,                                // from the viewer through that point (same space)
	@location( 2 ) push : vec2f,                               // the wind's push there (world x, z)
	@location( 3 ) @interpolate( flat ) cells : vec4f,         // the first two pictures' cells
	@location( 4 ) @interpolate( flat ) last_cell : vec2f,
	@location( 5 ) @interpolate( flat ) weights : vec3f,
	@location( 6 ) @interpolate( flat ) instance_id : u32,
	@location( 7 ) @interpolate( flat ) fade : f32,
}

struct ImpostorSample {
	coverage : f32,
	albedo : vec3f,
	ao : f32,
	normal : vec3f,        // rotated to the world, its length = how much the normals in it agree
	face : vec3f,          // rotated to the world, its length = how much light comes through
	world : vec3f,
	place : vec3f,         // the same point in the ball around the tree (its own space, -1 .. 1)
}

// One corner of a tree's card. eye: the viewer from the ball's centre in the tree's own space; for
// the sun (far away) only its direction counts.
fn impostor_corner( vertex_index : u32, entry : u32, viewer : vec3f, viewer_is_sun : bool ) -> ImpostorOut {
	let instance_id = visible_instance( entry );
	let instance = instances[ instance_id ];
	let scale = instance.position_scale.w;
	let base = instance.position_scale.xyz;
	let back = vec4f( -instance.rotation.xyz, instance.rotation.w );
	let centre = impostor.sphere.xyz;
	let radius = impostor.sphere.w;
	var eye = quat_rotate( back, viewer );
	if ( !viewer_is_sun ) {
		eye = quat_rotate( back, viewer - base ) / scale - centre;
	}
	let distance = max( length( eye ), 1e-3 );
	let facing = eye / distance;
	let right = impostor_right( facing );
	let up = cross( facing, right );
	// close by, the ball looks larger than its radius
	var reach = radius;
	if ( !viewer_is_sun ) {
		let share = min( radius / distance, 0.85 );
		reach = radius / sqrt( 1.0 - share * share );
	}
	var corners = array<vec2f, 6>( vec2f( -1.0, -1.0 ), vec2f( 1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, 1.0 ) );
	let corner = corners[ vertex_index ] * reach;

	var out : ImpostorOut;
	out.point = right * corner.x + up * corner.y;
	out.ray = select( out.point - eye, -facing, viewer_is_sun );
	out.instance_id = instance_id;
	out.fade = visible_fade( entry );
	// the trunk's sway, as on the mesh; the limbs' would not show at this distance
	let gust = wind_gust( base.xz, motion.wind.xyz, frame.time );
	let phase = fract( f32( instance_id ) * 0.61803 ) * 6.2832;
	let height = max( centre.y + out.point.y, 0.0 ) * scale;
	out.push = tree_trunk_push( height, plant.crown.w * scale, gust, motion.wind.xyz, plant.sway.x, phase, frame.time );
	// the three pictures around this direction, and how much each counts
	let grid = clamp( impostor_cell( facing ), vec2f( 0.0 ), vec2f( f32( IMPOSTOR_GRID - 1u ) ) );
	let first = min( floor( grid ), vec2f( f32( IMPOSTOR_GRID - 2u ) ) );
	let f = grid - first;
	let lower = f.x > f.y;
	out.cells = vec4f( first, first + select( vec2f( 0.0, 1.0 ), vec2f( 1.0, 0.0 ), lower ) );
	out.last_cell = first + 1.0;
	out.weights = select( vec3f( 1.0 - f.y, f.y - f.x, f.x ), vec3f( 1.0 - f.x, f.x - f.y, f.y ), lower );
	return out;
}

// World position (camera-relative) of a point given from the ball's centre in the tree's space.
fn impostor_world( point : vec3f, instance_id : u32, push : vec2f ) -> vec3f {
	let instance = instances[ instance_id ];
	return instance.position_scale.xyz + quat_rotate( instance.rotation, ( impostor.sphere.xyz + point ) * instance.position_scale.w ) + vec3f( push.x, 0.0, push.y );
}

// Where a point in a picture's plane (-1 .. 1) is in the atlas.
fn atlas_uv( cell : vec2f, plane : vec2f ) -> vec2f {
	let in_cell = clamp( plane * vec2f( 0.5, -0.5 ) + 0.5, vec2f( 0.0 ), vec2f( 1.0 ) );
	return ( cell + in_cell ) / f32( IMPOSTOR_GRID );
}

fn impostor_sample( in : ImpostorOut ) -> ImpostorSample {
	let radius = impostor.sphere.w;
	let ray = normalize( in.ray );
	var cells = array<vec2f, 3>( in.cells.xy, in.cells.zw, in.last_cell );
	var colour = vec4f( 0.0 );
	var normal = vec4f( 0.0 );
	var detail = vec4f( 0.0 );
	var along_ray = 0.0;
	for ( var k = 0; k < 3; k++ ) {
		let direction = impostor_direction( cells[ k ] );
		let right = impostor_right( direction );
		let up = cross( direction, right );
		let slant = min( dot( ray, direction ), -0.2 );
		// where the ray crosses the picture's plane through the middle of the tree
		let middle = -dot( in.point, direction ) / slant;
		let flat_point = ( in.point + ray * middle ) / radius;
		let flat_plane = vec2f( dot( flat_point, right ), dot( flat_point, up ) );
		let dx = dpdx( flat_plane ) * vec2f( 0.5, -0.5 ) / f32( IMPOSTOR_GRID ) * frame.texture_scale;
		let dy = dpdy( flat_plane ) * vec2f( 0.5, -0.5 ) / f32( IMPOSTOR_GRID ) * frame.texture_scale;
		let flat_uv = atlas_uv( cells[ k ], flat_plane );
		// the tree's surface there is in front of or behind the plane: move along the ray to it
		let found = textureSampleGrad( picture_colour, picture_sampler, flat_uv, dx, dy ).a;
		let stored = textureSampleGrad( picture_detail, picture_sampler, flat_uv, dx, dy ).a;
		let depth = select( 0.0, stored / max( found, 0.01 ) * 2.0 - 1.0, found > 0.05 ) * radius;
		let t = middle + depth / slant;
		let hit = ( in.point + ray * t ) / radius;
		let plane = vec2f( dot( hit, right ), dot( hit, up ) );
		let uv = atlas_uv( cells[ k ], plane );
		let inside = select( 0.0, in.weights[ k ], max( abs( plane.x ), abs( plane.y ) ) < 1.0 );
		let c = textureSampleGrad( picture_colour, picture_sampler, uv, dx, dy ) * inside;
		colour += c;
		normal += textureSampleGrad( picture_normal, picture_sampler, uv, dx, dy ) * inside;
		detail += textureSampleGrad( picture_detail, picture_sampler, uv, dx, dy ) * inside;
		along_ray += t * c.a;
	}
	let share = 1.0 / max( colour.a, 1e-4 );
	let rotation = instances[ in.instance_id ].rotation;
	var out : ImpostorSample;
	out.coverage = colour.a;
	out.albedo = colour.rgb * share;
	out.ao = normal.a * share;
	out.normal = quat_rotate( rotation, normal.rgb * share * 2.0 - 1.0 ) + vec3f( 0.0, 1e-4, 0.0 );
	out.face = quat_rotate( rotation, detail.rgb * share * 2.0 - 1.0 );
	out.place = ( in.point + ray * along_ray * share ) / radius;
	out.world = impostor_world( in.point + ray * along_ray * share, in.instance_id, in.push );
	return out;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> ImpostorOut {
	var out = impostor_corner( vertex_index, visible[ instance_index ], frame.cam_pos, false );
	out.position = frame.view_proj * vec4f( impostor_world( out.point, out.instance_id, out.push ) - frame.cam_pos, 1.0 );
	return out;
}

struct FragmentOut {
	@location( 0 ) colour : vec4f,
	@builtin( frag_depth ) depth : f32,
}

@fragment
fn fs_main( in : ImpostorOut ) -> FragmentOut {
	let tree = impostor_sample( in );
	if ( tree.coverage < COVERAGE_CUTOFF || faded_out( in.fade, in.position.xy ) ) {
		discard;
	}
	let m = u32( impostor.card.x ) * PLANT_MATERIAL_STRIDE;
	let variation = plant.materials[ m + 2u ];
	// leaves pointing different ways shorten the average, so only (nearly) nothing means wood
	let leaves = smoothstep( 0.04, 0.2, length( tree.face ) );
	let through = plant.materials[ m + 1u ].w * leaves;
	let agreement = min( length( tree.normal ), 1.0 );
	let plant_random = fract( f32( in.instance_id ) * 0.61803 );
	var surface : Surface;
	surface.albedo = mix( tree.albedo, vary_colour( tree.albedo, instances[ in.instance_id ].info.w ), leaves ) * instances[ in.instance_id ].tint_radius.rgb;
	if ( plant_random < variation.w && leaves > 0.5 ) {
		surface.albedo *= variation.rgb;
	}
	surface.roughness = clamp( plant.materials[ m ].w, 0.05, 1.0 );
	surface.metallic = 0.0;
	surface.normal = normalize( tree.normal );
	surface.ao = tree.ao;
	// wood lets no light through, so it has no leaf normal: it uses the rounded one
	var face = tree.normal;
	if ( leaves > 0.5 ) {
		face = tree.face / max( through, 0.05 );
		face /= max( length( face ), 1.0 );
	}
	// The leaves between this point and the sun. A mesh up close shades itself through the shadow map, but far
	// away that is too coarse for it, and far bushes cast no shadow at all: without this they glow, as the
	// full sun would shine through every leaf. The farther to the edge of the ball, the less light
	let rotation = instances[ in.instance_id ].rotation;
	let to_sun = quat_rotate( vec4f( -rotation.xyz, rotation.w ), frame.sun_dir );
	let toward = dot( tree.place, to_sun );
	let leaves_between = max( sqrt( max( toward * toward + 1.0 - dot( tree.place, tree.place ), 0.0 ) ) - toward, 0.0 );
	let own_light = exp( -impostor.card.y * leaves_between );
	let above = instances[ in.instance_id ].position_scale.y > SEA_LEVEL - 0.2 || motion.mode.x > 0.5;
	let clip = frame.view_proj * vec4f( tree.world - frame.cam_pos, 1.0 );
	var out : FragmentOut;
	out.colour = vec4f( plant_light( surface, face, through, vary_saturation( plant.materials[ m + 3u ].rgb, instances[ in.instance_id ].info.w ), 0.0, true, plant.leaves.y * leaves * SHEEN_SHARE, agreement, above, own_light, tree.world ), 1.0 );
	out.depth = clamp( clip.z / clip.w, 0.0, 1.0 );
	return out;
}

@vertex
fn vs_shadow( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> ImpostorOut {
	var out = impostor_corner( vertex_index, visible[ instance_index ], -shadow_info.axis_d.xyz, true );
	out.position = shadow_info.view_proj[ cascade.x ] * vec4f( impostor_world( out.point, out.instance_id, out.push ) - frame.cam_pos, 1.0 );
	out.position.z = clamp( out.position.z, 0.0, 1.0 );
	return out;
}

@fragment
fn fs_shadow( in : ImpostorOut ) -> @builtin( frag_depth ) f32 {
	let tree = impostor_sample( in );
	if ( tree.coverage < COVERAGE_CUTOFF ) {
		discard;
	}
	// a little deeper than it is: the pictures seen from the sun and from the viewer never agree
	// exactly, and the outer leaves would shadow themselves
	let deeper = shadow_info.axis_d.xyz * SHADOW_SETBACK * impostor.sphere.w * instances[ in.instance_id ].position_scale.w;
	let clip = shadow_info.view_proj[ cascade.x ] * vec4f( tree.world + deeper - frame.cam_pos, 1.0 );
	return clamp( clip.z, 0.0, 1.0 );
}
