// ---------------------------------------------------------------------------
// Plants (DESIGN.md 4.10): drawn by the island's scatter (island/scatter.js, one indirect draw per
// bucket: one plant mesh at one LOD) and by the Plant Editor's preview (one instance). The vertex
// shader finds its instance through the bucket's visible list, its vertex by index pulling, then
// places it by the instance's position, rotation and scale and moves it by the sway below.
//
// Sway: the plant bends as a chain. The sideways push at a point grows with its path length from
// the root (to the power 1.25), and the point drops a little as it bends, so stalks keep their
// length. Under the water (the plant's base below sea level) the push is a surge on the swell's
// period plus a lean along the current, as a wave travelling up the stalk, with a faster second
// harmonic and a phase that drifts across the bed. Above the water it is wind with slow gusts.
// Blades also sway on their own: each bends from where it attaches with the surge (or wind), a
// little behind the stalk, so they stream and trail. And they flutter: a wave running along
// them, across their face.
// Trees (plants with cards) have their own wind instead: trunk, limbs and branches swing from their
// joints (plant/plant_wind.wgsl), and only the cards use the blade sway and flutter.
//
// Shading, from the level's plant material (shared/generators/plant_material.js): base to tip
// colour along each part, a variation colour on a share of the plants, darker blade edges and
// veins, ribs bulging between them, seen from both sides, and light through blades from behind. Deeper levels and the base of
// each part are darker (as the inside of a coral bush), an open top's throat is dark, and a
// material can glow faintly (fluorescent reef colours) or have bark. Lit like the fish (sun
// through the caustics and cloud shadow, and the sky); the underwater pass darkens and fogs it.
//
// Cards (trees) show a spray picture (shared/generators/plant_spray.js), cut out by its alpha.
// Their normal is a mix of the leaves' own (from the picture) and the blob field's (baked per
// vertex), so the crown shades as rounded masses of leaves. The base and tip colours tint the
// leaves deep inside and on the outside of the crown. Above the water plants also take the object
// shadows (lib/shadows.wgsl), and vs_shadow / fs_shadow draw them into the shadow cascades.
//
// vs_bake / fs_bake take the pictures of a tree for its impostor (plant/impostor.wgsl).
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/colour_vary.wgsl
// #include lib/pbr.wgsl
// #include sky/atmosphere.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl
// #include lib/shadows.wgsl
// #include lib/noise3d.wgsl
// #include lib/material_sampling.wgsl
// #include plant/plant_albedo.wgsl
// #include plant/plant_types.wgsl
// #include plant/plant_wind.wgsl
// #include lib/sky_voxels.wgsl
// #include plant/plant_lighting.wgsl
// #include plant/impostor_grid.wgsl

const SEA_LEVEL : f32 = 0.0;

const ALPHA_CUTOFF : f32 = 0.45;   // a card's leaves are where its picture's alpha is above this

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> plant : PlantDraw;
@group( 0 ) @binding( 2 ) var<uniform> motion : PlantMotion;
@group( 0 ) @binding( 3 ) var<storage, read> vertices : array<vec4f>;   // 5 per vertex, see shared/generators/plant.js
@group( 0 ) @binding( 4 ) var<storage, read> indices : array<u32>;
@group( 0 ) @binding( 5 ) var<storage, read> instances : array<Instance>;
@group( 0 ) @binding( 6 ) var<storage, read> visible : array<u32>;      // this bucket's slice
@group( 0 ) @binding( 7 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 8 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var lut_sampler : sampler;
@group( 0 ) @binding( 10 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 11 ) var<uniform> caustics : CausticsParams;   // lib/caustics.wgsl
@group( 0 ) @binding( 12 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 13 ) var caustics_sampler : sampler;
@group( 0 ) @binding( 14 ) var spray_colour : texture_2d_array<f32>;   // the cards' pictures
@group( 0 ) @binding( 15 ) var spray_detail : texture_2d_array<f32>;
@group( 0 ) @binding( 16 ) var spray_sampler : sampler;
@group( 0 ) @binding( 17 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 18 ) var shadow_map : texture_depth_2d_array;
@group( 0 ) @binding( 19 ) var shadow_sampler : sampler_comparison;
@group( 0 ) @binding( 20 ) var<uniform> cascade : vec4u;               // vs_shadow: x = which cascade
@group( 0 ) @binding( 21 ) var<storage, read> pivots : array<Pivot>;    // where a tree's limbs and branches swing from
@group( 0 ) @binding( 22 ) var<uniform> impostor : ImpostorInfo;        // vs_bake only
@group( 0 ) @binding( 24 ) var<uniform> sky_voxels : SkyVoxels;         // lib/sky_voxels.wgsl
@group( 0 ) @binding( 25 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 26 ) var sky_ground_map : texture_2d<f32>;
@group( 0 ) @binding( 27 ) var albedo_array : texture_2d_array<f32>;    // Material Editor materials on corals and sponges
@group( 0 ) @binding( 28 ) var normal_array : texture_2d_array<f32>;    // (lib/material_sampling.wgsl)
@group( 0 ) @binding( 29 ) var orm_array : texture_2d_array<f32>;
@group( 0 ) @binding( 30 ) var height_array : texture_2d_array<f32>;
@group( 0 ) @binding( 31 ) var material_sampler : sampler;

struct PlantOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) world : vec3f,
	@location( 1 ) normal : vec3f,
	@location( 2 ) along : f32,                          // 0 .. 1 along its own part
	@location( 3 ) across : f32,                         // -1 .. 1 across a blade, 0 on tubes
	@location( 4 ) @interpolate( flat ) material : u32,   // material number + 4 x level + 32 x ( picture + 1 ) on cards
	@location( 5 ) @interpolate( flat ) random : f32,    // per part, packed (see leaf_facts)
	@location( 6 ) @interpolate( flat ) plant_random : f32,
	@location( 7 ) @interpolate( flat ) tint : vec3f,
	@location( 8 ) @interpolate( flat ) blade : f32,     // 1 on blades and cards, 0 on tubes
	@location( 9 ) face : vec3f,                         // cards: the way the card faces
	@location( 10 ) right : vec3f,                       // cards: the picture's right-hand direction, tubes: the way they run, blades of bushes and trees: the blob normal
	@location( 11 ) open : f32,                          // cards: 1 outside the crown .. 0 deep inside
	@location( 12 ) grown : vec4f,                       // the point on the plant before it moves (for the bark), path length from the root
	@location( 13 ) @interpolate( flat ) above : f32,    // 1 above the water, 0 under it
	@location( 14 ) @interpolate( flat ) fade : f32,     // how far along the switch to another LOD, see faded_out
	@location( 15 ) @interpolate( flat ) colour_change : u32,   // the instance's hue and saturation, see lib/colour_vary.wgsl
}

// A plant vertex, placed and swayed. position is left for the entry points (camera or cascade).
fn plant_vertex( vertex_index : u32, instance_index : u32 ) -> PlantOut {
	let entry = visible[ instance_index ];
	let instance_id = visible_instance( entry );
	let instance = instances[ instance_id ];
	let index = indices[ vertex_index ];
	let v0 = vertices[ index * 5u ];          // position, material code + 256 x pivot
	let v1 = vertices[ index * 5u + 1u ];     // normal, along
	let v2 = vertices[ index * 5u + 2u ];     // path length, length along part, across, random (packed, see leaf_facts)
	let v3 = vertices[ index * 5u + 3u ];     // flutter direction, level flutter
	let v4 = vertices[ index * 5u + 4u ];     // cards: picture's right, how open
	let scale = instance.position_scale.w;
	let base = instance.position_scale.xyz;
	var world = base + quat_rotate( instance.rotation, v0.xyz * scale );
	let path = v2.x * scale;
	let local = v2.y * scale;
	let plant_random = fract( f32( instance_id ) * 0.61803 );
	let part_random = fract( v2.w );
	let time = frame.time;

	// under or above the water: by the base's height, unless the preview forces one
	var under = base.y < SEA_LEVEL - 0.2;
	if ( motion.mode.x > -0.5 ) {
		under = motion.mode.x < 0.5;
	}
	let sway_amount = plant.sway.x;
	let flutter_amount = plant.sway.y;
	let flutter_rate = max( plant.sway.w, 0.0 );
	let blade_sway = plant.blades.x;
	let blade_lag = plant.blades.y;
	// where this vertex's part attaches along the chain (blades bend from there)
	let anchor = max( path - local, 0.0 );
	let main_dir = select( motion.wind.xy, motion.current.xy, under );
	let cross_dir = vec2f( -main_dir.y, main_dir.x );
	// the phase drifts across the ground (waves roll through a bed of plants), plus a bit per plant
	var phase = dot( base.xz, vec2f( 0.11, 0.07 ) ) + plant_random * 1.3;
	let chain = pow( max( path, 0.0 ), 1.25 );
	var push = vec2f( 0.0 );
	var blade_push = vec2f( 0.0 );
	var flutter_strength = 0.0;
	var flutter_speed = 0.0;
	if ( under ) {
		// surge on the swell's period, travelling up the stalk, with a faster second harmonic;
		// a steady lean along the current; a little sway across it; more in shallow water
		let w = 6.2832 / max( motion.wind.w, 1.0 );
		let surge = sin( w * time - path * 0.35 + phase ) + 0.35 * sin( 2.3 * w * time - path * 0.8 + phase * 1.7 );
		let across = sin( 0.7 * w * time - path * 0.25 + phase * 2.1 );
		let depth = max( SEA_LEVEL - base.y, 0.0 );
		let shallow = 1.6 - saturate( depth / 25.0 );
		let strength = 0.03 * sway_amount * shallow;
		push = main_dir * ( motion.current.z * 0.6 + surge * motion.current.w ) * strength * chain + cross_dir * across * motion.current.w * 0.3 * strength * chain;
		// blade sway: the same surge where the blade attaches, blade_lag seconds later, plus the
		// current's lean; grows along the blade
		let late = time - blade_lag;
		let blade_surge = sin( w * late - anchor * 0.35 + phase ) + 0.35 * sin( 2.3 * w * late - anchor * 0.8 + phase * 1.7 );
		blade_push = main_dir * ( motion.current.z * 0.6 + blade_surge * motion.current.w ) * blade_sway * 0.25 * shallow * pow( local, 1.3 );
		flutter_strength = ( motion.current.z + motion.current.w ) * 0.5;
		flutter_speed = 2.2;
	} else {
		// wind: a lean that comes and goes in slow gusts, with a quicker sway on top.
		// on a tree: first the branch swings from its joint, carrying its twigs and leaves, then
		// the limb it grows on, then the trunk
		let wind = motion.wind.z / 10.0;
		let tree_height = plant.crown.w * scale;
		var gust = 0.6 + 0.4 * sin( time * 0.37 + phase );
		if ( tree_height > 0.0 ) {
			gust = wind_gust( base.xz, motion.wind.xyz, time );
			var point = world - base;
			var pivot_number = u32( v0.w ) >> 8u;
			for ( var i = 0; i < 3 && pivot_number > 0u; i++ ) {
				let pivot = pivots[ pivot_number ];
				let on = u32( pivot.joint.w );
				let amount = select( plant.crown.z, plant.crown.y, on == 0u );
				let joint = quat_rotate( instance.rotation, pivot.joint.xyz * scale );
				let pointing = quat_rotate( instance.rotation, pivot.pointing.xyz );
				let own_phase = ( plant_random + f32( pivot_number ) * 0.381966 ) * 6.2832;
				point = swing_branch( point, joint, pointing, pivot.pointing.w * scale, gust, motion.wind.xyz, amount, plant.sway.z, own_phase, time );
				pivot_number = on;
			}
			let trunk = tree_trunk_push( max( point.y, 0.0 ), tree_height, gust, motion.wind.xyz, sway_amount, plant_random * 6.2832, time );
			world = base + point + vec3f( trunk.x, 0.0, trunk.y );
			// so the leaves do not all move together; on fronds that bend, ripples run along them instead
			phase += part_random * mix( 3.0, 1.0, plant.sway.z ) - anchor * plant.sway.z * 1.6;
		} else {
			let sway = 0.5 * gust + 0.5 * sin( time * 1.7 + phase - path * 0.1 );
			push = main_dir * sway * wind * 0.012 * sway_amount * chain;
		}
		// blade sway: the leaves bend from their stems with the wind, a little behind
		let late_sway = 0.5 * gust + 0.5 * sin( ( time - blade_lag ) * 1.7 + phase - anchor * 0.1 );
		blade_push = main_dir * late_sway * wind * blade_sway * 0.15 * pow( local, 1.3 );
		flutter_strength = wind;
		flutter_speed = 6.0;
	}
	// keep the length: bending sideways lowers the point (a circle's arc, roughly)
	let drop = min( dot( push, push ) / ( 2.0 * max( path, 0.3 ) ), path * 0.9 );
	world += vec3f( push.x, -drop, push.y );
	// blade sway, only on blades (they carry a flutter direction), keeping the blade's length too
	let is_blade = select( 0.0, 1.0, dot( v3.xyz, v3.xyz ) > 0.25 );
	blade_push *= is_blade * v3.w;
	let blade_drop = min( dot( blade_push, blade_push ) / ( 2.0 * max( local, 0.1 ) ), local * 0.9 );
	world += vec3f( blade_push.x, -blade_drop, blade_push.y );
	// blade flutter: a wave running along the blade, across its face, more toward its end
	let flutter_dir = quat_rotate( instance.rotation, v3.xyz );
	let flutter = v3.w * flutter_amount * flutter_strength * local * 0.15 * sin( time * flutter_speed * flutter_rate - local * 3.0 + part_random * 6.2832 );
	world += flutter_dir * flutter;

	var out : PlantOut;
	out.world = world;
	out.normal = quat_rotate( instance.rotation, v1.xyz );
	if ( ( u32( v0.w ) & 255u ) >= 32u ) {
		// cards that cover the ground (grass) are lit like it: their blob normals turn up
		out.normal = mix( out.normal, vec3f( 0.0, 1.0, 0.0 ), plant.leaves.z );
	}
	out.along = v1.w;
	out.across = v2.z;
	out.material = u32( v0.w ) & 255u;
	out.random = v2.w;
	out.plant_random = plant_random;
	out.tint = instance.tint_radius.rgb;
	out.colour_change = instance.info.w;
	out.blade = select( 0.0, 1.0, dot( v3.xyz, v3.xyz ) > 0.25 );
	out.face = flutter_dir;
	out.right = quat_rotate( instance.rotation, v4.xyz );
	out.open = v4.w;
	out.grown = vec4f( v0.xyz * scale, path );
	out.above = select( 1.0, 0.0, under );
	out.fade = visible_fade( entry );
	return out;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> PlantOut {
	var out = plant_vertex( vertex_index, instance_index );
	out.position = frame.view_proj * vec4f( out.world - frame.cam_pos, 1.0 );
	return out;
}

// The same plant seen from the sun, into one shadow cascade (as rock/rock_shadow.wgsl).
@vertex
fn vs_shadow( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance_index : u32 ) -> PlantOut {
	var out = plant_vertex( vertex_index, instance_index );
	out.position = shadow_info.view_proj[ cascade.x ] * vec4f( out.world - frame.cam_pos, 1.0 );
	out.position.z = max( out.position.z, 0.0 );
	return out;
}

@fragment
fn fs_shadow( in : PlantOut ) {
	let uv = vec2f( in.across * 0.5 + 0.5, 1.0 - in.along );
	let dx = dpdx( uv );
	let dy = dpdy( uv );
	if ( in.material >= 32u && card_alpha( uv, dx, dy, in.material / 32u - 1u ) < ALPHA_CUTOFF ) {
		discard;
	}
}

// The alpha of a card's picture.
fn card_alpha( uv : vec2f, dx : vec2f, dy : vec2f, picture : u32 ) -> f32 {
	return textureSampleGrad( spray_colour, spray_sampler, uv, picture, dx, dy ).a;
}

// The direction along a surface in which a value grows: from how the position and the value change
// over the screen (world_x, world_y, value_x, value_y).
fn growing_direction( world_x : vec3f, world_y : vec3f, value_x : f32, value_y : f32, normal : vec3f ) -> vec3f {
	let direction = cross( world_y, normal ) * value_x + cross( normal, world_x ) * value_y;
	let handed = select( -1.0, 1.0, dot( cross( world_x, world_y ), normal ) > 0.0 );
	return direction * handed / max( length( direction ), 1e-9 );
}

// What a pixel of a plant is made of, before the light.
struct PlantSurface {
	surface : Surface,
	face : vec3f,        // the leaf's own normal, for light coming through from behind
	through : f32,       // how much light comes through
	transmit : vec3f,    // and its colour
	glow : f32,
	waxy : f32,          // how much of the leaf's waxy sheen is left: 1 fresh .. 0 dead
}

// Reads the material (and a card's picture). Pixels outside a card's leaves are discarded.
fn plant_surface( in : PlantOut, view_dir : vec3f ) -> PlantSurface {
	let uv = vec2f( in.across * 0.5 + 0.5, 1.0 - in.along );
	let dx = dpdx( uv ) * frame.texture_scale;
	let dy = dpdy( uv ) * frame.texture_scale;
	let path_step = fwidth( in.grown.w );   // metres along the plant per pixel, for the rings
	let is_card = in.material >= 32u;
	let facts = leaf_facts( in.random );
	let level = f32( ( in.material % 32u ) / 4u );
	let m = ( in.material % 4u ) * PLANT_MATERIAL_STRIDE;
	let base_colour = plant.materials[ m ];
	let tip_colour = plant.materials[ m + 1u ];
	let variation = plant.materials[ m + 2u ];
	let transmit = plant.materials[ m + 3u ];
	let veins = plant.materials[ m + 4u ];
	let leaf_info = plant.materials[ m + 5u ];   // rings, ring count, ribs, side veins
	// the place among the leaf's veins, for its ribs: how much of it a pixel covers, and the way it grows
	let vein = vein_place( in.along, in.across, veins.y, leaf_info.w );
	let vein_step = fwidth( vein );
	let vein_way = growing_direction( dpdx( in.world ), dpdy( in.world ), dpdx( vein ), dpdy( vein ), in.normal );

	var surface : Surface;
	surface.roughness = clamp( base_colour.w, 0.05, 1.0 );
	surface.metallic = 0.0;
	var n = normalize( in.normal );       // the normal the sun and sky light
	var face = n;
	var through = tip_colour.w;
	var light_through = transmit.rgb;
	var waxy = 1.0;
	if ( is_card ) {
		// cards: the picture, cut out by its alpha
		let picture = in.material / 32u - 1u;
		// a card seen nearly edge-on would show as a thin sliver, so it thins out and vanishes
		let edge_on = smoothstep( 0.06, 0.26, abs( dot( normalize( in.face ), view_dir ) ) );
		if ( card_alpha( uv, dx, dy, picture ) * edge_on < ALPHA_CUTOFF ) {
			discard;
		}
		let detail = textureSampleGrad( spray_detail, spray_sampler, uv, picture, dx, dy );
		surface.albedo = textureSampleGrad( spray_colour, spray_sampler, uv, picture, dx, dy ).rgb;
		// tinted by the material: base deep inside the crown, tip on its outside
		surface.albedo *= mix( base_colour.rgb, tip_colour.rgb, in.open ) * ( 0.8 + 0.4 * facts.x );
		if ( in.plant_random < variation.w ) {
			surface.albedo *= variation.rgb;
		}
		through *= detail.z;
		// the drier, the less light comes through, the rougher and the less waxy (stems count as dry)
		let dryness = saturate( ( 1.0 - detail.z ) / 0.6 );
		surface.roughness = mix( surface.roughness, 1.0, dryness );
		waxy = 1.0 - dryness;
		// the leaf's own normal from the picture, toward the viewer; the blob field's part does not
		// flip, or the back of every card would shade as if it faced away from the crown
		let leaf_xy = detail.xy * 2.0 - 1.0;
		let front = normalize( in.face );
		let right = normalize( in.right );
		let mirror = select( 1.0, -1.0, facts.x < 0.5 );   // as shared/generators/plant.js
		let up = normalize( cross( front, right ) ) * mirror;
		let leaf_z = sqrt( max( 1.0 - dot( leaf_xy, leaf_xy ), 0.05 ) );
		let side = select( -1.0, 1.0, dot( front, view_dir ) > 0.0 );
		face = normalize( right * leaf_xy.x + up * leaf_xy.y + front * leaf_z * side );
		let blob = n;
		// the soft light: the rounded shape's normal (part flat card, part blob), with the picture's
		// normal map laid over it, so each leaf tilts away from the shape as it does from the card
		let shape = normalize( mix( front * side, blob, plant.blades.w ) );
		let shape_right = normalize( right - shape * dot( right, shape ) + up * 1e-3 );
		let shape_up = cross( shape, shape_right ) * mirror;
		let tilt = ( shape_right * leaf_xy.x + shape_up * leaf_xy.y ) * plant.leaves.x;
		n = normalize( shape * leaf_z + tilt );
		// some of it for the shine and the light through the leaves too, or those show the flat cards
		// (kept toward the viewer: a normal that points away mirrors the sky at full strength)
		face = normalize( mix( face, blob, plant.blades.w * 0.35 ) );
		face = normalize( face + view_dir * max( 0.5 - dot( face, view_dir ), 0.0 ) );
		// darker deep inside the crown and on leaves behind others in the picture
		surface.ao = detail.w * mix( 1.0, mix( 0.2, 1.0, in.open ), plant.crown.x );
	} else {
		// blades are seen from both sides
		if ( dot( n, view_dir ) < 0.0 ) {
			n = -n;
		}
		// ribs: the leaf bulges up between its veins, so its normal leans to each side of a rib. Far
		// away they are thinner than a pixel and fade
		let ribs = leaf_info.z;
		var rib_lean = vec3f( 0.0 );
		if ( ribs > 0.0 && in.blade > 0.5 ) {
			let from_vein = fract( vein + 0.5 ) - 0.5;   // 0 on a vein, +-0.5 on top of a rib
			let slope = sign( from_vein ) * ( 1.0 - 2.0 * abs( from_vein ) ) * smoothstep( 0.0, 0.06, abs( from_vein ) );
			// toward the vein the rib falls away, so the normal leans over the vein
			rib_lean = -vein_way * slope * ribs * ( 1.0 - smoothstep( 0.25, 0.7, vein_step ) );
			n = normalize( n + rib_lean );
		}
		face = n;
		surface.albedo = plant_albedo( base_colour, tip_colour, variation, transmit.w, veins, leaf_info.w, in.along, in.across, facts.x, in.plant_random, in.blade );
		// dried tips and edges: yellow, then brown, which lets less light through. The drier,
		// the rougher, and the wax goes: halfway where it is yellow, all of it where it is brown
		if ( in.blade > 0.5 ) {
			let yellow = plant.materials[ m + 6u ];
			let brown = plant.materials[ m + 7u ];
			let dried = leaf_drying( yellow, brown, plant.materials[ m + 8u ], facts, in.along, in.across );
			surface.albedo = dried_albedo( surface.albedo, yellow.rgb, brown.rgb, dried, facts.x );
			let dryness = max( dried.x * 0.5, dried.y );
			surface.roughness = mix( surface.roughness, 1.0, dryness );
			waxy = 1.0 - dryness;
			through *= 1.0 - 0.6 * dried.y;
			light_through = mix( mix( light_through, vec3f( 1.1, 0.8, 0.15 ), dried.x ), vec3f( 0.95, 0.75, 0.5 ), dried.y );
		}
		// darker toward each part's base and on deeper levels (the inside of a bush); the open top's
		// throat (marked by across < -1.5) is nearly black
		// (base shade scales both: 1 = full, 0 = none)
		// the leaves of bushes and trees: the blob field's normal for the soft light, as on cards
		let has_blob = in.blade > 0.5 && dot( in.right, in.right ) > 0.25;
		if ( has_blob ) {
			n = normalize( mix( face, normalize( in.right ), plant.blades.w ) + rib_lean * plant.blades.w );
		}
		let base_ao = mix( 0.55, 1.0, saturate( in.along * 1.5 ) ) * max( 1.0 - level * 0.12, 0.5 );
		surface.ao = mix( 1.0, base_ao, plant.blades.z );
		if ( has_blob ) {
			// darker deep inside the bush, in its own colour too
			let depth = mix( 1.0, in.open, plant.crown.x );
			surface.ao *= mix( 0.25, 1.0, depth );
			surface.albedo *= mix( 0.55, 1.0, depth );
		}
		if ( in.across < -1.0 ) {
			surface.albedo *= mix( 1.0, 0.12, saturate( -in.across - 1.0 ) );
		}
		// bark: long cracks and patches running along the wood, with their own bumps
		if ( veins.w > 0.0 ) {
			let p = in.grown.xyz * vec3f( 22.0, 5.0, 22.0 );
			let crack = noise_fractal3( p, 3u, 3, 2.1, 0.5, 0u );
			let step = 0.12;
			let slope = vec3f( noise_fractal3( p + vec3f( step, 0.0, 0.0 ), 3u, 3, 2.1, 0.5, 0u ), noise_fractal3( p + vec3f( 0.0, step, 0.0 ), 3u, 3, 2.1, 0.5, 0u ), noise_fractal3( p + vec3f( 0.0, 0.0, step ), 3u, 3, 2.1, 0.5, 0u ) ) - crack;
			let patches = noise_perlin3( in.grown.xyz * vec3f( 3.0, 1.5, 3.0 ), 9u );
			surface.albedo *= clamp( 1.0 + veins.w * ( crack * 1.1 + patches * 0.5 ), 0.25, 1.8 );
			n = normalize( n - slope / step * veins.w * 0.35 );
		}
		// rings round a trunk, where old leaves sat: a dark groove under each, its upper lip catching
		// the light, unevenly spaced and not quite level
		let rings = leaf_info;
		if ( rings.x > 0.0 && in.blade < 0.5 ) {
			let uneven = noise_perlin3( in.grown.xyz * vec3f( 4.0, 1.7, 4.0 ), 21u ) * 0.7 + noise_perlin3( in.grown.xyz * vec3f( 14.0, 5.0, 14.0 ), 22u ) * 0.25;
			let position = in.grown.w * rings.y + uneven;
			// far away the rings are thinner than a pixel and fade into their average
			let shown = rings.x * ( 1.0 - smoothstep( 0.25, 0.7, path_step * rings.y ) );
			let q = fract( position );
			let groove = 1.0 - smoothstep( 0.0, 0.22, min( q, 1.0 - q ) );
			let one = noise_perlin3( vec3f( floor( position ) * 0.73, 0.5, 0.5 ), 23u );
			surface.albedo *= ( 1.0 - shown * groove * 0.65 ) * ( 1.0 + shown * one * 0.5 );
			let lean = select( -1.0, 1.0, q < 0.5 ) * groove;
			n = normalize( n - normalize( in.right ) * lean * shown * 0.45 );
		}
	}
	// the instance's own colour; on trees only the leaves have one, not the wood
	if ( is_card || in.blade > 0.5 || plant.crown.w == 0.0 ) {
		surface.albedo = vary_colour( surface.albedo, in.colour_change );
	}
	surface.albedo *= in.tint;
	surface.normal = n;
	return PlantSurface( surface, face, through, vary_saturation( light_through, in.colour_change ), veins.z, waxy );
}

// Lays a Material Editor material over a tube: from three sides, at the point where it is on the plant
// before the plant moves, so the texture bends and sways with it. Its colours tint the plant's own.
// The point on the plant and in the world change together from pixel to pixel, which tells how the
// plant is turned here: the normal goes into the plant's space for the texture, and its bumps back out.
fn textured( plain : Surface, texture : vec4f, grown : vec3f, grown_x : vec3f, grown_y : vec3f, world_x : vec3f, world_y : vec3f ) -> Surface {
	var surface = plain;
	let world_out = cross( world_x, world_y );
	let grown_out = cross( grown_x, grown_y );
	let world_area = dot( world_out, world_out );
	let grown_area = dot( grown_out, grown_out );
	if ( world_area < 1e-24 || grown_area < 1e-24 ) {
		return surface;
	}
	// n = a * world_x + b * world_y + c * world_out, then the same steps on the plant
	let n = surface.normal;
	let steps = vec3f( dot( n, cross( world_y, world_out ) ), dot( n, cross( world_out, world_x ) ), dot( n, world_out ) ) / world_area;
	let on_plant = normalize( grown_x * steps.x + grown_y * steps.y + grown_out * steps.z );
	let found = sample_material_world( i32( texture.x ), texture.y, 1.0, 0.0, grown, on_plant, grown_x * frame.texture_scale, grown_y * frame.texture_scale, 0.0 );
	let bumped = normalize( mix( on_plant, normalize( found.normal ), texture.w ) );
	let back = vec3f( dot( bumped, cross( grown_y, grown_out ) ), dot( bumped, cross( grown_out, grown_x ) ), dot( bumped, grown_out ) ) / grown_area;
	surface.normal = normalize( world_x * back.x + world_y * back.y + world_out * back.z );
	surface.albedo *= mix( vec3f( 1.0 ), found.albedo * 2.0, texture.z );
	surface.roughness = clamp( found.orm.g, 0.05, 1.0 );
	surface.ao *= found.orm.r;
	return surface;
}

@fragment
fn fs_main( in : PlantOut ) -> @location( 0 ) vec4f {
	let grown_x = dpdx( in.grown.xyz );
	let grown_y = dpdy( in.grown.xyz );
	let world_x = dpdx( in.world );
	let world_y = dpdy( in.world );
	var found = plant_surface( in, normalize( frame.cam_pos - in.world ) );
	let texture = plant.materials[ ( in.material % 4u ) * PLANT_MATERIAL_STRIDE + 9u ];
	if ( texture.x >= 0.0 && in.blade < 0.5 ) {
		found.surface = textured( found.surface, texture, in.grown.xyz, grown_x, grown_y, world_x, world_y );
		found.face = found.surface.normal;
	}
	if ( faded_out( in.fade, in.position.xy ) ) {
		discard;
	}
	// a tree's leaves: its cards, or its blades (the leaflets of a palm)
	let is_leaf = in.material >= 32u || ( plant.crown.w > 0.0 && in.blade > 0.5 );
	let colour = plant_light( found.surface, found.face, found.through, found.transmit, found.glow, is_leaf, plant.leaves.y * found.waxy, 1.0, in.above > 0.5, 1.0, in.world );
	return vec4f( colour, 1.0 );
}

// ---- the pictures for impostors ----

struct BakeOut {
	@location( 0 ) colour : vec4f,   // see plant/impostor.wgsl
	@location( 1 ) normal : vec4f,
	@location( 2 ) detail : vec4f,
}

// One picture: the first instance (standing still at the origin) seen from far away along the
// picture's direction. instance_index is the picture's number, its cell is set as the viewport.
@vertex
fn vs_bake( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) picture : u32 ) -> PlantOut {
	var out = plant_vertex( vertex_index, 0u );
	let direction = impostor_direction( vec2f( f32( picture % IMPOSTOR_GRID ), f32( picture / IMPOSTOR_GRID ) ) );
	let right = impostor_right( direction );
	let p = ( out.world - impostor.sphere.xyz ) / impostor.sphere.w;
	out.position = vec4f( dot( p, right ), dot( p, cross( direction, right ) ), dot( p, direction ) * 0.5 + 0.5, 1.0 );
	out.plant_random = 1.0;   // the variation colour is added when the impostor is drawn
	out.tint = direction;     // no tint in the pictures: it carries the way to the viewer instead
	return out;
}

@fragment
fn fs_bake( in : PlantOut ) -> BakeOut {
	var plain = in;
	plain.tint = vec3f( 1.0 );
	let found = plant_surface( plain, normalize( in.tint ) );
	var out : BakeOut;
	out.colour = vec4f( found.surface.albedo, 1.0 );
	out.normal = vec4f( normalize( found.surface.normal ) * 0.5 + 0.5, found.surface.ao );
	out.detail = vec4f( found.face * saturate( found.through ) * 0.5 + 0.5, in.position.z );
	return out;
}
