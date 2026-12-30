// ---------------------------------------------------------------------------
// Fish (island/fish.js): drawn in the scene pass, one indirect draw per species. Each instance is
// one live fish of that species, found through the species' draw list made by the simulation
// (fish/fish_sim.wgsl); the mesh (shared/generators/fish_body.js, all species in one buffer) is
// read by vertex number.
//
// Swimming: a wave travels down the body from head to tail, small at the head and large at the
// tail (the tail fin carries on past the body), beating faster the faster the fish swims. The
// fish faces the way it swims and leans into its turns; the normals bend with the wave.
//
// Fins follow the body's wave by their `follow` and flap on their own by their `flutter`, more
// toward their edges (shared/generators/fish_body.js).
//
// Shading, from each part's fish material (shared/generators/fish_material.js): countershading
// (back colour on top, belly colour underneath), a silver flank that flashes as a fish turns
// toward the light, pattern layers (stripes, bars, spots, mottle) in the fish's own frame, a fine
// scale pattern, and thin fins that let light through. Lit like the rocks (sun through the
// caustics and cloud shadow, and the sky); the underwater pass darkens and fogs it by depth.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/pbr.wgsl
// #include sky/atmosphere.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl
// #include fish/fish_common.wgsl

struct DrawParams {
	species : u32,      // which species this draw is
	pad0 : u32,
	pad1 : u32,
	pad2 : u32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> draw : DrawParams;
@group( 0 ) @binding( 2 ) var<storage, read> mesh : array<vec4f>;   // 3 per vertex: position + along, normal + part, material + follow + flutter + edge
@group( 0 ) @binding( 3 ) var<storage, read> species : array<vec4f>;
@group( 0 ) @binding( 4 ) var<storage, read> fish : array<vec4f>;
@group( 0 ) @binding( 5 ) var<storage, read> draw_list : array<u32>;
@group( 0 ) @binding( 6 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 7 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var lut_sampler : sampler;
@group( 0 ) @binding( 9 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 10 ) var<uniform> caustics : CausticsParams;   // lib/caustics.wgsl
@group( 0 ) @binding( 11 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 12 ) var caustics_sampler : sampler;
@group( 0 ) @binding( 13 ) var<storage, read> materials : array<vec4f>;   // MATERIAL_STRIDE per material

const MATERIAL_STRIDE : u32 = 16u;   // as shared/generators/fish_material.js

struct FishOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) world : vec3f,
	@location( 1 ) normal : vec3f,          // world space
	@location( 2 ) local_up : f32,          // the normal's up part on the fish itself (back +1, belly -1)
	@location( 3 ) @interpolate( flat ) part : f32,   // 0 body, 1 fin
	@location( 4 ) local : vec3f,           // the point on the fish before swimming (fish lengths, nose +x)
	@location( 5 ) @interpolate( flat ) material : u32,
}

// The sideways swing of the body at `along` (0 nose .. 1 tail end, more on the tail fin), in
// fish lengths: a wave travelling toward the tail, growing toward it.
// The sideways swing of the body at `along` (0 nose .. 1 tail end, more on the tail fin), in
// fish lengths: a wave travelling toward the tail, growing toward it.
fn swim_wave( along : f32, phase : f32, amplitude : f32, wave_length : f32 ) -> f32 {
	let amount = amplitude * ( 0.15 + 0.85 * along * along );
	return amount * sin( along / max( wave_length, 0.05 ) * 6.2832 - phase );
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance : u32 ) -> FishOut {
	var out : FishOut;
	let base_row = draw.species * SPECIES_STRIDE;
	let size_speed = species[ base_row + 2u ];
	let swim = species[ base_row + 3u ];

	// this fish: where it is, which way and how fast it swims, how far it has faded in
	let slot = draw_list[ draw.species * MAX_FISH + instance ];
	let a = fish[ slot * SLOT_STRIDE ];
	let b = fish[ slot * SLOT_STRIDE + 1u ];
	let c = fish[ slot * SLOT_STRIDE + 2u ];
	let d = fish[ slot * SLOT_STRIDE + 3u ];
	let size = a.w * c.z;
	let speed = length( b.xyz );
	var forward = vec3f( 1.0, 0.0, 0.0 );
	if ( speed > 1e-4 ) {
		forward = b.xyz / speed;
	}
	// level sideways, up from there, then leaning into its turn (the bank)
	var level_side = cross( forward, vec3f( 0.0, 1.0, 0.0 ) );
	if ( dot( level_side, level_side ) < 1e-6 ) {
		level_side = vec3f( 0.0, 0.0, 1.0 );
	}
	level_side = normalize( level_side );
	let level_up = cross( level_side, forward );
	let up = level_up * cos( d.x ) + level_side * sin( d.x );
	let side = cross( forward, up );

	// the mesh point, swung sideways by the swimming wave (the tail beats faster the faster it swims)
	let point = mesh[ vertex_index * 3u ];
	let normal_part = mesh[ vertex_index * 3u + 1u ];
	let extra = mesh[ vertex_index * 3u + 2u ];   // material, follow, flutter, edge
	let along = point.w;
	let follow = extra.y;
	// the tail beat phase, kept by the simulation (it follows how far the fish has swum)
	let phase = ( d.y + b.w ) * 6.2832;
	var local = point.xyz;
	local.z += swim_wave( along, phase, size_speed.w, swim.x ) * follow;
	// fins flapping on their own, more toward their edges
	local += normal_part.xyz * extra.z * extra.w * sin( frame.time * 6.0 + b.w * 6.2832 + extra.w * 2.0 );
	// the normal follows the bend (along runs toward -x, so the slope along x is minus the slope along the body)
	let slope = -( swim_wave( along + 0.01, phase, size_speed.w, swim.x ) - swim_wave( along - 0.01, phase, size_speed.w, swim.x ) ) / 0.02 * follow;
	let local_normal = normalize( vec3f( normal_part.x - slope * normal_part.z, normal_part.y, normal_part.z ) );

	let world = a.xyz + ( forward * local.x + up * local.y + side * local.z ) * size;
	out.position = frame.view_proj * vec4f( world - frame.cam_pos, 1.0 );
	out.world = world;
	out.normal = forward * local_normal.x + up * local_normal.y + side * local_normal.z;
	out.local_up = local_normal.y;
	out.part = normal_part.w;
	out.local = point.xyz;
	out.material = u32( extra.x );
	return out;
}

// Soft value noise 0..1.
fn fish_noise( p : vec2f ) -> f32 {
	let cell = floor( p );
	let f = p - cell;
	let s = f * f * ( 3.0 - 2.0 * f );
	let base = bitcast<vec2u>( vec2i( cell ) );
	let a = hash_to_unit( pcg3d( vec3u( base, 3u ) ) ).x;
	let b = hash_to_unit( pcg3d( vec3u( base + vec2u( 1u, 0u ), 3u ) ) ).x;
	let c = hash_to_unit( pcg3d( vec3u( base + vec2u( 0u, 1u ), 3u ) ) ).x;
	let d = hash_to_unit( pcg3d( vec3u( base + vec2u( 1u, 1u ), 3u ) ) ).x;
	return mix( mix( a, b, s.x ), mix( c, d, s.x ), s.y );
}

// Distance to the nearest of a scatter of points (one per cell), 0..about 1.
fn fish_cells( p : vec2f ) -> f32 {
	let cell = floor( p );
	var nearest = 2.0;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let other = cell + vec2f( f32( x ), f32( y ) );
			let jitter = hash_to_unit( pcg3d( vec3u( bitcast<vec2u>( vec2i( other ) ), 9u ) ) ).xy;
			nearest = min( nearest, length( other + 0.2 + jitter * 0.6 - p ) );
		}
	}
	return nearest;
}

// How much of a pattern layer covers a point: type 0 stripes (along the body), 1 bars (across
// it), 2 spots, 3 mottle; `p` is the point in the pattern's own rotated, scaled frame.
fn pattern_cover( pattern_type : u32, p : vec2f ) -> f32 {
	if ( pattern_type == 0u ) {
		return smoothstep( 0.3, 0.7, 0.5 + 0.5 * sin( p.y * 6.2832 ) );
	}
	if ( pattern_type == 1u ) {
		return smoothstep( 0.3, 0.7, 0.5 + 0.5 * sin( p.x * 6.2832 ) );
	}
	if ( pattern_type == 2u ) {
		return 1.0 - smoothstep( 0.18, 0.28, fish_cells( p ) );
	}
	return smoothstep( 0.45, 0.65, fish_noise( p ) * 0.65 + fish_noise( p * 2.3 + 7.1 ) * 0.35 );
}

@fragment
fn fs_main( in : FishOut, @builtin( front_facing ) front : bool ) -> @location( 0 ) vec4f {
	var n = normalize( in.normal );
	let to_point = in.world - frame.cam_pos;
	let view_dir = -normalize( to_point );
	// fins are seen from both sides
	if ( in.part > 0.5 && dot( n, view_dir ) < 0.0 ) {
		n = -n;
	}
	// the material: countershading (back colour on top, belly underneath), a silver mirror on the
	// flanks (bodies only), then its pattern layers in the fish's own frame
	let base = in.material * MATERIAL_STRIDE;
	let back_colour = materials[ base ];
	let belly_colour = materials[ base + 1u ];
	let looks = materials[ base + 2u ];   // translucency, scales, pattern count
	let back = smoothstep( -0.35, 0.45, in.local_up );
	var albedo = mix( belly_colour.rgb, back_colour.rgb, back );
	var silver = back_colour.w * ( 1.0 - smoothstep( 0.25, 0.8, abs( in.local_up ) ) ) * ( 1.0 - back * 0.5 );
	if ( in.part > 0.5 ) {
		silver = 0.0;
	}
	// the point as along the fish (0 nose .. 1 tail) and up it (fish lengths)
	let flat_point = vec2f( 0.5 - in.local.x, in.local.y );
	let count = min( u32( looks.z ), 4u );
	for ( var k = 0u; k < count; k++ ) {
		let layer = materials[ base + 3u + 3u * k ];
		let colour = materials[ base + 4u + 3u * k ];
		let region = materials[ base + 5u + 3u * k ];
		let turn = vec2f( cos( layer.w ), sin( layer.w ) );
		let p = vec2f( flat_point.x * turn.x - flat_point.y * turn.y, flat_point.x * turn.y + flat_point.y * turn.x ) * layer.z;
		let inside = smoothstep( region.x - 0.03, region.x, flat_point.x ) * ( 1.0 - smoothstep( region.y, region.y + 0.03, flat_point.x ) )
			* smoothstep( region.z - 0.1, region.z, in.local_up ) * ( 1.0 - smoothstep( region.w, region.w + 0.1, in.local_up ) );
		let cover = pattern_cover( u32( layer.x ), p ) * layer.y * inside;
		albedo = mix( albedo, colour.rgb, cover );
		silver *= 1.0 - cover * 0.8;
	}
	// fine scales: a slight light and dark mottling in small cells
	if ( in.part < 0.5 && looks.y > 0.0 ) {
		albedo *= 1.0 + ( fish_cells( flat_point * vec2f( 60.0, 90.0 ) ) - 0.5 ) * looks.y * 0.4;
	}
	var surface : Surface;
	surface.albedo = mix( albedo, vec3f( 0.92, 0.95, 0.97 ), silver );
	surface.normal = n;
	surface.roughness = belly_colour.w;
	surface.metallic = silver;
	surface.ao = mix( 0.7, 1.0, saturate( in.local_up * 0.5 + 0.5 ) );

	// lighting as the rocks: sun (through the caustics and cloud shadow) and the sky
	let P = vec3f( in.world.x * 0.001, in.world.y * 0.001 + ATMO_RG, in.world.z * 0.001 );
	let sun = frame.sun_illum * atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler ) * cloud_shadow( in.world, frame.sun_dir ) * caustics_light( in.world );
	var colour = pbr_direct( surface, view_dir, frame.sun_dir, sun ) + pbr_ambient( surface, view_dir, irradiance[ 0 ].rgb * PI );
	// thin parts let light through from behind (by the material's translucency)
	colour += albedo * sun * max( dot( -n, frame.sun_dir ), 0.0 ) * looks.x / PI;
	// alpha 0 marks fish in the scene image: the water's screen space reflections skip them (small,
	// fast moving things only shimmer there)
	return vec4f( min( colour, vec3f( 6e4 ) ), 0.0 );
}
