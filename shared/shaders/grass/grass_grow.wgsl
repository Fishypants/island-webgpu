// ---------------------------------------------------------------------------
// Grows the grass around the camera, every frame (run by island/grass.js). Nothing is stored for the
// island: the ground is divided into small cells, one tuft at most in each, and a cell always works
// out the same tuft from its own number. So the grass is the same when you come back to it.
//	cs_reset  empties the draw arguments
//	cs_grow   per cell in reach: is there a tuft? Where the terrain shows the chosen material (by the
//	          terrain's own rules), and in the view. Writes it as a plant instance and adds it to the
//	          list of its LOD
//	cs_limit  keeps the counts within the lists
// The tufts are then drawn as any other plant (plant/plant.wgsl).
//
// A cell keeps its place in the instance buffer (its number, wrapped round), because the plant
// shader takes each plant's random number from that place.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl
// #include lib/noise.wgsl
// #include lib/rotation.wgsl
// #include terrain/terrain_rules.wgsl

struct GrassInfo {
	start : vec2i,          // the first cell in reach
	window : u32,           // cells in reach per side
	slots : u32,            // places in the instance buffer per side
	cell_size : f32,        // metres
	distance : f32,         // metres: how far the grass reaches
	lod_scale : f32,
	reach : f32,            // how far a tuft of scale 1 reaches from its base (metres)
	scale_min : f32,
	scale_max : f32,
	big_share : f32,        // the share of tufts that are big clumps
	spread : f32,           // how far it spreads onto ground that is only partly grass (0 .. 1)
	material : u32,         // the terrain material it grows on
	ground_blend : f32,     // how much of the ground's colour it takes on (0 .. 1)
	hue : f32,              // variation, degrees
	saturation_variation : f32,
	saturation : f32,
	brightness : f32,       // variation
	patchy : f32,           // how much it grows in patches (0 .. 1)
	height : f32,           // of a tuft of scale 1 (metres)
	leaf_tint : vec4f,      // rgb = the plant material's colour, over the picture's; w = share of dry tufts
	index_counts : vec4u,   // per LOD
}

struct Instance {
	position_scale : vec4f,
	rotation : vec4f,
	tint_radius : vec4f,
	info : vec4u,
}

@group( 0 ) @binding( 0 ) var<uniform> grass : GrassInfo;
@group( 0 ) @binding( 1 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 2 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 3 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var mask_a : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var mask_b : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var ao_map : texture_2d<f32>;
@group( 0 ) @binding( 7 ) var albedo_array : texture_2d_array<f32>;
@group( 0 ) @binding( 8 ) var<uniform> materials : TerrainMaterials;
@group( 0 ) @binding( 9 ) var lut_sampler : sampler;
@group( 0 ) @binding( 10 ) var blade_colour : texture_2d_array<f32>;
@group( 0 ) @binding( 11 ) var<storage, read_write> instances : array<Instance>;
@group( 0 ) @binding( 12 ) var<storage, read_write> visible : array<u32>;   // one list per LOD, LIST_SIZE each
@group( 0 ) @binding( 13 ) var<storage, read_write> draw_args : array<atomic<u32>>;   // 4 per LOD

const GRASS_LODS : u32 = 4u;                // as island/grass.js
const LIST_SIZE : u32 = 65536u;             // as island/grass.js
const LOD_ENDS = array<f32, 3>( 5.0, 11.0, 20.0 );   // metres where each LOD but the last ends
const DRY_TINT : vec3f = vec3f( 3.0, 1.2, 2.2 );     // turns the green of the blades into straw
const LOD_FADE : f32 = 0.15;                // the last share of that distance dissolves into the next

fn cell_random3( cell : vec2i, purpose : u32 ) -> vec3f {
	return hash_to_unit( pcg3d( vec3u( vec2u( cell + 65536 ), 7001u + purpose ) ) );
}

// Whether a ball (camera-relative centre) can be seen: the four sides of the view and the near plane.
fn in_view( p : vec3f, radius : f32 ) -> bool {
	let m = transpose( frame.view_proj );
	let planes = array<vec4f, 5>( m[ 3 ] + m[ 0 ], m[ 3 ] - m[ 0 ], m[ 3 ] + m[ 1 ], m[ 3 ] - m[ 1 ], m[ 3 ] - m[ 2 ] );
	for ( var i = 0; i < 5; i++ ) {
		if ( dot( planes[ i ].xyz, p ) + planes[ i ].w < -radius * length( planes[ i ].xyz ) ) {
			return false;
		}
	}
	return true;
}

fn add_visible( lod : u32, entry : u32 ) {
	let place = atomicAdd( &draw_args[ lod * 4u + 1u ], 1u );
	if ( place < LIST_SIZE ) {
		visible[ lod * LIST_SIZE + place ] = entry;
	}
}

@compute @workgroup_size( 1 )
fn cs_reset() {
	for ( var lod = 0u; lod < GRASS_LODS; lod++ ) {
		atomicStore( &draw_args[ lod * 4u ], grass.index_counts[ lod ] );
		atomicStore( &draw_args[ lod * 4u + 1u ], 0u );
		atomicStore( &draw_args[ lod * 4u + 2u ], 0u );
		atomicStore( &draw_args[ lod * 4u + 3u ], 0u );
	}
}

@compute @workgroup_size( 8, 8 )
fn cs_grow( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= grass.window || id.y >= grass.window ) {
		return;
	}
	let cell = grass.start + vec2i( id.xy );
	let r_place = cell_random3( cell, 0u );
	let r_look = cell_random3( cell, 1u );
	let r_colour = cell_random3( cell, 2u );
	let xz = ( vec2f( cell ) + 0.05 + r_place.xy * 0.9 ) * grass.cell_size;

	// 1. in reach and in the view? (the cheap checks first)
	let ground = terrain_height( height_map, info, xz );
	let p = vec3f( xz.x, ground, xz.y ) - frame.cam_pos;
	let distance = length( p );
	// each tuft has its own end, and shrinks into the ground before it, so there is no line
	let own_end = grass.distance * ( 0.75 + 0.25 * r_look.z );
	let shrink = 1.0 - smoothstep( own_end * 0.75, own_end, distance );
	if ( shrink < 0.05 || ground < 0.3 ) {
		return;
	}
	let patches = noise_perlin( xz / 4.5, vec2f( 0.0 ), 911u );
	var scale = mix( grass.scale_min, grass.scale_max, saturate( r_look.x * 0.75 + 0.125 + patches * 0.5 ) );
	if ( r_look.y < grass.big_share ) {
		scale *= 1.7;
	}
	scale *= shrink;
	let reach = grass.reach * scale;
	if ( !in_view( p, reach * 1.2 ) ) {
		return;
	}

	// 2. what the ground is made of here, by the terrain's own rules
	let uv = terrain_uv( info, xz );
	let masks_a = textureSampleLevel( mask_a, lut_sampler, uv, 0.0 );
	let masks_b = textureSampleLevel( mask_b, lut_sampler, uv, 0.0 );
	let reef = textureSampleLevel( ao_map, lut_sampler, uv, 0.0 ).y;
	let smallest_mip = i32( textureNumLevels( albedo_array ) ) - 1;
	var total = 0.0;
	var own = 0.0;
	var ground_colour = vec3f( 0.0 );
	var colour_total = 0.0;
	let rule_slope = overgrown_slope( vec3f( xz.x, ground, xz.y ), masks_a.x * 90.0 );
	for ( var i = 0u; i < materials.count; i++ ) {
		let w = max( material_weight( i, vec3f( xz.x, ground, xz.y ), rule_slope, shore_mask_decode( masks_b.w ), masks_b.x, masks_a.z, masks_a.y, reef ), 0.0 );
		total += w;
		if ( i == grass.material ) {
			own = w;
		}
		ground_colour += textureLoad( albedo_array, vec2i( 0 ), i32( i ), smallest_mip ).rgb * w * w;
		colour_total += w * w;
	}
	let share = own / max( total, 1e-5 );
	var chance = smoothstep( mix( 0.45, 0.02, grass.spread ), mix( 0.65, 0.45, grass.spread ), share );
	// gaps between patches
	let gaps = noise_perlin( xz / 2.6 + 31.7, vec2f( 0.0 ), 912u );
	chance *= mix( 1.0, smoothstep( -0.3, 0.15, gaps ), grass.patchy );
	if ( r_place.z >= chance ) {
		return;
	}

	// 3. its colour: some of the ground's, more far away, so the end of the grass blends in
	let picture_mip = i32( textureNumLevels( blade_colour ) ) - 1;
	let own_colour = textureLoad( blade_colour, vec2i( 0 ), 0, picture_mip ).rgb * grass.leaf_tint.rgb;
	let toward_ground = clamp( ground_colour / max( colour_total, 1e-5 ) / max( own_colour, vec3f( 0.005 ) ), vec3f( 0.25 ), vec3f( 2.5 ) );
	let blend = saturate( grass.ground_blend * mix( 0.5, 1.6, saturate( distance / grass.distance ) ) );
	// a few tufts have dried out, some more than others
	var dryness = 0.0;
	if ( fract( r_look.y * 17.13 + r_colour.z ) < grass.leaf_tint.w ) {
		dryness = mix( 0.45, 1.0, fract( r_look.z * 23.7 + r_colour.y ) );
	}
	let tint = mix( mix( vec3f( 1.0 ), toward_ground, blend ), DRY_TINT, dryness ) * ( 1.0 + ( r_colour.z * 2.0 - 1.0 ) * grass.brightness );
	let vary = r_colour.xy * 2.0 - 1.0;
	let saturation = max( grass.saturation * ( 1.0 + vary.y * grass.saturation_variation ), 0.0 );

	// 4. the instance: turned at random, leaning a little and with the slope, sunk a little
	let n = terrain_normal( height_map, info, xz );
	let up = normalize( mix( vec3f( 0.0, 1.0, 0.0 ), n, 0.7 ) + vec3f( r_look.x - 0.5, 0.0, r_look.z - 0.5 ) * 0.25 );
	var instance : Instance;
	instance.position_scale = vec4f( vec3f( xz.x, ground, xz.y ) - up * grass.height * scale * 0.05, scale );
	instance.rotation = quat_multiply( quat_from_up( up ), quat_axis_angle( vec3f( 0.0, 1.0, 0.0 ), fract( r_colour.x * 7.31 + r_place.x ) * 6.2832 ) );
	instance.tint_radius = vec4f( tint, reach );
	instance.info = vec4u( 0u, 0u, 0u, pack2x16snorm( vec2f( vary.x * grass.hue / 180.0, saturation - 1.0 ) ) );
	let slots = i32( grass.slots );
	let wrapped = ( ( cell % slots ) + slots ) % slots;
	let place = u32( wrapped.y * slots + wrapped.x );
	instances[ place ] = instance;

	// 5. its LOD; during a switch both draw, each leaving out the other's pixels (as cs_cull in
	// scatter/scatter.wgsl). Bigger tufts keep their detail further
	let seen_from = distance / max( grass.lod_scale, 0.01 ) / clamp( scale, 0.6, 1.3 );
	var ends = LOD_ENDS;
	var lod = 0u;
	while ( lod < GRASS_LODS - 1u && seen_from > ends[ lod ] ) {
		lod++;
	}
	var switched = 0.0;
	if ( lod < GRASS_LODS - 1u ) {
		switched = saturate( ( seen_from / ends[ lod ] - 1.0 ) / LOD_FADE + 1.0 );
	}
	if ( switched <= 0.0 ) {
		add_visible( lod, place );
		return;
	}
	let fade_bits = clamp( u32( switched * 255.0 ), 1u, 255u ) << 22u;
	add_visible( lod, place | fade_bits );
	add_visible( lod + 1u, place | fade_bits | ( 1u << 30u ) );
}

@compute @workgroup_size( 1 )
fn cs_limit() {
	for ( var lod = 0u; lod < GRASS_LODS; lod++ ) {
		atomicMin( &draw_args[ lod * 4u + 1u ], LIST_SIZE );
	}
}
