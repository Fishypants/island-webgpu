// ---------------------------------------------------------------------------
// Bubbles (island/underwater_fx.js): streams rising from vents on the reef, and the swarm dragged
// under when the camera dives in (dive_bubble); drawn after the underwater fog, specks and distance blur (so their rims stay sharp), only where the view
// starts under the water. Everything is made up from the instance number (no particle data is
// stored): each bubble is a small camera-facing quad.
//
// Vents: candidate spots scattered over the world, wrapped into a box (VENT_BOX metres) around
// the camera so there are always some nearby; a spot is a vent only where the reef mask (the
// terrain's ao texture, y) is above the threshold. It sits on the reef's displaced surface
// (lib/reef_displace.wgsl, as the corals). Each vent has a character from its random number:
//	- trickle: a steady thin stream of small bubbles
//	- burst: a strong stream for a few seconds, then quiet
//	- burp: a handful of big bubbles let out together, now and then
// A bubble rises from the vent to the surface over and over (its age loops), bigger ones faster,
// spiralling round the column (small ones more), growing a little on the way up, and pops at
// the surface. Bigger bubbles flatten, and a smooth moving noise pulls them out of shape.
//
// Each bubble is drawn as a lens: the scene behind it (a copy taken just before, `backdrop`) seen
// through it, upside down and slightly magnified as through a real air bubble, with a bright rim
// where light glances off its edge (it reflects almost entirely there) and a highlight from the
// light above. The rim and highlight are lit by the sunlight and skylight reaching its depth
// (through the caustics pattern) and dimmed by the water between them and the camera. A bubble
// only a few pixels across is drawn as a sparkle with the same overall brightness.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl
// #include lib/noise3d.wgsl
// #include lib/reef_displace.wgsl
// #include ocean/ocean_params.wgsl
// #include ocean/water_medium.wgsl
// #include ocean/water_level.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl

struct BubbleParams {
	vents : f32,          // candidate vent spots in the box (only those on the reef bubble)
	threshold : f32,      // reef mask a spot needs to be a vent (0..1)
	burst_share : f32,    // share of vents that burst (0..1)
	burp_share : f32,     // share of vents that burp (0..1); the rest trickle
	size_min : f32,       // diameter (m) of the smallest bubbles
	rise : f32,           // x the bubbles' rising speed
	wobble : f32,         // x how far they spiral round their column
	refraction : f32,     // how strongly they bend the scene behind them (0 = clear glass)
	rim : f32,            // x the brightness of the rim and highlight
	pixel_angle : f32,    // radians across one pixel (for the smallest size drawn)
	size_max : f32,       // diameter (m) of the biggest bubbles
	rim_sharpness : f32,  // how fast the rim's brightness falls off inward from the edge (exponential; higher = thinner)
	spot_sharpness : f32, // how tight the highlight is (higher = smaller and sharper)
	warp : f32,           // x how far bubbles are pulled out of their round shape
	dive_count : f32,     // bubbles dragged under by a dive
	dive_time : f32,      // seconds the last of them live
	dive_size : f32,      // diameter (m) of the biggest of them
	pad0 : f32,
	pad1 : f32,
	pad2 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> ocean : OceanRender;
@group( 0 ) @binding( 2 ) var<uniform> bubbles : BubbleParams;
@group( 0 ) @binding( 3 ) var<storage, read> water_level : array<vec4f, 4>;
@group( 0 ) @binding( 4 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 5 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var lut_sampler : sampler;
@group( 0 ) @binding( 7 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var<uniform> caustics : CausticsParams;
@group( 0 ) @binding( 9 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 10 ) var caustics_sampler : sampler;
@group( 0 ) @binding( 11 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 12 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 13 ) var ao_map : texture_2d<f32>;       // y = the reef mask
@group( 0 ) @binding( 14 ) var backdrop : texture_2d<f32>;     // the scene behind the bubbles

const SEA_LEVEL : f32 = 0.0;              // as plant/plant.wgsl: the still water level
const VENT_BOX : f32 = 60.0;              // metres: the box of vent spots around the camera
const BUBBLES_PER_VENT : u32 = 32u;       // bubbles drawn per vent (instances = vents x this)
const MIN_PIXELS : f32 = 2.0;             // nothing is drawn smaller than this many pixels across
const QUAD_MARGIN : f32 = 1.5;            // the quad's size, x the round bubble: room for the shape to bulge

struct BubbleOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) uv : vec2f,                            // -1..1 across the round bubble (the quad reaches a little further)
	@location( 1 ) @interpolate( flat ) light : vec4f,    // light on its rim as seen through the water (rgb), how visible it is (a)
	@location( 2 ) @interpolate( flat ) shape : vec4f,    // x = how much it gives (0 = small and round .. 1), y = wobble phase, z = radius on screen (pixels), w = random per bubble
}

// A spot that repeats every `size` metres over the whole world: the one nearest the camera.
// The camera only picks which one. It must not take part in the place itself: that would shift by a
// rounding error as the camera moves, the height of the ground there with it, and so the time a
// bubble takes to rise; after minutes of running, that makes the bubbles race and jump.
fn nearest_repeat( spot : vec2f, camera : vec2f, size : f32 ) -> vec2f {
	return spot + round( ( camera - spot ) / size ) * size;
}

// Where one bubble is this frame.
struct BubblePlace {
	world : vec3f,
	radius : f32,   // m
	angle : f32,    // where it is on its spiral (radians), which its shape wobbles along with
	fade : f32,     // how visible it is (0 = not there)
}

// One of the bubbles rising from the reef.
fn vent_bubble( instance : u32 ) -> BubblePlace {
	var place : BubblePlace;
	let vent = instance / BUBBLES_PER_VENT;
	let bubble = instance % BUBBLES_PER_VENT;
	// the rise is timed against the still sea level, never the moving water at the camera: each
	// bubble's age comes from the clock divided by its rise time, so any change in that time would
	// make every bubble jump
	let surface = SEA_LEVEL;

	// 1. the vent: a spot on the reef, on its displaced surface
	let vent_random = hash_to_unit( pcg3d( vec3u( vent, 71u, 3u ) ) );
	let vent_random2 = hash_to_unit( pcg3d( vec3u( 29u, vent, 11u ) ) );
	let spot = nearest_repeat( vent_random.xy * VENT_BOX, frame.cam_pos.xz, VENT_BOX );
	let texel = clamp( vec2i( terrain_uv( info, spot ) * info.resolution ), vec2i( 0 ), vec2i( i32( info.resolution ) - 1 ) );
	let reef = textureLoad( ao_map, texel, 0 ).y;
	if ( reef < bubbles.threshold ) {
		return place;
	}
	let ground = vec3f( spot.x, terrain_height( height_map, info, spot ), spot.y );
	let base = ground + reef_offset( ground, terrain_normal( height_map, info, spot ), reef, info );
	let height = surface - base.y;
	if ( height < 0.5 ) {
		return place;
	}

	// 2. the vent's character: trickle, burst or burp
	let is_burp = vent_random.z < bubbles.burp_share;
	let is_burst = !is_burp && vent_random.z < bubbles.burp_share + bubbles.burst_share;
	let random = hash_to_unit( pcg3d( vec3u( vent, bubble, 17u ) ) );
	let random2 = hash_to_unit( pcg3d( vec3u( bubble, vent, 29u ) ) );
	// size, as a share of the way from the smallest to the biggest: trickles the smaller part of
	// the range, burps the bigger part, bursts all of it (more small than big)
	var size_share = 0.6 * random.x;
	if ( is_burst ) {
		size_share = random.x * random.x;
	}
	if ( is_burp ) {
		size_share = 0.6 + 0.4 * random.x;
	}
	// bigger is faster (real bubbles: about 0.2 m/s small, 0.3 m/s large)
	let speed = ( 0.18 + 0.14 * size_share ) * bubbles.rise;
	let life = height / max( speed, 0.01 );
	// when it was let out: spread evenly (trickle, burst), or all together (burp)
	var phase = random.y;
	if ( is_burp ) {
		phase = vent_random2.x + random.y * 0.04;
	}
	let cycle = frame.time / life + phase;
	let age = fract( cycle );
	let birth_time = ( floor( cycle ) - phase ) * life;
	// bursts: only the bubbles let out while the vent is on; burps: only now and then
	if ( is_burst ) {
		let period = 5.0 + 6.0 * vent_random2.y;
		if ( fract( birth_time / period + vent_random2.z ) > 0.35 ) {
			return place;
		}
	}
	if ( is_burp ) {
		let burp_random = hash_to_unit( pcg3d( vec3u( vent, u32( i32( floor( cycle ) ) + 100000 ), 53u ) ) );
		if ( burp_random.x > 0.45 ) {
			return place;
		}
	}

	// 3. where it is: rising, spiralling round its column (small ones more), the column leaning
	// and spreading a little on the way up
	let rise = age * height;
	let world_y = base.y + rise;
	let wobble = bubbles.wobble * ( 0.05 - 0.035 * size_share );
	let turn_rate = 5.0 + 4.0 * random2.x;
	let angle = frame.time * turn_rate + random2.y * 6.2832;
	let spread = ( random2.zx - 0.5 ) * ( 0.03 + 0.03 * rise ) * select( 1.0, 3.0, is_burp );
	let offset = spread + vec2f( cos( angle ), sin( angle ) ) * wobble;
	let world = vec3f( base.x + offset.x, world_y, base.z + offset.y );
	let depth = surface - world.y;
	// grows a little on the way up (less water pressing on it)
	let radius = 0.5 * mix( bubbles.size_min, bubbles.size_max, size_share ) * ( 1.0 + 0.35 * age );
	// in at the vent, popping at the surface, out at the edges of the box
	let box_edge = length( spot - frame.cam_pos.xz ) / ( VENT_BOX * 0.5 );
	place.world = world;
	place.radius = radius;
	place.angle = angle;
	place.fade = smoothstep( 0.0, 0.02, age ) * smoothstep( 0.0, 0.04, depth ) * ( 1.0 - smoothstep( 0.75, 1.0, box_edge ) );
	return place;
}

// One of the bubbles dragged under when the camera dives in. They start all around the camera
// within half a second, shoot down and outward, swirl, then rise and pop.
fn dive_bubble( index : u32 ) -> BubblePlace {
	var place : BubblePlace;
	let time = frame.time - water_level[ 2 ].x;   // since the dive
	let random = hash_to_unit( pcg3d( vec3u( index, 7u, 131u ) ) );
	let random2 = hash_to_unit( pcg3d( vec3u( 17u, index, 53u ) ) );
	let random3 = hash_to_unit( pcg3d( vec3u( 91u, 37u, index ) ) );
	let age = time - 0.45 * random.x * random.x;
	let life = bubbles.dive_time * mix( 0.3, 1.0, random2.x );
	if ( age <= 0.0 || age >= life ) {
		return place;
	}
	// a direction from the middle of the swarm, and how far out
	let up_part = random.y * 2.0 - 1.0;
	let turn = random.z * 6.2832;
	let ring = sqrt( 1.0 - up_part * up_part );
	let direction = vec3f( ring * cos( turn ), up_part, ring * sin( turn ) );
	let calmed = 1.0 - exp( -2.5 * age );   // 0 .. 1: the splash has spent itself
	var offset = direction * mix( 0.25, 2.0, random2.y );
	// most of them in clumps: near the middle of one of a few dozen, spreading as they go
	if ( random3.x < 0.75 ) {
		let clump = hash_to_unit( pcg3d( vec3u( index % 56u, 211u, 5u ) ) ) - 0.5;
		let middle = normalize( clump + 1e-4 ) * mix( 0.45, 1.7, fract( clump.x * 17.0 ) );
		offset = middle + direction * random2.y * ( 0.12 + 0.45 * calmed );
	}
	offset *= 0.6 + 0.6 * calmed;
	// many fine ones, few big ones; big ones rise faster
	let size_share = pow( random2.z, 5.0 );
	offset.y += ( 0.2 + 0.5 * size_share + 0.15 * random3.y ) * age - 0.7 * calmed;
	// swirling water (the same for neighbours), and each its own small spiral
	let spot = offset * 1.6;
	offset += 0.22 * calmed * sin( spot.yzx * 1.3 + vec3f( 0.0, 2.1, 4.3 ) + time * 1.7 );
	let spin = time * ( 5.0 + 4.0 * random3.y ) + random3.z * 6.2832;
	offset += vec3f( cos( spin ), 0.0, sin( spin ) ) * 0.02;
	place.world = water_level[ 3 ].xyz + offset;
	place.radius = 0.5 * mix( 0.004, bubbles.dive_size, size_share );
	place.angle = spin;
	// under the surface only, and not right on the lens
	let from_camera = place.world - frame.cam_pos;
	let surface = water_level[ 0 ].x + dot( water_level[ 0 ].yz, from_camera.xz );
	place.fade = smoothstep( 0.0, 0.05, surface - place.world.y ) * smoothstep( 0.0, 0.08, age ) * ( 1.0 - smoothstep( life - 0.15, life, age ) );
	place.fade *= smoothstep( 0.08, 0.25, length( from_camera ) );
	return place;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance : u32 ) -> BubbleOut {
	var out : BubbleOut;
	out.position = vec4f( 0.0, 0.0, -1.0, 1.0 );   // drawn nowhere, unless placed below
	out.uv = vec2f( 0.0 );
	out.light = vec4f( 0.0 );
	out.shape = vec4f( 0.0 );
	// the dive's bubbles come first, then those of the vents
	let dive_count = u32( bubbles.dive_count );
	var place : BubblePlace;
	if ( instance < dive_count ) {
		place = dive_bubble( instance );
	} else {
		place = vent_bubble( instance - dive_count );
	}
	if ( place.fade <= 0.0 ) {
		return out;
	}
	let world = place.world;
	let radius = place.radius;
	let depth = max( SEA_LEVEL - world.y, 0.0 );
	let to_camera = world - frame.cam_pos;
	let distance = max( length( to_camera ), 0.01 );

	// the quad, facing the camera, at least a pixel or so across (a smaller bubble is fainter instead)
	let corner = array<vec2f, 6>( vec2f( -1.0, -1.0 ), vec2f( 1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, 1.0 ) )[ vertex_index % 6u ];
	let smallest = MIN_PIXELS * 0.5 * bubbles.pixel_angle * distance;
	let size = max( radius, smallest );
	let coverage = saturate( radius / smallest );
	let forward = to_camera / distance;
	var side = cross( forward, vec3f( 0.0, 1.0, 0.0 ) );
	if ( dot( side, side ) < 1e-6 ) {
		side = vec3f( 1.0, 0.0, 0.0 );
	}
	side = normalize( side );
	let up = cross( side, forward );
	out.uv = corner * QUAD_MARGIN;
	out.position = frame.view_proj * vec4f( to_camera + ( side * out.uv.x + up * out.uv.y ) * size, 1.0 );

	// the light on its rim: the sun (bent into the water, through the caustics pattern and the
	// cloud shadow) and the sky, dimmed by the water above it, brightened like the water's own
	// glow (ocean.under.z); seen through the water, dimmed along the way (each colour by its own
	// amount, as the fog does)
	let P0 = vec3f( frame.cam_pos.x * 0.001, frame.cam_pos.y * 0.001 + ATMO_RG, frame.cam_pos.z * 0.001 );
	let sun = frame.sun_illum * atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, lut_sampler );
	let extinction = water_extinction() * ocean.shore7.z;
	let sun_height = max( frame.sun_dir.y, 0.0 );
	let from_sun = sun * cloud_shadow( world, frame.sun_dir ) * sun_height * exp( -extinction / max( sun_height, 0.2 ) * depth ) * caustics_light( world );
	let from_sky = irradiance[ 0 ].rgb * PI * exp( -extinction * depth );
	let light = ( from_sun + from_sky ) / PI * ocean.under.z * bubbles.rim;
	let through = exp( -water_extinction() * ocean.shore7.y * distance );
	out.light = vec4f( light * through, place.fade * coverage );
	// small bubbles stay round, big ones give more and more
	let give = 0.15 + 0.85 * smoothstep( 0.001, 0.018, radius );
	let radius_pixels = size / max( bubbles.pixel_angle * distance, 1e-6 );
	out.shape = vec4f( give, place.angle, radius_pixels, hash_to_unit( pcg3d( vec3u( instance, 3u, 77u ) ) ).x );
	return out;
}

@fragment
fn fs_main( in : BubbleOut ) -> @location( 0 ) vec4f {
	// 1. the shape: a round bubble, looked up in places moved about by a smooth noise (a few slow
	// sine waves across it, different for every bubble and drifting with time). Moving the places moves
	// the outline, the rim, the highlight and the lens together
	let give = in.shape.x;
	let amount = give * bubbles.warp;
	let phase = in.shape.y;
	let own = in.shape.w * 40.0;
	var p = in.uv;
	p += amount * 0.17 * sin( p.yx * vec2f( 1.6, 1.3 ) + vec2f( own, own * 1.7 ) + vec2f( 0.7, -0.6 ) * phase );
	p += amount * 0.045 * sin( p.yx * vec2f( 3.4, 2.9 ) + vec2f( own * 2.3, own * 3.1 ) + vec2f( -0.9, 1.1 ) * phase );
	// and it swings between long and wide, along a line that slowly turns
	let along = vec2f( cos( own + phase * 0.2 ), sin( own + phase * 0.2 ) );
	p += along * dot( p, along ) * amount * 0.25 * sin( phase * 0.8 + own );
	// flattened top to bottom
	let flatten = 0.3 * give;
	let squashed = vec2f( p.x, p.y * ( 1.0 + flatten ) + flatten * 0.2 );
	let r = length( squashed );
	// a pixel's width across it (for a smooth outline), measured before any pixel is discarded
	let soft = fwidth( r );
	if ( pixel_under_water( in.position.xy ) <= 0.0 ) {
		discard;
	}
	let edge = 0.95;
	let inside = 1.0 - smoothstep( edge - soft, edge + soft, r );
	if ( inside <= 0.0 ) {
		discard;
	}
	let rr = saturate( r / edge );

	// the scene behind, seen through it: the middle of the bubble shows the scene from the
	// opposite side, so it is upside down and a little magnified; toward the rim it bends further
	let size = vec2f( textureDimensions( backdrop ) );
	let down = vec2f( 1.0, -1.0 );   // (the quad's y goes up, the picture's down)
	let centre = in.position.xy - in.uv * down * in.shape.z;
	let bend = 1.0 + bubbles.refraction * ( 0.6 + 0.8 * rr * rr );
	let look = centre - squashed * down * in.shape.z * bend;
	let behind = textureLoad( backdrop, clamp( vec2i( look ), vec2i( 0 ), vec2i( size ) - 1 ), 0 ).rgb;

	// the rim: light glancing off the edge reflects almost entirely (a silvery ring), brightest
	// at the very edge and falling off sharply inward (rim_sharpness); a highlight toward the
	// top, where the light comes from
	let rim = exp( -( 1.0 - rr ) * bubbles.rim_sharpness );
	let spot_at = vec2f( -0.3, 0.45 );
	let spot = exp( -dot( squashed - spot_at, squashed - spot_at ) * bubbles.spot_sharpness );
	let shine = in.light.rgb * ( 2.5 * rim + 12.0 * spot );
	// a little of the light behind is lost toward the rim (it reflects away instead)
	var colour = behind * ( 1.0 - 0.5 * rim ) + shine;
	// a bubble only a few pixels across shows no lens, just a sparkle: its rim and highlight
	// averaged over it (the rim's exp falloff averages 2 / rim_sharpness over the disc, the
	// highlight's 1 / spot_sharpness), so a far bubble is as bright overall as a near one
	let average = 2.5 * 2.0 / max( bubbles.rim_sharpness, 1.0 ) + 12.0 / max( bubbles.spot_sharpness, 1.0 );
	let tiny = 1.0 - saturate( ( in.shape.z - 1.5 ) / 6.0 );
	colour = mix( colour, behind + in.light.rgb * average, tiny );
	let a = inside * in.light.a;
	// premultiplied: the bubble where it covers, the scene behind showing through the rest
	return vec4f( colour * a, a );
}
