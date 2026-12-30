// ---------------------------------------------------------------------------
// Lens flare of the sun, as a natural photo lens makes it. Drawn at half the screen's size (it is all
// soft) and added to the picture by tonemap.wgsl. Run by shared/lens_flare.js:
//	cs_sun           once a frame, one thread: where the sun is on the screen, and how much of it shows
//	                 past leaves, hills and clouds. Follows changes over a moment, so nothing pops
//	fs_main          the flare: a glow, a streak, a starburst, circles in a row through the middle of
//	                 the picture (reflections between the pieces of glass), a ring and a thin veil
// Edge flash: near the edge of the picture the glow gets brighter and larger and smears along the
// edge, then fades once the sun is well outside. What covers the sun there is not known; the nearest
// place on the screen stands in for it.
//
// Places are measured from the middle of the screen, in screen heights.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include lib/cloud_shadow.wgsl

struct FlareSettings {
	amount : f32,        // x everything
	circles : f32,
	streak : f32,
	starburst : f32,
	edge_flash : f32,
	veil : f32,
	jitter : vec2f,      // the small camera move of TAA, in clip space: taken out, or the flare trembles
}

struct Sun {
	place : vec2f,       // on the screen
	shown : f32,         // 0 hidden .. 1 in full view, smoothed over time
	time : f32,          // when this was worked out
	light : vec3f,       // its light into the lens, x shown and the fade outside the picture
	pad0 : f32,
	edges : vec2f,       // how close to a side edge, and to the top or bottom one: 0 .. 1 on the edge
	pad1 : vec2f,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> flare : FlareSettings;
@group( 0 ) @binding( 2 ) var<storage, read_write> sun_out : Sun;          // cs_sun
@group( 0 ) @binding( 3 ) var<storage, read> sun : Sun;                    // the drawing
@group( 0 ) @binding( 4 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 5 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 7 ) var lut_sampler : sampler;
@group( 0 ) @binding( 8 ) var<storage, read> water_level : array<vec4f, 2>;   // [ 1 ]: -, depth of the camera, -, 1 when valid

const SAMPLES : i32 = 32;
const SUN_SIZE : f32 = 0.011;        // the part of the sky looked at round the sun
const FOLLOW_TIME : f32 = 0.09;      // seconds to follow most of a change
const FADE_OUTSIDE : f32 = 0.5;      // how far outside the picture the sun still makes a flare
const EDGE_REACH : f32 = 0.3;        // how far from an edge the flash begins

@compute @workgroup_size( 1 )
fn cs_sun() {
	let before = sun_out;
	let size = vec2f( textureDimensions( scene_depth ) );
	let half_size = vec2f( size.x / size.y, 1.0 ) * 0.5;
	var now : Sun;
	now.time = frame.time;
	now.place = before.place;
	var target_shown = 0.0;
	var fade = 0.0;
	let clip = frame.view_proj * vec4f( frame.sun_dir, 0.0 );
	if ( clip.w > 0.02 && frame.sun_dir.y > -0.02 ) {
		now.place = ( clip.xy / clip.w - flare.jitter ) * vec2f( 1.0, -1.0 ) * half_size;
		// + outside the picture
		let past_edge = abs( now.place ) - half_size;
		fade = 1.0 - smoothstep( 0.0, FADE_OUTSIDE, max( past_edge.x, past_edge.y ) );
		now.edges = 1.0 - smoothstep( vec2f( 0.0 ), vec2f( EDGE_REACH ), abs( past_edge ) );
		if ( fade > 0.0 ) {
			let seen = clamp( now.place, -half_size + SUN_SIZE, half_size - SUN_SIZE );
			for ( var i = 0; i < SAMPLES; i++ ) {
				let angle = f32( i ) * 2.39996;
				let spot = seen + vec2f( cos( angle ), sin( angle ) ) * sqrt( ( f32( i ) + 0.5 ) / f32( SAMPLES ) ) * SUN_SIZE;
				let texel = vec2i( ( spot / half_size * 0.5 + 0.5 ) * size );
				// (depth 0 = nothing there but the sky)
				target_shown += select( 0.0, 1.0, textureLoad( scene_depth, clamp( texel, vec2i( 0 ), vec2i( size ) - 1 ), 0 ) <= 0.0 );
			}
			target_shown *= cloud_shadow( frame.cam_pos, frame.sun_dir ) / f32( SAMPLES );
		}
	}
	let passed = clamp( frame.time - before.time, 0.0, 0.5 );
	now.shown = mix( target_shown, before.shown, exp( -passed / FOLLOW_TIME ) );
	// none under the water
	var above = 1.0;
	if ( water_level[ 1 ].w > 0.5 ) {
		above = 1.0 - smoothstep( 0.0, 0.2, water_level[ 1 ].y );
	}
	let camera = vec3f( 0.0, ATMO_RG + max( frame.cam_pos.y, 0.0 ) * 0.001, 0.0 );
	now.light = frame.sun_illum * atmo_transmittance_to_sun( camera, frame.sun_dir, transmittance_lut, lut_sampler ) * now.shown * fade * above * flare.amount;
	sun_out = now;
}

struct FlareOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) place : vec2f,
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> FlareOut {
	var out : FlareOut;
	out.position = fullscreen_position( vertex_index );
	out.place = vec2f( out.position.x * frame.resolution.x / frame.resolution.y, -out.position.y ) * 0.5;
	// no sun: draw nothing
	if ( max( sun.light.r, sun.light.g ) < 1e-3 ) {
		out.position = vec4f( 2.0, 2.0, 0.0, 1.0 );
	}
	return out;
}

// One circle of the row: where along the line through the middle (0 = the middle, -1 = the sun, + the
// other side), its size, how soft its edge is, its brightness and its colour.
struct Circle {
	at : f32,
	size : f32,
	soft : f32,
	bright : f32,
	tint : vec3f,
}

const CIRCLES = array<Circle, 11>(
	Circle( -0.55, 0.022, 0.35, 0.55, vec3f( 1.0, 0.75, 0.5 ) ),
	Circle( -0.35, 0.034, 0.2, 0.65, vec3f( 1.0, 0.5, 0.45 ) ),
	Circle( -0.18, 0.012, 0.5, 0.6, vec3f( 0.5, 0.9, 1.0 ) ),
	Circle( 0.22, 0.05, 0.6, 0.22, vec3f( 0.6, 1.0, 0.7 ) ),
	Circle( 0.45, 0.066, 0.16, 0.34, vec3f( 0.45, 0.95, 0.65 ) ),
	Circle( 0.62, 0.018, 0.4, 0.5, vec3f( 1.0, 0.85, 0.4 ) ),
	Circle( 0.8, 0.028, 0.3, 0.45, vec3f( 0.55, 0.65, 1.0 ) ),
	Circle( 1.05, 0.085, 0.7, 0.16, vec3f( 0.8, 0.55, 1.0 ) ),
	Circle( 1.25, 0.11, 0.12, 0.2, vec3f( 0.5, 0.7, 1.0 ) ),
	Circle( 1.6, 0.05, 0.3, 0.2, vec3f( 1.0, 0.6, 0.75 ) ),
	Circle( 2.1, 0.19, 0.16, 0.15, vec3f( 0.6, 0.95, 0.85 ) ),
);

// How far out a point is in the lens opening's shape, 1 = on its edge: 8 blades, nearly round.
fn opening_distance( p : vec2f ) -> f32 {
	let part = PI / 4.0;
	let angle = atan2( p.y, p.x ) + 0.3;
	let within = angle - part * floor( angle / part ) - part * 0.5;
	return length( p ) * mix( 1.0, cos( within ) / cos( part * 0.5 ), 0.55 );
}

fn circle_light( circle : Circle, place : vec2f, grow : f32 ) -> vec3f {
	let middle = -sun.place * circle.at;
	let size = circle.size * grow;
	let from_middle = ( place - middle ) / size;
	if ( dot( from_middle, from_middle ) > 1.8 ) {
		return vec3f( 0.0 );
	}
	// glass bends the colours a little differently: red larger, blue smaller
	let out = vec3f( opening_distance( from_middle ) ) / vec3f( 1.035, 1.0, 0.965 );
	let inside = 1.0 - smoothstep( vec3f( 1.0 - circle.soft ), vec3f( 1.0 ), out );
	// brighter toward the rim, more so on the sharp ones
	let rim = smoothstep( vec3f( 0.55 ), vec3f( 0.95 ), out ) * ( 1.0 - circle.soft );
	// toward the edges of the picture the lens barrel cuts a side off
	let cut = length( from_middle + middle * 0.75 );
	let whole = 1.0 - smoothstep( 1.05, 1.25, cut );
	return inside * ( 0.55 + 0.75 * rim ) * whole * circle.bright * circle.tint;
}

// Uneven light around the sun by angle, 0 .. 1: smooth noise round a circle of `count` places.
fn ray_noise( turn : f32, count : f32, seed : u32 ) -> f32 {
	let at = turn * count;
	let first = floor( at );
	let a = hash_to_unit( pcg3d( vec3u( u32( first ) % u32( count ), seed, 5u ) ) ).x;
	let b = hash_to_unit( pcg3d( vec3u( u32( first + 1.0 ) % u32( count ), seed, 5u ) ) ).x;
	let f = at - first;
	return mix( a, b, f * f * ( 3.0 - 2.0 * f ) );
}

@fragment
fn fs_main( in : FlareOut ) -> @location( 0 ) vec4f {
	let from_sun = in.place - sun.place;
	let away = length( from_sun );
	let flash = sun.edges * flare.edge_flash;
	let strongest = max( flash.x, flash.y );
	var light = vec3f( 0.0 );

	// 1. the glow; near an edge larger, brighter and smeared along it
	let smear = vec2f( 1.0 + flash.y * 2.2, 1.0 + flash.x * 2.2 ) * ( 1.0 + strongest * 0.4 );
	light += exp( -length( from_sun / smear ) * 8.0 ) * 0.05 * ( 1.0 + strongest * 2.4 );
	// and a soft band of light hugging the edge itself, warm outside, for the flash
	let half_size = vec2f( 0.5 * frame.resolution.x / frame.resolution.y, 0.5 );
	let to_edge = abs( sign( sun.place ) * half_size - in.place );
	let band_side = flash.x * flash.x * exp( -to_edge.x * 11.0 ) * exp( -from_sun.y * from_sun.y * 4.0 );
	let band_top = flash.y * flash.y * exp( -to_edge.y * 11.0 ) * exp( -from_sun.x * from_sun.x * 4.0 );
	light += ( band_side + band_top ) * 0.26 * vec3f( 1.0, 0.86, 0.68 );

	// 2. the streak
	light += vec3f( 0.55, 0.7, 1.0 ) * exp( -abs( from_sun.y ) * 220.0 ) * exp( -abs( from_sun.x ) * 2.5 ) * 0.03 * flare.streak;

	// 3. the starburst: light bent round the 8 blades of the opening, and finer uneven rays. They
	// change as leaves cover parts of the sun
	if ( away < 0.7 && flare.starburst > 0.0 ) {
		let turn = fract( atan2( from_sun.y, from_sun.x ) / ( 2.0 * PI ) + 1.0 );
		let blades = pow( abs( cos( ( turn * 2.0 * PI + 0.3 ) * 8.0 ) ), 24.0 );
		let shift = sun.shown * 1.5;
		let uneven = ray_noise( fract( turn + shift * 0.01 ), 37.0, 1u ) * 0.6 + ray_noise( turn, 113.0, 2u ) * 0.4;
		let fine = pow( ray_noise( fract( turn - shift * 0.02 + 1.0 ), 190.0, 3u ), 3.0 );
		let rays = blades * exp( -away * 11.0 ) * ( 0.35 + 0.65 * uneven ) + fine * exp( -away * 16.0 ) * 0.7;
		// red reaches further out than blue
		let spread = exp( -away * vec3f( 0.0, 1.2, 2.6 ) );
		light += rays * spread * smoothstep( 0.0, 0.03, away ) * ( 1.0 - smoothstep( 0.5, 0.7, away ) ) * 0.075 * flare.starburst;
	}

	// 4. the circles, a little larger as the sun nears the edge
	if ( flare.circles > 0.0 ) {
		var circles = vec3f( 0.0 );
		let grow = 1.0 + strongest * 0.25;
		for ( var i = 0; i < 11; i++ ) {
			circles += circle_light( CIRCLES[ i ], in.place, grow );
		}
		// 5. the ring, with a rainbow edge
		let ring = ( length( in.place + sun.place * 0.3 ) - vec3f( 0.43, 0.42, 0.41 ) ) * 22.0;
		circles += vec3f( 0.6, 0.7, 0.9 ) * exp( -ring * ring ) * 0.18 * smoothstep( 0.0, 0.5, length( sun.place ) );
		light += circles * 0.012 * flare.circles;
	}

	// 6. the veil: stray light inside the lens, all over the picture, thicker toward the sun
	light += vec3f( 1.0, 0.95, 0.86 ) * ( 0.0012 + 0.006 * exp( -away * 1.8 ) ) * flare.veil;

	return vec4f( light * sun.light, 1.0 );
}
