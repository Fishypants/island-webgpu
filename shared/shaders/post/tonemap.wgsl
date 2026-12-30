// ---------------------------------------------------------------------------
// Final pass: HDR scene to the screen, through the lens.
// Auto exposure from the light reaching the ground (sky irradiance + direct sun,
// no GPU readback), opened up under the water (ocean_render.wgsl cs_water_level),
// plus the manual EV offset and the eye adaptation (post/eye_adaptation.wgsl), then ACES tone mapping and sRGB.
// Same exposure model as Cloudscape.
//
// The lens effects are Cloudscape's too (settings: shared/lens.js; a page that does not use them has
// them off): distortion, chromatic aberration, bloom (made by post/bloom.wgsl), lens flare (made by
// post/flare.wgsl), vignette, sharpening, contrast and a letterbox. Saturation is new here, and so is the
// water left on the lens after coming up out of the sea (post/lens_water.wgsl). Under the water there is no flare.
//
// The exposure is the same for the whole picture, so it is worked out in the vertex shader:
// once per corner instead of once per pixel.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include post/lens_water.wgsl

struct Lens {
	on : f32,             // 0 = no lens effects
	bloom : f32,
	flare : f32,
	distortion : f32,
	aberration : f32,
	vignette : f32,
	contrast : f32,       // 1 = unchanged
	sharpen : f32,
	letterbox : f32,      // 1 = black bars, down to a 2.39:1 picture
	saturation : f32,     // 1 = unchanged
	desaturate_brights : f32,   // 0 = the same everywhere .. 1 = the brightest parts lose all colour
	water : f32,          // how much water is on the lens after surfacing
	water_time : f32,     // seconds until it is gone
	pad0 : f32,
	pad1 : f32,
	pad2 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var hdr_scene : texture_2d<f32>;
@group( 0 ) @binding( 2 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 3 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var lut_sampler : sampler;
@group( 0 ) @binding( 5 ) var<storage, read> water_level : array<vec4f, 4>;   // [ 1 ]: underwater exposure, [ 2 ]: when the camera went under and came up (ocean/water_level.wgsl)
@group( 0 ) @binding( 6 ) var<uniform> lens : Lens;
@group( 0 ) @binding( 7 ) var bloom_map : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var flare_map : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var<storage, read> eye_state : vec4f;   // .x: eye adaptation in stops, 0 without it

const LUMINANCE : vec3f = vec3f( 0.2126, 0.7152, 0.0722 );
const LETTERBOX_ASPECT : f32 = 2.39;

struct ScreenOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) @interpolate( flat ) exposure : f32,
	@location( 1 ) uv : vec2f,       // 0 .. 1 from the top left
	@location( 2 ) @interpolate( flat ) surfaced : f32,   // seconds since the camera came up out of the water, -1 = the lens is dry
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> ScreenOut {
	var out : ScreenOut;
	out.position = fullscreen_position( vertex_index );
	out.uv = vec2f( out.position.x, -out.position.y ) * 0.5 + 0.5;
	// illuminance on flat ground: sky + direct sun
	let illuminance = atmo_ground_light( irradiance[ 0 ].rgb, frame.sun_dir, frame.sun_illum, transmittance_lut, lut_sampler );
	out.exposure = min( 2.8 / pow( max( dot( illuminance, LUMINANCE ), 1e-5 ), 0.78 ), 60.0 ) * exp2( frame.exposure_ev + eye_state.x );
	// under the water: open up as the light fades with depth
	if ( water_level[ 1 ].w > 0.5 ) {
		out.exposure *= water_level[ 1 ].x;
	}
	out.surfaced = -1.0;
	let crossing = water_level[ 2 ];
	if ( crossing.y > 0.0 && crossing.z < 0.5 && lens.water > 0.0 && frame.time - crossing.y < lens.water_time ) {
		out.surfaced = max( frame.time - crossing.y, 0.0 );
	}
	return out;
}

// One reading for scene_at: the light squeezed into 0 .. 1, so the sun leaves no dark rings round it.
fn squeezed( texel : vec2f, exposure : f32 ) -> vec3f {
	let colour = max( textureSampleLevel( hdr_scene, lut_sampler, texel / vec2f( textureDimensions( hdr_scene ) ), 0.0 ).rgb * exposure, vec3f( 0.0 ) );
	return colour / ( 1.0 + colour );
}

// The scene at a place between its pixels. The plain way (bilinear) is softer the further the place
// is from a pixel's middle: with the picture bent, that shows as faint bands across it. A bicubic
// (Catmull-Rom) curve through the 4 nearest pixels each way stays evenly sharp. Read in 5 places
// instead of 16, by letting the sampler blend neighbours (Jimenez 2016).
fn scene_at( uv : vec2f, exposure : f32 ) -> vec3f {
	let place = uv * vec2f( textureDimensions( hdr_scene ) );
	let middle = floor( place - 0.5 ) + 0.5;
	let f = place - middle;
	// how much each of the 4 pixels counts, both ways
	let w0 = f * ( -0.5 + f * ( 1.0 - 0.5 * f ) );
	let w1 = 1.0 + f * f * ( -2.5 + 1.5 * f );
	let w2 = f * ( 0.5 + f * ( 2.0 - 1.5 * f ) );
	let w3 = f * f * ( -0.5 + 0.5 * f );
	// the two in the middle as one reading between them
	let w12 = w1 + w2;
	let p12 = middle + w2 / w12;
	let p0 = middle - 1.0;
	let p3 = middle + 2.0;
	var total = squeezed( p12, exposure ) * w12.x * w12.y;
	total += squeezed( vec2f( p12.x, p0.y ), exposure ) * w12.x * w0.y;
	total += squeezed( vec2f( p0.x, p12.y ), exposure ) * w0.x * w12.y;
	total += squeezed( vec2f( p3.x, p12.y ), exposure ) * w3.x * w12.y;
	total += squeezed( vec2f( p12.x, p3.y ), exposure ) * w12.x * w3.y;
	// (the 4 corners count for almost nothing and are left out)
	let weight = w12.x * w12.y + w12.x * w0.y + w0.x * w12.y + w3.x * w12.y + w12.x * w3.y;
	let result = clamp( total / weight, vec3f( 0.0 ), vec3f( 0.99995 ) );
	return result / ( 1.0 - result ) / exposure;
}

// Whether the picture is read between its pixels: when it is bent, or smaller than the screen (drawn
// smaller, without TAA to rebuild it).
var<private> between_pixels : bool;

// The scene through the lens. Where every place is the middle of a pixel, the plain reading is exact.
fn bent_scene( uv : vec2f, exposure : f32 ) -> vec3f {
	if ( between_pixels ) {
		return scene_at( uv, exposure );
	}
	return textureSampleLevel( hdr_scene, lut_sampler, uv, 0.0 ).rgb;
}

// How bright a place is on the screen.
fn shown_light( uv : vec2f, exposure : f32 ) -> f32 {
	return dot( aces( bent_scene( uv, exposure ) * exposure ), LUMINANCE );
}

@fragment
fn fs_main( in : ScreenOut ) -> @location( 0 ) vec4f {
	let size = vec2f( textureDimensions( hdr_scene ) );
	between_pixels = lens.distortion > 0.0 || abs( dpdx( in.uv.x ) ) * size.x < 0.999;
	if ( lens.on < 0.5 ) {
		let plain = textureSampleLevel( hdr_scene, lut_sampler, in.uv, 0.0 ).rgb;
		return vec4f( linear_to_srgb( aces( plain * in.exposure ) ), 1.0 );
	}
	let aspect = size.x / size.y;
	let wide = vec2f( aspect, 1.0 );
	let uv = in.uv;
	if ( lens.letterbox > 0.5 && abs( uv.y - 0.5 ) > min( 1.0, aspect / LETTERBOX_ASPECT ) * 0.5 ) {
		return vec4f( 0.0, 0.0, 0.0, 1.0 );
	}
	var place = ( uv - 0.5 ) * wide;

	// 0. water on the glass: shows another place of the picture
	var water : LensWater;
	water.shade = 1.0;
	if ( in.surfaced >= 0.0 ) {
		water = lens_water( place, in.surfaced, lens.water_time, lens.water, u32( water_level[ 2 ].y * 60.0 ) );
		place = clamp( place + water.offset, -0.499 * wide, 0.499 * wide );
		between_pixels = true;
	}

	// 1. distortion: the picture bulges, its corners stay where they are
	let corner = 0.25 * ( aspect * aspect + 1.0 );
	let bent = place * ( 1.0 + lens.distortion * dot( place, place ) ) / ( 1.0 + lens.distortion * corner );
	let bent_uv = bent / wide + 0.5;

	// 2. chromatic aberration: red a little larger, blue a little smaller. 3. bloom, spread the same way
	var colour = vec3f( 0.0 );
	let glow = lens.bloom * 0.12;
	if ( lens.aberration > 0.0 ) {
		let spread = lens.aberration * 0.006;
		let red_uv = bent * ( 1.0 + spread ) / wide + 0.5;
		let blue_uv = bent * ( 1.0 - spread ) / wide + 0.5;
		colour = vec3f( scene_at( red_uv, in.exposure ).r, bent_scene( bent_uv, in.exposure ).g, scene_at( blue_uv, in.exposure ).b );
		if ( glow > 0.0 ) {
			colour += glow * vec3f( textureSampleLevel( bloom_map, lut_sampler, red_uv, 0.0 ).r, textureSampleLevel( bloom_map, lut_sampler, bent_uv, 0.0 ).g, textureSampleLevel( bloom_map, lut_sampler, blue_uv, 0.0 ).b );
		}
	} else {
		colour = bent_scene( bent_uv, in.exposure ) + glow * textureSampleLevel( bloom_map, lut_sampler, bent_uv, 0.0 ).rgb;
	}

	// the film of water between the drops: a soft picture, from 8 places on a spiral
	if ( water.blur > 0.01 ) {
		var soft = vec3f( 0.0 );
		for ( var i = 0; i < 8; i++ ) {
			let turn = f32( i ) * 2.39996;
			let away = vec2f( cos( turn ), sin( turn ) ) * sqrt( ( f32( i ) + 0.5 ) / 8.0 ) * 0.012 * water.blur;
			let soft_colour = textureSampleLevel( hdr_scene, lut_sampler, ( bent + away ) / wide + 0.5, 0.0 ).rgb * in.exposure;
			soft += soft_colour / ( 1.0 + soft_colour );
		}
		soft = min( soft / 8.0, vec3f( 0.99995 ) );
		colour = mix( colour, soft / ( 1.0 - soft ) / in.exposure, saturate( water.blur * 2.0 ) );
	}
	colour *= water.shade;

	// 4. lens flare
	if ( lens.flare > 0.0 ) {
		colour += textureSampleLevel( flare_map, lut_sampler, uv, 0.0 ).rgb;
	}

	// 5. vignette: darker toward the corners
	let edge = dot( uv - 0.5, uv - 0.5 ) * 2.0;
	colour *= mix( 1.0, pow( saturate( 1.0 - edge * 0.75 ), 1.6 ), lens.vignette );

	var mapped = aces( colour * in.exposure );

	// 6. sharpen: after tone mapping, so the sun and bright sky get no rings. A bent picture has rows and
	// columns that fall between its pixels and lost fine detail there: those get more, the others less,
	// or faint bands would show (sharpness that comes and goes)
	var amount = vec2f( lens.sharpen * 1.25 );   // across, down
	if ( lens.distortion > 0.0 ) {
		let f = fract( bent_uv * size - 0.5 );
		let between = 4.0 * f * ( 1.0 - f );
		amount += 0.8 * between * between * between - 0.1;
	}
	amount *= 1.0 - saturate( water.blur * 4.0 );   // not through water
	if ( lens.sharpen > 0.0 || lens.distortion > 0.0 ) {
		let texel = 1.0 / size;
		let here = shown_light( bent_uv, in.exposure );
		let beside = shown_light( bent_uv + vec2f( texel.x, 0.0 ), in.exposure ) + shown_light( bent_uv - vec2f( texel.x, 0.0 ), in.exposure );
		let above = shown_light( bent_uv + vec2f( 0.0, texel.y ), in.exposure ) + shown_light( bent_uv - vec2f( 0.0, texel.y ), in.exposure );
		let detail = dot( clamp( here - vec2f( beside, above ) * 0.5, vec2f( -0.1 ), vec2f( 0.1 ) ), amount );
		mapped *= max( 0.0, 1.0 + detail / max( dot( mapped, LUMINANCE ), 0.03 ) );
	}

	// 7. contrast: an S-curve round middle grey
	var shown = linear_to_srgb( saturate( mapped ) );
	if ( abs( lens.contrast - 1.0 ) > 0.001 ) {
		let low = pow( max( shown, vec3f( 1e-5 ) ), vec3f( lens.contrast ) );
		let high = pow( max( 1.0 - shown, vec3f( 1e-5 ) ), vec3f( lens.contrast ) );
		shown = low / ( low + high );
	}

	// 8. saturation: bright parts can lose colour on top, as highlights do on film
	let light = dot( shown, LUMINANCE );
	let saturation = lens.saturation * ( 1.0 - lens.desaturate_brights * smoothstep( 0.3, 0.9, light ) );
	shown = saturate( mix( vec3f( light ), shown, saturation ) );

	// a tiny bit of noise, so the vignette and sky show no steps
	let noise = hash_to_unit( pcg3d( vec3u( vec2u( in.position.xy ), 91u ) ) ).x;
	return vec4f( shown + ( noise - 0.5 ) / 255.0, 1.0 );
}
