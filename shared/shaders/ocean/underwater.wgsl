// ---------------------------------------------------------------------------
// Underwater fog (island/ocean.js, encodeUnderwater): full screen, after the water surface and
// before the clouds, only while the camera is near or under the water. Each pixel whose view ray
// starts under the water (ocean/water_level.wgsl) gets the water between the camera and whatever
// it sees (seabed, rocks, the surface from below): light lost along the way, red first, and the
// water's own glow scattered in, lighter toward the surface and darker toward the bottom
// (ocean/water_medium.wgsl, the same water as seen from above).
// The seabed is also darkened by the water above it (sunlight reaching it lost colour on the way
// down). A thin dark meniscus line marks where the surface cuts across the lens.
// God rays: shafts of sunlight in the water, from the same light pattern as the caustics on the
// seabed (lib/caustics.wgsl). The view ray is stepped through the first RAY_DISTANCE metres; at
// each step the pattern is looked up where that point's sunlight came through the surface. The
// pattern averages 1, so the shafts only move the sun's glow around (brighter in the shafts,
// darker between them), they never add light overall. Blurrier deeper down.
// Pixels above the water are left alone (discarded).
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include ocean/ocean_params.wgsl
// #include ocean/water_medium.wgsl
// #include ocean/water_level.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> ocean : OceanRender;
@group( 0 ) @binding( 2 ) var scene_colour : texture_2d<f32>;     // the scene with the water drawn (a copy)
@group( 0 ) @binding( 3 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 4 ) var<storage, read> water_level : array<vec4f, 2>;
@group( 0 ) @binding( 5 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var lut_sampler : sampler;
@group( 0 ) @binding( 7 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 8 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var<uniform> caustics : CausticsParams;   // lib/caustics.wgsl
@group( 0 ) @binding( 10 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 11 ) var caustics_sampler : sampler;

const SKY_PATH : f32 = 1e4;   // metres of water assumed where nothing was drawn
const RAY_DISTANCE : f32 = 40.0;   // metres along the view the god rays are stepped through
const RAY_STEPS : i32 = 24;

// The god rays seen along view direction rd, through `path` metres of water from the camera:
// the sun's glow at each step, times how far the light pattern there is above or below its
// average, dimmed by the water back to the camera. Each pixel starts its steps a little
// differently (a fixed dither), which hides the steps.
fn god_rays( pixel : vec2f, rd : vec3f, path : f32, surface : f32, sun : vec3f, sky_irradiance : vec3f ) -> vec3f {
	let sigma = water_extinction() * ocean.shore7.y;
	let distance = min( path, RAY_DISTANCE );
	let step = distance / f32( RAY_STEPS );
	let dither = fract( 52.9829189 * fract( 0.06711056 * pixel.x + 0.00583715 * pixel.y ) );
	// the sunlight's direction in the water, and looking back along it is brightest
	let into_water = refract( -frame.sun_dir, vec3f( 0.0, 1.0, 0.0 ), 1.0 / 1.33 );
	let along = into_water.xz / max( -into_water.y, 0.05 );
	let phase = 4.0 * PI * phase_hg( dot( rd, -into_water ), WATER_FORWARD_SCATTER );
	var sum = vec3f( 0.0 );
	for ( var i = 0; i < RAY_STEPS; i++ ) {
		let t = ( f32( i ) + dither ) * step;
		let point = frame.cam_pos + rd * t;
		let depth = surface - point.y;
		if ( depth <= 0.0 ) {
			continue;
		}
		// where this point's sunlight came through the surface, and the pattern there (blurrier deeper)
		let entry = point.xz - along * depth;
		let lod = ocean.shore7.w + depth * 0.25;
		let pattern = textureSampleLevel( caustics_map, caustics_sampler, caustics_uv( entry ), lod ).r;
		// none right under the surface, full a little deeper
		let shaft = ( pattern - 1.0 ) * smoothstep( 0.0, 0.3, depth );
		let glow = water_light_at( sun, sky_irradiance, depth ).from_sun;
		sum += glow * shaft * exp( -sigma * t );
	}
	return sum * sigma * step * phase * ocean.under.z * ocean.under.w;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

@fragment
fn fs_main( @builtin( position ) position : vec4f ) -> @location( 0 ) vec4f {
	// how far under the water this pixel's ray starts, and how wide a pixel is in those units
	// (for a meniscus line a couple of pixels thick); measured before any pixel is discarded
	let under = pixel_under_water( position.xy );
	let line_width = max( fwidth( under ), 1e-6 ) * 1.5;
	if ( under < -line_width ) {
		discard;
	}
	let pixel = vec2i( position.xy );
	var colour = textureLoad( scene_colour, pixel, 0 ).rgb;

	if ( under > 0.0 ) {
		// what the ray hits, and how far away (where nothing was drawn, past the edge of the
		// terrain, the water simply goes on)
		let depth = textureLoad( scene_depth, pixel, 0 );
		let ndc = vec2f( position.x / frame.resolution.x * 2.0 - 1.0, 1.0 - position.y / frame.resolution.y * 2.0 );
		let far_point = frame.inv_view_proj * vec4f( ndc, 1e-6, 1.0 );
		let rd = normalize( far_point.xyz / far_point.w );
		var path = SKY_PATH;
		var end_height = frame.cam_pos.y + rd.y * SKY_PATH;
		if ( depth > 0.0 ) {
			let q = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
			let rel = q.xyz / q.w;
			path = length( rel );
			end_height = frame.cam_pos.y + rel.y;
		} else {
			colour = vec3f( 0.0 );
		}
		// depths under the surface (the surface taken as level at the camera's water height)
		let surface = water_level[ 0 ].x;
		let camera_depth = max( surface - frame.cam_pos.y, 0.0 );
		let end_depth = clamp( surface - end_height, 0.0, 200.0 );

		// the sun and sky at the surface above us
		let P0 = vec3f( frame.cam_pos.x * 0.001, frame.cam_pos.y * 0.001 + ATMO_RG, frame.cam_pos.z * 0.001 );
		let sun = frame.sun_illum * atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, lut_sampler ) * cloud_shadow( frame.cam_pos, frame.sun_dir );
		let sky_irradiance = irradiance[ 0 ].rgb;

		// the seabed (or rock) was lit by light that came down through the water above it (the
		// surface itself, seen from below, is at depth 0 and keeps its light)
		if ( depth > 0.0 ) {
			colour = water_seabed_light( colour, end_depth );
		}
		// the water between the camera and it: light lost, the water's glow added (brighter
		// toward the surface, darker toward the bottom)
		colour = water_fog( colour, rd, camera_depth, path, sun, sky_irradiance, ocean.shore7.y, ocean.under.z );
		// the shafts of sunlight
		if ( ocean.under.w > 0.0 && frame.sun_dir.y > 0.0 ) {
			colour = max( colour + god_rays( position.xy, rd, path, surface, sun, sky_irradiance ), vec3f( 0.0 ) );
		}
	}

	// the meniscus: a thin dark line where the surface crosses the lens
	let line = 1.0 - smoothstep( 0.0, line_width, abs( under ) );
	colour *= 1.0 - 0.75 * line;
	return vec4f( colour, 1.0 );
}
