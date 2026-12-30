// ---------------------------------------------------------------------------
// Volumetric cloud model (ported from Cloudscape; Schneider / Guerrilla 2015 and Nubis 2017
// style). Shared by the cloud passes (clouds/cloud_march.wgsl). Units: kilometres, with the
// world origin on the sea at the island's centre and the planet centre at ( 0, -ATMO_RG, 0 ).
//
// A shader that includes this file must declare these bindings (any binding numbers):
//	clouds         : CloudParams uniform (the settings, packed in island/clouds.js)
//	shape_noise    : texture_3d<f32>   base shape: r = Perlin-Worley, gba = cell noise fbm at 3 frequencies
//	detail_noise   : texture_3d<f32>   erosion: rgb = cell noise fbm at 3 frequencies
//	weather_map    : texture_2d<f32>   r = coverage, g = cloud type
//	curl_map       : texture_2d<f32>   rgb = curl offset (turbulence)
//	noise_sampler  : sampler           linear, repeat, mipmapped
// and the atmosphere's: frame, transmittance_lut, multiscatter_lut, lut_sampler, irradiance.
// ---------------------------------------------------------------------------

const WEATHER_SCALE : f32 = 45.0;    // km per tile of the weather map
const SHAPE_RES : f32 = 128.0;       // texels per side of the shape noise (island/clouds.js SHAPE_SIZE)
const DETAIL_RES : f32 = 64.0;       // texels per side of the detail noise (island/clouds.js DETAIL_SIZE)
const CURL_SCALE : f32 = 2.5;        // km per tile of the curl noise

struct CloudParams {
	prev_view_proj : mat4x4f,     // last frame's camera-relative view * projection (temporal reprojection)
	prev_cam_pos : vec3f,         // last frame's camera position (km)
	reset : f32,                  // 1: ignore the history this frame
	wind : vec3f,                 // how far the clouds have drifted (km)
	steps : f32,                  // raymarch steps through the cloud layer
	wind_dir : vec3f,             // unit: the way the wind blows
	light_steps : f32,            // steps toward the sun for self shadowing
	octave_weights : vec3f,       // detail octave weights (from roughness)
	frame_index : f32,            // frame counter (jitter)
	low_size : vec2f,             // cloud march resolution
	full_size : vec2f,            // screen resolution
	bottom : f32,                 // cloud layer base altitude (km)
	top : f32,                    // cloud layer top altitude (km)
	coverage : f32,               // 0..1
	cloud_type : f32,             // 0 stratus .. 0.5 strato-cumulus .. 1 cumulus
	density : f32,
	erosion : f32,                // how much the detail noise eats into the shapes
	turbulence : f32,             // curl distortion of the detail
	sharpness : f32,              // 0 soft edges .. 1 near-hard surfaces
	shape_scale : f32,            // km per tile of the shape noise
	mid_scale : f32,              // km per tile of the mid detail octave
	fine_scale : f32,             // km per tile of the fine detail octave
	mid_amount : f32,
	fine_amount : f32,
	ambient : f32,                // sky light on the clouds
	crease : f32,                 // dark creases between billows (in-scatter probability)
	cloud_far : f32,              // km: clouds fade out toward this distance
	sun_brightness : f32,         // sunlight on the clouds (x)
	shadow_strength : f32,        // 0..1: how dark the clouds' shadows on the ground are
	multi_scatter : f32,          // 0..1: how much light bounces around inside the clouds
	shaft_strength : f32,         // sun shafts: how much light the cloud shadows take out of the air (0 = off)
	sky_dimming : f32,            // 0..1: how much cloud cover dims the sky light on the ground
	shaft_haze : f32,             // extra haze only the sun shafts see (0 = off)
	pad2 : f32,
	pad3 : f32,
}

// Height in the cloud layer: 0 at the base, 1 at the top (on the curved planet).
fn cloud_height_fraction( W : vec3f ) -> f32 {
	return ( length( W + vec3f( 0.0, ATMO_RG, 0.0 ) ) - ATMO_RG - clouds.bottom ) / ( clouds.top - clouds.bottom );
}

// Coverage and cloud type at a point, from the weather map (drifting with the wind).
fn cloud_weather( W : vec3f ) -> vec2f {
	let w = textureSampleLevel( weather_map, noise_sampler, ( W.xz - clouds.wind.xz * 0.6 ) / WEATHER_SCALE, 0.0 );
	let threshold = 1.0 - clouds.coverage * 1.3;
	let coverage = smoothstep( threshold, threshold + 0.45, w.r );
	let cloud_type = saturate( clouds.cloud_type + ( w.g - 0.5 ) * 0.7 );
	return vec2f( coverage, cloud_type );
}

// Height profile for a cloud type: ( fade in start, fade in end, fade out start, fade out end ).
fn cloud_profile( cloud_type : f32 ) -> vec4f {
	let stratus = vec4f( 0.0, 0.07, 0.12, 0.25 );
	let strato_cumulus = vec4f( 0.0, 0.12, 0.35, 0.55 );
	let cumulus = vec4f( 0.0, 0.10, 0.55, 1.00 );
	if ( cloud_type < 0.5 ) {
		return mix( stratus, strato_cumulus, cloud_type * 2.0 );
	}
	return mix( strato_cumulus, cumulus, cloud_type * 2.0 - 1.0 );
}

fn remap( v : f32, a : f32, b : f32, c : f32, d : f32 ) -> f32 {
	return c + ( v - a ) / ( b - a ) * ( d - c );
}

// The base cloud shape (before erosion). h = height fraction, weather = ( coverage, type ).
fn cloud_base( W : vec3f, h : f32, weather : vec2f, lod : f32 ) -> f32 {
	if ( weather.x <= 0.001 || h < 0.0 || h > 1.0 ) {
		return 0.0;
	}
	let p = W - clouds.wind + clouds.wind_dir * h * 0.6;   // tops lean downwind
	let n = textureSampleLevel( shape_noise, noise_sampler, p / clouds.shape_scale, lod );
	let fbm = dot( n.gba, vec3f( 0.625, 0.25, 0.125 ) );
	var base = remap( n.r, fbm - 1.0, 1.0, 0.0, 1.0 );
	let g = cloud_profile( weather.y );
	base *= smoothstep( g.x, g.y, h ) * ( 1.0 - smoothstep( g.z, g.w, h ) );
	// coverage shrinks toward the top of this type's profile, so clouds dome and taper instead of
	// being the weather map extruded into flat-sided slabs
	let hn = saturate( ( h - g.y ) / max( g.w - g.y, 1e-3 ) );
	let coverage = weather.x * mix( 1.0, 0.5, hn * hn );
	base = remap( base, 1.0 - coverage, 1.0, 0.0, 1.0 ) * coverage;
	return saturate( base );
}

// One erosion stage: the detail noise at this scale eats into the shape. fp = log2 of the pixel
// footprint in km (mip selection). Wispy near the base, billowy above.
fn erode_octave( b : f32, p : vec3f, scale : f32, h : f32, amount : f32, fp : f32 ) -> f32 {
	let lod = clamp( fp + log2( DETAIL_RES / scale ), 0.0, 5.0 );
	let n = dot( textureSampleLevel( detail_noise, noise_sampler, p / scale, lod ).rgb, clouds.octave_weights );
	let m = mix( n, 1.0 - n, saturate( h * 8.0 ) );
	return saturate( remap( b, m * clouds.erosion * amount, 1.0, 0.0, 1.0 ) );
}

// Cheap version for the light samples: mid octave only, no curl.
fn cloud_detail_light( W : vec3f, h : f32, base : f32 ) -> f32 {
	let p = W - clouds.wind * 1.4 + vec3f( 17.3, 5.1, -9.7 );
	return erode_octave( base, p, clouds.mid_scale, h, clouds.mid_amount, -4.0 );
}

// Full detail: the mid octave carves billows out of the shape, then the fine octave carves puffs
// into the billows, both distorted by the curl noise.
fn cloud_detail( W : vec3f, h : f32, base : f32, fp : f32 ) -> f32 {
	var p = W - clouds.wind * 1.4;
	let curl = textureSampleLevel( curl_map, noise_sampler, p.xz / CURL_SCALE, 0.0 ).rgb;
	p += curl * ( clouds.turbulence * 0.18 * ( 1.0 - 0.7 * saturate( h ) ) );
	let b = erode_octave( base, p + vec3f( 17.3, 5.1, -9.7 ), clouds.mid_scale, h, clouds.mid_amount, fp );
	if ( b <= 0.003 ) {
		return 0.0;   // the mid stage already ate it: skip the fine fetch
	}
	return erode_octave( b, p, clouds.fine_scale, h, clouds.fine_amount, fp );
}

// Two-lobe phase: some back scattering, strong forward scattering (silver lining).
fn cloud_phase( c : f32, k : f32 ) -> f32 {
	return mix( phase_hg( c, -0.25 * k ), phase_hg( c, 0.82 * k ), 0.72 );
}

// Phase value of each multiple scattering octave for one view direction (same for the whole ray).
// Octave 0 is single scattering. Each higher octave stands in for light that has bounced more times
// inside the cloud, so it forgets the sun direction: its anisotropy halves, and multi_scatter blends
// it toward even (isotropic) scattering. This is what keeps the side facing away from the sun bright.
fn cloud_octave_phases( cos_theta : f32 ) -> vec4f {
	let isotropic = 1.0 / ( 4.0 * PI );
	let ms = clouds.multi_scatter;
	let p0 = cloud_phase( cos_theta, 1.0 );
	let p1 = mix( cloud_phase( cos_theta, 0.5 ), isotropic, ms * 0.33 );
	let p2 = mix( cloud_phase( cos_theta, 0.25 ), isotropic, ms * 0.67 );
	let p3 = mix( cloud_phase( cos_theta, 0.125 ), isotropic, ms );
	return vec4f( p0, p1, p2, p3 );
}

// Sunlight scattered toward the eye from a point with optical depth od toward the sun.
// Each octave sees half the optical depth of the one before (light that bounced gets through deeper);
// its energy falls off by 0.5, or slower (0.7) with more multi_scatter.
fn cloud_scatter( phases : vec4f, od : f32 ) -> f32 {
	let e = 0.5 + 0.2 * clouds.multi_scatter;
	var light = phases.x * exp( -od );
	light += e * phases.y * exp( -od * 0.5 );
	light += e * e * phases.z * exp( -od * 0.25 );
	light += e * e * e * phases.w * exp( -od * 0.125 );
	return light;
}

// Optical depth toward the sun from a point in the cloud (a few growing steps), for self shadowing.
fn light_optical_depth( W : vec3f, weather : vec2f, sigma : f32 ) -> f32 {
	var optical_depth = 0.0;
	var ds = 0.08;
	var p = W;
	for ( var i = 0; i < 8; i++ ) {
		if ( f32( i ) >= clouds.light_steps ) {
			break;
		}
		p += frame.sun_dir * ds;
		let h = cloud_height_fraction( p );
		if ( h > 1.0 || h < 0.0 ) {
			break;
		}
		let b = cloud_base( p, h, weather, 1.0 );
		if ( b > 0.0 ) {
			if ( i < 2 ) {
				optical_depth += cloud_detail_light( p, h, b ) * ds;
			} else {
				optical_depth += b * 0.8 * ds;
			}
		}
		ds *= 1.8;
	}
	return optical_depth * sigma;
}

// The clouds along a view ray, cheaply (for the reflection cube: a fixed number of steps, the
// light detail octave only): rgb = cloud light (with the air in front of it), a = transmittance.
// cam in km.
fn cloud_sky( cam : vec3f, rd : vec3f, steps : i32 ) -> vec4f {
	if ( clouds.coverage <= 0.0 ) {
		return vec4f( 0.0, 0.0, 0.0, 1.0 );
	}
	let P0 = cam + vec3f( 0.0, ATMO_RG, 0.0 );
	let r0 = length( P0 );
	let inner = ray_sphere2( P0, rd, ATMO_RG + clouds.bottom );
	let outer = ray_sphere2( P0, rd, ATMO_RG + clouds.top );
	var t0 = 0.0;
	var t1 = outer.y;
	if ( r0 < ATMO_RG + clouds.bottom ) {
		t0 = inner.y;
	}
	t1 = min( t1, clouds.cloud_far );
	if ( t1 <= t0 || t0 < 0.0 ) {
		return vec4f( 0.0, 0.0, 0.0, 1.0 );
	}
	let dt = ( t1 - t0 ) / f32( steps );
	let cos_theta = dot( rd, frame.sun_dir );
	let phases = cloud_octave_phases( cos_theta );
	let sigma = 45.0 * clouds.density;
	var colour = vec3f( 0.0 );
	var T = 1.0;
	var distance_sum = 0.0;
	var weight_sum = 0.0;
	for ( var i = 0; i < steps; i++ ) {
		if ( T < 0.02 ) {
			break;
		}
		let t = t0 + ( f32( i ) + 0.5 ) * dt;
		let W = cam + rd * t;
		let h = cloud_height_fraction( W );
		let weather = cloud_weather( W );
		let base = cloud_base( W, h, weather, 2.0 );
		if ( base <= 0.0 ) {
			continue;
		}
		let dens = cloud_detail_light( W, h, base ) * ( 1.0 - smoothstep( clouds.cloud_far * 0.6, clouds.cloud_far, t ) );
		if ( dens <= 0.002 ) {
			continue;
		}
		let od = light_optical_depth( W, weather, sigma );
		let sun_light = frame.sun_illum * clouds.sun_brightness * atmo_transmittance_to_sun( W + vec3f( 0.0, ATMO_RG, 0.0 ), frame.sun_dir, transmittance_lut, lut_sampler );
		let beer = cloud_scatter( phases, od );
		let ambient = mix( irradiance[ 0 ].rgb * 0.55, irradiance[ 1 ].rgb, saturate( h ) ) * clouds.ambient;
		let a = 1.0 - exp( -dens * sigma * dt );
		colour += T * ( sun_light * beer + ambient ) * a;
		distance_sum += T * a * t;
		weight_sum += T * a;
		T *= 1.0 - a;
	}
	if ( weight_sum > 0.0 ) {
		let air = atmo_integrate( P0, rd, distance_sum / weight_sum, frame.sun_dir, frame.sun_illum, frame.haze, 6, transmittance_lut, multiscatter_lut, lut_sampler );
		colour = colour * air.transmittance + air.radiance * ( 1.0 - T );
	}
	return vec4f( colour, T );
}
