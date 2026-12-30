// ---------------------------------------------------------------------------
// Physically based atmosphere after Hillaire (2020), ported from Cloudscape.
// Provides the scattering medium, phase functions, ray/sphere tests, the
// transmittance LUT mapping and a single function that integrates the sky
// along a ray (in-scattered light + transmittance).
//
// Units are kilometres. Positions are planet-centred: sea level is at radius ATMO_RG.
// World metres convert as: P = world_metres * 0.001 + vec3f( 0.0, ATMO_RG, 0.0 ).
//
// Requires: lib/common.wgsl
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

const ATMO_RG : f32 = 6360.0;   // planet (sea level) radius, km
const ATMO_RT : f32 = 6460.0;   // top of the atmosphere, km
const RAYLEIGH_SCATTER : vec3f = vec3f( 5.802e-3, 13.558e-3, 33.1e-3 );
const MIE_SCATTER : f32 = 3.996e-3;
const OZONE_ABSORB : vec3f = vec3f( 0.650e-3, 1.881e-3, 0.085e-3 );

// Transmittance and multi-scattering LUT sizes (must match the textures made in island/main.js).
const TRANSMITTANCE_LUT_SIZE : vec2f = vec2f( 256.0, 64.0 );
const MULTISCATTER_LUT_SIZE : vec2f = vec2f( 32.0, 32.0 );

struct Medium {
	rayleigh : vec3f,     // Rayleigh scattering coefficient
	mie : f32,            // Mie scattering coefficient (aerosols + haze)
	extinction : vec3f,   // total extinction (scattering + absorption)
}

struct SkySample {
	radiance : vec3f,       // light scattered toward the viewer along the ray
	transmittance : vec3f,  // how much of what lies behind the ray segment gets through
}

// Scattering and extinction at a height above sea level (km).
fn atmo_medium( height_km : f32, haze : f32 ) -> Medium {
	let h = max( height_km, 0.0 );
	let density_rayleigh = exp( -h / 8.0 );
	let density_mie = exp( -h / 1.2 );
	let density_haze = exp( -h / 0.8 ) * haze;
	let density_ozone = max( 0.0, 1.0 - abs( h - 25.0 ) / 15.0 );
	var m : Medium;
	m.rayleigh = RAYLEIGH_SCATTER * density_rayleigh;
	m.mie = MIE_SCATTER * density_mie + 0.012 * density_haze;
	m.extinction = m.rayleigh + vec3f( m.mie * 1.11 ) + OZONE_ABSORB * density_ozone;
	return m;
}

fn phase_rayleigh( cos_theta : f32 ) -> f32 {
	return 3.0 / ( 16.0 * PI ) * ( 1.0 + cos_theta * cos_theta );
}

// Cornette-Shanks Mie phase function.
fn phase_mie( cos_theta : f32, g : f32 ) -> f32 {
	let g2 = g * g;
	let denom = ( 2.0 + g2 ) * pow( max( 1.0 + g2 - 2.0 * g * cos_theta, 1e-4 ), 1.5 );
	return 3.0 / ( 8.0 * PI ) * ( ( 1.0 - g2 ) * ( 1.0 + cos_theta * cos_theta ) ) / denom;
}

// Henyey-Greenstein phase function.
fn phase_hg( cos_theta : f32, g : f32 ) -> f32 {
	let g2 = g * g;
	return ( 1.0 - g2 ) / ( 4.0 * PI * pow( max( 1.0 + g2 - 2.0 * g * cos_theta, 1e-4 ), 1.5 ) );
}

// Both intersection distances of a ray with a sphere at the origin (x = near, y = far).
// Returns ( 1e9, -1e9 ) on a miss.
fn ray_sphere2( ro : vec3f, rd : vec3f, radius : f32 ) -> vec2f {
	let b = dot( ro, rd );
	let lr = length( ro );
	let c = ( lr - radius ) * ( lr + radius );
	var d = b * b - c;
	if ( d < 0.0 ) {
		return vec2f( 1e9, -1e9 );
	}
	d = sqrt( d );
	return vec2f( -b - d, -b + d );
}

// Nearest positive intersection distance with a sphere, or -1 on a miss.
fn ray_sphere( ro : vec3f, rd : vec3f, radius : f32 ) -> f32 {
	let t = ray_sphere2( ro, rd, radius );
	if ( t.y < 0.0 ) {
		return -1.0;
	}
	if ( t.x > 0.0 ) {
		return t.x;
	}
	return t.y;
}

// Transmittance LUT coordinates for a radius r and view cosine mu (Bruneton's mapping).
fn transmittance_uv( r : f32, mu : f32 ) -> vec2f {
	let H = sqrt( ATMO_RT * ATMO_RT - ATMO_RG * ATMO_RG );
	let rho = sqrt( max( ( r - ATMO_RG ) * ( r + ATMO_RG ), 0.0 ) );
	let disc = r * r * ( mu * mu - 1.0 ) + ATMO_RT * ATMO_RT;
	let d = max( 0.0, -r * mu + sqrt( max( disc, 0.0 ) ) );
	let d_min = ATMO_RT - r;
	let d_max = rho + H;
	return vec2f( ( d - d_min ) / max( d_max - d_min, 1e-4 ), rho / H );
}

// Inverse of transmittance_uv: LUT coordinates back to ( r, mu ).
fn transmittance_uv_inverse( uv : vec2f ) -> vec2f {
	let H = sqrt( ATMO_RT * ATMO_RT - ATMO_RG * ATMO_RG );
	let rho = H * uv.y;
	let r = sqrt( rho * rho + ATMO_RG * ATMO_RG );
	let d_min = ATMO_RT - r;
	let d_max = rho + H;
	let d = d_min + uv.x * ( d_max - d_min );
	var mu = 1.0;
	if ( d > 0.0 ) {
		mu = ( H * H - rho * rho - d * d ) / ( 2.0 * r * d );
	}
	return vec2f( r, clamp( mu, -1.0, 1.0 ) );
}

// Transmittance from planet-centred point P toward the sun, with a soft terminator at the horizon.
fn atmo_transmittance_to_sun( P : vec3f, sun_dir : vec3f, transmittance_lut : texture_2d<f32>, lut_sampler : sampler ) -> vec3f {
	let r = length( P );
	let mu = dot( P, sun_dir ) / r;
	let sin_horizon = ATMO_RG / r;
	let mu_horizon = -sqrt( max( 0.0, 1.0 - sin_horizon * sin_horizon ) );
	let visible = smoothstep( mu_horizon - 0.012, mu_horizon + 0.006, mu );
	if ( visible <= 0.0 ) {
		return vec3f( 0.0 );
	}
	return textureSampleLevel( transmittance_lut, lut_sampler, transmittance_uv( r, mu ), 0.0 ).rgb * visible;
}

// All the daylight on flat open ground (illuminance): the sky's plus the direct sun's.
fn atmo_ground_light( sky_irradiance : vec3f, sun_dir : vec3f, sun_illum : vec3f, transmittance_lut : texture_2d<f32>, lut_sampler : sampler ) -> vec3f {
	let sun_t = atmo_transmittance_to_sun( vec3f( 0.0, ATMO_RG + 0.3, 0.0 ), sun_dir, transmittance_lut, lut_sampler );
	return sky_irradiance * PI + sun_illum * sun_t * max( sun_dir.y, 0.0 );
}

// Multiple-scattering contribution at a height (km) for a sun cosine.
fn atmo_multiscatter( height_km : f32, mu_sun : f32, multiscatter_lut : texture_2d<f32>, lut_sampler : sampler ) -> vec3f {
	let uv = vec2f( mu_sun * 0.5 + 0.5, sqrt( saturate( height_km / ( ATMO_RT - ATMO_RG ) ) ) );
	return textureSampleLevel( multiscatter_lut, lut_sampler, uv, 0.0 ).rgb;
}

// Integrates the atmosphere along a ray from planet-centred P for distance t_max (km).
// Steps are spaced quadratically, so they are denser near the viewer.
fn atmo_integrate( P : vec3f, rd : vec3f, t_max : f32, sun_dir : vec3f, sun_illum : vec3f, haze : f32, steps : i32, transmittance_lut : texture_2d<f32>, multiscatter_lut : texture_2d<f32>, lut_sampler : sampler ) -> SkySample {
	let cos_theta = dot( rd, sun_dir );
	let phase_r = phase_rayleigh( cos_theta );
	let phase_m = phase_mie( cos_theta, 0.8 );
	var radiance = vec3f( 0.0 );
	var transmittance = vec3f( 1.0 );
	var t_prev = 0.0;
	for ( var i = 0; i < steps; i++ ) {
		// segment [ t_prev, t_next ], sampled at its midpoint
		let s = f32( i + 1 ) / f32( steps );
		let t_next = t_max * s * s;
		let dt = t_next - t_prev;
		let t = t_prev + dt * 0.5;
		t_prev = t_next;
		let pos = P + rd * t;
		let r = length( pos );
		let height = r - ATMO_RG;
		let m = atmo_medium( height, haze );
		// single scattering from the sun plus the multiple-scattering term from the LUT
		let sun_t = atmo_transmittance_to_sun( pos, sun_dir, transmittance_lut, lut_sampler );
		let ms = atmo_multiscatter( height, dot( pos, sun_dir ) / r, multiscatter_lut, lut_sampler );
		let scatter = sun_illum * ( ( m.rayleigh * phase_r + m.mie * phase_m ) * sun_t + ( m.rayleigh + m.mie ) * ms );
		// analytic integration over the segment (energy-conserving)
		let segment_t = exp( -m.extinction * dt );
		radiance += transmittance * ( scatter - scatter * segment_t ) / max( m.extinction, vec3f( 1e-8 ) );
		transmittance *= segment_t;
	}
	var result : SkySample;
	result.radiance = radiance;
	result.transmittance = transmittance;
	return result;
}
