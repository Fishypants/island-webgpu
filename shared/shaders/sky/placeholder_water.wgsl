// ---------------------------------------------------------------------------
// Placeholder sea for the early phases (replaced by the real ocean in phase 6):
// a flat surface at sea level with Fresnel sky reflection, a sun glint, and
// clear-water absorption for anything seen through it. Used by the terrain
// shader (for underwater terrain) and the sky pass (open sea beyond the terrain).
//
// Requires: sky/atmosphere.wgsl
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl

// Absorption and scattering of clear tropical water, per metre (red is absorbed fastest).
const WATER_ABSORB : vec3f = vec3f( 0.35, 0.06, 0.035 );
const WATER_SCATTER_COLOUR : vec3f = vec3f( 0.004, 0.03, 0.045 );

// Colour of light scattered back out of deep water, from the light falling on the sea.
fn water_body_colour( sun_dir : vec3f, sun_illum : vec3f, sun_t : vec3f, sky_irradiance : vec3f ) -> vec3f {
	let illuminance = sun_illum * sun_t * max( sun_dir.y, 0.0 ) + sky_irradiance * PI;
	return illuminance / PI * WATER_SCATTER_COLOUR;
}

// What you see at the water surface along view ray rd: the refracted colour (already lit)
// attenuated by path_length metres of water, blended with the reflected sky by Fresnel.
// P0 is the camera position on the planet (km); used to look up the reflected sky.
fn water_surface( rd : vec3f, P0 : vec3f, below : vec3f, path_length : f32, sun_dir : vec3f, sun_illum : vec3f, haze : f32, sky_irradiance : vec3f, transmittance_lut : texture_2d<f32>, multiscatter_lut : texture_2d<f32>, lut_sampler : sampler ) -> vec3f {
	let sun_t = atmo_transmittance_to_sun( P0, sun_dir, transmittance_lut, lut_sampler );
	// light coming up from under the surface
	let absorbed = exp( -WATER_ABSORB * path_length );
	let refracted = below * absorbed + water_body_colour( sun_dir, sun_illum, sun_t, sky_irradiance ) * ( 1.0 - absorbed );
	// reflected sky (flat surface, so reflect about straight up)
	let reflected_dir = vec3f( rd.x, abs( rd.y ), rd.z );
	let t_top = max( ray_sphere( P0, reflected_dir, ATMO_RT ), 0.0 );
	let sky = atmo_integrate( P0, reflected_dir, t_top, sun_dir, sun_illum, haze, 12, transmittance_lut, multiscatter_lut, lut_sampler );
	// sun glint
	let glint = pow( max( dot( reflected_dir, sun_dir ), 0.0 ), 900.0 ) * 60.0;
	let reflected = sky.radiance + sun_illum * sun_t * glint;
	// Schlick Fresnel, water f0 = 0.02
	let cos_view = abs( rd.y );
	let fresnel = 0.02 + 0.98 * pow( 1.0 - cos_view, 5.0 );
	return mix( refracted, reflected, fresnel );
}
