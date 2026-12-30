// ---------------------------------------------------------------------------
// Physically based shading helpers: GGX specular with Smith visibility and
// Schlick Fresnel, Lambert diffuse, and a simple ambient term from the sky.
// Shared by the material preview and (from phase 4) the terrain and assets.
//
// Requires: sky/atmosphere.wgsl
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl

struct Surface {
	albedo : vec3f,       // linear base colour
	normal : vec3f,       // world-space shading normal
	roughness : f32,      // perceptual roughness 0..1
	metallic : f32,
	ao : f32,
}

fn fresnel_schlick( cos_theta : f32, f0 : vec3f ) -> vec3f {
	return f0 + ( 1.0 - f0 ) * pow( 1.0 - saturate( cos_theta ), 5.0 );
}

// Direct light from one direction: returns outgoing radiance for incoming irradiance `light` (already * N.L omitted).
fn pbr_direct( surface : Surface, view_dir : vec3f, light_dir : vec3f, light : vec3f ) -> vec3f {
	let n = surface.normal;
	let h = normalize( view_dir + light_dir );
	let n_dot_l = saturate( dot( n, light_dir ) );
	let n_dot_v = max( dot( n, view_dir ), 1e-3 );
	let n_dot_h = saturate( dot( n, h ) );
	let alpha = max( surface.roughness * surface.roughness, 0.002 );
	let alpha2 = alpha * alpha;
	// GGX distribution
	let d_denom = n_dot_h * n_dot_h * ( alpha2 - 1.0 ) + 1.0;
	let distribution = alpha2 / ( PI * d_denom * d_denom );
	// height-correlated Smith visibility (approximation)
	let k = alpha * 0.5;
	let visibility = 0.25 / ( ( n_dot_l * ( 1.0 - k ) + k ) * ( n_dot_v * ( 1.0 - k ) + k ) );
	let f0 = mix( vec3f( 0.04 ), surface.albedo, surface.metallic );
	let fresnel = fresnel_schlick( saturate( dot( h, view_dir ) ), f0 );
	let specular = distribution * visibility * fresnel;
	let diffuse = ( 1.0 - fresnel ) * ( 1.0 - surface.metallic ) * surface.albedo / PI;
	return ( diffuse + specular ) * light * n_dot_l;
}

// Ambient light from the sky. sky_irradiance is the sky's irradiance on an upward surface divided by PI
// (as stored by cs_irradiance); a rough split between sky above and darker bounce below.
fn pbr_ambient( surface : Surface, view_dir : vec3f, sky_irradiance : vec3f ) -> vec3f {
	let n = surface.normal;
	let up = n.y * 0.5 + 0.5;
	let ambient_light = sky_irradiance * mix( 0.35, 1.0, up );
	let f0 = mix( vec3f( 0.04 ), surface.albedo, surface.metallic );
	let fresnel = fresnel_schlick( max( dot( n, view_dir ), 0.0 ), f0 );
	let diffuse = ( 1.0 - fresnel ) * ( 1.0 - surface.metallic ) * surface.albedo * ambient_light;
	// specular ambient: reflected sky, dimmer when rough
	let reflected_up = reflect( -view_dir, n ).y * 0.5 + 0.5;
	let specular = fresnel * sky_irradiance * mix( 0.35, 1.0, reflected_up ) * mix( 1.0, 0.3, surface.roughness );
	return ( diffuse + specular ) * surface.ao;
}
