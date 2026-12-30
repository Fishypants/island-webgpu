// ---------------------------------------------------------------------------
// Spray particles: the drawing (island/spray.js). One camera-facing quad per particle
// (draw( 6, count ), instanced), textured with one of the four spray variants (a 2 x 2 grid
// of a grayscale image: brightness = density), turned by the particle's rotation, growing
// and fading over its life.
//
// Blending into the water and the ground (soft particles):
//	- each pixel compares its own height with the shore simulation's water level right
//	  there, and fades out over the softness as it goes under, so a particle half in the
//	  water dissolves into the surface instead of being cut off along a hard line
//	- and with the scene's depth copy taken before the water was drawn (sand, rocks), so
//	  it fades out where it touches them
// The water's own depth is not used for the depth test (that would cut the particles off at
// the surface), so the depth test is off and both fades are done here.
//
// Lighting: sun (through the atmosphere, in the shadow of the land and rocks as worked out per
// particle in spray_sim.wgsl) and sky. Each particle is shaded as a sphere: per pixel, the normal of
// a sphere filling the quad, lit with wrap diffuse (the light falls off softly around to the dark
// side, by the wrap amount), so splashes read as round puffs against the white foam
// behind them; looking toward the sun the spray glows (light scattered forward through the
// droplets). Edge sharpness raises the texture's contrast for harder droplet shapes.
// Drawn unsorted with premultiplied alpha.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include lib/terrain_common.wgsl
// #include spray/spray_params.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> spray : SprayParams;
@group( 0 ) @binding( 2 ) var<storage, read> particles : array<Particle>;
@group( 0 ) @binding( 3 ) var spray_texture : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var spray_sampler : sampler;
@group( 0 ) @binding( 5 ) var sim_map : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var map_sampler : sampler;
@group( 0 ) @binding( 7 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 8 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 9 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 10 ) var<storage, read> irradiance : array<vec4f, 2>;

const NEAR_FADE : f32 = 4.0;   // metres: particles closer than this fade out

struct VertexOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) rel : vec3f,          // camera-relative position of this point of the quad
	@location( 1 ) uv : vec2f,           // in the spray texture (the variant's quarter)
	@location( 2 ) alpha : f32,          // fade over the particle's life
	@location( 3 ) corner : vec2f,       // -1..1 across the quad (not turned with the texture): where on the sphere
	@location( 5 ) right : vec3f,        // the quad's axes (world), for the sphere's normal
	@location( 6 ) up : vec3f,
	@location( 7 ) toward : vec3f,       // toward the camera
	@location( 4 ) sun_light : f32,      // 0..1: sunlight reaching the particle (shadows)
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) index : u32 ) -> VertexOut {
	var out : VertexOut;
	let p = particles[ index ];
	if ( p.age >= p.life || p.life <= 0.0 ) {
		out.position = vec4f( 0.0, 0.0, -1.0, 1.0 );   // dead: nothing drawn
		return out;
	}
	// the quad's corner (two triangles)
	var corners = array<vec2f, 6>( vec2f( -1.0, -1.0 ), vec2f( 1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, 1.0 ) );
	let corner = corners[ vertex_index ];
	let t = p.age / p.life;
	let half_size = 0.5 * p.size * ( 1.0 + spray.growth * t );
	// facing the camera: right and up across the view direction
	let centre = p.position - frame.cam_pos;
	let forward = normalize( centre );
	let right = normalize( cross( forward, vec3f( 0.0, 1.0, 0.0 ) ) + vec3f( 1e-5, 0.0, 0.0 ) );
	let up = cross( right, forward );
	let c = cos( p.rotation );
	let s = sin( p.rotation );
	let turned = vec2f( corner.x * c - corner.y * s, corner.x * s + corner.y * c );
	out.rel = centre + ( right * turned.x + up * turned.y ) * half_size;
	out.position = frame.view_proj * vec4f( out.rel, 1.0 );
	// the variant's quarter of the texture
	let cell = vec2f( p.variant % 2.0, floor( p.variant / 2.0 ) );
	out.uv = ( cell + corner * vec2f( 0.5, -0.5 ) + 0.5 ) * 0.5;
	// quick fade in, slow fade out
	out.alpha = smoothstep( 0.0, 0.08, t ) * ( 1.0 - smoothstep( 0.4, 1.0, t ) );
	// for the sphere's normal in the fragment shader (not turned with the texture, so the lit side
	// stays toward the sun)
	out.corner = corner;
	out.right = right;
	out.up = up;
	out.toward = -forward;
	out.sun_light = p.sun_light;
	return out;
}

@fragment
fn fs_main( in : VertexOut ) -> @location( 0 ) vec4f {
	// the texture's density, with its contrast raised for sharper edges (the low end is cut away)
	let raw = textureSample( spray_texture, spray_sampler, in.uv ).r;
	let contrast = 1.0 + spray.sharpness * 8.0;
	let density = saturate( ( raw - 0.25 ) * contrast + 0.25 );
	var alpha = density * in.alpha * spray.opacity;
	let world = in.rel + frame.cam_pos;
	let softness = max( spray.softness, 0.01 );
	// into the water: fade out as the pixel goes under the simulated water level
	let uv = terrain_uv( info, world.xz );
	var level = 0.0;
	if ( all( uv >= vec2f( 0.0 ) ) && all( uv <= vec2f( 1.0 ) ) ) {
		level = textureSampleLevel( sim_map, map_sampler, uv, 0.0 ).x;
	}
	alpha *= smoothstep( 0.0, softness, world.y - level );
	// into the ground: fade out where the scene behind (before the water) is close
	let pixel = vec2i( in.position.xy );
	let depth = textureLoad( scene_depth, clamp( pixel, vec2i( 0 ), vec2i( textureDimensions( scene_depth ) ) - 1 ), 0 );
	let distance = length( in.rel );
	if ( depth > 0.0 ) {
		let ndc = vec2f( in.position.x / frame.resolution.x * 2.0 - 1.0, 1.0 - in.position.y / frame.resolution.y * 2.0 );
		let p = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		let behind = length( p.xyz / p.w );
		alpha *= saturate( ( behind - distance ) / softness );
	}
	// near the camera: fade out over the last few metres (large particles right in front of the
	// lens would cover the whole screen, which also costs the most to draw)
	alpha *= smoothstep( NEAR_FADE * 0.3, NEAR_FADE, distance );
	if ( alpha <= 0.002 ) {
		discard;
	}
	// light: sun through the atmosphere, sky, and a forward-scattering glow toward the sun
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, cam_km.y + ATMO_RG, cam_km.z );
	let sun = frame.sun_illum * atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, map_sampler );
	let rd = in.rel / max( distance, 1e-4 );
	let glow = phase_hg( dot( rd, frame.sun_dir ), 0.7 ) * 4.0 * PI * spray.backlight;
	let sky = irradiance[ 0 ].rgb;
	// sun on the puff: wrapped light on its normal (shading 0 = flat, lit evenly), times its shadow
	// the sphere's normal here: the quad's position across it, and out toward the camera by what is left
	// (past the sphere's edge, in the quad's corners, it stays on the silhouette)
	let along = in.corner * min( 1.0, 1.0 / max( length( in.corner ), 1e-4 ) );
	let out_z = sqrt( max( 1.0 - dot( along, along ), 0.0 ) );
	let n = normalize( in.right * along.x + in.up * along.y + in.toward * out_z );
	// wrap diffuse: N.L shifted by the wrap and renormalised, then squared for a soft, rounded falloff
	// (wrap 1 is the classic half-Lambert, ( N.L * 0.5 + 0.5 )^2; wrap 0 is plain N.L squared)
	let w = spray.wrap;
	let wrap_lambert = saturate( ( dot( n, frame.sun_dir ) + w ) / ( 1.0 + w ) );
	let wrapped = wrap_lambert * wrap_lambert;
	let facing = mix( max( frame.sun_dir.y, 0.0 ), wrapped, spray.shading );
	// the sky lights the top more than the underside
	let sky_light = mix( 1.0, 0.55 + 0.45 * n.y, spray.shading );
	let colour = ( sun * in.sun_light * ( facing * 0.8 + glow * max( frame.sun_dir.y, 0.0 ) ) + sky * PI * sky_light ) / PI * 0.9;
	return vec4f( colour * alpha, alpha );
}
