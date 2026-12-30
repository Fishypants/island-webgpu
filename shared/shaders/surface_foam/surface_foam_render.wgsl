// ---------------------------------------------------------------------------
// Surface foam particles: the drawing (island/surface_foam.js). One quad per particle
// (draw( 6, count ), instanced) lying flat on the water, tilted to the shore simulation's
// surface slope, textured with one of four bubble clump variants (a 2 x 2 grid of a grayscale
// image: brightness = density).
//
// Each quad is pulled a little toward the camera (in depth only) so it sits on top of the water
// surface without flickering against it, while the depth test still hides it behind wave crests
// in front. It fades in and out over its life, where the foam under it thins out, toward the
// edge of the window around the camera, and where it touches sand or rocks. Lit like the foam on
// the water (sun on its normal, and sky). Unsorted, premultiplied alpha.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include lib/terrain_common.wgsl
// #include surface_foam/surface_foam_params.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> foam : SurfaceFoamParams;
@group( 0 ) @binding( 2 ) var<storage, read> particles : array<FoamParticle>;
@group( 0 ) @binding( 3 ) var foam_texture : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var foam_sampler : sampler;
@group( 0 ) @binding( 5 ) var sim_map : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var sim_foam : texture_2d<f32>;
@group( 0 ) @binding( 7 ) var map_sampler : sampler;
@group( 0 ) @binding( 8 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 9 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 10 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 11 ) var<storage, read> irradiance : array<vec4f, 2>;

const DEPTH_PULL : f32 = 0.25;   // metres the quads are pulled toward the camera (plus a little with distance)

struct VertexOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) rel : vec3f,          // camera-relative position (before the depth pull)
	@location( 1 ) uv : vec2f,           // in the foam texture (the variant's quarter)
	@location( 2 ) alpha : f32,          // life, foam and distance fades
	@location( 3 ) normal : vec3f,       // the water surface's normal under the particle
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) index : u32 ) -> VertexOut {
	var out : VertexOut;
	let p = particles[ index ];
	let distance_xz = length( p.position.xz - frame.cam_pos.xz );
	if ( p.age >= p.life || p.life <= 0.0 || distance_xz > foam.radius ) {
		out.position = vec4f( 0.0, 0.0, -1.0, 1.0 );   // dead or outside the window: nothing drawn
		return out;
	}
	var corners = array<vec2f, 6>( vec2f( -1.0, -1.0 ), vec2f( 1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, 1.0 ) );
	let corner = corners[ vertex_index ];
	// the surface's normal from the simulated water level around the particle
	let uv = terrain_uv( info, p.position.xz );
	let texel = 1.0 / vec2f( textureDimensions( sim_map ) );
	let cell = info.terrain_size * texel.x;
	let dx = textureSampleLevel( sim_map, map_sampler, uv + vec2f( texel.x, 0.0 ), 0.0 ).x - textureSampleLevel( sim_map, map_sampler, uv - vec2f( texel.x, 0.0 ), 0.0 ).x;
	let dz = textureSampleLevel( sim_map, map_sampler, uv + vec2f( 0.0, texel.y ), 0.0 ).x - textureSampleLevel( sim_map, map_sampler, uv - vec2f( 0.0, texel.y ), 0.0 ).x;
	let n = normalize( vec3f( -dx / ( 2.0 * cell ), 1.0, -dz / ( 2.0 * cell ) ) );
	// the quad's axes on the surface, turned by the particle's rotation
	let c = cos( p.rotation );
	let s = sin( p.rotation );
	let along = normalize( vec3f( c, 0.0, s ) - n * dot( vec3f( c, 0.0, s ), n ) );
	let across = cross( n, along );
	let half_size = 0.5 * p.size;
	let rel = p.position - frame.cam_pos + ( along * corner.x + across * corner.y ) * half_size;
	out.rel = rel;
	// pulled toward the camera, in depth only (the screen position stays the same)
	let distance = length( rel );
	let pulled = rel * max( 1.0 - ( DEPTH_PULL + distance * 0.003 ) / max( distance, 0.01 ), 0.05 );
	out.position = frame.view_proj * vec4f( pulled, 1.0 );
	let cell_index = vec2f( p.variant % 2.0, floor( p.variant / 2.0 ) );
	out.uv = ( cell_index + corner * 0.5 + 0.5 ) * 0.5;
	out.normal = n;
	// fades: in and out over its life, with the foam it sits on, and toward the window's edge
	let t = p.age / p.life;
	let carried = textureSampleLevel( sim_foam, map_sampler, uv, 0.0 );
	let under = smoothstep( 0.02, 0.2, max( carried.r, carried.g ) );
	out.alpha = smoothstep( 0.0, 0.1, t ) * ( 1.0 - smoothstep( 0.6, 1.0, t ) ) * under * ( 1.0 - smoothstep( foam.radius * 0.7, foam.radius, distance_xz ) );
	return out;
}

@fragment
fn fs_main( in : VertexOut ) -> @location( 0 ) vec4f {
	let raw = textureSample( foam_texture, foam_sampler, in.uv ).r;
	let contrast = 1.0 + foam.sharpness * 6.0;
	let density = saturate( ( raw - 0.2 ) * contrast + 0.2 );
	var alpha = density * in.alpha * foam.opacity;
	// fade where it touches sand or rocks (the scene's depth before the water was drawn)
	let pixel = vec2i( in.position.xy );
	let depth = textureLoad( scene_depth, clamp( pixel, vec2i( 0 ), vec2i( textureDimensions( scene_depth ) ) - 1 ), 0 );
	let distance = length( in.rel );
	if ( depth > 0.0 ) {
		let ndc = vec2f( in.position.x / frame.resolution.x * 2.0 - 1.0, 1.0 - in.position.y / frame.resolution.y * 2.0 );
		let q = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		alpha *= saturate( ( length( q.xyz / q.w ) - distance ) / 0.05 );
	}
	if ( alpha <= 0.002 ) {
		discard;
	}
	// lit like the foam on the water: sun on the surface normal, and sky
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, cam_km.y + ATMO_RG, cam_km.z );
	let sun = frame.sun_illum * atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, map_sampler );
	let n = normalize( in.normal );
	let colour = ( sun * saturate( dot( n, frame.sun_dir ) ) + irradiance[ 0 ].rgb * PI ) / PI * 0.85;
	return vec4f( colour * alpha, alpha );
}
