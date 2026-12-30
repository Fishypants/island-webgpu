// ---------------------------------------------------------------------------
// Sea fog (island/sea_fog.js): a low bank of fog lying on the sea far out, so the water's horizon
// melts into the sky instead of ending in a hard line. Drawn over the finished scene, after the
// clouds, as one fullscreen triangle blended on top: scene * ( 1 - fog ) + fog light.
//
// The fog is thickest on the water and thins out with height (halving every 0.7 x its height). It
// lies in a ring: a circle around the island (the middle of the world) is free of it, so the island
// stays clear from everywhere. How much fog a view ray goes through has an exact answer, so there
// are no steps.
// Its colour is the clear sky's just above the horizon in the same direction: over the sea it reads
// as the sky coming down to the water, and in the sky it only softens the feet of the clouds.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include ocean/water_level.wgsl

struct SeaFog {
	density : f32,      // how much light a metre of fog on the water takes away
	clear : f32,        // metres: radius of the circle around the island without fog
	height : f32,       // metres: how fast it thins out going up
	brightness : f32,   // x the sky's colour
}

const LOWEST_SKY : f32 = 0.02;   // the lowest direction (y) the fog's colour is read from
const FOG_STEPS : i32 = 12;      // steps through the atmosphere for that colour

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> fog : SeaFog;
@group( 0 ) @binding( 2 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var lut_sampler : sampler;
@group( 0 ) @binding( 5 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 6 ) var<storage, read> water_level : array<vec4f, 2>;

// How thick the fog is along the view ray between two distances: density * exp( -y / height ), added up.
fn fog_between( rd_y : f32, from_t : f32, to_t : f32 ) -> f32 {
	let path = to_t - from_t;
	if ( path <= 0.0 ) {
		return 0.0;
	}
	let start_height = max( frame.cam_pos.y + rd_y * from_t, 0.0 );
	let climb = rd_y * path / fog.height;
	var average = 1.0 - climb * 0.5;   // nearly level rays (the exact form divides by about 0 there)
	if ( abs( climb ) > 1e-3 ) {
		average = ( 1.0 - exp( -climb ) ) / climb;
	}
	return fog.density * exp( -start_height / fog.height ) * average * path;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

@fragment
fn fs_main( @builtin( position ) position : vec4f ) -> @location( 0 ) vec4f {
	// under the water there is no fog
	if ( pixel_under_water( position.xy ) > 0.0 ) {
		discard;
	}
	let rd = view_ray( position.xy, frame.resolution, frame.inv_view_proj );

	// how far the ray goes: to what was drawn there, or to the flat sea, or on into the sky
	var end = 1e6;
	let depth = textureLoad( scene_depth, vec2i( position.xy ), 0 );
	if ( depth > 0.0 ) {
		let ndc = vec2f( position.x / frame.resolution.x * 2.0 - 1.0, 1.0 - position.y / frame.resolution.y * 2.0 );
		let q = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		end = length( q.xyz / q.w );
	} else if ( rd.y < 0.0 ) {
		end = min( end, max( frame.cam_pos.y, 0.0 ) / -rd.y );
	}

	// where the ray goes into and out of the clear circle, seen from above
	let flat_length = max( dot( rd.xz, rd.xz ), 1e-6 );
	let toward = dot( frame.cam_pos.xz, rd.xz );
	let outside = dot( frame.cam_pos.xz, frame.cam_pos.xz ) - fog.clear * fog.clear;   // below 0: the camera is in the circle
	let crossing = toward * toward - flat_length * outside;
	var into = 0.0;
	var out_of = 0.0;
	if ( crossing > 0.0 ) {
		into = clamp( ( -toward - sqrt( crossing ) ) / flat_length, 0.0, end );
		out_of = clamp( ( -toward + sqrt( crossing ) ) / flat_length, 0.0, end );
	}
	// the fog before the circle and the fog behind it
	let thickness = fog_between( rd.y, 0.0, into ) + fog_between( rd.y, out_of, end );
	let amount = 1.0 - exp( -thickness );
	if ( amount < 0.002 ) {
		discard;
	}

	// the sky's colour just above the horizon this way
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, max( cam_km.y, 0.0 ) + ATMO_RG, cam_km.z );
	let sky_dir = normalize( vec3f( rd.x, max( rd.y, LOWEST_SKY ), rd.z ) );
	let t_top = max( ray_sphere( P0, sky_dir, ATMO_RT ), 0.0 );
	let sky = atmo_integrate( P0, sky_dir, t_top, frame.sun_dir, frame.sun_illum, frame.haze, FOG_STEPS, transmittance_lut, multiscatter_lut, lut_sampler );
	return vec4f( min( sky.radiance * fog.brightness, vec3f( 6e4 ) ) * amount, amount );
}
