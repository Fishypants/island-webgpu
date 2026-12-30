// ---------------------------------------------------------------------------
// Specks hanging in the water (island/underwater_fx.js): tiny bits of matter around the camera,
// drawn after the underwater fog, only where the view starts under the water. Everything is
// made up from the instance number (no particle data is stored): each speck is a small
// camera-facing quad.
// The specks are wrapped in a box (SPECK_BOX metres) around the camera that moves with it, so
// there are always some nearby; they fade out toward its edges so the wrap is never seen. They
// drift slowly upward and along the wind (the way the waves travel), with a little sway.
// They are lit by the sunlight and skylight reaching their depth (through the caustics pattern,
// so they light up where they cross a shaft) and fade into the water's glow with distance.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include ocean/ocean_params.wgsl
// #include ocean/water_medium.wgsl
// #include ocean/water_level.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/caustics.wgsl

struct SpeckParams {
	size : f32,           // speck diameter (m) of the biggest specks
	rise : f32,           // metres per second they drift upward
	drift : f32,          // metres per second they drift along the wind
	pixel_angle : f32,    // radians across one pixel (for the smallest size drawn)
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> ocean : OceanRender;
@group( 0 ) @binding( 2 ) var<uniform> specks : SpeckParams;
@group( 0 ) @binding( 3 ) var<storage, read> water_level : array<vec4f, 2>;
@group( 0 ) @binding( 4 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 5 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 6 ) var lut_sampler : sampler;
@group( 0 ) @binding( 7 ) var cloud_shadow_map : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var<uniform> caustics : CausticsParams;
@group( 0 ) @binding( 9 ) var caustics_map : texture_2d<f32>;
@group( 0 ) @binding( 10 ) var caustics_sampler : sampler;

const SPECK_BOX : f32 = 14.0;     // metres: the box of specks around the camera
const MIN_PIXELS : f32 = 1.2;     // nothing is drawn smaller than this many pixels across

struct SpeckOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) uv : vec2f,                            // -1..1 across the quad
	@location( 1 ) @interpolate( flat ) colour : vec4f,   // its light (rgb), how visible it is (a)
}

// Wraps a position into a box of `size` metres centred on `centre`.
fn around( p : vec3f, centre : vec3f, size : f32 ) -> vec3f {
	return centre + ( fract( ( p - centre ) / size + 0.5 ) - 0.5 ) * size;
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) instance : u32 ) -> SpeckOut {
	var out : SpeckOut;
	out.position = vec4f( 0.0, 0.0, -1.0, 1.0 );   // drawn nowhere, unless placed below
	out.uv = vec2f( 0.0 );
	out.colour = vec4f( 0.0 );
	let surface = select( 0.0, water_level[ 0 ].x, water_level[ 0 ].w > 0.5 );
	let random = hash_to_unit( pcg3d( vec3u( instance, 5u, 91u ) ) );
	let random2 = hash_to_unit( pcg3d( vec3u( 13u, instance, 37u ) ) );

	// drifting up and along the wind (each a little faster or slower), with a little sway
	let wind = vec2f( caustics.wind_x, caustics.wind_z );
	let pace = 0.5 + random2.x;
	let drift = vec3f( wind.x * specks.drift, specks.rise, wind.y * specks.drift ) * pace * frame.time;
	let sway = vec3f( sin( frame.time * 0.7 + random2.y * 6.2832 ), sin( frame.time * 0.5 + random2.z * 6.2832 ), cos( frame.time * 0.6 + random2.y * 6.2832 ) ) * 0.04;
	let world = around( random * 997.0 + drift + sway, frame.cam_pos, SPECK_BOX );
	let depth = surface - world.y;
	if ( depth < 0.05 ) {
		return out;
	}
	// most tiny, a few bigger; fading out toward the edges of the box and just under the surface
	let radius = 0.5 * specks.size * ( 0.2 + 0.8 * random2.z * random2.z * random2.z );
	let to_speck = world - frame.cam_pos;
	let distance = max( length( to_speck ), 0.01 );
	let fade = 0.6 * ( 1.0 - smoothstep( 0.3, 0.5, distance / SPECK_BOX ) ) * smoothstep( 0.05, 0.3, depth );

	// the quad, facing the camera, at least a pixel or so across (a smaller speck is fainter instead)
	let corner = array<vec2f, 6>( vec2f( -1.0, -1.0 ), vec2f( 1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, -1.0 ), vec2f( 1.0, 1.0 ), vec2f( -1.0, 1.0 ) )[ vertex_index % 6u ];
	let smallest = MIN_PIXELS * 0.5 * specks.pixel_angle * distance;
	let size = max( radius, smallest );
	let coverage = saturate( radius / smallest );
	let forward = to_speck / distance;
	var side = cross( forward, vec3f( 0.0, 1.0, 0.0 ) );
	if ( dot( side, side ) < 1e-6 ) {
		side = vec3f( 1.0, 0.0, 0.0 );
	}
	side = normalize( side );
	let up = cross( side, forward );
	out.position = frame.view_proj * vec4f( to_speck + ( side * corner.x + up * corner.y ) * size, 1.0 );
	out.uv = corner;

	// the light reaching it: the sun (bent into the water, through the caustics pattern and the
	// cloud shadow) and the sky, both dimmed by the water above it, brightened like the water's
	// own glow (ocean.under.z) so the specks stand out from it as much as real ones
	let P0 = vec3f( frame.cam_pos.x * 0.001, frame.cam_pos.y * 0.001 + ATMO_RG, frame.cam_pos.z * 0.001 );
	let sun = frame.sun_illum * atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, lut_sampler );
	let extinction = water_extinction() * ocean.shore7.z;
	let sun_height = max( frame.sun_dir.y, 0.0 );
	let from_sun = sun * cloud_shadow( world, frame.sun_dir ) * sun_height * exp( -extinction / max( sun_height, 0.2 ) * depth ) * caustics_light( world );
	let from_sky = irradiance[ 0 ].rgb * PI * exp( -extinction * depth );
	let light = ( from_sun + from_sky ) / PI * ocean.under.z;
	// fading into the water's own glow with distance (what the fog would turn it into)
	let through = exp( -water_extinction() * ocean.shore7.y * distance );
	let glow = water_light( sun, irradiance[ 0 ].rgb, depth ) * ocean.under.z;
	out.colour = vec4f( mix( glow, light, through ) * 0.5, fade * coverage );
	return out;
}

@fragment
fn fs_main( in : SpeckOut ) -> @location( 0 ) vec4f {
	// only where the view starts under the water
	if ( pixel_under_water( in.position.xy ) <= 0.0 ) {
		discard;
	}
	// a soft dot; premultiplied: its light where it covers, the scene behind showing through the rest
	let r = length( in.uv );
	let a = exp( -r * r * 3.0 ) * ( 1.0 - smoothstep( 0.8, 1.0, r ) ) * in.colour.a;
	return vec4f( in.colour.rgb * a, a );
}
