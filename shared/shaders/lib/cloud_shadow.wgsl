// ---------------------------------------------------------------------------
// Cloud shadows for anything lit by the sun: how much sunlight gets through the clouds to a
// point (1 = clear sky, 0 = full shade). Reads the cloud shadow map (island/clouds.js,
// clouds/cloud_march.wgsl cs_shadow): a fixed square of sea level around the island, each texel
// holding the light that reaches it through the cloud layer. A point above sea level is followed
// down the sun's direction to sea level first. Outside the square: no cloud shadow.
//
// A shader that includes this file must declare:
//	cloud_shadow_map : texture_2d<f32>   (renderer.cloud_shadow_map)
// ---------------------------------------------------------------------------

const CLOUD_SHADOW_EXTENT_M : f32 = 25000.0;   // metres each way from the island's centre (cloud_march.wgsl CLOUD_SHADOW_EXTENT)

fn cloud_shadow( world : vec3f, sun_dir : vec3f ) -> f32 {
	if ( sun_dir.y <= 0.01 ) {
		return 1.0;
	}
	// down the sun's direction to sea level, then into the map (bilinear by hand: no sampler needed)
	let ground = world.xz - sun_dir.xz / sun_dir.y * world.y;
	let uv = ground / CLOUD_SHADOW_EXTENT_M * 0.5 + 0.5;
	let size = vec2f( textureDimensions( cloud_shadow_map ) );
	let edge = min( min( uv.x, 1.0 - uv.x ), min( uv.y, 1.0 - uv.y ) );
	if ( edge <= 0.0 ) {
		return 1.0;
	}
	let pos = uv * size - 0.5;
	let base = vec2i( floor( pos ) );
	let f = pos - floor( pos );
	let high = vec2i( size ) - 1;
	let a = textureLoad( cloud_shadow_map, clamp( base, vec2i( 0 ), high ), 0 ).r;
	let b = textureLoad( cloud_shadow_map, clamp( base + vec2i( 1, 0 ), vec2i( 0 ), high ), 0 ).r;
	let c = textureLoad( cloud_shadow_map, clamp( base + vec2i( 0, 1 ), vec2i( 0 ), high ), 0 ).r;
	let d = textureLoad( cloud_shadow_map, clamp( base + vec2i( 1, 1 ), vec2i( 0 ), high ), 0 ).r;
	let light = mix( mix( a, b, f.x ), mix( c, d, f.x ), f.y );
	// fade out toward the map's edge
	return mix( 1.0, light, smoothstep( 0.0, 0.04, edge ) );
}
