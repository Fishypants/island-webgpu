// ---------------------------------------------------------------------------
// Caustics on things under the water: the light net (ocean/caustics.wgsl) where the sunlight
// that reaches a point came through the surface. Multiplies the direct sunlight only.
//	- the pattern is followed back up along the sun's bent direction in the water, so it lands
//	  where the light really falls, and drifts across slopes as the sun moves
//	- sharpest at the focus depth, blurring (a blurrier mip) further from it
//	- red and blue read a little apart along the light's direction (a cheat for the colour
//	  fringes real caustics have), more so deeper down
//	- fades in over the first few cm under the surface, so the waterline has none
//	- laid out along the wind: it drifts with the waves and can be stretched along the crests
//	- fade out by caustics.radius from the camera (above the water too: seen through the surface,
//	  they show only when the camera is close to the water), there at caustics.above x the strength
//	  and caustics.above_size x the size
// Sea level is y = 0.
//
// A shader that includes this file must declare:
//	frame : Frame
//	caustics : CausticsParams   (uniform, renderer.caustics_buffer; lib/caustics_params.wgsl)
//	caustics_map : texture_2d<f32>   (renderer.caustics_map)
//	caustics_sampler : sampler   (repeat, with mips: renderer.caustics_sampler)
// ---------------------------------------------------------------------------

// #include lib/caustics_params.wgsl

// World xz to the pattern's uv: turned to line up with the wind, moved on with the waves,
// and stretched along the crests (across the wind).
fn caustics_uv( xz : vec2f ) -> vec2f {
	let wind = vec2f( caustics.wind_x, caustics.wind_z );
	let across = vec2f( -wind.y, wind.x );
	let along_wind = dot( xz, wind ) - caustics.drift * frame.time;
	let along_crest = dot( xz, across ) / max( caustics.stretch, 0.1 );
	let size = caustics.tile * select( 1.0, caustics.above_size, frame.cam_pos.y > 0.0 );
	return vec2f( along_wind, along_crest ) / max( size, 0.01 );
}

fn caustics_light( world : vec3f ) -> vec3f {
	let depth = -world.y;
	if ( caustics.strength <= 0.0 || depth <= 0.0 || frame.sun_dir.y <= 0.0 ) {
		return vec3f( 1.0 );
	}
	// fading out towards the view radius around the camera
	let distance = length( world - frame.cam_pos );
	let near = 1.0 - smoothstep( caustics.radius * 0.6, caustics.radius, distance );
	if ( near <= 0.0 ) {
		return vec3f( 1.0 );
	}
	// the sunlight's direction in the water, and where the light reaching this point entered the surface
	let into_water = refract( -frame.sun_dir, vec3f( 0.0, 1.0, 0.0 ), 1.0 / 1.33 );
	let along = into_water.xz / max( -into_water.y, 0.05 );
	let entry = world.xz - along * depth;
	let uv = caustics_uv( entry );
	// sharpest at the focus depth
	let lod = abs( depth - caustics.focus ) * caustics.softness;
	// colour fringes: red and blue a little either side of green, along the light's direction
	let split = caustics_uv( entry + along * depth * caustics.aberration * 0.01 ) - uv;
	let red = textureSampleLevel( caustics_map, caustics_sampler, uv - split, lod ).r;
	let green = textureSampleLevel( caustics_map, caustics_sampler, uv, lod ).r;
	let blue = textureSampleLevel( caustics_map, caustics_sampler, uv + split, lod ).r;
	let pattern = vec3f( red, green, blue );
	// none right at the waterline, full a few cm down
	var amount = caustics.strength * smoothstep( 0.0, 0.15, depth ) * near;
	// weaker while the camera is above the water (blended over a little around sea level)
	let camera_under = smoothstep( 0.3, -0.3, frame.cam_pos.y );
	amount *= mix( caustics.above, 1.0, camera_under );
	return max( mix( vec3f( 1.0 ), pattern, amount ), vec3f( 0.0 ) );
}
