// ---------------------------------------------------------------------------
// The structs plants and tree impostors share (plant/plant.wgsl, plant/impostor.wgsl).
// ---------------------------------------------------------------------------

struct PlantDraw {
	materials : array<vec4f, 40>,   // 4 materials, PLANT_MATERIAL_STRIDE vec4s each
	sway : vec4f,                   // sway amount, flutter amount, limb bend (0 stiff .. 1 along its length), flutter speed
	blades : vec4f,                 // blade sway, blade lag (seconds behind the stalk), base shade (0..1), blob normals (0..1)
	crown : vec4f,                  // crown shade (0..1), limb sway, branch sway, height of a tree (0: not a tree)
	leaves : vec4f,                 // leaf normal strength on cards (1 = as in the picture), sheen of the top sides (0 = none), upward normals on cards (0..1), -
}

struct PlantMotion {
	current : vec4f,      // current direction x, z, current strength, surge strength
	wind : vec4f,         // wind direction x, z, wind speed (m/s), surge period (s)
	mode : vec4f,         // forced mode (-1 by the base's height, 0 under the water, 1 above), -, -, -
}

struct Instance {
	position_scale : vec4f,
	rotation : vec4f,      // quaternion
	tint_radius : vec4f,
	info : vec4u,
}

// Rotates v by unit quaternion q.
fn quat_rotate( q : vec4f, v : vec3f ) -> vec3f {
	let t = 2.0 * cross( q.xyz, v );
	return v + q.w * t + cross( q.xyz, t );
}

// A visible list entry: the instance number (22 bits), then how far along the switch to the next
// LOD it is (8 bits), then whether this is the LOD fading in (1 bit). See cs_cull in scatter.wgsl.
fn visible_instance( entry : u32 ) -> u32 {
	return entry & 0x3fffffu;
}

fn visible_fade( entry : u32 ) -> f32 {
	let t = f32( ( entry >> 22u ) & 0xffu ) / 255.0;
	return select( t, -t, ( entry >> 30u ) > 0u );
}

// Whether a pixel belongs to the other LOD during a switch: the LOD fading out loses pixels in a
// scattered pattern, and the one fading in (negative fade) gets exactly those.
fn faded_out( fade : f32, pixel : vec2f ) -> bool {
	if ( fade == 0.0 ) {
		return false;
	}
	// interleaved gradient noise (Jimenez 2014): evenly spread values 0..1
	let noise = fract( 52.9829189 * fract( dot( floor( pixel ), vec2f( 0.06711056, 0.00583715 ) ) ) );
	if ( fade > 0.0 ) {
		return noise < fade;
	}
	return noise >= -fade;
}
