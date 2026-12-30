// ---------------------------------------------------------------------------
// Each placed object's own hue and saturation change, so a forest is not all one green. Worked out
// at placement (scatter/scatter.wgsl, from the generator's Saturation and its Hue and Saturation variation) and packed
// into the instance's info.w; 0 = no change.
// ---------------------------------------------------------------------------

// Only the saturation part, for the colour of the light through leaves.
fn vary_saturation( colour : vec3f, packed : u32 ) -> vec3f {
	let light = dot( colour, vec3f( 0.2126, 0.7152, 0.0722 ) );
	return max( mix( vec3f( light ), colour, 1.0 + unpack2x16snorm( packed ).y ), vec3f( 0.0 ) );
}

// packed: two signed numbers, -1 .. 1: the hue turn (x half a circle), the saturation change.
fn vary_colour( albedo : vec3f, packed : u32 ) -> vec3f {
	if ( packed == 0u ) {
		return albedo;
	}
	let change = unpack2x16snorm( packed );
	// hue: turn the colour about the grey axis (red = green = blue)
	let angle = change.x * 3.14159265;
	let axis = vec3f( 0.57735 );
	let turned = albedo * cos( angle ) + cross( axis, albedo ) * sin( angle ) + axis * dot( axis, albedo ) * ( 1.0 - cos( angle ) );
	// keep its brightness, then move it away from or toward grey
	let weights = vec3f( 0.2126, 0.7152, 0.0722 );
	let light = dot( albedo, weights );
	let colour = max( turned, vec3f( 0.0 ) );
	let same_light = colour * light / max( dot( colour, weights ), 1e-4 );
	return vary_saturation( same_light, packed );
}
