// ---------------------------------------------------------------------------
// The light on plants, shared by their meshes (plant/plant.wgsl) and the impostors of trees
// (plant/impostor.wgsl), so a tree looks the same on both sides of the switch.
//
// The including shader must declare the bindings frame, irradiance, transmittance_lut, lut_sampler
// and those of lib/cloud_shadow.wgsl, lib/caustics.wgsl, lib/shadows.wgsl and lib/sky_voxels.wgsl.
// ---------------------------------------------------------------------------

// How much a group of leaves faces the light, on average. facing: the light's direction dot their
// average direction, agreement: that average's length (1 = they all point the same way, and this is
// the usual clamped cosine; less = some of them face the light even when the group does not).
// The 0.1 (how strong that is) comes from comparing impostors with meshes under several suns.
fn leaves_facing( facing : f32, agreement : f32 ) -> f32 {
	return 0.5 * ( facing + sqrt( facing * facing + max( 1.0 - agreement * agreement, 0.0 ) * 0.1 ) );
}

// The waxy sheen on the top side of leaves: a soft highlight from the sun, and the sky mirrored
// more the flatter it is looked at. Only where the leaf faces the sky, so undersides stay matte.
// face: the leaf's own normal, toward the viewer. Shorter than 1 on an impostor, where one pixel
// holds many leaves: the more they differ, the wider and weaker the highlight.
fn leaf_sheen( face : vec3f, view_dir : vec3f, sun : vec3f, sky : vec3f, ao : f32 ) -> vec3f {
	let alike = saturate( length( face ) );
	var wax : Surface;
	wax.albedo = vec3f( 0.0 );
	wax.normal = normalize( face );
	wax.roughness = mix( 0.75, 0.42, alike );
	wax.metallic = 0.0;
	wax.ao = ao;
	let top = smoothstep( 0.0, 0.5, wax.normal.y );
	return ( pbr_direct( wax, view_dir, frame.sun_dir, sun ) + pbr_ambient( wax, view_dir, sky ) ) * top * 1.5;
}

// plant_surface: colour, the normal the sun and sky light, ao. face: the leaf's own normal, toward the
// viewer. through: how much light comes through from behind, transmit: its colour. leaf: true for
// the cards of trees (soft light by the crown's rounded normal, shine by the leaf's own).
// agreement: how much the normals inside this pixel agree. 1 on a mesh; on an impostor one pixel
// holds many leaves, and both this and the length of face say how much they differ. Without them
// the shaded side of a far tree is too dark, as its lit leaves are averaged away.
// sheen: how strong the waxy shine of the leaves' top sides is.
// own_light: how much sun gets past the plant's own leaves, where its shadow does not tell (impostors).
// above: above the water, where plants take the object shadows. glow: fluorescence of corals.
fn plant_light( plant_surface : Surface, face : vec3f, through : f32, transmit : vec3f, glow : f32, leaf : bool, sheen : f32, agreement : f32, above : bool, own_light : f32, world : vec3f ) -> vec3f {
	let to_point = world - frame.cam_pos;
	let view_dir = -normalize( to_point );
	var surface = plant_surface;
	let n = surface.normal;
	// less sky where other plants stand around and above (bounced light finds its way in better: it
	// only gets the plant's own shade)
	let own_ao = surface.ao;
	surface.ao *= sky_visibility( world, n );
	// lighting as the fish: sun (through the caustics and cloud shadow) and the sky
	let P = vec3f( world.x * 0.001, world.y * 0.001 + ATMO_RG, world.z * 0.001 );
	let open_sun = frame.sun_illum * atmo_transmittance_to_sun( P, frame.sun_dir, transmittance_lut, lut_sampler ) * cloud_shadow( world, frame.sun_dir ) * caustics_light( world );
	// above the water: the object shadows (its own leaves' and its neighbours')
	var shadow = 1.0;
	if ( above ) {
		shadow = cascade_shadow( to_point, n, length( to_point ) );
	}
	shadow *= own_light;
	let sun = open_sun * shadow;
	let sky = irradiance[ 0 ].rgb * PI;
	var colour = vec3f( 0.0 );
	if ( leaf ) {
		// the crown's rounded normal for the soft light, the leaf's own for the shine (the rounded one
		// can point away from the viewer, which would mirror the sky at full strength)
		let up = n.y * agreement * 0.5 + 0.5;
		colour = surface.albedo * ( sun * leaves_facing( dot( n, frame.sun_dir ) * agreement, agreement ) / PI + sky * mix( 0.35, 1.0, up ) * surface.ao );
		var shine = surface;
		shine.albedo = vec3f( 0.0 );
		shine.normal = normalize( face );
		colour += pbr_direct( shine, view_dir, frame.sun_dir, sun ) + pbr_ambient( shine, view_dir, sky ) * 0.5;
		colour += leaf_sheen( face, view_dir, sun, sky, surface.ao ) * sheen;
		// leaves seen edge-on mirror the sky; where the leaves differ there are always some
		let differ = saturate( ( 1.0 - dot( face, face ) ) / 0.75 );
		colour += sky * 0.025 * differ * surface.ao;
	} else {
		colour = pbr_direct( surface, view_dir, frame.sun_dir, sun ) + pbr_ambient( surface, view_dir, sky );
	}
	// light through the blade from behind, tinted, brightest looking toward the sun
	let behind = leaves_facing( dot( -face, frame.sun_dir ), length( face ) );
	let toward_sun = 0.4 + 0.6 * pow( max( dot( -view_dir, frame.sun_dir ), 0.0 ), 4.0 );
	colour += transmit * surface.albedo * 3.0 * sun * behind * toward_sun * through / PI;
	// in a crown, some sun still reaches the shaded leaves through the ones above, turned green
	if ( leaf ) {
		colour += transmit * surface.albedo * open_sun * ( 1.0 - shadow ) * through * surface.ao * 0.12;
	}
	// sunlight thrown back by the leaves and ground around; a leaf also lets some of it through
	let bounce_from = n * mix( 1.0, 0.5, f32( leaf ) );
	colour += surface.albedo * bounced_sun( world, bounce_from ) * open_sun * own_ao;
	// glow: a faint fluorescence, leaning green-cyan, scaled by the sky light so it fits the exposure
	colour += surface.albedo * glow * vec3f( 0.8, 1.1, 1.1 ) * sky * 1.5;
	return min( colour, vec3f( 6e4 ) );
}
