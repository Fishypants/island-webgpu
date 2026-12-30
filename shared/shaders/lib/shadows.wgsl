// ---------------------------------------------------------------------------
// Cascaded shadow maps: reading them. Objects (rocks now, plants later) are drawn into
// four depth maps, each an orthographic view from the sun covering a slice of the
// camera's view (near slices small and sharp, far ones large). island/shadows.js works
// out the cascades each frame; scatter/scatter.wgsl culls the casters for each.
// The terrain is not drawn into them: its shadows come from the heightfield march
// (terrain_shadow in terrain_common.wgsl), and receivers take the darker of the two.
//
// The including shader must declare these bindings (any group / binding numbers):
//	shadow_info : ShadowInfo (uniform)
//	shadow_map : texture_depth_2d_array
//	shadow_sampler : sampler_comparison
//
// All positions are camera-relative (world - camera position), like the rest of the renderer.
// ---------------------------------------------------------------------------

// #include lib/shadow_info.wgsl

// One cascade's light for a camera-relative point with geometric normal n:
// 1 lit, 0 shadowed, soft at the edges (3 x 3 filtered samples).
fn sample_cascade( cascade : u32, rel : vec3f, n : vec3f ) -> f32 {
	let size = shadow_info.params.y;
	let texel = 2.0 * shadow_info.centre_radius[ cascade ].w / size;
	// move the point out along its normal by about a texel, so surfaces do not shadow themselves
	let p = rel + n * texel * 1.5;
	let clip = shadow_info.view_proj[ cascade ] * vec4f( p, 1.0 );
	let uv = clip.xy * vec2f( 0.5, -0.5 ) + 0.5;
	let depth = clip.z;
	if ( any( uv < vec2f( 0.0 ) ) || any( uv > vec2f( 1.0 ) ) || depth > 1.0 ) {
		return 1.0;
	}
	var light = 0.0;
	for ( var y = -1; y <= 1; y++ ) {
		for ( var x = -1; x <= 1; x++ ) {
			let offset = vec2f( f32( x ), f32( y ) ) / size;
			light += textureSampleCompareLevel( shadow_map, shadow_sampler, uv + offset, i32( cascade ), depth - 0.0005 );
		}
	}
	return light / 9.0;
}

// Object shadows at a camera-relative point at view distance `distance`: from the first cascade
// that reaches that far, blended into the next one near its end so the switch does not show.
// 1 beyond the last cascade (the heightfield march still shadows the terrain there).
fn cascade_shadow( rel : vec3f, n : vec3f, distance : f32 ) -> f32 {
	if ( shadow_info.params.x < 0.5 || distance >= shadow_info.splits.w ) {
		return 1.0;
	}
	var cascade = 0u;
	for ( var k = 0u; k < SHADOW_CASCADES; k++ ) {
		if ( distance < shadow_info.splits[ k ] ) {
			cascade = k;
			break;
		}
	}
	var light = sample_cascade( cascade, rel, n );
	// blend band at the end of this cascade
	let start = select( 0.0, shadow_info.splits[ max( cascade, 1u ) - 1u ], cascade > 0u );
	let end = shadow_info.splits[ cascade ];
	let band = ( end - start ) * shadow_info.params.z;
	let t = smoothstep( end - band, end, distance );
	if ( t > 0.0 ) {
		var next = 1.0;
		if ( cascade + 1u < SHADOW_CASCADES ) {
			next = sample_cascade( cascade + 1u, rel, n );
		}
		light = mix( light, next, t );
	}
	return light;
}
