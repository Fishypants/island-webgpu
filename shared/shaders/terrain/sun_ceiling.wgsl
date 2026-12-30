// ---------------------------------------------------------------------------
// Sun shadow ceiling: for each spot over the island, the height below which the air is in the
// island's shadow. Read by the sun shafts (clouds/cloud_march.wgsl), so the ridges block light in
// the air as well as the clouds.
//
// For a texel at xz, walk toward the sun along the ground: a ridge of height h at horizontal
// distance d shadows everything below h - d * tan( sun elevation ) here. The ceiling is the
// highest of those over the walk. Built by island/clouds.js only when the sun or the terrain
// changed (renderer.sun_ceiling_map, r32float, metres; covers the terrain square).
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/terrain_common.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 2 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var ceiling_out : texture_storage_2d<r32float, write>;

const CEILING_STEPS : i32 = 96;
const FIRST_STEP : f32 = 2.0;     // metres
const STEP_GROWTH : f32 = 1.075;  // each step 7.5 % longer: reaches about 2 km in 96 steps

@compute @workgroup_size( 8, 8 )
fn cs_sun_ceiling( @builtin( global_invocation_id ) id : vec3u ) {
	let size = textureDimensions( ceiling_out );
	if ( any( id.xy >= size ) ) {
		return;
	}
	// this texel's world xz (the map covers the terrain square)
	let xz = ( ( vec2f( id.xy ) + 0.5 ) / vec2f( size ) - 0.5 ) * info.terrain_size;
	let sun = frame.sun_dir;
	let flat_length = length( sun.xz );
	// sun below the horizon, or straight overhead: no useful ceiling
	if ( sun.y <= 0.01 || flat_length < 1e-4 ) {
		textureStore( ceiling_out, id.xy, vec4f( -1e4, 0.0, 0.0, 0.0 ) );
		return;
	}
	let toward_sun = sun.xz / flat_length;
	let slope = sun.y / flat_length;   // rise per metre walked toward the sun
	var ceiling = -1e4;
	var d = FIRST_STEP;
	var step_size = FIRST_STEP;
	for ( var i = 0; i < CEILING_STEPS; i++ ) {
		let h = terrain_height( height_map, info, xz + toward_sun * d );
		ceiling = max( ceiling, h - d * slope );
		step_size *= STEP_GROWTH;
		d += step_size;
	}
	textureStore( ceiling_out, id.xy, vec4f( ceiling, 0.0, 0.0, 0.0 ) );
}
