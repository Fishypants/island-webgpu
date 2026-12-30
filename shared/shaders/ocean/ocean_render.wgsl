// ---------------------------------------------------------------------------
// The sea surface. Draws a camera-centred grid out toward the horizon, moved by
// the three FFT wave cascades (ocean/ocean_fft.wgsl), and shades it: sky
// reflection and sun glint by Fresnel, the seabed seen through the water
// (refracted, from a copy of the scene drawn so far), light absorbed with depth
// (clear, then turquoise, then deep blue), foam where waves fold, and the
// atmosphere between the camera and the water.
//
// Lighting follows Bruneton, Neyret and Holzschuch, "Real-time Realistic Ocean Lighting
// using Seamless Transitions from Geometry to BRDF" (2010): waves too small to see in a
// pixel are not dropped but turned into roughness (slope variance from the mip maps of the
// slopes and slopes squared), and the sun glint, Fresnel and sky reflection are averaged
// over that roughness. So the sea keeps the same brightness from near to far.
//
// Foam: each wave cascade carries foam coverage (fresh at folding crests, then fading).
// Backlight (light through the waves): sunlight entering the back of a wave scatters in
// the water and comes out of its front face, tinted by the water's absorption.
//	- through the wave: strongest where the view ray, bent into the water by the surface,
//	  heads toward the sun (seen level, so it shows with the sun high as well as low)
//	- ambient scatter: a soft glow over the crests from the sun above, stronger on taller crests
// Both grow from the troughs (none) to the crests (full), over the crest height range above and
// below sea level, and only show when the water is seen at a low angle (looking across the waves,
// through their tops; looking straight down there is no thin wave between you and the light).
//
// Reflections: the sky and terrain from a small cubemap around the camera (blurrier mip
// levels for rougher water), with screen-space reflections on top: the reflected ray is
// marched across the screen against the scene's depth copy, and where it hits something on
// screen (cliffs, rocks, beaches) that pixel's colour is used, fading out toward the screen
// edges, with distance and on rough water.
//
// Foam patterns: two Material Editor materials (layer 0: the main foam, layer 1: the lingering web
// foam behind breaking waves). A foam pattern (a Material Editor material's height, warped here so it never visibly tiles
// and slowly crawls) turns coverage into foam: solid when fresh, a lacy web of
// streaks as it fades, then nothing.
//
// Grid: LEVELS square rings of QUADS x QUADS quads, each ring twice the spacing of
// the one inside it. Each ring is snapped to its own grid (so the waves do not swim as
// the camera moves) and leaves a hole where the finer ring sits. Near the outer edge
// of each ring, every other vertex slides onto its even neighbour (geomorphing), so
// the edge matches the coarser ring outside it with no cracks.
//
// One instance per ring: draw( 6 * QUADS * QUADS, LEVELS ).
//
// Seen from below (the camera under the water, per pixel: ocean/water_level.wgsl), the surface is
// shaded as the underside instead: Snell's window (the sky and land bent through a cone overhead)
// and total internal reflection outside it (the water's own glow mirrored back down). The water
// between the camera and the surface is added afterwards by the underwater fog (ocean/underwater.wgsl).
//
// cs_water_level (compute, one thread a frame): the water surface's height and slope right at the
// camera, for the per-pixel above / below test.
// ---------------------------------------------------------------------------

// #include lib/terrain_common.wgsl
// #include sky/placeholder_water.wgsl

// #include ocean/ocean_params.wgsl
// #include ocean/water_medium.wgsl
// #include ocean/water_level.wgsl
// #include ocean/swell.wgsl
// #include lib/cloud_shadow.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> ocean : OceanRender;
@group( 0 ) @binding( 2 ) var displacement_map : texture_2d_array<f32>;
@group( 0 ) @binding( 3 ) var slopes_map : texture_2d_array<f32>;
@group( 0 ) @binding( 4 ) var ocean_sampler : sampler;
@group( 0 ) @binding( 5 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 6 ) var height_map : texture_2d<f32>;
@group( 0 ) @binding( 7 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 8 ) var multiscatter_lut : texture_2d<f32>;
@group( 0 ) @binding( 9 ) var lut_sampler : sampler;
@group( 0 ) @binding( 10 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 11 ) var scene_colour : texture_2d<f32>;
@group( 0 ) @binding( 12 ) var scene_depth : texture_depth_2d;
@group( 0 ) @binding( 13 ) var moments_map : texture_2d_array<f32>;
@group( 0 ) @binding( 14 ) var foam_map : texture_2d_array<f32>;      // foam pattern (Material Editor height)
@group( 0 ) @binding( 15 ) var foam_sampler : sampler;
@group( 0 ) @binding( 16 ) var foam_normal_map : texture_2d_array<f32>;   // the foam material's normal map
@group( 0 ) @binding( 17 ) var reflection_cube : texture_cube<f32>;      // sky and terrain around the camera (island/reflections.js)
@group( 0 ) @binding( 18 ) var shore_map : texture_2d<f32>;              // distance and direction to the shore (ocean/shore_map.wgsl)
@group( 0 ) @binding( 19 ) var sim_map : texture_2d<f32>;                // shore simulation: surface height, velocity, depth (ocean/shore_sim.wgsl)
@group( 0 ) @binding( 21 ) var cloud_shadow_map : texture_2d<f32>;        // island/clouds.js (lib/cloud_shadow.wgsl)
@group( 0 ) @binding( 20 ) var sim_foam : texture_2d<f32>;               // shore simulation foam: r = amount, g = fresh, b = place on the wave
@group( 0 ) @binding( 22 ) var<storage, read_write> water_level_out : array<vec4f, 4>;   // cs_water_level writes it
@group( 0 ) @binding( 23 ) var<storage, read> water_level : array<vec4f, 2>;             // the surface at the camera (ocean/water_level.wgsl)

// What the shore simulation gives the water surface at a point.
struct ShoreWave {
	offset : vec3f,     // displacement to add to the flat sea point (metres; the simulated water level, and the lip's push)
	stage : f32,        // debug colour: 0 swell .. 0.5 breaking .. 0.75 bore .. 1 on land; -1 = outside the simulation
	weight : f32,       // how much the simulation counts here (0 out at sea, 1 inside the band)
	near : f32,         // how far the open sea's chop has calmed down: 0 out at sea .. 1 almost at the waterline
	lip : f32,          // 0..1: how thin and forward-leaning the water is (the curling lip)
	foam : f32,         // 0..1 solid foam (the breaking lip): the main foam pattern
	web : f32,          // 0..1 lingering foam (behind the lip, the swash and backwash): the web foam pattern
	flow : vec2f,       // water velocity (m / s): the foam patterns are carried along it
	churn : f32,        // 0..1 how stirred up the water is (bubbles in it make it milky white)
	dry : bool,         // on the sand beyond the water's reach this frame: the water pixel is not drawn
}

// The shore simulation's map read with a smooth (cubic B-spline) filter instead of plain
// bilinear: bilinear is only smooth inside each cell and creases along the cell edges, and with
// the lighting reading the surface's slope those creases showed as a blocky grid. Four bilinear
// reads, placed to give the cubic weights (Sigg and Hadwiger 2005).
fn sample_sim_smooth( uv : vec2f ) -> vec4f {
	let size = vec2f( textureDimensions( sim_map ) );
	let p = uv * size - 0.5;
	let base = floor( p );
	let f = p - base;
	let f2 = f * f;
	let f3 = f2 * f;
	let w0 = ( 1.0 - 3.0 * f + 3.0 * f2 - f3 ) / 6.0;
	let w1 = ( 4.0 - 6.0 * f2 + 3.0 * f3 ) / 6.0;
	let w2 = ( 1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3 ) / 6.0;
	let w3 = f3 / 6.0;
	let g0 = w0 + w1;
	let g1 = w2 + w3;
	let h0 = ( base - 0.5 + w1 / g0 ) / size;
	let h1 = ( base + 1.5 + w3 / g1 ) / size;
	let a = textureSampleLevel( sim_map, lut_sampler, vec2f( h0.x, h0.y ), 0.0 );
	let b = textureSampleLevel( sim_map, lut_sampler, vec2f( h1.x, h0.y ), 0.0 );
	let c = textureSampleLevel( sim_map, lut_sampler, vec2f( h0.x, h1.y ), 0.0 );
	let d = textureSampleLevel( sim_map, lut_sampler, vec2f( h1.x, h1.y ), 0.0 );
	return ( a * g0.x + b * g1.x ) * g0.y + ( c * g0.x + d * g1.x ) * g1.y;
}

// What the water does near the shore. A band along the coast (from the waterline out to the band
// width) comes from the shore simulation, which is fed by the open sea just outside it. The two
// change places over a long stretch, or the end of the open sea's waves shows as a line: it starts
// the sea blend further out than the band, where the simulation follows the open sea's height (its
// driven cells reach out to 2.5 x the band). The big waves are the simulation's alone from 60 % of the
// band in; the small chop on top calms down all the way to the waterline.
// Breaking is found from the simulated water (a crest tall for its depth, with a steep front), and
// the curl is added there, along the flow.
// Foam comes from the simulation's carried foam (ocean/shore_sim.wgsl cs_foam), shaped by where the
// point sits on its wave (0 at the trough, 1 at the crest): the solid foam is that place raised to
// the crest falloff power, so it is white on the lip and gone well before the trough; the web foam
// is the older, longer-lived foam, also fading toward the troughs.
fn shore_surface( xz : vec2f ) -> ShoreWave {
	let uv = terrain_uv( info, xz );
	var wave : ShoreWave;
	wave.offset = vec3f( 0.0 );
	wave.stage = -1.0;
	wave.weight = 0.0;
	wave.near = 0.0;
	wave.lip = 0.0;
	wave.foam = 0.0;
	wave.web = 0.0;
	wave.flow = vec2f( 0.0 );
	wave.churn = 0.0;
	wave.dry = false;
	if ( ocean.shore1.y < 0.5 || any( uv < vec2f( 0.0 ) ) || any( uv > vec2f( 1.0 ) ) ) {
		return wave;
	}
	let state = sample_sim_smooth( uv );
	let level = state.x;
	let velocity = state.yz;
	let water = state.w;
	let bed = terrain_height( height_map, info, xz );   // (the map's level is not ground + depth on dry cells)
	let band = ocean.shore2.z;
	let map = textureSampleLevel( shore_map, lut_sampler, uv, 0.0 );
	let start = -band - min( ocean.above.w, band * 1.4 );
	let blend = smoothstep( start, -band * 0.6, map.w );
	if ( blend <= 0.0 ) {
		return wave;
	}
	let speed = length( velocity );
	let along_flow = velocity / max( speed, 1e-4 );
	// how fast the water runs up the beach (+) or back down it (-)
	let up_beach = dot( velocity, map.yz / max( length( map.yz ), 1e-5 ) );

	// how steeply the water surface drops in the direction the water moves (a wave's front, or the
	// face of a bore), measured across two cells either side so single-cell noise does not count
	let texel = 1.0 / f32( textureDimensions( sim_map ).x );
	let level_ahead = sample_sim_smooth( uv + along_flow * texel * 2.0 ).x;
	let level_behind = sample_sim_smooth( uv - along_flow * texel * 2.0 ).x;
	let cell = 1.0 / max( ocean.shore2.x, 1e-4 );
	let front_slope = ( level_behind - level_ahead ) / ( 4.0 * cell );
	// the flow direction is only meaningful where the water really moves: in slow water it swings
	// about from pixel to pixel, which threw the curl in random directions (thin folded slivers)
	let steady_flow = smoothstep( 0.4, 1.2, speed );

	// breaking: a crest standing well above sea level and tall for the depth under it, with a steep
	// front, in water that is really moving. Only over water at least ~0.4 m deep: on the sand flats
	// any thin sheet is "tall for its depth".
	var breaking = 0.0;
	var forward = vec2f( 0.0 );
	if ( bed < 0.0 ) {
		let tall = level / max( -bed, 0.1 );
		breaking = smoothstep( 0.35, 0.6, tall ) * smoothstep( 0.12, 0.35, front_slope ) * smoothstep( 0.1, 0.3, level ) * smoothstep( 0.2, 0.6, -bed ) * steady_flow;
		// the lip, thrown forward along the flow (the maths cheat for the curl), at most 0.6 m (x curl):
		// pushed further than the surface's own spacing, it folded the mesh over into slivers
		let lip = breaking * ocean.shore1.x;
		forward = along_flow * min( lip * level * 1.2, 0.6 * ocean.shore1.x );
		wave.lip = lip;
		wave.stage = 0.5 + 0.25 * breaking;
	}
	wave.offset = vec3f( forward.x, level * blend, forward.y );
	wave.weight = blend;
	wave.near = smoothstep( start, -band * 0.1, map.w );
	// on land: dry where (almost) no water is left, or where the (smoothed) water surface is under the
	// real ground at this exact point
	wave.dry = bed > -0.05 && ( water < 0.02 || level < bed + 0.01 );

	// foam from the simulation: r = how much (long-lived), g = fresh foam (just made at a breaking
	// crest, short-lived), b = where this point is on its wave (0 trough .. 1 crest)
	let carried = textureSampleLevel( sim_foam, lut_sampler, uv, 0.0 );
	let on_wave = carried.b;
	let crest_mask = pow( on_wave, max( ocean.shore3.z, 0.1 ) );
	// solid: the breaking lip itself, and the fresh foam spilling down from it, both shaped by the ramp
	let crest_top = breaking * smoothstep( 0.0, 0.25, level );
	let bore_face = smoothstep( 0.1, 0.3, front_slope ) * smoothstep( 1.5, 3.0, speed ) * smoothstep( 0.05, 0.2, water );
	let solid = max( max( crest_top, bore_face ), saturate( carried.g * 1.5 ) ) * crest_mask;
	// web: the older foam left behind, thinning toward the troughs (keeping the trough web part), and a
	// soft band along the run-up's leading edge where the water is a few cm deep and moving up the beach
	let run_edge = smoothstep( 0.002, 0.012, water ) * ( 1.0 - smoothstep( 0.02, 0.15, water ) ) * smoothstep( 0.0, 0.8, up_beach ) * smoothstep( -0.6, 0.0, bed );
	let web = max( saturate( carried.r * 1.5 ) * mix( ocean.shore6.x, 1.0, sqrt( on_wave ) ), 0.8 * run_edge );
	wave.foam = solid * blend;
	wave.web = web * blend;
	wave.flow = velocity * blend;
	// churn: water stirred up enough to be full of tiny bubbles: fast water in the shallows, and always
	// at breaking crests, bore faces and fresh foam. Fades out in deeper water.
	let churn_speed = smoothstep( 0.0, CHURN_SPEED, speed - 0.3 );
	let churn_depth = 1.0 - smoothstep( CHURN_DEPTH * 0.5, CHURN_DEPTH, max( -bed, 0.0 ) );
	wave.churn = saturate( max( churn_speed * churn_depth * smoothstep( 0.01, 0.06, water ), max( max( breaking, bore_face ), carried.g ) ) ) * blend;
	// the churned water is the base under the foam: wherever there is foam there is milky water under
	// it, so the gaps in the foam pattern show white water, not clear water
	wave.churn = max( wave.churn, max( wave.foam, wave.web * 0.7 ) );
	if ( bed > 0.0 ) {
		wave.stage = 1.0;
	}
	return wave;
}

// #include lib/noise.wgsl

const REFRACTION_FULL_DEPTH : f32 = 2.0;   // metres of water under the surface for the full refraction bend
const FLOW_PERIOD : f32 = 1.2;    // seconds: how long the foam pattern slides before it restarts
const FLOW_MAX_SLIDE : f32 = 5.0; // metres: the furthest the pattern slides in one period (keeps up with surf up to ~4 m / s)
const CONTACT_SPEED : f32 = 0.6;        // m / s: water this fast gets the full contact foam (slower water less)
const CHURN_SPEED : f32 = 2.0;          // m / s: water this fast is fully churned
const CHURN_DEPTH : f32 = 1.5;          // metres: churn fades out in water deeper than this

struct VertexOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) rel : vec3f,          // displaced position, camera-relative
	@location( 1 ) grid_xz : vec2f,      // undisplaced world xz (where the wave maps are read)
	@location( 2 ) calm : f32,           // 0 in shallow water (waves damped), 1 in open water
	@location( 3 ) wave_height : f32,    // height of the waves here (m, + = crest)
}

// How strongly each cascade shows at a distance (they fade out far away, where they would only shimmer).
fn cascade_weights( distance : f32 ) -> vec3f {
	return saturate( 1.0 - distance / ocean.fade.xyz );
}

// How much of each open-sea cascade shows here. Normally all of them calm down in shallow water.
// From the sea, across the simulation band the big swell cascades (0, 1) give way to the simulated
// water, while the small chop (2) stays on top of it, sinking to the surf chop strength near the
// waterline. band, near: ShoreWave's weight and near.
fn cascade_scale( c : u32, calm : f32, band : f32, near : f32 ) -> f32 {
	if ( c < 2u ) {
		return calm * ( 1.0 - band );
	}
	return mix( calm, ocean.shore5.z, near );
}

// The slopes of one cascade, read smoothly. Where the texture is magnified (close to the camera,
// a texel covering several pixels) plain bilinear filtering leaves a kink in the slope at every
// texel edge, which the sun glint and Snell's window show as blocky, grid-aligned highlights.
// There it is read with a cubic B-spline filter instead (4 bilinear reads, smooth across texel
// edges); further away, where the mips take over, the usual filtered read is used.
fn smooth_slopes_sample( uv : vec2f, layer : u32 ) -> vec4f {
	let size = vec2f( textureDimensions( slopes_map ) );
	let usual = textureSample( slopes_map, ocean_sampler, uv, layer );
	// how magnified the texture is here: texels per pixel (below 1 = magnified)
	let texel = uv * size;
	let texels_per_pixel = max( length( dpdx( texel ) ), length( dpdy( texel ) ) );
	// cubic B-spline as 4 bilinear reads: the weights of each pair of texels are folded into one
	// read placed between them
	let base = floor( texel - 0.5 ) + 0.5;
	let f = texel - base;
	let f2 = f * f;
	let f3 = f2 * f;
	let w0 = ( 1.0 - 3.0 * f + 3.0 * f2 - f3 ) / 6.0;
	let w1 = ( 4.0 - 6.0 * f2 + 3.0 * f3 ) / 6.0;
	let w2 = ( 1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3 ) / 6.0;
	let w3 = f3 / 6.0;
	let g0 = w0 + w1;
	let g1 = w2 + w3;
	let p0 = ( base - 1.0 + w1 / g0 ) / size;
	let p1 = ( base + 1.0 + w3 / g1 ) / size;
	let a = textureSampleLevel( slopes_map, ocean_sampler, vec2f( p0.x, p0.y ), layer, 0.0 );
	let b = textureSampleLevel( slopes_map, ocean_sampler, vec2f( p1.x, p0.y ), layer, 0.0 );
	let c = textureSampleLevel( slopes_map, ocean_sampler, vec2f( p0.x, p1.y ), layer, 0.0 );
	let d = textureSampleLevel( slopes_map, ocean_sampler, vec2f( p1.x, p1.y ), layer, 0.0 );
	let smooth_read = ( a * g0.x + b * g1.x ) * g0.y + ( c * g0.x + d * g1.x ) * g1.y;
	// cubic while magnified, handing over to the usual read as a texel shrinks to a pixel
	return mix( smooth_read, usual, smoothstep( 0.5, 1.0, texels_per_pixel ) );
}

// The same for the lighting only (the slopes): over the band the medium and small cascades keep
// lighting the surface at the surf detail strength, so the breaking waves and the surf carry the open
// sea's chop in their shading even where their shape comes from the simulation.
fn cascade_shading_scale( c : u32, calm : f32, band : f32, near : f32 ) -> f32 {
	if ( c == 0u ) {
		return calm * ( 1.0 - band );
	}
	return mix( calm, max( ocean.shore5.w, cascade_scale( c, calm, band, near ) ), near );
}

// Waves calm down in shallow water and stop at the shore.
fn wave_calm( xz : vec2f ) -> f32 {
	let ground = terrain_height( height_map, info, xz );
	return saturate( -ground / max( ocean.look.y, 0.01 ) );
}

// How far the sea surface point that sits at xz when flat is moved: the wave cascades and the swell,
// then the breaking waves near the shore (and the swash on the sand: there the offset is the water's height).
// Inside the shore band the simulation carries the swell (it is driven by it), so the open sea's
// swell fades out across the band, as the big cascades do.
// The shore comes first: its band decides how much of the open sea's waves show. `distance` fades
// the cascades out far away; the wave maps are read at a mip that matches `spacing` (metres between
// grid points), so waves smaller than the grid do not jitter it. The one place the surface's shape
// is worked out: the grid (vs_main) and the water level at the camera (cs_water_level) both use it.
fn water_displacement( xz : vec2f, distance : f32, spacing : f32, calm : f32 ) -> vec3f {
	let shore = shore_surface( xz );
	let weights = cascade_weights( distance );
	var displacement = vec3f( 0.0 );
	for ( var c = 0u; c < 3u; c++ ) {
		if ( weights[ c ] > 0.0 ) {
			let texel = ocean.patch_size[ c ] / 256.0;
			let lod = max( log2( spacing / texel ), 0.0 );
			let uv = xz / ocean.patch_size[ c ];
			displacement += textureSampleLevel( displacement_map, ocean_sampler, uv, c, lod ).xyz * weights[ c ] * cascade_scale( c, calm, shore.weight, shore.near );
		}
	}
	displacement.y += swell_level( xz ) * ( 1.0 - shore.weight );
	return displacement + shore.offset;
}

// The water surface right at the camera: its height and slope there (one thread, once a frame).
// The waves also move the water sideways, so the point found under the camera started somewhere
// else: a few rounds of "start from where it must have come from" find it.
@compute @workgroup_size( 1 )
fn cs_water_level() {
	let target_xz = frame.cam_pos.xz;
	var start_xz = target_xz;
	var displacement = vec3f( 0.0 );
	for ( var i = 0; i < 4; i++ ) {
		displacement = water_displacement( start_xz, 0.0, ocean.patch_size.w, wave_calm( start_xz ) );
		start_xz = target_xz - displacement.xz;
	}
	let height = displacement.y;
	// slope: the height a short step either way (half a metre, enough for the plane over the lens)
	let e = 0.5;
	let height_px = water_displacement( start_xz + vec2f( e, 0.0 ), 0.0, ocean.patch_size.w, wave_calm( start_xz + vec2f( e, 0.0 ) ) ).y;
	let height_nx = water_displacement( start_xz - vec2f( e, 0.0 ), 0.0, ocean.patch_size.w, wave_calm( start_xz - vec2f( e, 0.0 ) ) ).y;
	let height_pz = water_displacement( start_xz + vec2f( 0.0, e ), 0.0, ocean.patch_size.w, wave_calm( start_xz + vec2f( 0.0, e ) ) ).y;
	let height_nz = water_displacement( start_xz - vec2f( 0.0, e ), 0.0, ocean.patch_size.w, wave_calm( start_xz - vec2f( 0.0, e ) ) ).y;
	let slope = vec2f( height_px - height_nx, height_pz - height_nz ) / ( 2.0 * e );
	water_level_out[ 0 ] = vec4f( height, slope.x, slope.y, 1.0 );
	// underwater exposure (read by the tone mapping): the light reaching the camera fades with depth,
	// and the exposure opens up to follow it, as the eye adapts (same partial adaptation as above
	// water), plus the underwater exposure offset, faded in over the first half metre under
	let depth = max( height - frame.cam_pos.y, 0.0 );
	let light_left = exp( -water_extinction() * ocean.shore7.z * depth );
	let fraction = max( dot( light_left, vec3f( 0.2126, 0.7152, 0.0722 ) ), 1e-3 );
	let exposure = pow( 1.0 / fraction, 0.78 ) * exp2( ocean.under.y * smoothstep( 0.0, 0.5, depth ) );
	water_level_out[ 1 ] = vec4f( exposure, depth, 0.0, 1.0 );

	// going under and coming up (ocean/water_level.wgsl): when each last happened. A few centimetres
	// either way count as no change, so a ripple at the lens does not set it off over and over
	var crossing = water_level_out[ 2 ];
	var swarm = water_level_out[ 3 ].xyz;
	let was_under = crossing.z > 0.5;
	let is_under = height - frame.cam_pos.y > select( 0.04, -0.04, was_under );
	if ( is_under && !was_under ) {
		crossing.x = frame.time;
		swarm = frame.cam_pos;
	}
	if ( !is_under && was_under ) {
		crossing.y = frame.time;
	}
	// the middle of the dive's bubbles: dragged along by the camera at first, then left behind
	let follow = 9.0 * ( 1.0 - smoothstep( 0.3, 1.6, frame.time - crossing.x ) );
	let time_step = clamp( frame.time - crossing.w, 0.0, 0.1 );
	swarm += ( frame.cam_pos - swarm ) * ( 1.0 - exp( -follow * time_step ) );
	water_level_out[ 2 ] = vec4f( crossing.xy, select( 0.0, 1.0, is_under ), frame.time );
	water_level_out[ 3 ] = vec4f( swarm, 0.0 );
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32, @builtin( instance_index ) level : u32 ) -> VertexOut {
	var out : VertexOut;
	let quads = u32( ocean.fade.w );
	let spacing = ocean.patch_size.w * f32( 1u << level );

	// which quad and which corner of it
	let quad = vertex_index / 6u;
	let corner_index = vertex_index % 6u;
	var corner = vec2u( 0u, 0u );
	if ( corner_index == 1u || corner_index == 4u ) {
		corner = vec2u( 1u, 0u );
	} else if ( corner_index == 2u || corner_index == 3u ) {
		corner = vec2u( 0u, 1u );
	} else if ( corner_index == 5u ) {
		corner = vec2u( 1u, 1u );
	}
	let quad_xz = vec2u( quad % quads, quad / quads );

	// this ring's centre, snapped to twice its spacing (so the odd / even vertex pattern stays fixed)
	let centre = floor( frame.cam_pos.xz / ( 2.0 * spacing ) ) * ( 2.0 * spacing );
	let half_size = f32( quads / 2u ) * spacing;
	let corner_index_world = floor( ( centre - half_size ) / spacing + 0.5 ) + vec2f( quad_xz + corner );
	var xz = corner_index_world * spacing;

	// leave a hole where the finer ring sits (collapse the quad to nothing)
	if ( level > 0u ) {
		let inner_spacing = spacing * 0.5;
		let inner_centre = floor( frame.cam_pos.xz / ( 2.0 * inner_spacing ) ) * ( 2.0 * inner_spacing );
		let inner_half = f32( quads / 2u ) * inner_spacing;
		let quad_centre = ( floor( ( centre - half_size ) / spacing + 0.5 ) + vec2f( quad_xz ) + 0.5 ) * spacing;
		let offset = abs( quad_centre - inner_centre );
		if ( max( offset.x, offset.y ) < inner_half ) {
			out.position = vec4f( 0.0, 0.0, -1.0, 1.0 );
			return out;
		}
	}

	// geomorph: near the ring's outer edge, odd vertices slide onto their even neighbour
	let edge = max( abs( xz.x - centre.x ), abs( xz.y - centre.y ) ) / half_size;
	let morph = saturate( ( edge - 0.75 ) / 0.2 );
	let odd = corner_index_world - 2.0 * floor( corner_index_world * 0.5 );   // 1 for odd indices, 0 for even
	xz -= odd * spacing * morph;

	// Toward the ring's edge the wave maps are read at the coarser ring's mip (spacing x 2), so both
	// rings read exactly the same heights where they meet (otherwise thin cracks open along the seam).
	let calm = wave_calm( xz );
	let rel_flat = vec3f( xz.x - frame.cam_pos.x, -frame.cam_pos.y, xz.y - frame.cam_pos.z );
	let displacement = water_displacement( xz, length( rel_flat ), spacing * ( 1.0 + morph ), calm );

	out.rel = rel_flat + displacement;
	out.grid_xz = xz;
	out.calm = calm;
	out.wave_height = displacement.y;
	out.position = frame.view_proj * vec4f( out.rel, 1.0 );
	return out;
}

// Complementary error function (Abramowitz and Stegun 7.1.26, good to about 1e-7).
fn erfc_approx( x : f32 ) -> f32 {
	let t = 1.0 / ( 1.0 + 0.3275911 * abs( x ) );
	let poly = t * ( 0.254829592 + t * ( -0.284496736 + t * ( 1.421413741 + t * ( -1.453152027 + t * 1.061405429 ) ) ) );
	let result = poly * exp( -x * x );
	return select( 2.0 - result, result, x >= 0.0 );
}

// Smith shadowing for a rough surface with slope variance sigma2 seen at cos_theta from straight up:
// how many facets are hidden behind others (0 = none).
fn smith_lambda( cos_theta : f32, sigma2 : f32 ) -> f32 {
	let v = cos_theta / sqrt( max( ( 1.0 - cos_theta * cos_theta ) * 2.0 * sigma2, 1e-8 ) );
	return max( 0.0, ( exp( -v * v ) - v * sqrt( PI ) * erfc_approx( v ) ) / ( 2.0 * v * sqrt( PI ) ) );
}

// Slope variance seen along a horizontal direction (sigma2 is per world axis x, z).
fn sigma2_along( direction : vec3f, sigma2 : vec2f ) -> f32 {
	let flat_dir = direction.xz;
	let length2 = max( dot( flat_dir, flat_dir ), 1e-6 );
	return ( sigma2.x * flat_dir.x * flat_dir.x + sigma2.y * flat_dir.y * flat_dir.y ) / length2;
}

// Fraction of light reflected, averaged over the rough surface (Bruneton 2010 fit).
fn mean_fresnel( cos_view : f32, sigma_view : f32 ) -> f32 {
	return 0.02 + 0.98 * pow( 1.0 - cos_view, 5.0 * exp( -2.69 * sigma_view ) ) / ( 1.0 + 22.7 * pow( sigma_view, 1.5 ) );
}

// Sun glint: sun light reflected toward the camera by the facets of a rough surface with
// mean normal n and slope variance sigma2 (Gaussian slopes, Smith shadowing). Returns a factor
// for the sun illuminance.
fn sun_glint( l : vec3f, v : vec3f, n : vec3f, sigma2 : vec2f ) -> f32 {
	let h = normalize( l + v );
	// the half vector's slope in the mean surface's frame
	let tangent_x = normalize( vec3f( n.y, -n.x, 0.0 ) );
	let tangent_z = cross( tangent_x, n );
	let z_h = max( dot( h, n ), 1e-3 );
	let zeta = vec2f( dot( h, tangent_x ), dot( h, tangent_z ) ) / z_h;
	let p = exp( -0.5 * ( zeta.x * zeta.x / sigma2.x + zeta.y * zeta.y / sigma2.y ) ) / ( 2.0 * PI * sqrt( sigma2.x * sigma2.y ) );
	let z_l = max( dot( l, n ), 0.01 );
	let z_v = max( dot( v, n ), 0.01 );
	let shadowing = 1.0 + smith_lambda( z_l, sigma2_along( l, sigma2 ) ) + smith_lambda( z_v, sigma2_along( v, sigma2 ) );
	let fresnel = 0.02 + 0.98 * pow( 1.0 - saturate( dot( v, h ) ), 5.0 );
	return fresnel * p / ( shadowing * z_v * z_h * z_h * z_h * z_h * 4.0 );
}

// What a screen-space reflection ray found.
struct ReflectionHit {
	colour : vec3f,     // the scene's colour where the ray hit
	trust : f32,        // how much to trust it (0 = nothing found)
	distance : f32,     // how far the ray went to the hit (m)
}

// Screen-space reflection: marches the ray from start (camera-relative) along dir against the
// scene's depth copy. Used above the water (the sky side) and below it (the mirror of the seabed).
fn trace_ssr( start : vec3f, dir : vec3f, jitter : f32 ) -> ReflectionHit {
	var result : ReflectionHit;
	result.colour = vec3f( 0.0 );
	result.trust = 0.0;
	result.distance = 0.0;
	let steps = i32( ocean.reflect.z );
	let max_distance = ocean.reflect.w;
	let size = vec2i( textureDimensions( scene_depth ) );
	// distance of the near plane (depth = near / view distance with the infinite reversed-Z projection)
	let near_point = frame.inv_view_proj * vec4f( 0.0, 0.0, 1.0, 1.0 );
	let near = length( near_point.xyz / near_point.w );
	var previous_t = 0.0;
	for ( var i = 0; i < steps; i++ ) {
		// steps grow with distance (fine near the water, coarse far away)
		let f = ( f32( i ) + jitter ) / f32( steps );
		let t = max_distance * f * f;
		let p = start + dir * t;
		let clip = frame.view_proj * vec4f( p, 1.0 );
		if ( clip.w <= 0.0 ) {
			break;
		}
		let ndc = clip.xyz / clip.w;
		if ( abs( ndc.x ) > 1.0 || abs( ndc.y ) > 1.0 ) {
			break;   // left the screen
		}
		let pixel = clamp( vec2i( vec2f( ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5 ) * frame.resolution ), vec2i( 0 ), size - 1 );
		let scene = textureLoad( scene_depth, pixel, 0 );
		if ( scene > 0.0 && ndc.z < scene ) {
			// the ray went behind something: is it a real hit (close behind its front) or did it pass behind?
			let behind = near / max( ndc.z, 1e-9 ) - near / scene;
			let step_length = t - previous_t;
			if ( behind < ocean.reflect2.x + step_length ) {
				// refine between the last point in front and this one
				var lo = previous_t;
				var hi = t;
				var hit_uv = vec2f( ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5 );
				for ( var k = 0; k < 5; k++ ) {
					let mid = ( lo + hi ) * 0.5;
					let q = frame.view_proj * vec4f( start + dir * mid, 1.0 );
					let q_ndc = q.xyz / q.w;
					let q_pixel = clamp( vec2i( vec2f( q_ndc.x * 0.5 + 0.5, 0.5 - q_ndc.y * 0.5 ) * frame.resolution ), vec2i( 0 ), size - 1 );
					let q_scene = textureLoad( scene_depth, q_pixel, 0 );
					if ( q_scene > 0.0 && q_ndc.z < q_scene ) {
						hi = mid;
						hit_uv = vec2f( q_ndc.x * 0.5 + 0.5, 0.5 - q_ndc.y * 0.5 );
					} else {
						lo = mid;
					}
				}
				let edge = max( abs( ndc.x ), abs( ndc.y ) );
				let trust = ( 1.0 - smoothstep( 0.8, 1.0, edge ) ) * ( 1.0 - smoothstep( 0.6, 1.0, f ) );
				// filtered between pixels (a nearest-pixel read sparkles where neighbouring rays land on different pixels)
				// the scene image's alpha is 0 on fish (shared/shaders/fish/fish.wgsl): not reflected
				let hit_colour = textureSampleLevel( scene_colour, lut_sampler, hit_uv, 0.0 );
				result.colour = hit_colour.rgb;
				result.trust = trust * hit_colour.a;
				result.distance = ( lo + hi ) * 0.5;
				return result;
			}
		}
		previous_t = t;
	}
	return result;
}

// The breakup noises (patches where the contact, edge and web foam thin out). Two octaves each; the
// contact and edge noise also drifts slowly with time. size: metres per noise cell.
fn contact_breakup_noise( p : vec2f, size_setting : f32 ) -> f32 {
	let drift_noise = frame.time * 0.03;
	let size = max( size_setting, 0.05 );
	return noise_perlin( p / size + drift_noise, vec2f( 0.0 ), 71u ) * 0.65 + noise_perlin( p / ( size * 0.37 ) - drift_noise, vec2f( 0.0 ), 72u ) * 0.35;
}

fn web_breakup_noise( p : vec2f ) -> f32 {
	let size = max( ocean.shore5.y, 0.1 );
	return noise_perlin( p / size, vec2f( 0.0 ), 81u ) * 0.6 + noise_perlin( p / ( size * 0.33 ), vec2f( 0.0 ), 82u ) * 0.4;
}

@fragment
fn fs_main( in : VertexOut ) -> @location( 0 ) vec4f {
	let distance = length( in.rel );
	let rd = in.rel / distance;
	let cam_km = frame.cam_pos * 0.001;
	let P0 = vec3f( cam_km.x, cam_km.y + ATMO_RG, cam_km.z );

	// slopes, roughness and foam from the cascades (mip mapped, so small waves average out with
	// distance; what averages out, and whole cascades as they fade, become roughness instead)
	let weights = cascade_weights( distance );
	let shore = shore_surface( in.grid_xz );
	// The breakup noises slide with the simulated water too (breakup flow x the water's speed), the same
	// way as the foam patterns: two copies half a period apart, cross-faded so the restart never shows.
	var breakup_slide = shore.flow * ocean.shore6.y * FLOW_PERIOD;
	breakup_slide *= min( 1.0, FLOW_MAX_SLIDE / max( length( breakup_slide ), 1e-4 ) );
	let breakup_phase_a = fract( frame.time / FLOW_PERIOD );
	let breakup_phase_b = fract( frame.time / FLOW_PERIOD + 0.5 );
	let breakup_to_b = abs( breakup_phase_a * 2.0 - 1.0 );
	let breakup_a = in.grid_xz - breakup_slide * breakup_phase_a;
	let breakup_b = in.grid_xz - breakup_slide * breakup_phase_b + vec2f( 37.0, 53.0 );
	let foam_weights = vec3f( 1.0, 0.7, 0.15 );     // foam mostly from the big waves' crests
	var slopes = vec4f( 0.0 );
	var sigma2 = vec2f( 0.0 );
	var coverage = 0.0;
	for ( var c = 0u; c < 3u; c++ ) {
		let uv = in.grid_xz / ocean.patch_size[ c ];
		let mean = smooth_slopes_sample( uv, c );
		let squares = textureSample( moments_map, ocean_sampler, uv, c ).xy;
		let total = textureSampleLevel( moments_map, ocean_sampler, vec2f( 0.5 ), c, 8.0 ).xy;   // the whole tile's variance
		let scale = cascade_shading_scale( c, in.calm, shore.weight, shore.near );
		slopes += mean * weights[ c ] * scale;
		sigma2 += ( max( squares - mean.xy * mean.xy, vec2f( 0.0 ) ) * weights[ c ] + total * ( 1.0 - weights[ c ] ) ) * scale * scale;
		coverage += textureSample( displacement_map, ocean_sampler, uv, c ).w * weights[ c ] * foam_weights[ c ] * scale;
	}
	// ripples smaller than the finest cascade (grows with the wind)
	sigma2 += vec2f( 0.0008 + 0.0002 * ocean.scatter.w );
	sigma2 = max( sigma2, vec2f( 2e-4 ) );
	coverage = saturate( coverage * ocean.look.z );

	// normal of the displaced surface (slopes divided by how much the surface was stretched)
	let stretch = max( vec2f( 1.0 ) + slopes.zw, vec2f( 0.2 ) );
	var n = normalize( vec3f( -slopes.x / stretch.x, 1.0, -slopes.y / stretch.y ) );
	// the breaking waves' surface: the displaced shape's own tangents (it can lean past upright in the
	// curl), measured across the surf normal smoothing distance either side. Wider = smoother shading:
	// the 1 m simulation's steep fronts and the curl's push vary from point to point, and measured
	// close up that showed as jagged dark teeth along the wave faces.
	if ( shore.weight > 0.0 ) {
		let e = max( ocean.shore6.z, 0.05 );
		let shore_px = shore_surface( in.grid_xz + vec2f( e, 0.0 ) );
		let shore_nx = shore_surface( in.grid_xz - vec2f( e, 0.0 ) );
		let shore_pz = shore_surface( in.grid_xz + vec2f( 0.0, e ) );
		let shore_nz = shore_surface( in.grid_xz - vec2f( 0.0, e ) );
		let along_x = vec3f( 2.0 * e, 0.0, 0.0 ) + shore_px.offset - shore_nx.offset;
		let along_z = vec3f( 0.0, 0.0, 2.0 * e ) + shore_pz.offset - shore_nz.offset;
		let n_shore = normalize( cross( along_z, along_x ) );
		n = normalize( n + n_shore - vec3f( 0.0, 1.0, 0.0 ) );
	}
	// breaking waves make their own foam (through the same pattern as the open sea's)
	coverage = max( coverage, saturate( shore.foam * ocean.shore3.x ) );
	var web_coverage = saturate( shore.web * ocean.shore3.y );
	let view_dir = -rd;
	// the wave normal as it is (pointing up), before the fix below: the underside (seen from below)
	// needs the real surface, and from below every normal "faces away" from the camera
	let n_wave = n;
	if ( dot( n, view_dir ) < 0.02 ) {
		// facing away from the camera (a wave back seen at a grazing angle): bend it to face us
		n = normalize( n + view_dir * ( 0.02 - dot( n, view_dir ) ) );
	}
	let n_dot_v = saturate( dot( n, view_dir ) );
	let sigma_view = sqrt( sigma2_along( view_dir, sigma2 ) );

	// light reaching the water
	let sun_t = atmo_transmittance_to_sun( P0, frame.sun_dir, transmittance_lut, lut_sampler );
	// the sun, through the clouds above this point of the water
	let sun = frame.sun_illum * sun_t * cloud_shadow( vec3f( in.grid_xz.x, 0.0, in.grid_xz.y ), frame.sun_dir );
	let sky_irradiance = irradiance[ 0 ].rgb;

	// ---- where the foam pattern sits (used by the foam further down) ----
	// Worked out here, before any pixel can leave early: the screen derivatives below need every
	// pixel of a 2 x 2 group still running.
	// the pattern is warped by slow noise, so it never repeats visibly and creeps over time
	let drift = frame.time * 0.05;
	let warp = vec2f( noise_perlin( in.grid_xz * 0.15 + drift, vec2f( 0.0 ), 11u ), noise_perlin( in.grid_xz * 0.15 + 17.3 - drift, vec2f( 0.0 ), 12u ) ) * ocean.foam.y * ocean.foam.x * 0.5;
	// The foam patterns sit on the water where it actually is: the breaking lip pushes the surface
	// forward (sideways), and reading the pattern where the water was before the push stretched it
	// across the pushed part.
	let foam_point = in.grid_xz + vec2f( shore.offset.x, shore.offset.z );
	let foam_base = foam_point + warp;
	// The patterns are read with the mip level of the unslid point: neighbouring pixels slide by
	// different amounts (the water's speed varies), and the texture unit took that as the pattern
	// being squeezed, picked a very blurry mip and the foam lost its texture.
	let base_dx = dpdx( foam_base ) * frame.texture_scale;
	let base_dy = dpdy( foam_base ) * frame.texture_scale;

	// ---- seen from below: Snell's window and total internal reflection ----
	if ( pixel_under_water( in.position.xy ) > 0.0 ) {
		if ( shore.dry ) {
			discard;
		}
		// the surface faces down toward us; the view ray leaves the water into the air (1.33 to 1)
		let n_down = -n_wave;
		let into_air = refract( rd, n_down, 1.33 );
		// the mirror: the water below reflected by the underside, bent by the waves. What the
		// reflected ray finds on screen (seabed, rocks), seen back down through the water; where
		// it finds nothing, the water's own glow in that direction.
		// (kept pointing down: a reflection tipped upward by a steep wave would only meet the
		// surface again)
		var mirror_dir = reflect( rd, n_down );
		mirror_dir = normalize( vec3f( mirror_dir.x, min( mirror_dir.y, -0.02 ), mirror_dir.z ) );
		var mirror = water_fog( vec3f( 0.0 ), mirror_dir, 0.0, 4000.0, sun, sky_irradiance, ocean.shore7.y, ocean.under.z );
		if ( ocean.reflect.y > 0.5 && mirror_dir.y < 0.0 ) {
			let hit = trace_ssr( in.rel, mirror_dir, 0.5 );
			if ( hit.trust > 0.0 ) {
				let hit_depth = -mirror_dir.y * hit.distance;
				let seen = water_fog( water_seabed_light( hit.colour, hit_depth ), mirror_dir, 0.0, hit.distance, sun, sky_irradiance, ocean.shore7.y, ocean.under.z );
				mirror = mix( mirror, seen, saturate( hit.trust * ocean.reflect2.y ) );
			}
		}
		var under = mirror;   // outside Snell's window: total internal reflection, a perfect mirror
		if ( dot( into_air, into_air ) > 0.0 ) {
			// inside Snell's window: the sky and land above, bent; reflection rises to a mirror at the
			// window's edge (the critical angle), where the refracted ray grazes the surface
			let cos_out = saturate( dot( into_air, n_wave ) );
			let fresnel_under = 0.02 + 0.98 * pow( 1.0 - cos_out, 5.0 );
			var above = textureSampleLevel( reflection_cube, lut_sampler, into_air, 0.0 ).rgb;
			// the sun itself through the window, spread by the waves' roughness. The spread has a floor
			// that grows with distance (a far pixel covers many ripples, so the glint is a soft streak,
			// not one lucky facet), and the glint is capped at half the sun's light: a low sun right at
			// the window's edge otherwise lit single pixels far beyond anything else on screen.
			let spread = max( sigma2.x + sigma2.y, 0.004 + distance * 2e-4 );
			let glint = sun * exp( ( dot( into_air, frame.sun_dir ) - 1.0 ) / spread ) * 0.05 / spread;
			above += min( glint, sun * 0.5 );
			// window brightness: the sky is far brighter than anything under the water and clips to
			// white; this tones it down so its clouds and ripples still read
			under = above * ocean.under.x * ( 1.0 - fresnel_under ) + mirror * fresnel_under;
		}
		// foam blocks some of the light from above (a soft shade: the foam's pattern is not drawn from
		// below yet; mixing toward a sunlit foam colour lit the whole underside up like a lamp)
		let foam_cover = saturate( max( coverage, web_coverage ) * ocean.foam_look.x );
		under *= 1.0 - 0.3 * foam_cover;
		return vec4f( min( under, vec3f( 6e4 ) ), 1.0 );
	}

	// ---- refraction: the scene under the water, nudged by the waves ----
	let pixel = vec2i( in.position.xy );
	let size = vec2i( textureDimensions( scene_depth ) );
	// three kinds of bending: the swell (the two big cascades, read blurred) sways the seabed a lot,
	// every wave adds the fine shimmer, and wave faces turned away from the camera (seen edge-on,
	// like the slope of a wave before its crest) bend much more, as real refraction does at grazing angles
	var swell = vec2f( 0.0 );
	for ( var c = 0u; c < 2u; c++ ) {
		swell += textureSampleLevel( slopes_map, ocean_sampler, in.grid_xz / ocean.patch_size[ c ], c, 4.0 ).xy * weights[ c ];
	}
	swell *= in.calm;
	let edge = pow( 1.0 - n_dot_v, 3.0 );
	let bend = -swell * ocean.absorb.w + n.xz * ocean.look.w + n.xz * edge * ocean.foam.z;
	// The bend grows with the water's depth under this pixel: light through a few cm of water barely
	// shifts, through metres of it a lot. The depth is measured straight down this pixel first (before
	// any bend), and full bending is reached at REFRACTION_FULL_DEPTH.
	var straight_thickness = REFRACTION_FULL_DEPTH;
	let straight_depth = textureLoad( scene_depth, clamp( pixel, vec2i( 0 ), size - 1 ), 0 );
	if ( straight_depth > 0.0 ) {
		let ndc0 = vec2f( ( f32( pixel.x ) + 0.5 ) / frame.resolution.x * 2.0 - 1.0, 1.0 - ( f32( pixel.y ) + 0.5 ) / frame.resolution.y * 2.0 );
		let p0 = frame.inv_view_proj * vec4f( ndc0, straight_depth, 1.0 );
		straight_thickness = max( length( p0.xyz / p0.w ) - distance, 0.0 ) * max( -rd.y, 0.05 );
	}
	let depth_scale = saturate( straight_thickness / REFRACTION_FULL_DEPTH );
	let nudge = vec2i( bend * depth_scale * frame.resolution.y / max( distance, 1.0 ) );
	var sample_pixel = clamp( pixel + nudge, vec2i( 0 ), size - 1 );
	var depth = textureLoad( scene_depth, sample_pixel, 0 );
	if ( depth > in.position.z ) {
		// the nudged pixel lands on something in front of the water: use the straight one
		sample_pixel = pixel;
		depth = textureLoad( scene_depth, sample_pixel, 0 );
	}
	var below = textureLoad( scene_colour, sample_pixel, 0 ).rgb;
	var water_path = 1e4;
	var seen_depth = 0.0;   // how far what is seen lies under the water surface above it (m)
	var water_thickness = 1e4;   // the water's depth under this pixel (m), for the soft edge where it meets the ground
	if ( depth > 0.0 ) {
		let ndc = vec2f( ( f32( sample_pixel.x ) + 0.5 ) / frame.resolution.x * 2.0 - 1.0, 1.0 - ( f32( sample_pixel.y ) + 0.5 ) / frame.resolution.y * 2.0 );
		let p = frame.inv_view_proj * vec4f( ndc, depth, 1.0 );
		let behind = length( p.xyz / p.w );
		water_path = max( behind - distance, 0.0 );
		seen_depth = clamp( in.rel.y - p.y / p.w, 0.0, 200.0 );
		// contact foam: a band of foam where the water meets the ground (beaches, rocks), solid right
		// at the touching line and thinning into the web as the water gets deeper. The water's depth
		// there is the view ray's path through it, turned upright.
		let thickness = water_path * max( -rd.y, 0.05 );
		water_thickness = thickness;
		// soft falloff (no crisp outline): strongest at the touching line, easing off into the deeper water
		var contact = exp( -2.5 * thickness / max( ocean.shore4.x, 0.01 ) ) * 0.85;
		// broken up by slowly drifting noise laid over the water from above, carried with the water
		let breakup = mix( contact_breakup_noise( breakup_a, ocean.swell.z ), contact_breakup_noise( breakup_b, ocean.swell.z ), breakup_to_b );
		contact *= mix( 1.0, smoothstep( -0.25, 0.35, breakup ), ocean.shore4.z );
		// only where the water is moving (still pools and calm corners get none). Needs the shore
		// simulation's flow; without it the speed is unknown and this is skipped.
		if ( ocean.shore1.y > 0.5 ) {
			contact *= smoothstep( 0.0, CONTACT_SPEED, length( shore.flow ) );
		}
		web_coverage = max( web_coverage, saturate( contact * ocean.shore4.y ) );
	} else {
		below = vec3f( 0.0 );
	}
	// The same water as seen from under the surface (ocean/water_medium.wgsl): what lies below was
	// lit by light that came down through the water above it (darker and bluer the deeper it is),
	// then the view ray through the water dims it and adds the water's glow, darker the deeper
	// the ray goes. The ray is bent into the water by the wave. Fog and glow have their own
	// strengths from above (ocean.above), so the view from below keeps its look.
	if ( depth > 0.0 ) {
		below = water_seabed_light( below, seen_depth );
	}
	var into_water_ray = refract( rd, n, 1.0 / 1.33 );
	if ( dot( into_water_ray, into_water_ray ) < 0.5 || into_water_ray.y > -0.01 ) {
		into_water_ray = normalize( vec3f( rd.x, min( rd.y, -0.01 ), rd.z ) );
	}
	let refracted = water_fog( below, into_water_ray, 0.0, water_path, sun, sky_irradiance, ocean.above.y, ocean.above.x );

	// ---- reflection: the sky, and the sun glint ----
	// At a low angle the facets we see are mostly the ones tilted toward us (the rest hide behind
	// them), and they reflect higher, bluer sky than the flat average would: tilt the normal that way.
	let toward_camera = normalize( vec3f( view_dir.x, 0.0, view_dir.z ) + vec3f( 1e-5, 0.0, 0.0 ) );
	let tilt = sigma_view * ( 1.0 - n_dot_v );
	let n_sky = normalize( n + toward_camera * tilt );
	var reflected_dir = reflect( rd, n_sky );
	reflected_dir.y = max( reflected_dir.y, 0.002 );
	reflected_dir = normalize( reflected_dir );
	var environment = vec3f( 0.0 );
	if ( ocean.reflect.x > 0.5 ) {
		// the cubemap, at the blur level that matches the roughness (a lobe about 2 sigma wide)
		let texel_angle = ( 0.5 * PI ) / ocean.reflect2.z;
		let lod = clamp( log2( max( 2.0 * sigma_view / texel_angle, 1.0 ) ), 0.0, ocean.reflect2.w - 1.0 );
		environment = textureSampleLevel( reflection_cube, lut_sampler, reflected_dir, lod ).rgb;
	} else {
		let t_top = max( ray_sphere( P0, reflected_dir, ATMO_RT ), 0.0 );
		environment = atmo_integrate( P0, reflected_dir, t_top, frame.sun_dir, frame.sun_illum, frame.haze, 8, transmittance_lut, multiscatter_lut, lut_sampler ).radiance;
	}
	if ( ocean.reflect.y > 0.5 ) {
		// what is on screen wins where the ray finds it; rough water keeps the (blurred) cubemap
		// The rays follow a smoothed normal (the waves read at a blurrier mip): with the full detail,
		// neighbouring pixels' rays scatter to unrelated spots and the reflection turns to grain.
		// The detail is still in the roughness, which fades SSR toward the blurred cube.
		var smooth_slopes = vec2f( 0.0 );
		for ( var c = 0u; c < 3u; c++ ) {
			smooth_slopes += textureSampleLevel( slopes_map, ocean_sampler, in.grid_xz / ocean.patch_size[ c ], c, 3.0 ).xy * weights[ c ];
		}
		let n_smooth = normalize( vec3f( -smooth_slopes.x * in.calm, 1.0, -smooth_slopes.y * in.calm ) );
		let n_ssr = normalize( mix( n, n_smooth, ocean.reflect3.y ) );
		let hit = trace_ssr( in.rel, reflect( rd, n_ssr ), 0.5 );
		let trust = hit.trust * ocean.reflect2.y * ( 1.0 - smoothstep( 0.15, 0.45, sigma_view ) );
		environment = mix( environment, hit.colour, saturate( trust ) );
	}
	// Fresnel averaged over the roughness (Bruneton) drops at grazing angles on rough water;
	// glancing mirror blends toward the plain Fresnel of the visible normal, which keeps rising
	// to a mirror at grazing angles
	let plain_fresnel = 0.02 + 0.98 * pow( 1.0 - n_dot_v, 5.0 );
	let fresnel = mix( mean_fresnel( n_dot_v, sigma_view ), plain_fresnel, ocean.reflect3.x );
	let glint = sun_glint( frame.sun_dir, view_dir, n, sigma2 ) * select( 0.0, 1.0, frame.sun_dir.y > 0.0 );
	// ---- backlight: sun through the thin tops of the waves ----
	let range = max( ocean.backlight.z, 0.01 );
	let crest = max( smoothstep( -range, range, in.wave_height ) * in.calm, shore.lip );   // the curling lip is thin too
	let view_elevation = asin( saturate( -rd.y ) );
	let across = 1.0 - smoothstep( ocean.reflect3.z * 0.4, ocean.reflect3.z, view_elevation );
	let into_water = refract( rd, n, 1.0 / 1.33 );
	let sun_level = normalize( vec3f( frame.sun_dir.x, 0.0, frame.sun_dir.z ) + vec3f( 0.0, -0.05, 0.0 ) );
	let through = pow( saturate( dot( into_water, sun_level ) ), ocean.backlight.y );
	let sun_up = 1.0 - 1.0 / ( 1.0 + 5.0 * max( frame.sun_dir.y, 0.0 ) );   // fades out as the sun sets
	// the colour light keeps after a couple of metres through the water (red goes first: turquoise)
	let tint = exp( -ocean.absorb.rgb * ocean.look.x * 2.5 );
	let backlight = sun * tint * crest * across * ( through * ocean.backlight.x * sun_up + ocean.backlight.w * max( frame.sun_dir.y, 0.0 ) ) * ocean.scatter.rgb * 1.5;
	// churned white water: the bubbles scatter light straight back, so the water under the surface
	// turns milky, a pale turquoise-white lit by the sun and sky (under the reflection, not over it)
	let bubbles = ( sun * max( frame.sun_dir.y, 0.0 ) + sky_irradiance * PI ) / PI * mix( vec3f( 0.55, 0.8, 0.8 ), vec3f( 0.85 ), 0.5 );
	let churned = mix( refracted, bubbles, saturate( shore.churn * ocean.shore4.w ) );
	// the saturation setting: the water and what is seen through it, not the reflections or the foam
	let water = churned + backlight;
	let grey = dot( water, vec3f( 0.2126, 0.7152, 0.0722 ) );
	let water_colour = max( mix( vec3f( grey ), water, ocean.above.z ), vec3f( 0.0 ) );
	var colour = water_colour * ( 1.0 - fresnel ) + environment * fresnel + sun * glint;

	// ---- foam: coverage through the foam pattern; fresh foam is solid, old foam a lacy web ----
	// Near the shore both foam patterns are carried along by the simulated water (a flow map): the
	// pattern is slid along the water's velocity, restarting every FLOW_PERIOD seconds, with two copies
	// half a period apart cross-faded so the restart never shows. Out at sea (no flow) the slide is zero.
	let flow = shore.flow * ocean.shore3.w;
	let flow_time = frame.time / FLOW_PERIOD;
	let phase_a = fract( flow_time );
	let phase_b = fract( flow_time + 0.5 );
	// how far the pattern slides over a full period, capped: neighbouring water moving at different
	// speeds slides the pattern by different amounts, which stretches it, and the cap keeps that in check
	var slide = flow * FLOW_PERIOD;
	slide *= min( 1.0, FLOW_MAX_SLIDE / max( length( slide ), 1e-4 ) );
	let to_b = abs( phase_a * 2.0 - 1.0 );   // 0 when copy a is mid-slide, 1 when it restarts
	// main (solid) pattern, layer 0
	let foam_uv_a = ( foam_base - slide * phase_a ) / ocean.foam.x;
	let foam_uv_b = ( foam_base - slide * phase_b ) / ocean.foam.x + 0.5;
	let foam_dx = base_dx / ocean.foam.x;
	let foam_dy = base_dy / ocean.foam.x;
	let pattern = mix( textureSampleGrad( foam_map, foam_sampler, foam_uv_a, 0, foam_dx, foam_dy ).r, textureSampleGrad( foam_map, foam_sampler, foam_uv_b, 0, foam_dx, foam_dy ).r, to_b );
	let foam_tangent_normal = mix( textureSampleGrad( foam_normal_map, foam_sampler, foam_uv_a, 0, foam_dx, foam_dy ).xyz, textureSampleGrad( foam_normal_map, foam_sampler, foam_uv_b, 0, foam_dx, foam_dy ).xyz, to_b ) * 2.0 - 1.0;
	// web pattern, layer 1 (its own tile size)
	let web_base = foam_base;
	let web_uv_a = ( web_base - slide * phase_a ) / ocean.shore1.z;
	let web_uv_b = ( web_base - slide * phase_b ) / ocean.shore1.z + 0.5;
	let web_dx = base_dx / ocean.shore1.z;
	let web_dy = base_dy / ocean.shore1.z;
	let web_pattern = mix( textureSampleGrad( foam_map, foam_sampler, web_uv_a, 1, web_dx, web_dy ).r, textureSampleGrad( foam_map, foam_sampler, web_uv_b, 1, web_dx, web_dy ).r, to_b );
	let web_tangent_normal = mix( textureSampleGrad( foam_normal_map, foam_sampler, web_uv_a, 1, web_dx, web_dy ).xyz, textureSampleGrad( foam_normal_map, foam_sampler, web_uv_b, 1, web_dx, web_dy ).xyz, to_b ) * 2.0 - 1.0;
	// The foam is eaten away from the bottom of the pattern up as it fades: a cut-off height
	// rises from below the lowest value (full coverage: all of the pattern shows) to above the
	// highest (no coverage: none), so the low parts go first and the peaks of the pattern last.
	// Sharpness sets how wide the soft edge at the cut-off is.
	let softness = mix( 0.5, 0.01, ocean.foam.w );
	let cut = mix( 1.0 + softness, -softness, coverage );
	let main_foam = smoothstep( cut - softness, cut + softness, pattern );
	// the web foam broken up by its own noise (larger patches than the contact foam's), drifting with the foam
	let web_shift = web_base - in.grid_xz;   // the warp and the lip's push, so the noise sits on the same water as the pattern
	let web_breakup = mix( web_breakup_noise( breakup_a + web_shift ), web_breakup_noise( breakup_b + web_shift ), breakup_to_b );
	web_coverage *= mix( 1.0, smoothstep( -0.3, 0.3, web_breakup ), ocean.shore5.x );
	let web_cut = mix( 1.0 + softness, -softness, web_coverage );
	let web_foam = smoothstep( web_cut - softness, web_cut + softness, web_pattern );
	let foam = max( main_foam, web_foam ) * ocean.foam_look.x;
	// the foam's own bumps: the material's normal map (x along world x, y along -z, as the
	// terrain reads its materials from above), tilted onto the wave's normal
	let tangent_normal = select( foam_tangent_normal, web_tangent_normal, web_foam > main_foam );
	let bumps = vec3f( tangent_normal.x, 0.0, -tangent_normal.y ) * ocean.foam_look.y;
	let foam_n = normalize( n * max( tangent_normal.z, 0.1 ) + bumps );
	let foam_light = ( sun * saturate( dot( foam_n, frame.sun_dir ) ) + sky_irradiance * PI ) / PI * 0.85;
	colour = mix( colour, foam_light, foam );

	// atmosphere between the camera and the water
	let air = atmo_integrate( P0, rd, distance * 0.001, frame.sun_dir, frame.sun_illum, frame.haze, 12, transmittance_lut, multiscatter_lut, lut_sampler );
	colour = air.radiance + air.transmittance * colour;
	// debug views of the shore: 1 wave stage (blue swell, green breaking, yellow bore, red on land),
	// 2 simulated depth (dark to bright cyan, up to 1 m), 3 flow (red = in toward the shore,
	// blue = out, brightness = speed), 4 where the simulation is driven by the open sea (magenta)
	let debug_view = u32( ocean.shore1.w + 0.5 );
	if ( debug_view > 0u ) {
		var debug = vec3f( 0.0 );
		let state = textureSampleLevel( sim_map, lut_sampler, terrain_uv( info, in.grid_xz ), 0.0 );
		if ( debug_view == 1u ) {
			let t = shore.stage;
			debug = mix( vec3f( 0.1, 0.3, 1.0 ), vec3f( 0.1, 1.0, 0.3 ), saturate( t * 2.0 ) );
			debug = mix( debug, vec3f( 1.0, 0.9, 0.1 ), smoothstep( 0.6, 0.8, t ) );
			debug = mix( debug, vec3f( 1.0, 0.15, 0.1 ), smoothstep( 0.95, 1.0, t ) );
		} else if ( debug_view == 2u ) {
			debug = vec3f( 0.0, 1.0, 1.0 ) * saturate( state.w );
		} else if ( debug_view == 3u ) {
			let map = textureSampleLevel( shore_map, lut_sampler, terrain_uv( info, in.grid_xz ), 0.0 );
			let toward_shore = map.yz / max( length( map.yz ), 1e-5 );
			let incoming = dot( state.yz, toward_shore );
			debug = select( vec3f( 0.1, 0.3, 1.0 ), vec3f( 1.0, 0.2, 0.1 ), incoming > 0.0 ) * saturate( abs( incoming ) / 3.0 ) + 0.05;
		} else if ( debug_view == 5u ) {
			// carried foam: red = amount (web), green = fresh (solid), blue = place on the wave
			debug = textureSampleLevel( sim_foam, lut_sampler, terrain_uv( info, in.grid_xz ), 0.0 ).rgb + 0.03;
		} else {
			let driven = textureSampleLevel( shore_map, lut_sampler, terrain_uv( info, in.grid_xz ), 0.0 ).w < -ocean.shore2.z;
			debug = select( vec3f( 0.2 ), vec3f( 1.0, 0.1, 1.0 ), driven );
		}
		colour = debug * irradiance[ 0 ].rgb * PI * ( 0.4 + 0.6 * saturate( dot( n, frame.sun_dir ) ) );
	}
	// on the sand beyond the swash's reach: not water this moment
	// a soft edge where the water meets the ground: the last few cm fade into what is under them
	// (no reflection, no colour), instead of a hard line
	colour = mix( colour, below, 1.0 - smoothstep( 0.0, 0.04, water_thickness ) );
	// edge foam: a thin white line along the water's edge, solid right at the touching line, about
	// 60 % at 5 cm out, then fading smoothly to nothing at the edge foam width. Measured sideways
	// from the waterline: the water's depth here divided by how steep the ground is.
	if ( ocean.edge.x > 0.0 && water_thickness < 100.0 ) {
		let ground_n = terrain_normal( height_map, info, in.grid_xz );
		let steepness = sqrt( max( 1.0 - ground_n.y * ground_n.y, 0.0 ) ) / max( ground_n.y, 0.05 );
		let from_edge = water_thickness / max( steepness, 0.02 );
		let width = max( ocean.edge.y, 0.01 );
		let near = 1.0 - 0.4 * smoothstep( 0.0, min( 0.05, width * 0.5 ), from_edge );
		let fade = 1.0 - smoothstep( min( 0.05, width * 0.5 ), width, from_edge );
		var edge = near * fade * ocean.edge.x;
		// broken up by its own drifting noise (the same kind as the contact foam's), carried with the water
		let edge_noise = mix( contact_breakup_noise( breakup_a + 113.0, ocean.swell.w ), contact_breakup_noise( breakup_b + 113.0, ocean.swell.w ), breakup_to_b );
		edge *= mix( 1.0, smoothstep( -0.25, 0.35, edge_noise ), saturate( ocean.edge.w ) );
		// only where the water is moving (needs the shore simulation's flow)
		if ( ocean.shore1.y > 0.5 ) {
			edge *= mix( 1.0, smoothstep( 0.0, CONTACT_SPEED, length( shore.flow ) ), saturate( ocean.edge.z ) );
		}
		let edge_light = ( sun * saturate( dot( n, frame.sun_dir ) ) + sky_irradiance * PI ) / PI * 0.9;
		colour = mix( colour, edge_light, saturate( edge ) );
	}
	if ( shore.dry ) {
		discard;
	}
	return vec4f( min( colour, vec3f( 6e4 ) ), 1.0 );
}
