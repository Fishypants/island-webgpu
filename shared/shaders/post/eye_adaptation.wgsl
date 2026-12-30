// ---------------------------------------------------------------------------
// Eye adaptation (shared/eye_adaptation.js): how bright is the picture, next to the daylight there is
// now? One workgroup reads a coarse grid of points from the picture, sorts them into brightness steps,
// leaves out the darkest and brightest, and moves the exposure offset a little toward what suits the rest.
// The final pass (post/tonemap.wgsl) adds that offset to its own exposure.
//
// Measured against the daylight, so the time of day and the clouds keep their look: only what is in
// view changes the result. Under the water it fades out, the water has its own adaptation
// (ocean_render.wgsl cs_water_level).
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl

struct Eye {
	strength : f32,       // 0 = none .. 1 = every view ends up equally bright
	darkest : f32,        // limits of the offset, in stops
	brightest : f32,
	to_bright : f32,      // part of the way moved this frame, when the view got brighter
	to_dark : f32,        // and when it got darker
	pad0 : f32,
	pad1 : f32,
	pad2 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> eye : Eye;
@group( 0 ) @binding( 2 ) var picture : texture_2d<f32>;
@group( 0 ) @binding( 3 ) var<storage, read> irradiance : array<vec4f, 2>;
@group( 0 ) @binding( 4 ) var transmittance_lut : texture_2d<f32>;
@group( 0 ) @binding( 5 ) var lut_sampler : sampler;
@group( 0 ) @binding( 6 ) var<storage, read> water_level : array<vec4f, 2>;
@group( 0 ) @binding( 7 ) var<storage, read_write> eye_state : vec4f;   // offset in stops, measured brightness, -, -

const THREADS : u32 = 8;                       // 8 x 8 threads
const POINTS_EACH : vec2u = vec2u( 6, 4 );     // and each reads this many points: 48 x 32 in all
const STEPS : u32 = 64;                        // brightness steps
const LOWEST : f32 = -12.0;                    // stops, brightness of the first step next to the daylight
const STEPS_PER_STOP : f32 = 4.0;
const SKIP_DARK : f32 = 0.1;                   // part of the picture left out at each end
const SKIP_BRIGHT : f32 = 0.05;
const NEUTRAL_DAY : f32 = -2.5;                // stops: a view this bright keeps its exposure (the open beach and sea: -2 to -3)
const NEUTRAL_LOW_SUN : f32 = -0.8;            // the same without direct sun on the ground: the sky is the brightest thing then
const LUMINANCE : vec3f = vec3f( 0.2126, 0.7152, 0.0722 );

var<workgroup> steps : array<atomic<u32>, STEPS>;

@compute @workgroup_size( THREADS, THREADS )
fn cs_adapt( @builtin( local_invocation_id ) thread : vec3u, @builtin( local_invocation_index ) index : u32 ) {
	// the light on flat ground now, as the brightness of a white sheet lying on it
	let ground_light = atmo_ground_light( irradiance[ 0 ].rgb, frame.sun_dir, frame.sun_illum, transmittance_lut, lut_sampler );
	let white = max( dot( ground_light, LUMINANCE ) / PI, 1e-7 );

	// every thread sorts its own points into the steps
	let grid = POINTS_EACH * THREADS;
	for ( var y = 0u; y < POINTS_EACH.y; y++ ) {
		for ( var x = 0u; x < POINTS_EACH.x; x++ ) {
			let uv = ( vec2f( thread.xy * POINTS_EACH + vec2u( x, y ) ) + 0.5 ) / vec2f( grid );
			let light = dot( textureSampleLevel( picture, lut_sampler, uv, 0.0 ).rgb, LUMINANCE );
			let stops = log2( max( light / white, 1e-6 ) );
			let step = u32( clamp( ( stops - LOWEST ) * STEPS_PER_STOP, 0.0, f32( STEPS - 1 ) ) );
			// the middle of the picture counts four times as much as the corners
			let from_middle = length( uv - 0.5 ) / 0.707;
			atomicAdd( &steps[ step ], u32( round( mix( 16.0, 4.0, from_middle ) ) ) );
		}
	}
	workgroupBarrier();
	if ( index != 0u ) {
		return;
	}

	// one thread averages the steps, without the darkest and brightest parts
	var total = 0.0;
	for ( var i = 0u; i < STEPS; i++ ) {
		total += f32( atomicLoad( &steps[ i ] ) );
	}
	let first = total * SKIP_DARK;
	let last = total * ( 1.0 - SKIP_BRIGHT );
	var passed = 0.0;
	var sum = 0.0;
	for ( var i = 0u; i < STEPS; i++ ) {
		let next = passed + f32( atomicLoad( &steps[ i ] ) );
		let counted = max( min( next, last ) - max( passed, first ), 0.0 );
		sum += counted * ( LOWEST + ( f32( i ) + 0.5 ) / STEPS_PER_STOP );
		passed = next;
	}
	let brightness = sum / ( last - first );

	// where the exposure should go, and a small step that way
	let neutral = mix( NEUTRAL_LOW_SUN, NEUTRAL_DAY, smoothstep( 0.0, 0.3, frame.sun_dir.y ) );
	var wanted = clamp( ( neutral - brightness ) * eye.strength, eye.darkest, eye.brightest );
	if ( water_level[ 1 ].w > 0.5 ) {
		wanted *= 1.0 - smoothstep( 0.0, 0.5, water_level[ 1 ].y );
	}
	let now = eye_state.x;
	let speed = select( eye.to_dark, eye.to_bright, wanted < now );
	eye_state = vec4f( now + ( wanted - now ) * speed, brightness, 0.0, 0.0 );
}
