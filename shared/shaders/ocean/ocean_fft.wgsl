// ---------------------------------------------------------------------------
// Open-ocean waves: an FFT ocean (Tessendorf, "Simulating Ocean Water") in three
// cascades, each a 256 x 256 tile covering a different patch size, so big swells,
// chop and ripples all tile without visible repeats.
//
// Passes:
//	cs_init       (when the wind changes) the starting spectrum h0 of every wave vector k: a
//	              random Gaussian amplitude shaped by the Phillips spectrum for the wind.
//	              Each cascade keeps only its own band of wavelengths, so they do not double up.
//	cs_spectrum   (every frame) moves every wave on by its own speed (deep water: w = sqrt( g k ))
//	              and builds 8 spectra: displacement x, y, z and the slopes needed for normals and
//	              for folding (the Jacobian). Two real results are packed into each complex FFT
//	              (A + i B), so 8 results need only 4 FFTs, stored as two rgba32float textures.
//	cs_fft_rows, cs_fft_cols   inverse FFT, one row (or column) per workgroup, in shared memory
//	cs_finalize   undoes the centred-spectrum sign, applies choppiness, works out folding
//	              (the Jacobian: below 1 the surface is squeezing together, at 0 it folds over)
//	              and updates the lingering foam, then writes the textures the water mesh samples:
//	              displacement (x, y, z, foam) and slopes (dy/dx, dy/dz, dx/dx, dz/dz), and the
//	              slopes squared (dy/dx ^ 2, dy/dz ^ 2): averaged by the mips, they tell the lighting how
//	              rough the waves that were averaged away are (slope variance = mean of the squares
//	              minus the square of the mean).
//	cs_downsample (per mip level) averages 2 x 2 texels into the next smaller mip, so far
//	              away the water reads the averaged waves instead of sparkling noise.
//
// Texel ( x, y ) of cascade c holds wave vector k = ( x - N / 2, y - N / 2 ) * 2 pi / patch_size.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

const N : u32 = 256u;
const LOG_N : u32 = 8u;
const GRAVITY : f32 = 9.81;

struct OceanSim {
	patch_size : vec4f,     // metres per tile, per cascade (w unused)
	cut_low : vec4f,        // each cascade's band of wave numbers |k| (rad / m)
	cut_high : vec4f,
	wind : vec4f,           // direction x, z (unit), speed (m / s), height scale
	params : vec4f,         // time (s), choppiness, directional spread (0 = all directions, 1 = with the wind only), seed
	foam : vec4f,           // folding threshold, foam strength, foam fade per second, frame time (s)
}

@group( 0 ) @binding( 0 ) var<uniform> sim : OceanSim;
@group( 0 ) @binding( 1 ) var h0_out : texture_storage_2d_array<rgba32float, write>;      // cs_init
@group( 0 ) @binding( 2 ) var h0_in : texture_2d_array<f32>;                             // cs_spectrum
@group( 0 ) @binding( 3 ) var spec_a_out : texture_storage_2d_array<rgba32float, write>;  // A, B (or the FFT output)
@group( 0 ) @binding( 4 ) var spec_b_out : texture_storage_2d_array<rgba32float, write>;  // C, D
@group( 0 ) @binding( 5 ) var fft_in : texture_2d_array<f32>;                            // FFT input
@group( 0 ) @binding( 6 ) var fft_out : texture_storage_2d_array<rgba32float, write>;    // FFT output
@group( 0 ) @binding( 7 ) var spec_a_in : texture_2d_array<f32>;                         // cs_finalize
@group( 0 ) @binding( 8 ) var spec_b_in : texture_2d_array<f32>;
@group( 0 ) @binding( 9 ) var displacement_out : texture_storage_2d_array<rgba16float, write>;
@group( 0 ) @binding( 10 ) var slopes_out : texture_storage_2d_array<rgba16float, write>;
@group( 0 ) @binding( 11 ) var<storage, read_write> foam_state : array<f32>;   // lingering foam per texel
@group( 0 ) @binding( 12 ) var mip_in : texture_2d_array<f32>;                    // cs_downsample: one mip level
@group( 0 ) @binding( 13 ) var mip_out : texture_storage_2d_array<rgba16float, write>;   // the next, half size
@group( 0 ) @binding( 14 ) var moments_out : texture_storage_2d_array<rgba16float, write>;   // slopes squared

// ---- complex helpers (vec2: x = real, y = imaginary) ----

fn cmul( a : vec2f, b : vec2f ) -> vec2f {
	return vec2f( a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x );
}

fn cconj( a : vec2f ) -> vec2f {
	return vec2f( a.x, -a.y );
}

// i * a
fn ci( a : vec2f ) -> vec2f {
	return vec2f( -a.y, a.x );
}

fn wave_vector( texel : vec2u, cascade : u32 ) -> vec2f {
	return ( vec2f( texel ) - f32( N / 2u ) ) * ( 2.0 * PI / sim.patch_size[ cascade ] );
}

// Two independent standard normal random numbers for a texel (Box-Muller).
fn gaussian2( texel : vec2u, cascade : u32 ) -> vec2f {
	let r = hash_to_unit( pcg3d( vec3u( texel.x, texel.y, cascade * 7919u + u32( sim.params.w ) * 104729u ) ) );
	let radius = sqrt( -2.0 * log( max( r.x, 1e-6 ) ) );
	let angle = 2.0 * PI * r.y;
	return vec2f( radius * cos( angle ), radius * sin( angle ) );
}

// Starting amplitude of one wave: Phillips spectrum for the wind, limited to this cascade's band.
fn h0( texel : vec2u, cascade : u32 ) -> vec2f {
	let k = wave_vector( texel, cascade );
	let k_length = length( k );
	if ( k_length < sim.cut_low[ cascade ] || k_length >= sim.cut_high[ cascade ] || k_length < 1e-4 ) {
		return vec2f( 0.0 );
	}
	let wind_speed = max( sim.wind.z, 0.5 );
	let longest = wind_speed * wind_speed / GRAVITY;      // largest waves the wind can raise
	let smallest = longest * 0.0008;                      // ripples below this are damped
	let k2 = k_length * k_length;
	var phillips = exp( -1.0 / ( k2 * longest * longest ) ) / ( k2 * k2 );
	phillips *= exp( -k2 * smallest * smallest );
	// directional spreading: waves along the wind are strongest; against it, weaker
	let along = dot( k / k_length, sim.wind.xy );
	let spread = mix( 1.0, along * along, sim.params.z );
	phillips *= spread;
	if ( along < 0.0 ) {
		phillips *= mix( 1.0, 0.2, sim.params.z );
	}
	// amplitude for one wave of this tile (dk squared), times the height control
	let dk = 2.0 * PI / sim.patch_size[ cascade ];
	let amplitude = sqrt( max( phillips, 0.0 ) * 0.5 ) * dk * sim.wind.w * 0.054;     // 0.054: matches real sea heights for the wind at height scale 1
	return gaussian2( texel, cascade ) * amplitude;
}

@compute @workgroup_size( 8, 8, 1 )
fn cs_init( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= N || id.y >= N ) {
		return;
	}
	// h0( k ) and the conjugate of h0( -k ), side by side (the time step needs both)
	let minus = vec2u( ( N - id.x ) % N, ( N - id.y ) % N );
	let a = h0( id.xy, id.z );
	let b = cconj( h0( minus, id.z ) );
	textureStore( h0_out, id.xy, id.z, vec4f( a, b ) );
}

@compute @workgroup_size( 8, 8, 1 )
fn cs_spectrum( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= N || id.y >= N ) {
		return;
	}
	let k = wave_vector( id.xy, id.z );
	let k_length = max( length( k ), 1e-4 );
	let start = textureLoad( h0_in, id.xy, id.z, 0 );
	// every wave moves at its own speed (deep water dispersion)
	let omega = sqrt( GRAVITY * k_length );
	let phase = omega * sim.params.x;
	let turn = vec2f( cos( phase ), sin( phase ) );
	// h0( k ) turns one way and h0( -k ) the other, so each wave travels along its k: with the
	// wind's waves strongest, the sea moves the way the wind blows
	let h = cmul( start.xy, cconj( turn ) ) + cmul( start.zw, turn );
	// displacements and slopes in k space
	let kx = k.x;
	let kz = k.y;
	let dy = h;
	// horizontal: points slide toward the crests, so crests come to sharp peaks and troughs widen
	let dx = ci( h ) * ( kx / k_length );
	let dz = ci( h ) * ( kz / k_length );
	let dy_dx = ci( h ) * kx;
	let dy_dz = ci( h ) * kz;
	let dx_dx = h * ( -kx * kx / k_length );
	let dz_dz = h * ( -kz * kz / k_length );
	let dx_dz = h * ( -kx * kz / k_length );
	// pack two real results per complex FFT: A = dx + i dz, B = dy + i dy_dx, C = dy_dz + i dx_dx, D = dz_dz + i dx_dz
	let a = dx + ci( dz );
	let b = dy + ci( dy_dx );
	let c = dy_dz + ci( dx_dx );
	let d = dz_dz + ci( dx_dz );
	textureStore( spec_a_out, id.xy, id.z, vec4f( a, b ) );
	textureStore( spec_b_out, id.xy, id.z, vec4f( c, d ) );
}

// ---- inverse FFT along rows or columns, 256 points, two complex values per texel ----

var<workgroup> buffer_a : array<vec4f, 256>;
var<workgroup> buffer_b : array<vec4f, 256>;

fn reverse_bits( i : u32 ) -> u32 {
	return reverseBits( i ) >> ( 32u - LOG_N );
}

// One 1D inverse FFT over the shared buffer (input already loaded in bit-reversed order into
// buffer_a). Each stage combines pairs of half-size results (Cooley-Tukey, decimation in time),
// ping-ponging between the two buffers. Returns this thread's output.
fn inverse_fft( i : u32 ) -> vec4f {
	var from_a = true;
	for ( var stage = 1u; stage <= LOG_N; stage++ ) {
		workgroupBarrier();
		let size = 1u << stage;
		let half = size >> 1u;
		let j = i & ( size - 1u );             // position inside this block of `size`
		let block = i - j;
		let k = j & ( half - 1u );             // which butterfly
		let angle = 2.0 * PI * f32( k ) / f32( size );   // + for the inverse transform
		let w = vec2f( cos( angle ), sin( angle ) );
		var even : vec4f;
		var odd : vec4f;
		if ( from_a ) {
			even = buffer_a[ block + k ];
			odd = buffer_a[ block + k + half ];
		} else {
			even = buffer_b[ block + k ];
			odd = buffer_b[ block + k + half ];
		}
		let odd_w = vec4f( cmul( odd.xy, w ), cmul( odd.zw, w ) );
		var result = even + odd_w;
		if ( j >= half ) {
			result = even - odd_w;
		}
		if ( from_a ) {
			buffer_b[ i ] = result;
		} else {
			buffer_a[ i ] = result;
		}
		from_a = !from_a;
	}
	workgroupBarrier();
	if ( from_a ) {
		return buffer_a[ i ];
	}
	return buffer_b[ i ];
}

@compute @workgroup_size( 256 )
fn cs_fft_rows( @builtin( local_invocation_id ) local : vec3u, @builtin( workgroup_id ) group : vec3u ) {
	let i = local.x;
	let row = group.x;
	let cascade = group.y;
	buffer_a[ reverse_bits( i ) ] = textureLoad( fft_in, vec2u( i, row ), cascade, 0 );
	let result = inverse_fft( i );
	textureStore( fft_out, vec2u( i, row ), cascade, result );
}

@compute @workgroup_size( 256 )
fn cs_fft_cols( @builtin( local_invocation_id ) local : vec3u, @builtin( workgroup_id ) group : vec3u ) {
	let i = local.x;
	let column = group.x;
	let cascade = group.y;
	buffer_a[ reverse_bits( i ) ] = textureLoad( fft_in, vec2u( column, i ), cascade, 0 );
	let result = inverse_fft( i );
	textureStore( fft_out, vec2u( column, i ), cascade, result );
}

// ---- final maps ----

@compute @workgroup_size( 8, 8, 1 )
fn cs_finalize( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= N || id.y >= N ) {
		return;
	}
	// the spectrum was centred (k = 0 in the middle), which flips the sign of every other texel
	let flip = select( -1.0, 1.0, ( ( id.x + id.y ) & 1u ) == 0u );
	let ab = textureLoad( spec_a_in, id.xy, id.z, 0 ) * flip;
	let cd = textureLoad( spec_b_in, id.xy, id.z, 0 ) * flip;
	let choppy = sim.params.y;
	let dx = ab.x * choppy;
	let dz = ab.y * choppy;
	let dy = ab.z;
	let dy_dx = ab.w;
	let dy_dz = cd.x;
	let dx_dx = cd.y * choppy;
	let dz_dz = cd.z * choppy;
	let dx_dz = cd.w * choppy;
	// folding: the Jacobian of the horizontal displacement (1 = undisturbed, 0 or less = folded)
	let jacobian = ( 1.0 + dx_dx ) * ( 1.0 + dz_dz ) - dx_dz * dx_dz;
	// foam appears where the surface squeezes past the threshold near a crest (pushed up), and fades slowly.
	// The value is foam coverage: 1 = solid fresh foam; as it fades the shading breaks it up into a web.
	let index = ( id.z * N + id.y ) * N + id.x;
	let crest = saturate( dy * 3.0 + 0.2 );
	let fresh = saturate( ( sim.foam.x - jacobian ) * sim.foam.y ) * crest;
	let lingering = foam_state[ index ] * exp( -sim.foam.z * sim.foam.w );
	let foam = max( fresh, lingering );
	foam_state[ index ] = foam;
	textureStore( displacement_out, id.xy, id.z, vec4f( dx, dy, dz, foam ) );
	textureStore( slopes_out, id.xy, id.z, vec4f( dy_dx, dy_dz, dx_dx, dz_dz ) );
	textureStore( moments_out, id.xy, id.z, vec4f( dy_dx * dy_dx, dy_dz * dy_dz, 0.0, 0.0 ) );
}

// ---- mip maps ----

@compute @workgroup_size( 8, 8, 1 )
fn cs_downsample( @builtin( global_invocation_id ) id : vec3u ) {
	let size = textureDimensions( mip_out );
	if ( id.x >= size.x || id.y >= size.y ) {
		return;
	}
	let source = id.xy * 2u;
	var sum = vec4f( 0.0 );
	for ( var j = 0u; j < 2u; j++ ) {
		for ( var i = 0u; i < 2u; i++ ) {
			sum += textureLoad( mip_in, source + vec2u( i, j ), id.z, 0 );
		}
	}
	textureStore( mip_out, id.xy, id.z, sum * 0.25 );
}
