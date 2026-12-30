// ---------------------------------------------------------------------------
// Bloom, as in Cloudscape: the bright glow light spreads inside a lens. The picture is shrunk step by
// step (fs_down), then every small copy is blurred and added onto the next larger one (fs_up). The
// largest, half the screen's size, ends up holding all of them; tonemap.wgsl adds it to the picture.
// Run by shared/lens.js.
// ---------------------------------------------------------------------------

@group( 0 ) @binding( 0 ) var source : texture_2d<f32>;
@group( 0 ) @binding( 1 ) var linear : sampler;

struct BloomOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) uv : vec2f,
}

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> BloomOut {
	let corner = vec2f( f32( ( vertex_index << 1u ) & 2u ), f32( vertex_index & 2u ) );
	var out : BloomOut;
	out.position = vec4f( corner * 2.0 - 1.0, 0.0, 1.0 );
	out.uv = vec2f( corner.x, 1.0 - corner.y );
	return out;
}

// The source at uv, moved by texels of the source.
fn read( uv : vec2f, x : f32, y : f32 ) -> vec3f {
	let texel = 1.0 / vec2f( textureDimensions( source ) );
	return clamp( textureSampleLevel( source, linear, uv + vec2f( x, y ) * texel, 0.0 ).rgb, vec3f( 0.0 ), vec3f( 6e4 ) );
}

// Half the size, from 13 places in 5 overlapping boxes (Jimenez 2014), so small lights do not flicker.
fn shrink( uv : vec2f, first : bool ) -> vec4f {
	let a = read( uv, -2.0, 2.0 );
	let b = read( uv, 0.0, 2.0 );
	let c = read( uv, 2.0, 2.0 );
	let d = read( uv, -2.0, 0.0 );
	let e = read( uv, 0.0, 0.0 );
	let f = read( uv, 2.0, 0.0 );
	let g = read( uv, -2.0, -2.0 );
	let h = read( uv, 0.0, -2.0 );
	let i = read( uv, 2.0, -2.0 );
	let inner = read( uv, -1.0, 1.0 ) + read( uv, 1.0, 1.0 ) + read( uv, -1.0, -1.0 ) + read( uv, 1.0, -1.0 );
	let boxes = array<vec3f, 5>( inner * 0.25, ( a + b + d + e ) * 0.25, ( b + c + e + f ) * 0.25, ( d + e + g + h ) * 0.25, ( e + f + h + i ) * 0.25 );
	var total = vec3f( 0.0 );
	var weights = 0.0;
	for ( var k = 0; k < 5; k++ ) {
		var weight = select( 0.125, 0.5, k == 0 );
		// the first time, very bright single pixels count for less, or they would sparkle
		if ( first ) {
			weight /= 1.0 + dot( boxes[ k ], vec3f( 0.2126, 0.7152, 0.0722 ) ) * 0.25;
		}
		total += boxes[ k ] * weight;
		weights += weight;
	}
	return vec4f( total / weights, 1.0 );
}

@fragment
fn fs_first( in : BloomOut ) -> @location( 0 ) vec4f {
	return shrink( in.uv, true );
}

@fragment
fn fs_down( in : BloomOut ) -> @location( 0 ) vec4f {
	return shrink( in.uv, false );
}

// A soft blur of the smaller copy. Alpha 0, so the blending adds it to what is there.
@fragment
fn fs_up( in : BloomOut ) -> @location( 0 ) vec4f {
	let uv = in.uv;
	var total = 4.0 * read( uv, 0.0, 0.0 );
	total += 2.0 * ( read( uv, 0.0, 1.0 ) + read( uv, 0.0, -1.0 ) + read( uv, 1.0, 0.0 ) + read( uv, -1.0, 0.0 ) );
	total += read( uv, -1.0, 1.0 ) + read( uv, 1.0, 1.0 ) + read( uv, -1.0, -1.0 ) + read( uv, 1.0, -1.0 );
	return vec4f( total / 16.0, 0.0 );
}
