// ---------------------------------------------------------------------------
// Cloud noise textures (ported from Cloudscape), made once at startup and again when a noise
// setting changes (island/clouds.js). All of them tile.
//	cs_shape        3D shape noise: r = Perlin-Worley, gba = cell noise fbm at 3 frequencies
//	cs_detail       3D detail noise: rgb = cell noise fbm at 3 frequencies
//	cs_weather      2D weather map: r = coverage, g = cloud type
//	cs_curl         2D curl noise (signed): a world xyz offset for the turbulence
//	cs_downsample   one mip level of a 3D texture from the level above (2 x 2 x 2 average)
// Cell noise types: 0 = Alligator (round puffs with soft creases), 1 = Worley, 2 = Billow Perlin.
// ---------------------------------------------------------------------------

// #include lib/common.wgsl

struct NoiseParams {
	size : f32,           // texels per side of the texture being made
	noise_type : f32,     // cell noise type (shape: 0 = Perlin-Alligator, 1 = Perlin-Worley)
	pad0 : f32,
	pad1 : f32,
}

@group( 0 ) @binding( 0 ) var<uniform> params : NoiseParams;
@group( 0 ) @binding( 1 ) var volume_out : texture_storage_3d<rgba8unorm, write>;
@group( 0 ) @binding( 2 ) var weather_out : texture_storage_2d<rgba8unorm, write>;
@group( 0 ) @binding( 3 ) var curl_out : texture_storage_2d<rgba16float, write>;
@group( 0 ) @binding( 4 ) var volume_in : texture_3d<f32>;

fn saturate_f( x : f32 ) -> f32 {
	return clamp( x, 0.0, 1.0 );
}

// Wraps a lattice point into the tile (period per).
fn wrap( p : vec3f, per : f32 ) -> vec3f {
	return p - per * floor( p / per );
}

fn hash33( p : vec3f ) -> vec3f {
	return hash_to_unit( pcg3d( vec3u( vec3i( floor( p ) ) + vec3i( 4096 ) ) ) );
}

// Tiling Perlin noise, period per (in lattice cells).
fn perlin_p( p : vec3f, per : f32 ) -> f32 {
	let i = floor( p );
	let f = p - i;
	let u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
	var n : array<f32, 8>;
	for ( var k = 0u; k < 8u; k++ ) {
		let o = vec3f( f32( k & 1u ), f32( ( k >> 1u ) & 1u ), f32( ( k >> 2u ) & 1u ) );
		n[ k ] = dot( hash33( wrap( i + o, per ) ) * 2.0 - 1.0, f - o );
	}
	return mix( mix( mix( n[ 0 ], n[ 1 ], u.x ), mix( n[ 2 ], n[ 3 ], u.x ), u.y ),
		mix( mix( n[ 4 ], n[ 5 ], u.x ), mix( n[ 6 ], n[ 7 ], u.x ), u.y ), u.z );
}

// Tiling Worley (cell) noise, inverted: 1 at the feature points.
fn worley_p( p : vec3f, per : f32 ) -> f32 {
	let id = floor( p );
	let f = p - id;
	var nearest = 1.0;
	for ( var z = -1; z <= 1; z++ ) {
		for ( var y = -1; y <= 1; y++ ) {
			for ( var x = -1; x <= 1; x++ ) {
				let o = vec3f( f32( x ), f32( y ), f32( z ) );
				let r = o + hash33( wrap( id + o, per ) ) - f;
				nearest = min( nearest, dot( r, r ) );
			}
		}
	}
	return 1.0 - sqrt( nearest );
}

// Alligator-style cell noise (cf. Houdini / Nubis 2017): every cell holds a rounded bump with a
// random radius and strength; bumps combine with max: round puffs separated by soft creases.
fn alligator_p( p : vec3f, per : f32 ) -> f32 {
	let id = floor( p );
	let f = p - id;
	var v = 0.0;
	for ( var z = -1; z <= 1; z++ ) {
		for ( var y = -1; y <= 1; y++ ) {
			for ( var x = -1; x <= 1; x++ ) {
				let o = vec3f( f32( x ), f32( y ), f32( z ) );
				let c = wrap( id + o, per );
				let r = o + hash33( c ) - f;
				let h2 = hash33( c + 131.0 );
				let radius = mix( 0.75, 1.35, h2.x );
				let amplitude = mix( 0.45, 1.0, h2.y );
				let d = saturate_f( dot( r, r ) / ( radius * radius ) );
				v = max( v, amplitude * sqrt( 1.0 - d ) * ( 1.0 - d * 0.35 ) );
			}
		}
	}
	return v;
}

// type 0 = Alligator, 1 = Worley, 2 = Billow Perlin
fn cell_noise( p : vec3f, per : f32, noise_type : i32 ) -> f32 {
	if ( noise_type == 0 ) {
		return alligator_p( p, per );
	}
	if ( noise_type == 1 ) {
		return worley_p( p, per );
	}
	return saturate_f( abs( perlin_p( p, per ) ) * 1.8 );
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_shape( @builtin( global_invocation_id ) id : vec3u ) {
	let size = u32( params.size );
	if ( any( id >= vec3u( size ) ) ) {
		return;
	}
	let p = ( vec3f( id ) + 0.5 ) / params.size;
	let noise_type = i32( params.noise_type );   // 1 = Perlin-Worley, 0 = Perlin-Alligator
	var pf = perlin_p( p * 4.0, 4.0 ) + 0.5 * perlin_p( p * 8.0, 8.0 ) + 0.25 * perlin_p( p * 16.0, 16.0 );
	pf = saturate_f( pf / 1.75 * 1.4 + 0.5 );
	let w4 = cell_noise( p * 4.0, 4.0, noise_type );
	let w8 = cell_noise( p * 8.0, 8.0, noise_type );
	let w16 = cell_noise( p * 16.0, 16.0, noise_type );
	let w32 = cell_noise( p * 32.0, 32.0, noise_type );
	let w64 = cell_noise( p * 64.0, 64.0, noise_type );
	let wf = w4 * 0.625 + w8 * 0.25 + w16 * 0.125;
	let pw = wf + pf * ( 1.0 - wf );   // remap( pf, 0, 1, wf, 1 )
	textureStore( volume_out, id, vec4f( pw, wf, w8 * 0.625 + w16 * 0.25 + w32 * 0.125, w16 * 0.625 + w32 * 0.25 + w64 * 0.125 ) );
}

@compute @workgroup_size( 4, 4, 4 )
fn cs_detail( @builtin( global_invocation_id ) id : vec3u ) {
	let size = u32( params.size );
	if ( any( id >= vec3u( size ) ) ) {
		return;
	}
	let p = ( vec3f( id ) + 0.5 ) / params.size;
	let noise_type = i32( params.noise_type );
	let w4 = cell_noise( p * 4.0, 4.0, noise_type );
	let w8 = cell_noise( p * 8.0, 8.0, noise_type );
	let w16 = cell_noise( p * 16.0, 16.0, noise_type );
	let w32 = cell_noise( p * 32.0, 32.0, noise_type );
	textureStore( volume_out, id, vec4f( w4 * 0.625 + w8 * 0.25 + w16 * 0.125, w8 * 0.625 + w16 * 0.25 + w32 * 0.125, w16 * 0.75 + w32 * 0.25, 1.0 ) );
}

@compute @workgroup_size( 8, 8 )
fn cs_weather( @builtin( global_invocation_id ) id : vec3u ) {
	let size = u32( params.size );
	if ( any( id.xy >= vec2u( size ) ) ) {
		return;
	}
	let p = vec3f( ( vec2f( id.xy ) + 0.5 ) / params.size, 0.21 );
	var n = perlin_p( p * 3.0, 3.0 ) + 0.5 * perlin_p( p * 6.0, 6.0 ) + 0.25 * perlin_p( p * 12.0, 12.0 )
		+ 0.125 * perlin_p( p * 24.0, 24.0 ) + 0.0625 * perlin_p( p * 48.0, 48.0 );
	n = saturate_f( n / 1.94 * 1.3 + 0.5 );
	let wl = worley_p( p * 12.0, 12.0 );
	let wh = worley_p( p * 24.0, 24.0 );
	let r = saturate_f( n * 0.6 + ( wl * 0.55 + wh * 0.45 ) * 0.7 - 0.15 );
	let t = saturate_f( 0.5 + perlin_p( p * 2.0 + 0.37, 2.0 ) * 0.9 );
	textureStore( weather_out, id.xy, vec4f( r, t, 0.0, 1.0 ) );
}

// A smooth tiling potential for the curl noise (an off-lattice slice of 3D Perlin).
fn curl_potential( q : vec2f ) -> f32 {
	let a = vec3f( q, 0.37 );
	return perlin_p( a * 4.0, 4.0 ) + 0.5 * perlin_p( a * 8.0, 8.0 ) + 0.25 * perlin_p( a * 16.0, 16.0 );
}

@compute @workgroup_size( 8, 8 )
fn cs_curl( @builtin( global_invocation_id ) id : vec3u ) {
	let size = u32( params.size );
	if ( any( id.xy >= vec2u( size ) ) ) {
		return;
	}
	let q = ( vec2f( id.xy ) + 0.5 ) / params.size;
	let e = 0.5 / params.size;
	let dx = ( curl_potential( q + vec2f( e, 0.0 ) ) - curl_potential( q - vec2f( e, 0.0 ) ) ) / ( 2.0 * e );
	let dy = ( curl_potential( q + vec2f( 0.0, e ) ) - curl_potential( q - vec2f( 0.0, e ) ) ) / ( 2.0 * e );
	let c = vec2f( dy, -dx ) / 8.0;
	textureStore( curl_out, id.xy, vec4f( clamp( c.x, -1.0, 1.0 ), clamp( curl_potential( q ) * 1.4, -1.0, 1.0 ) * 0.5, clamp( c.y, -1.0, 1.0 ), 1.0 ) );
}

// One mip level of a 3D texture: each texel is the average of the 2 x 2 x 2 texels above it.
@compute @workgroup_size( 4, 4, 4 )
fn cs_downsample( @builtin( global_invocation_id ) id : vec3u ) {
	let size = u32( params.size );   // the size of the level being made
	if ( any( id >= vec3u( size ) ) ) {
		return;
	}
	var sum = vec4f( 0.0 );
	for ( var k = 0u; k < 8u; k++ ) {
		let o = vec3u( k & 1u, ( k >> 1u ) & 1u, ( k >> 2u ) & 1u );
		sum += textureLoad( volume_in, vec3i( id * 2u + o ), 0 );
	}
	textureStore( volume_out, id, sum * 0.125 );
}
