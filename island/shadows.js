// ---------------------------------------------------------------------------
// Cascaded shadow maps for objects (rocks now, plants later). The terrain keeps its own
// heightfield shadows; receivers take the darker of the two (lib/shadows.wgsl).
//
// Each frame updateShadows():
//	1. splits the view from the camera out to max_distance into 4 slices, more of them near
//	   the camera (a mix of even and logarithmic spacing, the usual "practical split")
//	2. fits a sphere around each slice of the view; its radius only depends on the view's
//	   angles, so it does not change as the camera turns (no size shimmer)
//	3. looks at each sphere from the sun with an orthographic view, its centre snapped to whole
//	   shadow map texels along the sun view's axes (so edges do not crawl as the camera moves)
//	4. writes ShadowInfo (lib/shadows.wgsl) for the casters' cull, their drawing and the receivers
// The casters are culled per cascade on the GPU (scatter.wgsl) and drawn by drawShadowCasters
// in scatter.js, one depth-only pass per cascade.
//
// Usage:
//	const shadows = await createShadows( device );
//	updateShadows( shadows, camera_position, basis, fov_degrees, aspect, sun_dir, enabled, max_distance );
//	shadows.info_buffer, shadows.array_view, shadows.sampler      // for receivers' bind groups
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';

export const SHADOW_CASCADES = 4;
export const SHADOW_SIZE = 2048;
export const SHADOW_FORMAT = 'depth32float';
const INFO_FLOATS = 100;          // ShadowInfo in lib/shadows.wgsl: 4 mat4 + 4 vec4 + 3 vec4 + 2 vec4
const SPLIT_LAMBDA = 0.75;        // 0 = even slices, 1 = logarithmic (more detail near the camera)
const NEAR = 0.2;
const CASTER_HEIGHT = 160;        // depth range reaches this far toward the sun past each cascade (tall casters)
const BLEND_BAND = 0.15;          // fraction of a cascade blended into the next at its end

export async function createShadows( device ) {
	const shadows = {
		device: device,
		size: SHADOW_SIZE,
		enabled: true,
		max_distance: 600,
	};
	shadows.texture = await createResource( device, 'texture', {
		label: 'shadow cascades',
		width: SHADOW_SIZE,
		height: SHADOW_SIZE,
		layers: SHADOW_CASCADES,
		format: SHADOW_FORMAT,
		usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
	} );
	shadows.array_view = shadows.texture.createView( { dimension: '2d-array' } );
	shadows.layer_views = [];
	for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
		shadows.layer_views.push( shadows.texture.createView( { dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 } ) );
	}
	shadows.sampler = await createResource( device, 'sampler', { label: 'shadow sampler', filter: 'linear', address: 'clamp-to-edge', compare: 'less' } );
	shadows.info_buffer = await createResource( device, 'buffer', { label: 'shadow info', size: INFO_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	// which cascade a caster pass draws into (one tiny uniform per cascade)
	shadows.cascade_buffers = [];
	for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
		const buffer = await createResource( device, 'buffer', { label: 'shadow cascade ' + k, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
		device.queue.writeBuffer( buffer, 0, new Uint32Array( [ k, 0, 0, 0 ] ) );
		shadows.cascade_buffers.push( buffer );
	}
	return shadows;
}

// Works out this frame's cascades and writes ShadowInfo. basis = the camera's forward / right / up
// (from getCameraMatrices), sun_dir = unit vector toward the sun.
export function updateShadows( shadows, camera_position, basis, fov_degrees, aspect, sun_dir, enabled, max_distance ) {
	shadows.enabled = enabled && sun_dir[ 1 ] > 0;
	shadows.max_distance = max_distance;
	const data = new Float32Array( INFO_FLOATS );

	// the sun view's axes: d = the way the light travels, x and y across it
	const d = [ -sun_dir[ 0 ], -sun_dir[ 1 ], -sun_dir[ 2 ] ];
	const helper = Math.abs( d[ 1 ] ) > 0.99 ? [ 1, 0, 0 ] : [ 0, 1, 0 ];
	const x = normalize( cross( helper, d ) );
	const y = cross( d, x );

	// 1. split distances
	const splits = [];
	for ( let k = 1; k <= SHADOW_CASCADES; k++ ) {
		const f = k / SHADOW_CASCADES;
		const logarithmic = NEAR * Math.pow( max_distance / NEAR, f );
		const even = NEAR + ( max_distance - NEAR ) * f;
		splits.push( SPLIT_LAMBDA * logarithmic + ( 1 - SPLIT_LAMBDA ) * even );
	}

	// 2 - 3. one sphere and sun view per slice
	const tan_y = Math.tan( fov_degrees * Math.PI / 360 );
	const tan_x = tan_y * aspect;
	const k2 = tan_x * tan_x + tan_y * tan_y;   // squared spread of a slice corner per metre of distance
	let near = NEAR;
	for ( let k = 0; k < SHADOW_CASCADES; k++ ) {
		const far = splits[ k ];
		// sphere through the slice's near and far corners: centre along the view at distance c
		let c = ( near + far ) * ( 1 + k2 ) / 2;
		let radius;
		if ( c > far ) {
			c = far;
			radius = far * Math.sqrt( k2 );
		} else {
			radius = Math.sqrt( ( c - near ) * ( c - near ) + near * near * k2 );
		}
		radius = Math.ceil( radius * 4 ) / 4;
		// centre in world space, snapped to whole texels across the sun view
		const texel = 2 * radius / shadows.size;
		const world = [ 0, 1, 2 ].map( ( i ) => camera_position[ i ] + basis.forward[ i ] * c );
		const u = Math.floor( dot( world, x ) / texel ) * texel;
		const v = Math.floor( dot( world, y ) / texel ) * texel;
		const w = dot( world, d );
		const snapped = [ 0, 1, 2 ].map( ( i ) => x[ i ] * u + y[ i ] * v + d[ i ] * w );
		const centre = [ 0, 1, 2 ].map( ( i ) => snapped[ i ] - camera_position[ i ] );   // camera-relative
		const depth_half = radius + CASTER_HEIGHT;
		// clip = M * [ p, 1 ] for camera-relative p: x and y across the sphere to -1..1,
		// depth along the light from 0 (toward the sun) to 1, regular (not reversed) depth
		const rows = [
			[ x[ 0 ] / radius, x[ 1 ] / radius, x[ 2 ] / radius, -dot( centre, x ) / radius ],
			[ y[ 0 ] / radius, y[ 1 ] / radius, y[ 2 ] / radius, -dot( centre, y ) / radius ],
			[ d[ 0 ] / ( 2 * depth_half ), d[ 1 ] / ( 2 * depth_half ), d[ 2 ] / ( 2 * depth_half ), -dot( centre, d ) / ( 2 * depth_half ) + 0.5 ],
			[ 0, 0, 0, 1 ],
		];
		for ( let col = 0; col < 4; col++ ) {
			for ( let row = 0; row < 4; row++ ) {
				data[ k * 16 + col * 4 + row ] = rows[ row ][ col ];
			}
		}
		data.set( [ centre[ 0 ], centre[ 1 ], centre[ 2 ], radius ], 64 + k * 4 );
		near = far;
	}

	// 4. the rest of ShadowInfo
	data.set( [ x[ 0 ], x[ 1 ], x[ 2 ], 0 ], 80 );
	data.set( [ y[ 0 ], y[ 1 ], y[ 2 ], 0 ], 84 );
	data.set( [ d[ 0 ], d[ 1 ], d[ 2 ], CASTER_HEIGHT ], 88 );
	data.set( splits, 92 );
	data.set( [ shadows.enabled ? 1 : 0, shadows.size, BLEND_BAND, 0 ], 96 );
	shadows.device.queue.writeBuffer( shadows.info_buffer, 0, data );
}

function dot( a, b ) {
	return a[ 0 ] * b[ 0 ] + a[ 1 ] * b[ 1 ] + a[ 2 ] * b[ 2 ];
}

function cross( a, b ) {
	return [ a[ 1 ] * b[ 2 ] - a[ 2 ] * b[ 1 ], a[ 2 ] * b[ 0 ] - a[ 0 ] * b[ 2 ], a[ 0 ] * b[ 1 ] - a[ 1 ] * b[ 0 ] ];
}

function normalize( a ) {
	const length = Math.hypot( a[ 0 ], a[ 1 ], a[ 2 ] );
	return [ a[ 0 ] / length, a[ 1 ] / length, a[ 2 ] / length ];
}
