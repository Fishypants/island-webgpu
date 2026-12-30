// ---------------------------------------------------------------------------
// Volumetric clouds, ported from Cloudscape (shared/shaders/clouds/: cloud_noise.wgsl,
// cloud_model.wgsl, cloud_march.wgsl, cloud_composite.wgsl).
//
// Every frame:
//	encodeCloudShadows   the cloud shadow map (before the scene is drawn: the terrain, rocks,
//	                     water and spray read it through lib/cloud_shadow.wgsl)
//	encodeClouds         after the water: the cloud march at a reduced resolution (stopping at
//	                     the land and water), temporal accumulation with the last frames, and the
//	                     composite that blends the clouds over the scene (before tone mapping)
// The noise textures are made at startup and again when a noise setting changes.
// Units inside the cloud shaders are kilometres; the settings below are in km too.
//
// Usage:
//	const clouds = await createClouds( device, renderer );
//	encodeCloudShadows( encoder, clouds, settings.clouds, wind_direction_degrees, dt );
//	...scene and water...
//	encodeClouds( encoder, clouds, settings.clouds, matrices, camera_position );
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, CLOUD_SHADOW_SIZE } from '../shared/renderer.js';

export const CLOUD_DEFAULTS = {
	enabled: true,
	quality: 'High',
	coverage: 0.5,
	cloud_type: 0.8,
	density: 0.2,
	detail: 0.4,
	base: 1.0,              // km
	thickness: 2.0,         // km
	wind: 0,                // m/s (with a 25x time-lapse, like Cloudscape)
	sharpness: 1.0,
	turbulence: 0.5,
	ambient: 2.0,
	crease: 0.0,
	sun_brightness: 1.5,
	shadow_strength: 1.0,
	multi_scatter: 1.0,
	sun_shafts: true,
	shaft_strength: 1.0,
	shaft_haze: 2.0,
	sky_dimming: 0.5,       // 0..1: how much cloud cover dims the sky light on the ground     // 0..1: light bouncing inside the clouds (brightens the side away from the sun)
	shape_noise: 'Perlin-Worley',
	detail_noise: 'Alligator',
	shape_size: 2.0,        // km
	mid_size: 1.85,         // km
	mid_amount: 0.11,
	fine_size: 0.42,        // km
	fine_amount: 0.78,
	roughness: 1.0,
};

// Quality presets: march resolution (fraction of the screen), steps through the layer, steps toward the sun.
export const CLOUD_QUALITY = {
	Low: { scale: 0.35, steps: 48, light_steps: 4 },
	Medium: { scale: 0.5, steps: 80, light_steps: 5 },
	High: { scale: 0.5, steps: 120, light_steps: 6 },
	Ultra: { scale: 0.75, steps: 150, light_steps: 6 },
};
export const SHAPE_NOISE_TYPES = [ 'Perlin-Worley', 'Perlin-Alligator' ];
export const DETAIL_NOISE_TYPES = [ 'Alligator', 'Worley', 'Billow Perlin' ];

const SHAPE_SIZE = 128;        // cloud_model.wgsl SHAPE_RES
const DETAIL_SIZE = 64;        // cloud_model.wgsl DETAIL_RES
const WEATHER_SIZE = 512;
const CURL_SIZE = 128;
const PARAM_FLOATS = 60;       // cloud_model.wgsl CloudParams

export async function createClouds( device, renderer ) {
	const clouds = {
		device: device,
		renderer: renderer,
		frame: 0,
		wind_offset: [ 0, 0, 0 ],
		wind_dir: [ 1, 0, 0 ],
		prev_view_proj: null,
		prev_cam_pos: null,
		baked_shape: null,          // which noise types the textures hold
		baked_detail: null,
		low_size: [ 0, 0 ],
		bound_key: '',              // what the screen-sized bind groups were made for
		groups: null,
		history_index: 0,
		reset: true,
	};
	const storage_usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

	// noise textures (3D ones with full mip chains, made by cs_downsample)
	clouds.shape_noise = await createResource( device, 'texture', { label: 'cloud shape noise', width: SHAPE_SIZE, height: SHAPE_SIZE, depth: SHAPE_SIZE, format: 'rgba8unorm', usage: storage_usage, mip_levels: Math.log2( SHAPE_SIZE ) + 1 } );
	clouds.detail_noise = await createResource( device, 'texture', { label: 'cloud detail noise', width: DETAIL_SIZE, height: DETAIL_SIZE, depth: DETAIL_SIZE, format: 'rgba8unorm', usage: storage_usage, mip_levels: Math.log2( DETAIL_SIZE ) + 1 } );
	clouds.weather_map = await createResource( device, 'texture', { label: 'cloud weather map', width: WEATHER_SIZE, height: WEATHER_SIZE, format: 'rgba8unorm', usage: storage_usage } );
	clouds.curl_map = await createResource( device, 'texture', { label: 'cloud curl noise', width: CURL_SIZE, height: CURL_SIZE, format: 'rgba16float', usage: storage_usage } );
	clouds.shadow_map = renderer.cloud_shadow_map;   // owned by the renderer, so every lit shader can bind it
	clouds.noise_sampler = await createResource( device, 'sampler', { label: 'cloud noise', filter: 'linear', address: 'repeat' } );
	clouds.params = await createResource( device, 'buffer', { label: 'cloud params', size: PARAM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	clouds.noise_params = [];   // one small uniform per noise dispatch (each written once, before its own dispatch)

	// pipelines
	const noise_module = await createResource( device, 'shader', { label: 'cloud_noise.wgsl', code: await loadShaderSource( 'clouds/cloud_noise.wgsl' ) } );
	const march_module = await createResource( device, 'shader', { label: 'cloud_march.wgsl', code: await loadShaderSource( 'clouds/cloud_march.wgsl' ) } );
	const composite_module = await createResource( device, 'shader', { label: 'cloud_composite.wgsl', code: await loadShaderSource( 'clouds/cloud_composite.wgsl' ) } );
	clouds.pipelines = {};
	for ( const entry of [ 'cs_shape', 'cs_detail', 'cs_weather', 'cs_curl', 'cs_downsample' ] ) {
		clouds.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: `clouds ${ entry }`, module: noise_module, entry: entry } );
	}
	for ( const entry of [ 'cs_shadow', 'cs_cover', 'cs_march', 'cs_temporal' ] ) {
		clouds.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: `clouds ${ entry }`, module: march_module, entry: entry } );
	}
	clouds.pipelines.composite = await createResource( device, 'render_pipeline', {
		label: 'clouds composite',
		module: composite_module,
		target_format: HDR_FORMAT,
		blend: 'premultiplied',
	} );
	clouds.shadow_group = await createResource( device, 'bind_group', {
		label: 'cloud shadow',
		pipeline: clouds.pipelines.cs_shadow,
		bindings: {
			0: renderer.frame_buffer,
			1: clouds.params,
			2: clouds.shape_noise,
			4: clouds.weather_map,
			6: clouds.noise_sampler,
			12: clouds.shadow_map,
		},
	} );
	clouds.cover_group = await createResource( device, 'bind_group', {
		label: 'cloud cover',
		pipeline: clouds.pipelines.cs_cover,
		bindings: {
			1: clouds.params,
			21: clouds.shadow_map,
			22: renderer.irradiance_buffer,
		},
	} );
	return clouds;
}

// Makes the noise textures again when a noise type changed (and once at the start).
async function bakeNoise( encoder, clouds, settings ) {
	const device = clouds.device;
	const pipelines = clouds.pipelines;
	const passes = [];   // [ pipeline, bindings, workgroups ]
	const view = ( texture, level ) => texture.createView( { baseMipLevel: level, mipLevelCount: 1 } );
	const volume = async ( texture, size, entry, noise_type ) => {
		passes.push( [ pipelines[ entry ], { 1: view( texture, 0 ) }, [ size / 4, size / 4, size / 4 ], [ size, noise_type ] ] );
		for ( let level = 1; ( size >> level ) >= 1; level++ ) {
			const level_size = size >> level;
			passes.push( [ pipelines.cs_downsample, { 1: view( texture, level ), 4: view( texture, level - 1 ) }, [ Math.ceil( level_size / 4 ), Math.ceil( level_size / 4 ), Math.ceil( level_size / 4 ) ], [ level_size, 0 ] ] );
		}
	};
	const first = clouds.baked_shape === null;
	if ( clouds.baked_shape !== settings.shape_noise ) {
		await volume( clouds.shape_noise, SHAPE_SIZE, 'cs_shape', settings.shape_noise === 'Perlin-Alligator' ? 0 : 1 );
		clouds.baked_shape = settings.shape_noise;
	}
	if ( clouds.baked_detail !== settings.detail_noise ) {
		await volume( clouds.detail_noise, DETAIL_SIZE, 'cs_detail', DETAIL_NOISE_TYPES.indexOf( settings.detail_noise ) );
		clouds.baked_detail = settings.detail_noise;
	}
	if ( first ) {
		passes.push( [ pipelines.cs_weather, { 2: clouds.weather_map }, [ WEATHER_SIZE / 8, WEATHER_SIZE / 8, 1 ], [ WEATHER_SIZE, 0 ] ] );
		passes.push( [ pipelines.cs_curl, { 3: clouds.curl_map }, [ CURL_SIZE / 8, CURL_SIZE / 8, 1 ], [ CURL_SIZE, 0 ] ] );
	}
	// each dispatch gets its own small uniform (written now, so every dispatch sees its own values)
	for ( let i = 0; i < passes.length; i++ ) {
		const [ pipeline, bindings, groups, values ] = passes[ i ];
		const buffer = await createResource( device, 'buffer', { label: 'cloud noise params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data: new Float32Array( [ values[ 0 ], values[ 1 ], 0, 0 ] ) } );
		const group = await createResource( device, 'bind_group', { label: 'cloud noise', pipeline: pipeline, bindings: Object.assign( { 0: buffer }, bindings ) } );
		const pass = encoder.beginComputePass( { label: 'cloud noise' } );
		pass.setPipeline( pipeline );
		pass.setBindGroup( 0, group );
		pass.dispatchWorkgroups( groups[ 0 ], groups[ 1 ], groups[ 2 ] );
		pass.end();
	}
	clouds.reset = true;
}

// Writes the settings and makes the cloud shadow map (call before the scene is drawn).
// wind_direction_degrees: the way the wind blows (the ocean's wind setting); dt in seconds.
export async function encodeCloudShadows( encoder, clouds, settings, wind_direction_degrees, dt ) {
	if ( clouds.baked_shape !== settings.shape_noise || clouds.baked_detail !== settings.detail_noise ) {
		await bakeNoise( encoder, clouds, settings );
	}
	// the clouds drift with the wind (25x time-lapse)
	const angle = wind_direction_degrees * Math.PI / 180;
	const wind_dir = [ Math.cos( angle ), 0, Math.sin( angle ) ];
	const drift = settings.wind * 0.001 * dt * 25;
	for ( let i = 0; i < 3; i++ ) {
		clouds.wind_offset[ i ] += wind_dir[ i ] * drift;
	}
	clouds.wind_dir = wind_dir;
	writeParams( clouds, settings );
	const pass = encoder.beginComputePass( { label: 'cloud shadow' } );
	pass.setPipeline( clouds.pipelines.cs_shadow );
	pass.setBindGroup( 0, clouds.shadow_group );
	pass.dispatchWorkgroups( CLOUD_SHADOW_SIZE / 8, CLOUD_SHADOW_SIZE / 8 );
	// dim the sky light by the cloud cover (one workgroup)
	pass.setPipeline( clouds.pipelines.cs_cover );
	pass.setBindGroup( 0, clouds.cover_group );
	pass.dispatchWorkgroups( 1 );
	pass.end();
}

// The settings uniform (cloud_model.wgsl CloudParams). Also updates the march resolution.
function writeParams( clouds, settings ) {
	const renderer = clouds.renderer;
	const quality = CLOUD_QUALITY[ settings.quality ] || CLOUD_QUALITY.High;
	const low_size = [ Math.max( 1, Math.round( renderer.size[ 0 ] * quality.scale ) ), Math.max( 1, Math.round( renderer.size[ 1 ] * quality.scale ) ) ];
	if ( low_size[ 0 ] !== clouds.low_size[ 0 ] || low_size[ 1 ] !== clouds.low_size[ 1 ] ) {
		clouds.low_size = low_size;
		clouds.reset = true;
	}
	// detail octave weights from roughness: ( 1, r, r^2 ) normalised
	const k = 0.15 + settings.roughness * 0.85;
	const sum = 1 + k + k * k;
	const data = new Float32Array( PARAM_FLOATS );
	data.set( clouds.prev_view_proj || new Float32Array( 16 ), 0 );
	data.set( clouds.prev_cam_pos || [ 0, 0, 0 ], 16 );
	data[ 19 ] = clouds.reset || !clouds.prev_view_proj ? 1 : 0;
	data.set( clouds.wind_offset, 20 );
	data[ 23 ] = quality.steps;
	data.set( clouds.wind_dir, 24 );
	data[ 27 ] = quality.light_steps;
	data.set( [ 1 / sum, k / sum, k * k / sum ], 28 );
	data[ 31 ] = clouds.frame;
	data.set( [ low_size[ 0 ], low_size[ 1 ], renderer.size[ 0 ], renderer.size[ 1 ] ], 32 );
	data.set( [ settings.base, settings.base + settings.thickness, settings.enabled ? settings.coverage : 0, settings.cloud_type ], 36 );
	data.set( [ settings.density, settings.detail, settings.turbulence, settings.sharpness ], 40 );
	data.set( [ settings.shape_size, settings.mid_size, settings.fine_size, settings.mid_amount ], 44 );
	data.set( [ settings.fine_amount, settings.ambient, settings.crease, 180 ], 48 );
	data.set( [ settings.sun_brightness, settings.enabled ? settings.shadow_strength : 0, settings.multi_scatter, settings.enabled && settings.sun_shafts ? settings.shaft_strength : 0 ], 52 );
	data.set( [ settings.enabled ? settings.sky_dimming : 0, settings.enabled && settings.sun_shafts ? settings.shaft_haze : 0, 0, 0 ], 56 );
	clouds.device.queue.writeBuffer( clouds.params, 0, data );
}

// The clouds seen from the camera, blended over the HDR scene (call after the water, before tone mapping).
// matrices: this frame's camera matrices (view_proj is camera-relative); camera_position in metres.
export async function encodeClouds( encoder, clouds, settings, matrices, camera_position ) {
	const renderer = clouds.renderer;
	const device = clouds.device;
	if ( settings.enabled ) {
		// screen-sized textures and their bind groups, made again when the size or the targets change
		const key = clouds.low_size.join( 'x' ) + ':' + renderer.targets_version;
		if ( key !== clouds.bound_key ) {
			clouds.bound_key = key;
			clouds.groups = null;
			const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
			const make = ( label ) => createResource( device, 'texture', { label: label, width: clouds.low_size[ 0 ], height: clouds.low_size[ 1 ], format: 'rgba16float', usage: usage } );
			for ( const name of [ 'march', 'march_depth', 'history_a', 'history_depth_a', 'history_b', 'history_depth_b' ] ) {
				if ( clouds[ name ] ) {
					clouds[ name ].destroy();
				}
				clouds[ name ] = await make( `clouds ${ name }` );
			}
			const pipelines = clouds.pipelines;
			const march = await createResource( device, 'bind_group', {
				label: 'cloud march',
				pipeline: pipelines.cs_march,
				bindings: {
					0: renderer.frame_buffer,
					1: clouds.params,
					2: clouds.shape_noise,
					3: clouds.detail_noise,
					4: clouds.weather_map,
					5: clouds.curl_map,
					6: clouds.noise_sampler,
					7: renderer.transmittance_lut,
					8: renderer.multiscatter_lut,
					9: renderer.lut_sampler,
					10: renderer.irradiance_buffer,
					11: renderer.depth_target,
					13: clouds.march,
					14: clouds.march_depth,
					21: renderer.cloud_shadow_map,
					24: renderer.water_level,
				},
			} );
			// temporal: history a -> b on even frames, b -> a on odd ones
			const temporal = [];
			const composite = [];
			for ( const [ from, to ] of [ [ 'a', 'b' ], [ 'b', 'a' ] ] ) {
				temporal.push( await createResource( device, 'bind_group', {
					label: `cloud temporal ${ from } to ${ to }`,
					pipeline: pipelines.cs_temporal,
					bindings: {
						0: renderer.frame_buffer,
						1: clouds.params,
						15: clouds.march,
						16: clouds.march_depth,
						17: clouds[ `history_${ from }` ],
						18: clouds[ `history_depth_${ from }` ],
						19: clouds[ `history_${ to }` ],
						20: clouds[ `history_depth_${ to }` ],
					},
				} ) );
				composite.push( await createResource( device, 'bind_group', {
					label: `cloud composite ${ to }`,
					pipeline: pipelines.composite,
					bindings: { 0: renderer.frame_buffer, 1: clouds[ `history_${ to }` ], 2: clouds[ `history_depth_${ to }` ], 3: renderer.depth_target },
				} ) );
			}
			clouds.groups = { march: march, temporal: temporal, composite: composite };
			clouds.reset = true;
			writeParams( clouds, settings );
		}
		const groups = clouds.groups;
		const x = Math.ceil( clouds.low_size[ 0 ] / 8 );
		const y = Math.ceil( clouds.low_size[ 1 ] / 8 );
		const pass = encoder.beginComputePass( { label: 'clouds' } );
		pass.setPipeline( clouds.pipelines.cs_march );
		pass.setBindGroup( 0, groups.march );
		pass.dispatchWorkgroups( x, y );
		pass.setPipeline( clouds.pipelines.cs_temporal );
		pass.setBindGroup( 0, groups.temporal[ clouds.history_index ] );
		pass.dispatchWorkgroups( x, y );
		pass.end();
		const composite_pass = encoder.beginRenderPass( {
			label: 'clouds composite',
			colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
		} );
		composite_pass.setPipeline( clouds.pipelines.composite );
		composite_pass.setBindGroup( 0, groups.composite[ clouds.history_index ] );
		composite_pass.draw( 3 );
		composite_pass.end();
		clouds.history_index = 1 - clouds.history_index;
		clouds.reset = false;
	} else {
		clouds.reset = true;
	}
	// this frame's camera, for next frame's reprojection (km)
	clouds.prev_view_proj = new Float32Array( matrices.view_proj );
	clouds.prev_cam_pos = [ camera_position[ 0 ] * 0.001, camera_position[ 1 ] * 0.001, camera_position[ 2 ] * 0.001 ];
	clouds.frame += 1;
}
