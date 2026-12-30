// ---------------------------------------------------------------------------
// The ocean: FFT wave simulation (shared/shaders/ocean/ocean_fft.wgsl) and the
// sea surface drawn on top of the scene (shared/shaders/ocean/ocean_render.wgsl).
//
// Three wave cascades, each a 256 x 256 tile of a different size, so long swells,
// chop and ripples all show without visible repeats. The starting spectrum only
// changes with the wind; every frame the waves are moved on in time, turned back
// into heights with inverse FFTs, and the foam is updated.
//
// Frame order (island/main.js):
//	encodeOceanSimulation( encoder, ocean, settings, time, frame_time )   // compute, before drawing
//	... scene pass: terrain, rocks, sky ...
//	encodeSceneCopy( encoder, renderer )                                  // what lies under the water
//	encodeWaterLevel( encoder, ocean )                                    // the surface at the camera (after the simulation)
//	pass = beginOverlayPass( encoder, renderer ); drawOcean( pass, ocean ); pass.end()
//	encodeUnderwater( encoder, ocean, camera_height )                     // underwater fog (only near / under the water)
//
// Settings (from the Ocean tab): wind_speed, wind_direction (degrees), choppiness,
// directional (0..1), wave_height, foam_threshold, foam_amount, foam_fade,
// clarity, calm_depth, refraction (small: every wave), refraction_big (the swell only), refraction_edge (wave faces turned away),
// foam_material (a Material Editor material: its height is the foam pattern), foam_warp,
// foam_sharpness, foam_scale (multiplies the material's tile size), foam_opacity, foam_normal
// (strength of the material's normal map on the foam), and the reflection settings (island/reflections.js,
// ssr, ssr_steps, ssr_distance, ssr_thickness, ssr_strength, ssr_smoothness), glancing_mirror,
// backlight, backlight_sharpness, backlight_crest (m), backlight_view_angle (degrees), backlight_ambient (light through the waves).
// Shore (island/shore_sim.js): shore_waves (on / off), the swell along the wind (shore_period,
// shore_set_waves, shore_set_strength, swell_height, swell_crest: how peaked its crests are), shore_band, sea_blend, sea_drive, surf_chop, surf_detail,
// shore_curl, sim_* (speed, friction, breaking damping, foam made and faded); surf foam: shore_lip_foam,
// shore_web_foam, foam_crest_falloff, foam_flow, contact_foam*, contact_breakup_size, edge_foam* (the thin line
// at the water's edge: amount, width, motion, breakup and its size), churn, web_breakup*, with the
// lingering foam drawn through its own pattern, foam_web_material.
// Underwater (ocean/underwater.wgsl): underwater_fog (how thick the water looks from below, x the
// water's absorption), depth_darkening (how fast the light fades with depth), water_glow (the fog's
// scattered light, from below only), window_brightness (the sky through Snell's window), underwater_exposure
// (EV added to the automatic underwater exposure), god_rays (the light shafts' strength), god_ray_softness
// (extra blur of the shafts). Caustics (the light net on the seabed and rocks,
// ocean/caustics.wgsl, lib/caustics.wgsl): caustics (strength), caustic_focus (m), caustic_softness,
// caustic_aberration (red / blue split), caustic_size (m per tile), caustic_speed, caustic_sharpness,
// caustic_stretch (along the crests), caustic_drift (m/s with the waves), caustic_warble (m), caustic_warble_size (m), caustic_radius (m).
// ---------------------------------------------------------------------------

import { createResource } from '../shared/gpu/resources.js';
import { loadShaderSource } from '../shared/gpu/shader_loader.js';
import { HDR_FORMAT, DEPTH_FORMAT, CAUSTICS_SIZE, CAUSTICS_MIPS, encodeSceneCopy } from '../shared/renderer.js';
import { TERRAIN_SIZE } from './terrain.js';
import { createMaterialArray, buildMaterialIntoArray } from '../shared/generators/material_array.js';
import { createShoreSim, resetShoreSim, encodeShoreSim } from './shore_sim.js';
import { createSpray, encodeSpray, drawSpray } from './spray.js';
import { createSurfaceFoam, encodeSurfaceFoam, drawSurfaceFoam } from './surface_foam.js';

const N = 256;
const MIP_LEVELS = 9;                          // 256 down to 1 texel
const CASCADES = 3;
const PATCH_SIZES = [ 250, 40, 7 ];            // metres per wave tile
const FADE_DISTANCES = [ 30000, 4000, 800 ];   // each cascade has faded out by this distance (m)
// Water mesh detail (the water detail setting): quads per side of each grid ring (each ring spans
// 2x the one inside it), and how many rings (the outermost reaches about 65 km either way)
export const WATER_DETAIL = {
	High: { quads: 256, levels: 11 },          // 0.5 m triangles at 60-120 m, ~2.9M vertices
	Low: { quads: 128, levels: 12 },           // 1 m triangles at 60-120 m, ~0.8M vertices
};
const GRID_SPACING = 0.25;                     // finest grid spacing (m)
const WATER_ABSORB = [ 0.35, 0.06, 0.035 ];    // clear tropical water, per metre (red goes first)
const WATER_SCATTER = [ 0.004, 0.03, 0.045 ];  // colour scattered back out of deep water
const SIM_FLOATS = 24;
const RENDER_FLOATS = 92;
const SHORE_SIZE = 512;                        // shore map texels per side (about 4 m each)
const SHORE_BLUR_RADIUS = 6;                   // texels per blur pass
const SHORE_BLUR_ROUNDS = 3;                   // across + down, this many times
const FOAM_TEXTURE_SIZE = 1024;
const UNDERWATER_CHECK_HEIGHT = 15;           // metres: above this the camera cannot be in the water (no underwater pass)

export const SHORE_DEBUG_VIEWS = [ 'Off', 'Wave stage', 'Simulated depth', 'Flow in / out', 'Drive area', 'Carried foam' ];

export const OCEAN_DEFAULTS = {
	wind_speed: 4,
	wind_direction: -90,
	choppiness: 1,
	directional: 0.7,
	wave_height: 1,
	foam_threshold: 0,
	foam_amount: 1,
	foam_fade: 1,
	clarity: 0.3,
	calm_depth: 2.4,
	refraction: 0.2,
	refraction_big: 5,
	refraction_edge: 5,
	foam_material: 'ocean_foam.json',
	foam_web_material: 'ocean_foam_web.json',
	foam_warp: 0.6,
	foam_sharpness: 0.25,
	foam_scale: 0.2,
	foam_opacity: 1,
	foam_normal: 0.5,
	reflection_cube: true,
	reflection_size: '256',
	reflection_faces: 1,
	reflection_shadows: true,
	ssr: true,
	ssr_steps: 32,
	ssr_distance: 600,
	ssr_thickness: 10,
	ssr_strength: 1,
	ssr_smoothness: 1,
	glancing_mirror: 0.6,
	backlight: 5,
	backlight_sharpness: 5,
	backlight_crest: 3,
	backlight_view_angle: 25,
	backlight_ambient: 0.1,
	shore_waves: true,
	shore_debug: 'Off',
	shore_period: 8,
	shore_set_waves: 4,
	shore_set_strength: 0,
	swell_height: 0.4,
	swell_crest: 3,
	shore_band: 8,
	sea_blend: 18.5,             // metres beyond the band where the open sea starts to give way to the shore (at most 1.4 x the band)
	sea_drive: 0.5,
	surf_chop: 0.5,
	surf_detail: 0.1,
	surf_normal_smoothing: 2,
	water_detail: 'High',
	wave_spread: 0.1,
	lee_side: 1,
	underwater_fog: 0.6,
	depth_darkening: 0.5,
	window_brightness: 1,
	underwater_exposure: 0.2, 
	water_glow: 10,
	water_glow_above: 5,         // the same, for the water seen from above the surface
	saturation_above: 0.75,      // colour of the water and what is seen through it, from above (1 = full)
	bubble_vents: 100,          // vent spots in a 60 m box around the camera (only those on the reef bubble)
	bubble_threshold: 0.15,     // reef mask a spot needs to be a vent (0..1)
	bubble_bursts: 0.3,         // share of vents that bubble in bursts
	bubble_burps: 0.1,          // share of vents that let out a few big bubbles now and then (the rest trickle)
	bubble_size_min: 0.04,     // metres across the smallest bubbles
	bubble_size_max: 0.1,      // metres across the biggest bubbles
	bubble_rise: 5,             // x the rising speed
	bubble_wobble: 1,           // x how far they spiral round their column
	bubble_refraction: 2,     // how strongly they bend the scene behind them
	bubble_rim: 0.05,              // x the brightness of their rim and highlight
	bubble_spot_sharpness: 100,  // how tight their highlight is (higher = smaller and sharper)
	bubble_warp: 1,             // x how far a smooth noise pulls them out of their round shape
	dive_bubbles: 10000,        // bubbles dragged under when the camera dives in
	dive_bubble_time: 5,        // seconds the last of them live
	dive_bubble_size: 0.1,      // metres across the biggest of them
	bubble_rim_sharpness: 60,   // how tightly the bright rim hugs the edge (higher = thinner)
	fog_above: 2,                // underwater fog for the water seen from above the surface
	god_rays: 1,                // strength of the light shafts in the water
	god_ray_softness: 2,        // extra blur (mip levels) of the light pattern the shafts are made from
	// specks and the distance blur (island/underwater_fx.js)
	specks: 20000,              // specks hanging in the water around the camera
	speck_size: 0.005,          // metres across the biggest specks
	speck_rise: 0.04,           // metres per second they drift upward
	speck_drift: 0.1,           // metres per second they drift along the wind
	underwater_blur: 4,         // pixels of blur at the full distance
	blur_start: 2,              // metres where the blur begins
	blur_full: 20,              // metres where it reaches the full amount
	edge_wobble: 30,             // pixels the edges of the screen are pushed about
	wobble_size: 0.2,            // size of the wobble's bumps (fraction of the screen height)
	wobble_speed: 2,             // how fast the wobble drifts
	wobble_edge: 0,              // how far out from the middle it starts (0 = everywhere, 1 = only the corners)
	caustics: 1,
	caustic_focus: 0.2,          // metres under the surface where the light net is sharpest
	caustic_softness: 0.3,       // mip levels per metre away from the focus depth
	caustic_aberration: 4,
	caustic_size: 10,            // metres per tile of the pattern (7 big and 11 small cells across)
	caustic_speed: 6.6,
	caustic_sharpness: 0.2,
	caustic_stretch: 1.5,        // 1 = round cells, higher = long along the wave crests
	caustic_drift: 1,            // metres per second the net travels with the waves
	caustic_warble: 0.05,        // metres of fine distortion bending the lines
	caustic_warble_size: 0.5,    // metres per wiggle of that distortion
	caustics_above: 0.2,         // x the caustics' strength while the camera is above the water
	caustic_size_above: 0.5,     // x the pattern's size while the camera is above the water
	caustic_radius: 24,          // metres from the camera where the caustics have faded out
	shore_curl: 3,
	sim_speed: 0.8,
	sim_substeps: 4,
	sim_friction: 0.1,
	sim_break_damping: 3,
	sim_foam_emit: 4,
	sim_foam_fade: 1.5,
	sim_backwash_life: 1,
	sim_foam_dissipate: 1,
	web_in_troughs: 0.5,
	breakup_flow: 1,
	spray: true,
	spray_count: 100,
	spray_emission: 5000,
	spray_threshold: 0,
	spray_life: 1,
	spray_life_random: 0.5,
	spray_up: 1,
	spray_follow: 2,
	spray_stick: 0.5,
	spray_spread: 0.1,
	spray_gravity: 4,
	spray_drag: 1,
	spray_wind: 1,
	spray_size_min: 0.5,
	spray_size_max: 1.5,
	spray_growth: 1,
	spray_spin: 1,
	spray_opacity: 1,
	spray_softness: 0.02,
	spray_backlight: 0.8,
	spray_sharpness: 0.5,
	spray_shading: 1,
	spray_wrap: 1,
	mist: true,
	mist_count: 8,
	mist_emission: 1000,
	mist_threshold: 0,
	mist_life: 2,
	mist_life_random: 0.5,
	mist_up: 5,
	mist_follow: 0.6,
	mist_stick: 0.5,
	mist_spread: 0.6,
	mist_gravity: -3,
	mist_drag: 0.8,
	mist_wind: 8,
	mist_size_min: 1,
	mist_size_max: 2,
	mist_growth: 3,
	mist_spin: 1,
	mist_opacity: 0.02,
	mist_softness: 0.1,
	mist_backlight: 1,
	mist_sharpness: 0,
	mist_shading: 1,
	mist_wrap: 0.5,
	surface_foam: true,
	surface_foam_count: 50,
	surface_foam_radius: 80,
	surface_foam_density: 1,
	surface_foam_life: 12,
	surface_foam_size_min: 0.05,
	surface_foam_size_max: 0.1,
	surface_foam_follow: 1.5,
	surface_foam_opacity: 0.5,
	surface_foam_sharpness: 0.2,
	shore_lip_foam: 0.5,
	shore_web_foam: 1,
	foam_crest_falloff: 1,
	foam_flow: 1,
	contact_foam: 1.5,
	contact_foam_width: 0.5,
	contact_foam_breakup: 0.4,
	contact_breakup_size: 1,   // metres
	edge_foam: 1,
	edge_foam_width: 0.3,       // metres out from the waterline
	edge_foam_motion: 0.1,
	edge_foam_breakup: 0.75,
	edge_breakup_size: 0.2,         // metres
	churn: 0.5,
	web_breakup: 0.2,
	web_breakup_size: 1,
};

export async function createOcean( device, renderer, terrain, reflections ) {
	const ocean = {
		device: device,
		renderer: renderer,
		terrain: terrain,
		reflections: reflections,
		spectrum_key: '',
		render_group: null,
		bound_height: null,
		bound_colour: null,
		bound_cube: null,
		level_group: null,
		level_height: null,
		underwater_group: null,
		underwater_colour: null,
		shore_dirty: true,
		shore_ready: false,
	};

	// ---- textures and buffers ----
	const array_texture = async ( label, format, usage, mip_levels ) => {
		return createResource( device, 'texture', { label: label, width: N, height: N, layers: CASCADES, format: format, usage: usage, mip_levels: mip_levels } );
	};
	const work_usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
	ocean.h0 = await array_texture( 'ocean h0', 'rgba32float', work_usage );
	ocean.spec_a = await array_texture( 'ocean spectrum A', 'rgba32float', work_usage );
	ocean.spec_b = await array_texture( 'ocean spectrum B', 'rgba32float', work_usage );
	ocean.fft_temp = await array_texture( 'ocean fft temp', 'rgba32float', work_usage );
	ocean.displacement = await array_texture( 'ocean displacement', 'rgba16float', work_usage, MIP_LEVELS );
	ocean.slopes = await array_texture( 'ocean slopes', 'rgba16float', work_usage, MIP_LEVELS );
	ocean.moments = await array_texture( 'ocean slopes squared', 'rgba16float', work_usage, MIP_LEVELS );
	// one view per mip level (storage textures are written one level at a time)
	const mip_view = ( texture, level ) => texture.createView( { dimension: '2d-array', baseMipLevel: level, mipLevelCount: 1 } );
	ocean.foam_buffer = await createResource( device, 'buffer', { label: 'ocean foam', size: N * N * CASCADES * 4, usage: GPUBufferUsage.STORAGE } );
	ocean.sim_buffer = await createResource( device, 'buffer', { label: 'ocean sim', size: SIM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	ocean.render_buffer = await createResource( device, 'buffer', { label: 'ocean render', size: RENDER_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
	ocean.sampler = await createResource( device, 'sampler', { label: 'ocean sampler', filter: 'linear', address: 'repeat', anisotropy: 8 } );
	// the foam pattern: a Material Editor material, baked to a texture (its height channel is used)
	// layer 0: the main foam pattern, layer 1: the lingering web foam behind breaking waves
	ocean.foam = await createMaterialArray( device, { label: 'ocean foam', layers: 2, size: FOAM_TEXTURE_SIZE } );
	ocean.foam_files = [ null, null ];

	// ---- simulation pipelines (one explicit layout each, listing only the bindings it uses) ----
	const fft_module = await createResource( device, 'shader', { label: 'ocean_fft.wgsl', code: await loadShaderSource( 'ocean/ocean_fft.wgsl' ) } );
	const F32_OUT = 'storage_texture:rgba32float:2d-array';
	const F16_OUT = 'storage_texture:rgba16float:2d-array';
	const F32_IN = 'unfilterable_texture:2d-array';
	const layouts = {
		cs_init: [ 'uniform', F32_OUT ],
		cs_spectrum: [ 'uniform', null, F32_IN, F32_OUT, F32_OUT ],
		cs_fft_rows: [ null, null, null, null, null, F32_IN, F32_OUT ],
		cs_fft_cols: [ null, null, null, null, null, F32_IN, F32_OUT ],
		cs_finalize: [ 'uniform', null, null, null, null, null, null, F32_IN, F32_IN, F16_OUT, F16_OUT, 'storage', null, null, F16_OUT ],
		cs_downsample: [ null, null, null, null, null, null, null, null, null, null, null, null, F32_IN, F16_OUT ],
	};
	ocean.pipelines = {};
	for ( const entry of Object.keys( layouts ) ) {
		const layout = await createResource( device, 'pipeline_layout', { label: 'ocean ' + entry, bindings: layouts[ entry ] } );
		ocean.pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: 'ocean ' + entry, module: fft_module, entry: entry, layout: layout } );
	}
	const group = ( entry, bindings ) => {
		return createResource( device, 'bind_group', { label: 'ocean ' + entry, pipeline: ocean.pipelines[ entry ], bindings: bindings } );
	};
	ocean.groups = {
		init: await group( 'cs_init', { 0: ocean.sim_buffer, 1: ocean.h0 } ),
		spectrum: await group( 'cs_spectrum', { 0: ocean.sim_buffer, 2: ocean.h0, 3: ocean.spec_a, 4: ocean.spec_b } ),
		// each spectrum texture: rows into the temp texture, then columns back
		rows_a: await group( 'cs_fft_rows', { 5: ocean.spec_a, 6: ocean.fft_temp } ),
		cols_a: await group( 'cs_fft_cols', { 5: ocean.fft_temp, 6: ocean.spec_a } ),
		rows_b: await group( 'cs_fft_rows', { 5: ocean.spec_b, 6: ocean.fft_temp } ),
		cols_b: await group( 'cs_fft_cols', { 5: ocean.fft_temp, 6: ocean.spec_b } ),
		finalize: await group( 'cs_finalize', { 0: ocean.sim_buffer, 7: ocean.spec_a, 8: ocean.spec_b, 9: mip_view( ocean.displacement, 0 ), 10: mip_view( ocean.slopes, 0 ), 11: ocean.foam_buffer, 14: mip_view( ocean.moments, 0 ) } ),
		downsample: [],
	};
	for ( let level = 1; level < MIP_LEVELS; level++ ) {
		for ( const texture of [ ocean.displacement, ocean.slopes, ocean.moments ] ) {
			ocean.groups.downsample.push( {
				size: N >> level,
				group: await group( 'cs_downsample', { 12: mip_view( texture, level - 1 ), 13: mip_view( texture, level ) } ),
			} );
		}
	}

	// ---- surface pipeline ----
	const render_module = await createResource( device, 'shader', { label: 'ocean_render.wgsl', code: await loadShaderSource( 'ocean/ocean_render.wgsl' ) } );
	ocean.render_pipeline = await createResource( device, 'render_pipeline', {
		label: 'ocean surface',
		module: render_module,
		target_format: HDR_FORMAT,
		depth_format: DEPTH_FORMAT,
		depth_compare: 'greater',
		depth_write: true,
	} );
	// the water surface at the camera (one thread a frame, into renderer.water_level), read by the
	// surface, the underwater fog and the clouds' sun shafts
	ocean.level_pipeline = await createResource( device, 'compute_pipeline', { label: 'water level', module: render_module, entry: 'cs_water_level' } );
	// caustics: the light net pattern (into renderer.caustics_map), then its mips
	const caustics_module = await createResource( device, 'shader', { label: 'caustics.wgsl', code: await loadShaderSource( 'ocean/caustics.wgsl' ) } );
	ocean.caustics_pipeline = await createResource( device, 'compute_pipeline', { label: 'caustics', module: caustics_module, entry: 'cs_caustics' } );
	ocean.caustics_mip_pipeline = await createResource( device, 'compute_pipeline', { label: 'caustics mips', module: caustics_module, entry: 'cs_downsample' } );
	const caustics_level = ( level ) => renderer.caustics_map.createView( { baseMipLevel: level, mipLevelCount: 1 } );
	ocean.caustics_group = await createResource( device, 'bind_group', {
		label: 'caustics',
		pipeline: ocean.caustics_pipeline,
		bindings: {
			0: renderer.frame_buffer,
			1: renderer.caustics_buffer,
			3: caustics_level( 0 ),
		},
	} );
	ocean.caustics_mip_groups = [];
	for ( let level = 1; level < CAUSTICS_MIPS; level++ ) {
		ocean.caustics_mip_groups.push( await createResource( device, 'bind_group', {
			label: `caustics mip ${ level }`,
			pipeline: ocean.caustics_mip_pipeline,
			bindings: { 4: caustics_level( level - 1 ), 5: caustics_level( level ) },
		} ) );
	}
	// underwater fog over the whole screen
	const underwater_module = await createResource( device, 'shader', { label: 'underwater.wgsl', code: await loadShaderSource( 'ocean/underwater.wgsl' ) } );
	ocean.underwater_pipeline = await createResource( device, 'render_pipeline', {
		label: 'underwater',
		module: underwater_module,
		target_format: HDR_FORMAT,
	} );

	// ---- shore map (distance and direction to the shore, for the breaking waves) ----
	const shore_module = await createResource( device, 'shader', { label: 'shore_map.wgsl', code: await loadShaderSource( 'ocean/shore_map.wgsl' ) } );
	const shore_usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
	ocean.shore_map = await createResource( device, 'texture', { label: 'shore map', width: SHORE_SIZE, height: SHORE_SIZE, format: 'rgba16float', usage: shore_usage } );
	ocean.shore_temp = await createResource( device, 'texture', { label: 'shore map temp', width: SHORE_SIZE, height: SHORE_SIZE, format: 'rgba16float', usage: shore_usage } );
	const SHORE_OUT = 'storage_texture:rgba16float';
	const shore_layouts = {
		cs_seed: [ 'uniform', 'texture', null, SHORE_OUT ],
		cs_blur: [ 'uniform', null, 'unfilterable_texture', SHORE_OUT ],
		cs_finish: [ 'uniform', null, 'unfilterable_texture', SHORE_OUT ],
	};
	ocean.shore_pipelines = {};
	for ( const entry of Object.keys( shore_layouts ) ) {
		const layout = await createResource( device, 'pipeline_layout', { label: 'shore map ' + entry, bindings: shore_layouts[ entry ] } );
		ocean.shore_pipelines[ entry ] = await createResource( device, 'compute_pipeline', { label: 'shore map ' + entry, module: shore_module, entry: entry, layout: layout } );
	}
	// two small uniforms: blur across and blur down
	ocean.shore_params = [];
	for ( const direction of [ 0, 1 ] ) {
		ocean.shore_params.push( await createResource( device, 'buffer', {
			label: 'shore map blur ' + direction,
			size: 16,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			data: new Int32Array( [ SHORE_SIZE, SHORE_BLUR_RADIUS, direction, 0 ] ),
		} ) );
	}
	ocean.shore_groups = null;
	ocean.shore_mask = null;
	ocean.shore_sim = await createShoreSim( device, terrain, ocean );
	ocean.spray = await createSpray( device, renderer, terrain, ocean, 'spray', 'assets/textures/spray.png' );
	ocean.mist = await createSpray( device, renderer, terrain, ocean, 'mist', 'assets/textures/mist.png' );
	ocean.surface_foam = await createSurfaceFoam( device, renderer, terrain, ocean );
	return ocean;
}

// Bakes a foam material into the foam textures (when the file changed, or force to rebuild
// after editing it in the Material Editor). layer 0 = main foam, 1 = web foam.
export async function loadOceanFoam( ocean, layer, material_file, force ) {
	if ( material_file === ocean.foam_files[ layer ] && !force ) {
		return;
	}
	await buildMaterialIntoArray( ocean.foam, layer, material_file );
	ocean.foam_files[ layer ] = material_file;
}

// The shore map is rebuilt next frame (call after the terrain was regenerated).
export function markShoreDirty( ocean ) {
	ocean.shore_dirty = true;
}

// Builds the shore map from the terrain's coast distance: seed, blur across and down a few
// times (smooth wave fronts), then the direction toward the shore.
function encodeShoreMap( encoder, ocean ) {
	const terrain = ocean.terrain;
	if ( !terrain.mask_b ) {
		return;
	}
	// bind groups hold the terrain mask: make new ones when the terrain made a new mask texture
	if ( ocean.shore_mask !== terrain.mask_b ) {
		ocean.shore_mask = terrain.mask_b;
		ocean.shore_groups = null;
		const device = ocean.device;
		const pipelines = ocean.shore_pipelines;
		const make = ( entry, bindings ) => createResource( device, 'bind_group', { label: 'shore map ' + entry, pipeline: pipelines[ entry ], bindings: bindings } );
		const mask = terrain.mask_b;
		Promise.all( [
			make( 'cs_seed', { 0: ocean.shore_params[ 0 ], 1: mask, 3: ocean.shore_map } ),
			make( 'cs_blur', { 0: ocean.shore_params[ 0 ], 2: ocean.shore_map, 3: ocean.shore_temp } ),
			make( 'cs_blur', { 0: ocean.shore_params[ 1 ], 2: ocean.shore_temp, 3: ocean.shore_map } ),
			make( 'cs_finish', { 0: ocean.shore_params[ 0 ], 2: ocean.shore_map, 3: ocean.shore_temp } ),
		] ).then( ( groups ) => {
			if ( ocean.shore_mask === mask ) {
				ocean.shore_groups = { seed: groups[ 0 ], across: groups[ 1 ], down: groups[ 2 ], finish: groups[ 3 ] };
				ocean.shore_dirty = true;
			}
		} );
		return;
	}
	if ( !ocean.shore_groups ) {
		return;
	}
	const groups = ocean.shore_groups;
	const pipelines = ocean.shore_pipelines;
	const count = Math.ceil( SHORE_SIZE / 8 );
	const pass = encoder.beginComputePass( { label: 'shore map' } );
	pass.setPipeline( pipelines.cs_seed );
	pass.setBindGroup( 0, groups.seed );
	pass.dispatchWorkgroups( count, count );
	pass.setPipeline( pipelines.cs_blur );
	for ( let round = 0; round < SHORE_BLUR_ROUNDS; round++ ) {
		pass.setBindGroup( 0, groups.across );
		pass.dispatchWorkgroups( count, count );
		pass.setBindGroup( 0, groups.down );
		pass.dispatchWorkgroups( count, count );
	}
	// direction from the blurred distance; then copy back so the map is in shore_map
	pass.setPipeline( pipelines.cs_finish );
	pass.setBindGroup( 0, groups.finish );
	pass.dispatchWorkgroups( count, count );
	pass.end();
	encoder.copyTextureToTexture( { texture: ocean.shore_temp }, { texture: ocean.shore_map }, [ SHORE_SIZE, SHORE_SIZE ] );
	ocean.shore_dirty = false;
	ocean.shore_ready = true;
	resetShoreSim( ocean.shore_sim );   // the ground may have changed too
}

// Runs the wave simulation for this frame: a new starting spectrum when the wind changed,
// then the time step, the inverse FFTs and the final maps.
export function encodeOceanSimulation( encoder, ocean, settings, time, frame_time ) {
	const device = ocean.device;
	if ( ocean.shore_dirty || ocean.shore_mask !== ocean.terrain.mask_b ) {
		encodeShoreMap( encoder, ocean );
	}
	if ( ocean.shore_ready && settings.shore_waves ) {
		encodeShoreSim( encoder, ocean.shore_sim, settings, frame_time );
	}
	// spray thrown up by the breaking waves (reads the simulation just stepped)
	encodeSpray( encoder, ocean.spray, settings, frame_time );
	encodeSpray( encoder, ocean.mist, settings, frame_time );
	// bubble clumps riding the water near the camera
	encodeSurfaceFoam( encoder, ocean.surface_foam, settings, frame_time );

	// cascade bands: each keeps the wavelengths the finer tile cannot show
	const cut = PATCH_SIZES.map( ( size ) => 2 * Math.PI / size * 6 );
	const angle = settings.wind_direction * Math.PI / 180;
	const sim = new Float32Array( SIM_FLOATS );
	sim.set( [ PATCH_SIZES[ 0 ], PATCH_SIZES[ 1 ], PATCH_SIZES[ 2 ], 0 ], 0 );
	sim.set( [ 0, cut[ 1 ], cut[ 2 ], 0 ], 4 );
	sim.set( [ cut[ 1 ], cut[ 2 ], 1e9, 0 ], 8 );
	sim.set( [ Math.cos( angle ), Math.sin( angle ), settings.wind_speed, settings.wave_height ], 12 );
	sim.set( [ time, settings.choppiness, settings.directional, 1 ], 16 );
	sim.set( [ 1 - settings.foam_threshold, 1.5, settings.foam_fade, Math.min( frame_time, 0.1 ) ], 20 );   // 1.5: how quickly foam builds as the surface folds
	device.queue.writeBuffer( ocean.sim_buffer, 0, sim );

	const pass = encoder.beginComputePass( { label: 'ocean simulation' } );
	const spectrum_key = [ settings.wind_speed, settings.wind_direction, settings.directional, settings.wave_height ].join( ',' );
	if ( spectrum_key !== ocean.spectrum_key ) {
		pass.setPipeline( ocean.pipelines.cs_init );
		pass.setBindGroup( 0, ocean.groups.init );
		pass.dispatchWorkgroups( N / 8, N / 8, CASCADES );
		ocean.spectrum_key = spectrum_key;
	}
	pass.setPipeline( ocean.pipelines.cs_spectrum );
	pass.setBindGroup( 0, ocean.groups.spectrum );
	pass.dispatchWorkgroups( N / 8, N / 8, CASCADES );
	for ( const [ rows, cols ] of [ [ 'rows_a', 'cols_a' ], [ 'rows_b', 'cols_b' ] ] ) {
		pass.setPipeline( ocean.pipelines.cs_fft_rows );
		pass.setBindGroup( 0, ocean.groups[ rows ] );
		pass.dispatchWorkgroups( N, CASCADES );
		pass.setPipeline( ocean.pipelines.cs_fft_cols );
		pass.setBindGroup( 0, ocean.groups[ cols ] );
		pass.dispatchWorkgroups( N, CASCADES );
	}
	pass.setPipeline( ocean.pipelines.cs_finalize );
	pass.setBindGroup( 0, ocean.groups.finalize );
	pass.dispatchWorkgroups( N / 8, N / 8, CASCADES );
	pass.setPipeline( ocean.pipelines.cs_downsample );
	for ( const step of ocean.groups.downsample ) {
		pass.setBindGroup( 0, step.group );
		pass.dispatchWorkgroups( Math.ceil( step.size / 8 ), Math.ceil( step.size / 8 ), CASCADES );
	}
	// caustics from this frame's waves, then the mip chain
	pass.setPipeline( ocean.caustics_pipeline );
	pass.setBindGroup( 0, ocean.caustics_group );
	pass.dispatchWorkgroups( CAUSTICS_SIZE / 8, CAUSTICS_SIZE / 8 );
	pass.setPipeline( ocean.caustics_mip_pipeline );
	for ( let level = 1; level < CAUSTICS_MIPS; level++ ) {
		const size = Math.max( CAUSTICS_SIZE >> level, 1 );
		pass.setBindGroup( 0, ocean.caustics_mip_groups[ level - 1 ] );
		pass.dispatchWorkgroups( Math.ceil( size / 8 ), Math.ceil( size / 8 ) );
	}
	pass.end();
	// the caustics settings (lib/caustics_params.wgsl)
	const wind_angle = settings.wind_direction * Math.PI / 180;
	const caustics = new Float32Array( [
		settings.caustics,
		settings.caustic_focus,
		settings.caustic_softness,
		settings.caustic_aberration,
		settings.caustic_size,
		settings.caustic_speed,
		settings.caustic_sharpness,
		settings.caustic_stretch,
		Math.cos( wind_angle ),
		Math.sin( wind_angle ),
		settings.caustic_drift,
		settings.caustic_warble,
		settings.caustic_warble_size,
		settings.caustic_radius,
		settings.caustics_above,
		settings.caustic_size_above,
	] );
	device.queue.writeBuffer( ocean.renderer.caustics_buffer, 0, caustics );

	// surface look
	const look = new Float32Array( RENDER_FLOATS );
	look.set( [ PATCH_SIZES[ 0 ], PATCH_SIZES[ 1 ], PATCH_SIZES[ 2 ], GRID_SPACING ], 0 );
	ocean.grid = WATER_DETAIL[ settings.water_detail ] || WATER_DETAIL.High;
	look.set( [ FADE_DISTANCES[ 0 ], FADE_DISTANCES[ 1 ], FADE_DISTANCES[ 2 ], ocean.grid.quads ], 4 );
	look.set( [ settings.clarity > 0 ? 1 / settings.clarity : 100, settings.calm_depth, settings.foam_amount, settings.refraction ], 8 );
	look.set( [ WATER_ABSORB[ 0 ], WATER_ABSORB[ 1 ], WATER_ABSORB[ 2 ], settings.refraction_big ], 12 );
	look.set( [ WATER_SCATTER[ 0 ], WATER_SCATTER[ 1 ], WATER_SCATTER[ 2 ], settings.wind_speed ], 16 );
	look.set( [ ocean.foam.tile_sizes[ 0 ] * settings.foam_scale, settings.foam_warp, settings.refraction_edge, settings.foam_sharpness ], 20 );
	look.set( [ settings.foam_opacity, settings.foam_normal, 0, 0 ], 24 );
	const reflections = ocean.reflections;
	look.set( [ settings.reflection_cube ? 1 : 0, settings.ssr ? 1 : 0, settings.ssr_steps, settings.ssr_distance ], 28 );
	look.set( [ settings.ssr_thickness, settings.ssr_strength, reflections.size, reflections.mip_levels ], 32 );
	look.set( [ settings.glancing_mirror, settings.ssr_smoothness, settings.backlight_view_angle * Math.PI / 180, 0 ], 36 );
	look.set( [ settings.backlight, settings.backlight_sharpness, settings.backlight_crest, settings.backlight_ambient ], 40 );
	look.set( [ settings.shore_period, settings.shore_set_waves, settings.shore_set_strength, settings.swell_height ], 44 );
	look.set( [ settings.shore_curl, settings.shore_waves && ocean.shore_ready ? 1 : 0, ocean.foam.tile_sizes[ 1 ] * settings.foam_scale, SHORE_DEBUG_VIEWS.indexOf( settings.shore_debug ) ], 48 );
	look.set( [ ocean.shore_sim.size / TERRAIN_SIZE, settings.wind_direction * Math.PI / 180, settings.shore_band, settings.sea_drive ], 52 );
	look.set( [ settings.shore_lip_foam, settings.shore_web_foam, settings.foam_crest_falloff, settings.foam_flow ], 56 );
	look.set( [ settings.contact_foam_width, settings.contact_foam, settings.contact_foam_breakup, settings.churn ], 60 );
	look.set( [ settings.web_breakup, settings.web_breakup_size, settings.surf_chop, settings.surf_detail ], 64 );
	look.set( [ settings.web_in_troughs, settings.breakup_flow, settings.surf_normal_smoothing, settings.wave_spread ], 68 );
	look.set( [ settings.lee_side, settings.underwater_fog, settings.depth_darkening, settings.god_ray_softness ], 72 );
	look.set( [ settings.window_brightness, settings.underwater_exposure, settings.water_glow, settings.god_rays ], 76 );
	look.set( [ settings.swell_crest, swellAverage( settings.swell_crest ), settings.contact_breakup_size, settings.edge_breakup_size ], 80 );
	look.set( [ settings.edge_foam, settings.edge_foam_width, settings.edge_foam_motion, settings.edge_foam_breakup ], 84 );
	look.set( [ settings.water_glow_above, settings.fog_above, settings.saturation_above, settings.sea_blend ], 88 );
	device.queue.writeBuffer( ocean.render_buffer, 0, look );
}

// Draws the sea surface into an overlay pass (after encodeSceneCopy).
export function drawOcean( pass, ocean ) {
	const renderer = ocean.renderer;
	const terrain = ocean.terrain;
	if ( !terrain.height_texture ) {
		return;
	}
	// the bind group holds the screen-sized scene copies and the terrain heights: when either
	// was replaced, build a new one and skip drawing until it is ready
	const reflections = ocean.reflections;
	if ( ocean.bound_height !== terrain.height_texture || ocean.bound_colour !== renderer.scene_colour_copy || ocean.bound_cube !== reflections.cube_view ) {
		ocean.bound_height = terrain.height_texture;
		ocean.bound_colour = renderer.scene_colour_copy;
		ocean.bound_cube = reflections.cube_view;
		ocean.render_group = null;
		const pending = createResource( ocean.device, 'bind_group', {
			label: 'ocean surface',
			pipeline: ocean.render_pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: ocean.render_buffer,
				2: ocean.displacement,
				3: ocean.slopes,
				4: ocean.sampler,
				5: terrain.info_buffer,
				6: terrain.height_texture,
				7: renderer.transmittance_lut,
				8: renderer.multiscatter_lut,
				9: renderer.lut_sampler,
				10: renderer.irradiance_buffer,
				11: renderer.scene_colour_copy,
				12: renderer.scene_depth_copy,
				13: ocean.moments,
				14: ocean.foam.views.height,
				15: ocean.foam.sampler,
				16: ocean.foam.views.normal,
				17: reflections.cube_view,
				18: ocean.shore_map,
				19: ocean.shore_sim.output,
				20: ocean.shore_sim.foam_output,
				21: renderer.cloud_shadow_map,
				23: renderer.water_level,
			},
		} );
		pending.then( ( render_group ) => {
			if ( ocean.bound_height === terrain.height_texture && ocean.bound_colour === renderer.scene_colour_copy && ocean.bound_cube === reflections.cube_view ) {
				ocean.render_group = render_group;
			}
		} );
	}
	if ( !ocean.render_group ) {
		return;
	}
	pass.setPipeline( ocean.render_pipeline );
	pass.setBindGroup( 0, ocean.render_group );
	const grid = ocean.grid || WATER_DETAIL.High;
	pass.draw( 6 * grid.quads * grid.quads, grid.levels );
	// the bubble clumps on it, then the spray over everything (it fades into the water by itself)
	drawSurfaceFoam( pass, ocean.surface_foam );
	drawSpray( pass, ocean.mist );
	drawSpray( pass, ocean.spray );
}

// The water surface's height and slope right at the camera (ocean_render.wgsl cs_water_level), for
// the per-pixel above / below test. After encodeOceanSimulation (it reads this frame's waves).
export async function encodeWaterLevel( encoder, ocean ) {
	const terrain = ocean.terrain;
	if ( !terrain.height_texture ) {
		return;
	}
	if ( ocean.level_height !== terrain.height_texture ) {
		ocean.level_height = terrain.height_texture;
		ocean.level_group = await createResource( ocean.device, 'bind_group', {
			label: 'water level',
			pipeline: ocean.level_pipeline,
			bindings: {
				0: ocean.renderer.frame_buffer,
				1: ocean.render_buffer,
				2: ocean.displacement,
				4: ocean.sampler,
				5: terrain.info_buffer,
				6: terrain.height_texture,
				9: ocean.renderer.lut_sampler,
				18: ocean.shore_map,
				19: ocean.shore_sim.output,
				20: ocean.shore_sim.foam_output,
				22: ocean.renderer.water_level,
			},
		} );
	}
	const pass = encoder.beginComputePass( { label: 'water level' } );
	pass.setPipeline( ocean.level_pipeline );
	pass.setBindGroup( 0, ocean.level_group );
	pass.dispatchWorkgroups( 1 );
	pass.end();
}

// Underwater fog (ocean/underwater.wgsl), after the water surface is drawn. Only when the camera
// is low enough to be in the water: the scene is copied (the fog reads it and writes over it), then
// every pixel whose view starts under the water is fogged; the rest are left alone.
export async function encodeUnderwater( encoder, ocean, camera_height ) {
	if ( camera_height > UNDERWATER_CHECK_HEIGHT ) {
		return;
	}
	const renderer = ocean.renderer;
	if ( ocean.underwater_colour !== renderer.scene_colour_copy ) {
		ocean.underwater_colour = renderer.scene_colour_copy;
		ocean.underwater_group = await createResource( ocean.device, 'bind_group', {
			label: 'underwater',
			pipeline: ocean.underwater_pipeline,
			bindings: {
				0: renderer.frame_buffer,
				1: ocean.render_buffer,
				2: renderer.scene_colour_copy,
				3: renderer.scene_depth_copy,
				4: renderer.water_level,
				5: renderer.transmittance_lut,
				6: renderer.lut_sampler,
				7: renderer.irradiance_buffer,
				8: renderer.cloud_shadow_map,
				9: renderer.caustics_buffer,
				10: renderer.caustics_map,
				11: renderer.caustics_sampler,
			},
		} );
	}
	encodeSceneCopy( encoder, renderer );
	const pass = encoder.beginRenderPass( {
		label: 'underwater',
		colorAttachments: [ { view: renderer.hdr_target.createView(), loadOp: 'load', storeOp: 'store' } ],
	} );
	pass.setPipeline( ocean.underwater_pipeline );
	pass.setBindGroup( 0, ocean.underwater_group );
	pass.draw( 3 );
	pass.end();
}

// The average height of the swell's crest shape ( ( 1 + cos ) / 2 ) ^ crest over one wave
// (ocean/swell.wgsl subtracts it, so the swell's mean level stays at sea level).
function swellAverage( crest ) {
	const samples = 256;
	let sum = 0;
	for ( let i = 0; i < samples; i++ ) {
		const theta = ( i + 0.5 ) / samples * 2 * Math.PI;
		sum += Math.pow( 0.5 + 0.5 * Math.cos( theta ), Math.max( crest, 1 ) );
	}
	return sum / samples;
}
