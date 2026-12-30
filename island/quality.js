// ---------------------------------------------------------------------------
// Quality presets (Display tab, Quality): how finely the island is drawn, for faster and slower
// graphics cards. They set a handful of the normal settings, which can still be changed one by one
// afterwards; what is generated never changes. The choice is remembered by the browser.
// High is whatever the settings start out as, so it has no list of its own here: change a default
// and High follows.
//
// Usage:
//	startQuality( settings );                                  // once, before the settings are used
//	addQualitySelect( tabs.Display, settings, controls );      // controls: see there; returns { update() }
// ---------------------------------------------------------------------------

import { addFrame, addSelect, readSetting, writeSetting } from '../shared/panel.js';

const STORAGE_KEY = 'island-quality';

const QUALITY_PRESETS = {
	Low: {
		resolution_cap: '900p',
		render_scale: 0.65,
		cloud_quality: 'Low',
		water_detail: 'Low',
		detail_distance: 0.5,    // x the distances where rocks and plants get simpler
		shadow_distance: 100,    // metres
		grass_density: 6,        // tufts per square metre
		grass_distance: 25,      // metres
	},
	Medium: {
		resolution_cap: '1080p',
		render_scale: 0.75,
		cloud_quality: 'Medium',
		water_detail: 'Low',
		detail_distance: 0.75,
		shadow_distance: 160,
		grass_density: 9,
		grass_distance: 35,
	},
	High: {},                    // filled in by startQuality
	Ultra: {
		resolution_cap: 'Native',
		render_scale: 1,
		cloud_quality: 'Ultra',
		water_detail: 'High',
		detail_distance: 1.5,
		shadow_distance: 400,
		grass_density: 14,
		grass_distance: 50,
	},
};
const CUSTOM = 'Custom';         // shown when the settings match no preset

// The settings the presets are about, as they are now.
function readQuality( settings ) {
	return {
		resolution_cap: settings.resolution_cap,
		render_scale: settings.render_scale,
		cloud_quality: settings.clouds.quality,
		water_detail: settings.ocean.water_detail,
		detail_distance: settings.rock_lod_scale,
		shadow_distance: settings.shadow_distance,
		grass_density: settings.grass.density,
		grass_distance: settings.grass.distance,
	};
}

// Puts a preset into the settings.
function applyQuality( settings, name ) {
	const preset = QUALITY_PRESETS[ name ];
	settings.resolution_cap = preset.resolution_cap;
	settings.render_scale = preset.render_scale;
	settings.clouds.quality = preset.cloud_quality;
	settings.ocean.water_detail = preset.water_detail;
	settings.rock_lod_scale = preset.detail_distance;
	settings.shadow_distance = preset.shadow_distance;
	settings.grass.density = preset.grass_density;
	settings.grass.distance = preset.grass_distance;
}

// The preset the settings match right now, or Custom.
function findQuality( settings ) {
	const now = readQuality( settings );
	for ( const name of Object.keys( QUALITY_PRESETS ) ) {
		const preset = QUALITY_PRESETS[ name ];
		if ( Object.keys( now ).every( ( key ) => now[ key ] === preset[ key ] ) ) {
			return name;
		}
	}
	return CUSTOM;
}

// Takes the starting settings as High, then applies the preset chosen last time.
export function startQuality( settings ) {
	QUALITY_PRESETS.High = readQuality( settings );
	const saved = readSetting( STORAGE_KEY );
	if ( saved in QUALITY_PRESETS ) {
		applyQuality( settings, saved );
	}
}

// The dropdown. controls: the panel's own control for each setting, under the names used in
// QUALITY_PRESETS, so they can follow; it may be filled in after this call.
// Call update() of the result now and then: it shows Custom once a setting was changed by hand.
export function addQualitySelect( parent, settings, controls ) {
	const frame = addFrame( parent, 'Quality' );
	let shown = findQuality( settings );
	const select = addSelect( frame, { label: 'Quality', options: [ ...Object.keys( QUALITY_PRESETS ), CUSTOM ], value: shown, on_change: ( name ) => {
		if ( name === CUSTOM ) {
			select.set( shown );   // nothing to apply: it only says that the settings match no preset
			return;
		}
		applyQuality( settings, name );
		writeSetting( STORAGE_KEY, name );
		shown = name;
		const now = readQuality( settings );
		for ( const key of Object.keys( controls ) ) {
			controls[ key ].set( now[ key ] );
		}
	} } );
	return {
		update: () => {
			const name = findQuality( settings );
			if ( name !== shown ) {
				shown = name;
				select.set( name );
			}
		},
	};
}
