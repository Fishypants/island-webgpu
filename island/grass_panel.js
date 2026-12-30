// ---------------------------------------------------------------------------
// The Grass section of the island's Objects tab. The sliders act at once; the tuft itself is a plant
// (assets/plants/grass.json) and is changed in the Plant Editor, then loaded again with the button.
//
// Usage:
//	const sliders = buildGrassPanel( tabs.Objects, state.grass, settings.grass, state.rules );   // { density, distance }
// ---------------------------------------------------------------------------

import { addFrame, addSlider, addCheckbox, addSelect, addButton } from '../shared/panel.js';
import { loadGrass } from './grass.js';

export function buildGrassPanel( parent, grass, settings, rules ) {
	const frame = addFrame( parent, 'Grass' );
	const slider = ( label, key, min, max, step, format ) => addSlider( frame, { label: label, min: min, max: max, step: step, value: settings[ key ], format: format, on_change: ( v ) => { settings[ key ] = v; } } );
	const metres = ( v ) => v.toFixed( 2 ) + ' m';
	const times = ( v ) => v.toFixed( 2 ) + ' x';
	addCheckbox( frame, { label: 'Show grass', value: settings.show, on_change: ( v ) => { settings.show = v; } } );
	addSelect( frame, { label: 'Grows on', options: [ ...new Set( rules.materials.map( ( rule ) => rule.material ) ) ], value: settings.grows_on, on_change: ( v ) => { settings.grows_on = v; } } );
	const density = slider( 'Density (per m\u00b2)', 'density', 0, 18, 0.1, ( v ) => v.toFixed( 1 ) );
	slider( 'Height from', 'height_min', 0.05, 1.5, 0.01, metres );
	slider( 'Height to', 'height_max', 0.05, 1.5, 0.01, metres );
	slider( 'Big clumps', 'big_clumps', 0, 0.5, 0.01 );
	slider( 'Patchy', 'patchy', 0, 1, 0.01 );
	slider( 'Spread onto soil', 'spread', 0, 1, 0.01 );
	const distance = slider( 'Distance', 'distance', 10, 100, 1, ( v ) => v + ' m' );
	slider( 'Ground colour', 'ground_blend', 0, 1, 0.01 );
	slider( 'Dry tufts', 'dry', 0, 1, 0.01 );
	slider( 'Saturation', 'saturation', 0, 2, 0.01, times );
	slider( 'Hue variation', 'hue', 0, 40, 0.5, ( v ) => v + ' deg' );
	slider( 'Saturation variation', 'saturation_variation', 0, 1, 0.01 );
	slider( 'Brightness variation', 'brightness', 0, 0.6, 0.01 );
	const reload = addButton( frame, { label: 'Reload the plant (after editing it)', on_click: async () => {
		reload.element.textContent = 'Loading...';
		try {
			await loadGrass( grass, settings );
			reload.element.textContent = 'Reload the plant (after editing it)';
		} catch ( error ) {
			console.error( error );
			reload.element.textContent = error.message;
		}
	} } );
	return { density: density, distance: distance };
}
