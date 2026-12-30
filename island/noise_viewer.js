// ---------------------------------------------------------------------------
// Noise test viewer (JS side): the list of tiles, the tile layout and the text
// labels. The shader that draws the tiles is shared/shaders/debug/noise_view.wgsl;
// NOISE_TILES must stay in the same order as the switch in that shader.
// The layout is computed here once and used for both the shader uniforms and
// the label positions, so they always line up.
// ---------------------------------------------------------------------------

export const NOISE_TILES = [
	'Value',
	'Perlin',
	'Simplex (does not tile)',
	'Worley F1',
	'Worley F2',
	'Worley F2 - F1',
	'Worley cell id',
	'Gabor',
	'fBm',
	'Ridged',
	'Billow',
	'Hybrid multifractal',
	'Domain warped fBm',
];

// Base noise choices for the fractal tiles, in NOISE_* id order (see lib/noise.wgsl).
export const NOISE_BASE_TYPES = [ 'Value', 'Perlin', 'Simplex', 'Worley' ];

// Picks the column count that gives the biggest square tiles for the canvas size (pixels).
export function computeNoiseLayout( width, height ) {
	const gap = Math.round( Math.min( width, height ) * 0.012 ) + 4;
	const count = NOISE_TILES.length;
	let best = { columns: 1, size: 0 };
	for ( let columns = 1; columns <= count; columns++ ) {
		const rows = Math.ceil( count / columns );
		const size = Math.floor( Math.min( ( width - gap * ( columns + 1 ) ) / columns, ( height - gap * ( rows + 1 ) ) / rows ) );
		if ( size > best.size ) {
			best = { columns: columns, size: size };
		}
	}
	// centre the grid
	const rows = Math.ceil( count / best.columns );
	const grid_width = best.columns * best.size + ( best.columns - 1 ) * gap;
	const grid_height = rows * best.size + ( rows - 1 ) * gap;
	return {
		origin: [ Math.floor( ( width - grid_width ) / 2 ), Math.floor( ( height - grid_height ) / 2 ) ],
		size: best.size,
		gap: gap,
		columns: best.columns,
		count: count,
	};
}

// Places one label at the top-left corner of each tile. pixel_ratio converts canvas pixels to CSS pixels.
export function updateNoiseLabels( container, layout, pixel_ratio ) {
	container.innerHTML = '';
	const stride = layout.size + layout.gap;
	for ( let i = 0; i < layout.count; i++ ) {
		const column = i % layout.columns;
		const row = Math.floor( i / layout.columns );
		const label = document.createElement( 'div' );
		label.className = 'noise-label';
		label.textContent = NOISE_TILES[ i ];
		label.style.left = ( ( layout.origin[ 0 ] + column * stride ) / pixel_ratio ) + 'px';
		label.style.top = ( ( layout.origin[ 1 ] + row * stride ) / pixel_ratio ) + 'px';
		container.appendChild( label );
	}
}
