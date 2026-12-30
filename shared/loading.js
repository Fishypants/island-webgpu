// ---------------------------------------------------------------------------
// Loading screen: a list of named stages with per-stage and overall progress,
// an estimated time remaining, a fade into the scene when done, and a clear
// error message if something fails.
// Expects an empty <div id="loading"> in the page (styled by shared/ui.css).
//
// Usage:
//	const loading = createLoadingScreen( 'Island', [ 'Starting WebGPU', 'Compiling shaders' ] );
//	loading.startStage( 0 );
//	loading.setProgress( 0.5 );       // progress of the current stage, 0..1
//	loading.complete();               // fades out
//	loading.fail( 'message' );        // shows the error and stays up
// ---------------------------------------------------------------------------

export function createLoadingScreen( title, stage_names ) {
	const root = document.getElementById( 'loading' );
	root.innerHTML = `
		<div class="loading-box">
			<div class="loading-title">${ title }</div>
			<div class="loading-stages"></div>
			<div class="loading-bar"><div class="loading-fill"></div></div>
			<div class="loading-status"><span class="loading-percent">0%</span><span class="loading-eta"></span></div>
			<div class="loading-error"></div>
		</div>`;
	const stage_list = root.querySelector( '.loading-stages' );
	const fill = root.querySelector( '.loading-fill' );
	const percent_label = root.querySelector( '.loading-percent' );
	const eta_label = root.querySelector( '.loading-eta' );
	const error_box = root.querySelector( '.loading-error' );

	// one row per stage
	const rows = stage_names.map( ( name ) => {
		const row = document.createElement( 'div' );
		row.className = 'loading-stage';
		row.innerHTML = `<span class="loading-dot"></span><span class="loading-name">${ name }</span><span class="loading-stage-pct"></span>`;
		stage_list.appendChild( row );
		return row;
	} );

	const start_time = performance.now();
	let current = -1;

	// redraws the bar, percentage and estimate from the current stage and its progress
	function update( stage_fraction ) {
		const overall = Math.min( 1, ( Math.max( current, 0 ) + stage_fraction ) / stage_names.length );
		fill.style.width = ( overall * 100 ).toFixed( 1 ) + '%';
		percent_label.textContent = Math.round( overall * 100 ) + '%';
		if ( current >= 0 ) {
			rows[ current ].querySelector( '.loading-stage-pct' ).textContent = Math.round( stage_fraction * 100 ) + '%';
		}
		const elapsed = ( performance.now() - start_time ) / 1000;
		if ( overall > 0.15 && overall < 1 && elapsed > 0.5 ) {
			const remaining = elapsed / overall * ( 1 - overall );
			eta_label.textContent = 'about ' + Math.max( 1, Math.round( remaining ) ) + ' s left';
		} else {
			eta_label.textContent = '';
		}
	}

	return {
		startStage( index ) {
			if ( current >= 0 ) {
				rows[ current ].className = 'loading-stage done';
				rows[ current ].querySelector( '.loading-stage-pct' ).textContent = '';
			}
			current = index;
			rows[ current ].className = 'loading-stage active';
			update( 0 );
		},
		setProgress( fraction ) {
			update( Math.max( 0, Math.min( 1, fraction ) ) );
		},
		complete() {
			for ( const row of rows ) {
				row.className = 'loading-stage done';
				row.querySelector( '.loading-stage-pct' ).textContent = '';
			}
			fill.style.width = '100%';
			percent_label.textContent = '100%';
			eta_label.textContent = '';
			root.classList.add( 'hidden' );
			root.addEventListener( 'transitionend', () => {
				root.style.display = 'none';
			}, { once: true } );
		},
		fail( message ) {
			root.style.display = '';
			root.classList.remove( 'hidden' );
			if ( current >= 0 ) {
				rows[ current ].className = 'loading-stage failed';
			}
			error_box.textContent = message;
			error_box.style.display = 'block';
		},
	};
}
