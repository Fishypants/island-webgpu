// ---------------------------------------------------------------------------
// Builds the common editor page: a top bar (title, asset name, New / Library /
// Load / Save / Undo / Redo, status text), the settings sidebar and the preview viewport.
// The sidebar has id="panel", so the shared panel controls (shared/panel.js)
// work in it: pass page.panel to addFrame.
//
// Usage:
//	const page = createEditorPage( { title: 'Material Editor', hint: 'drag: rotate' } );
//	page.canvas, page.panel, page.name_input, page.buttons.save, page.library_select
//	setStatus( page, 'Saved', false );
// ---------------------------------------------------------------------------

export function createEditorPage( { title, hint } ) {
	document.body.classList.add( 'editor' );
	document.body.innerHTML = `
		<div class="editor-top">
			<span class="editor-title"></span>
			<input class="editor-name" type="text" spellcheck="false" title="Name">
			<button data-action="new">New</button>
			<select class="editor-library" title="Open from the project library"></select>
			<button data-action="load">Load file</button>
			<button data-action="save" title="Download as JSON (Ctrl+S)">Save</button>
			<button data-action="undo" title="Undo (Ctrl+Z)">Undo</button>
			<button data-action="redo" title="Redo (Ctrl+Y)">Redo</button>
			<button data-action="island" title="Open the island in a new tab">Island</button>
			<span class="editor-status"></span>
		</div>
		<div id="panel" class="editor-sidebar"><div class="panel-body"></div></div>
		<div class="editor-view">
			<canvas id="view"></canvas>
			<div class="editor-hint"></div>
		</div>`;
	document.querySelector( '.editor-title' ).textContent = title;
	document.querySelector( '.editor-hint' ).textContent = hint || '';
	document.title = title;
	const sidebar = document.getElementById( 'panel' );
	const buttons = {};
	for ( const button of document.querySelectorAll( '.editor-top button' ) ) {
		buttons[ button.dataset.action ] = button;
	}
	buttons.island.addEventListener( 'click', () => window.open( '../../index.html', '_blank' ) );
	return {
		canvas: document.getElementById( 'view' ),
		panel: { root: sidebar, body: sidebar.querySelector( '.panel-body' ), title: title },
		name_input: document.querySelector( '.editor-name' ),
		library_select: document.querySelector( '.editor-library' ),
		status: document.querySelector( '.editor-status' ),
		buttons: buttons,
	};
}

export function setStatus( page, text, is_error ) {
	page.status.textContent = text;
	page.status.classList.toggle( 'error', Boolean( is_error ) );
}

// True when the keyboard is typing into a text field (so shortcuts should leave the keys alone).
// Sliders and checkboxes do not count: shortcuts still work after using them.
export function isTypingInText( target ) {
	if ( target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' ) {
		return true;
	}
	return target.tagName === 'INPUT' && ( target.type === 'text' || target.type === 'number' );
}
