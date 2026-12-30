// ---------------------------------------------------------------------------
// Settings panel, styled like Cloudscape's: sections of sliders, checkboxes,
// dropdowns, colour pickers and buttons. Slider values can also be typed (typed values may go beyond
// the slider range). Click the title bar to collapse; press H to hide.
// Every control calls on_change( value ) when it changes, and returns an
// object with set( value ) for updating it from code.
//
// Layout (the island uses these; the editors still use addSection):
//	addTabs: a row of tabs across the top, one page each (the open tab is remembered)
//	addFrame: a collapsible frame with a header bar, like Maya's frameLayout; frames nest, and
//	          each remembers whether it was open (localStorage, keyed by the panel and its path)
//	addItemList: a list of items (rows with an enable box, double-click to rename) with add /
//	          duplicate / remove / up / down buttons; the caller redraws after a change
// Drag the panel's right edge to make it wider (also remembered).
//
// Usage:
//	const panel = createPanel( 'Island' );
//	const tabs = addTabs( panel, [ 'Scene', 'Terrain' ] );
//	const frame = addFrame( tabs.Scene, 'Time of day' );
//	addSlider( frame, { ... } );
//	const section = addSection( panel, 'Time of day' );
//	addSlider( section, { label: 'Haze', min: 0, max: 5, step: 0.01, value: 0.8, on_change: ( v ) => {} } );
//	addButton( section, { label: 'Regenerate', on_click: () => {} } );
//	setPanelStats( panel, '60 fps' );
// ---------------------------------------------------------------------------

export function createPanel( title ) {
	const root = document.createElement( 'div' );
	root.id = 'panel';
	root.innerHTML = `<header><span class="panel-title">${ title }</span><span class="panel-stats"></span></header><div class="panel-body"></div>`;
	document.body.appendChild( root );
	root.querySelector( 'header' ).addEventListener( 'click', () => {
		root.classList.toggle( 'collapsed' );
	} );
	window.addEventListener( 'keydown', ( event ) => {
		const tag = event.target.tagName;
		if ( event.code === 'KeyH' && tag !== 'INPUT' && tag !== 'SELECT' ) {
			const is_hidden = root.classList.toggle( 'hidden' );
			document.body.classList.toggle( 'ui-hidden', is_hidden );   // the hint and other overlays go too (ui.css)
		}
	} );
	// drag the right edge to resize (width remembered)
	const handle = document.createElement( 'div' );
	handle.className = 'panel-resize';
	root.appendChild( handle );
	const width_key = 'panel-width:' + title;
	const saved_width = Number( readSetting( width_key ) );
	if ( saved_width > 0 ) {
		root.style.width = saved_width + 'px';
	}
	handle.addEventListener( 'pointerdown', ( event ) => {
		event.preventDefault();
		event.stopPropagation();
		const start_x = event.clientX;
		const start_width = root.getBoundingClientRect().width;
		const move = ( e ) => {
			const width = Math.min( Math.max( start_width + e.clientX - start_x, 280 ), window.innerWidth - 40 );
			root.style.width = width + 'px';
		};
		const up = () => {
			window.removeEventListener( 'pointermove', move );
			window.removeEventListener( 'pointerup', up );
			writeSetting( width_key, Math.round( root.getBoundingClientRect().width ) );
		};
		window.addEventListener( 'pointermove', move );
		window.addEventListener( 'pointerup', up );
	} );
	return {
		root: root,
		body: root.querySelector( '.panel-body' ),
		stats: root.querySelector( '.panel-stats' ),
		title: title,
	};
}

// Tabs across the top of the panel. Returns { name: page element } (add frames to the pages).
export function addTabs( panel, names ) {
	const bar = document.createElement( 'div' );
	bar.className = 'panel-tabs';
	panel.body.appendChild( bar );
	const pages = {};
	const buttons = {};
	const key = 'panel-tab:' + panel.title;
	const show = ( name ) => {
		for ( const other of names ) {
			pages[ other ].style.display = other === name ? '' : 'none';
			buttons[ other ].classList.toggle( 'active', other === name );
		}
		writeSetting( key, name );
	};
	for ( const name of names ) {
		const button = document.createElement( 'button' );
		button.textContent = name;
		button.addEventListener( 'click', () => show( name ) );
		bar.appendChild( button );
		buttons[ name ] = button;
		const page = document.createElement( 'div' );
		page.className = 'panel-page';
		page.frame_path = panel.title + '/' + name;
		panel.body.appendChild( page );
		pages[ name ] = page;
	}
	const saved = readSetting( key );
	show( names.includes( saved ) ? saved : names[ 0 ] );
	return pages;
}

// A collapsible frame. parent: a panel, a tab page or another frame's body. open: the state
// the first time (after that the frame remembers). Returns the frame's body: add controls to it.
// body.set_title( text ) changes the header text.
export function addFrame( parent, title, { open = true } = {} ) {
	const container = parent.body || parent;
	const path = ( container.frame_path || parent.title || '' ) + '/' + title;
	const frame = document.createElement( 'div' );
	frame.className = 'panel-frame';
	frame.innerHTML = '<div class="frame-header"><span class="frame-arrow"></span><span class="frame-title"></span></div><div class="frame-body"></div>';
	const title_element = frame.querySelector( '.frame-title' );
	title_element.textContent = title;
	const body = frame.querySelector( '.frame-body' );
	body.frame_path = path;
	body.set_title = ( text ) => {
		title_element.textContent = text;
	};
	const key = 'panel-frame:' + path;
	const saved = readSetting( key );
	const closed = saved === null ? !open : saved === 'closed';
	frame.classList.toggle( 'closed', closed );
	frame.querySelector( '.frame-header' ).addEventListener( 'click', () => {
		frame.classList.toggle( 'closed' );
		writeSetting( key, frame.classList.contains( 'closed' ) ? 'closed' : 'open' );
	} );
	container.appendChild( frame );
	return body;
}

// A list of items with a toolbar. Rows: an enable box (when is_enabled is given) and the name;
// click to select, double-click the selected name (or Rename) to rename. Every handler is optional (its button is
// left out without it); the caller changes its data and redraws.
//	items, selected (index), name( item ), is_enabled( item ),
//	on_select( index ), on_toggle( index, enabled ), on_rename( index, name ),
//	on_add(), on_duplicate( index ), on_remove( index ), on_move( index, direction )
// How far each parent's item list was scrolled: callers redraw the whole list after every click,
// and the new list picks up where the old one was.
const list_scroll = new WeakMap();

export function addItemList( parent, { items, selected, name, is_enabled, on_select, on_toggle, on_rename, on_add, on_duplicate, on_remove, on_move } ) {
	const list = document.createElement( 'div' );
	list.className = 'item-list';
	list.addEventListener( 'scroll', () => list_scroll.set( parent, list.scrollTop ) );
	items.forEach( ( item, index ) => {
		const row = document.createElement( 'div' );
		row.className = 'item-row' + ( index === selected ? ' selected' : '' );
		if ( is_enabled && on_toggle ) {
			const box = document.createElement( 'input' );
			box.type = 'checkbox';
			box.checked = is_enabled( item );
			box.addEventListener( 'click', ( event ) => event.stopPropagation() );
			box.addEventListener( 'change', () => on_toggle( index, box.checked ) );
			row.appendChild( box );
		}
		const label = document.createElement( 'span' );
		label.className = 'item-name';
		label.textContent = name( item );
		row.appendChild( label );
		// (only a different row: the caller redraws the list on select, which would swallow the second
		// click of a double-click on the selected row)
		row.addEventListener( 'click', () => on_select && index !== selected && on_select( index ) );
		// rename in place: double-click, Enter to keep, Escape to cancel
		label.addEventListener( 'dblclick', ( event ) => {
			if ( !on_rename ) {
				return;
			}
			event.stopPropagation();
			const input = document.createElement( 'input' );
			input.type = 'text';
			input.className = 'item-rename';
			input.value = name( item );
			label.replaceWith( input );
			input.focus();
			input.select();
			let done = false;
			const finish = ( keep ) => {
				if ( done ) {
					return;
				}
				done = true;
				const text = input.value.trim();
				if ( keep && text && text !== name( item ) ) {
					on_rename( index, text );
				} else {
					input.replaceWith( label );
				}
			};
			input.addEventListener( 'keydown', ( e ) => {
				e.stopPropagation();
				if ( e.key === 'Enter' ) {
					finish( true );
				} else if ( e.key === 'Escape' ) {
					finish( false );
				}
			} );
			input.addEventListener( 'blur', () => finish( true ) );
		} );
		list.appendChild( row );
	} );
	if ( items.length === 0 ) {
		const empty = document.createElement( 'div' );
		empty.className = 'item-empty';
		empty.textContent = 'None yet';
		list.appendChild( empty );
	}
	parent.appendChild( list );
	// scrolled as before, then just enough more to show the selected row (a new one at the end)
	list.scrollTop = list_scroll.get( parent ) || 0;
	const selected_row = list.children[ selected ];
	if ( selected_row && items.length > 0 ) {
		const row_top = selected_row.getBoundingClientRect().top - list.getBoundingClientRect().top + list.scrollTop;
		const row_bottom = row_top + selected_row.offsetHeight;
		if ( row_top < list.scrollTop ) {
			list.scrollTop = row_top;
		} else if ( row_bottom > list.scrollTop + list.clientHeight ) {
			list.scrollTop = row_bottom - list.clientHeight;
		}
	}
	list_scroll.set( parent, list.scrollTop );
	// toolbar
	const bar = document.createElement( 'div' );
	bar.className = 'button-row';
	const has = selected >= 0 && selected < items.length;
	const buttons = [];   // [ label, enabled, click ]
	if ( on_add ) {
		buttons.push( [ 'Add', true, () => on_add() ] );
	}
	if ( on_duplicate ) {
		buttons.push( [ 'Duplicate', has, () => on_duplicate( selected ) ] );
	}
	if ( on_rename ) {
		buttons.push( [ 'Rename', has, () => {
			const text = prompt( 'New name', name( items[ selected ] ) );
			if ( text && text.trim() && text.trim() !== name( items[ selected ] ) ) {
				on_rename( selected, text.trim() );
			}
		} ] );
	}
	if ( on_remove ) {
		buttons.push( [ 'Remove', has, () => on_remove( selected ) ] );
	}
	if ( on_move ) {
		buttons.push( [ 'Up', has && selected > 0, () => on_move( selected, -1 ) ] );
		buttons.push( [ 'Down', has && selected < items.length - 1, () => on_move( selected, 1 ) ] );
	}
	for ( const [ label, enabled, click ] of buttons ) {
		const button = document.createElement( 'button' );
		button.textContent = label;
		button.disabled = !enabled;
		button.addEventListener( 'click', click );
		bar.appendChild( button );
	}
	parent.appendChild( bar );
}

// Remembered panel layout (open frames, tab, width). localStorage can be missing or full in some
// browsers, so failures just mean nothing is remembered.
export function readSetting( key ) {
	try {
		return window.localStorage.getItem( key );
	} catch ( error ) {
		return null;
	}
}

export function writeSetting( key, value ) {
	try {
		window.localStorage.setItem( key, String( value ) );
	} catch ( error ) {
		// not remembered, which is fine
	}
}

export function addSection( panel, name ) {
	const heading = document.createElement( 'h4' );
	heading.textContent = name;
	panel.body.appendChild( heading );
	const section = document.createElement( 'div' );
	panel.body.appendChild( section );
	return section;
}

// format turns a value into display text (default: up to 2 decimals).
export function addSlider( section, { label, min, max, step, value, format, on_change } ) {
	const display = format || ( ( v ) => String( Math.round( v * 100 ) / 100 ) );
	const row = document.createElement( 'div' );
	row.className = 'row';
	row.innerHTML = `<label></label><input type="range"><input class="value" type="text">`;
	row.querySelector( 'label' ).textContent = label;
	const slider = row.querySelector( 'input[type=range]' );
	const text = row.querySelector( 'input.value' );
	slider.min = min;
	slider.max = max;
	slider.step = step;
	section.appendChild( row );

	// shows a value in both the slider (clamped) and the text box
	function show( v ) {
		slider.value = v;
		text.value = display( v );
	}
	show( value );

	slider.addEventListener( 'input', () => {
		const v = Number( slider.value );
		text.value = display( v );
		on_change( v );
	} );
	// typed values: show the raw number while editing, apply on Enter or when focus leaves
	text.addEventListener( 'focus', () => {
		text.value = slider.value;
		text.select();
	} );
	text.addEventListener( 'keydown', ( event ) => {
		if ( event.key === 'Enter' ) {
			text.blur();
		}
	} );
	text.addEventListener( 'change', () => {
		const v = Number( text.value );
		if ( Number.isFinite( v ) ) {
			show( v );
			on_change( v );
		}
	} );
	text.addEventListener( 'blur', () => {
		text.value = display( Number( slider.value ) );
	} );
	return { set: ( v ) => show( v ) };
}

export function addCheckbox( section, { label, value, on_change } ) {
	const row = document.createElement( 'label' );
	row.className = 'check';
	row.innerHTML = `<input type="checkbox"><span></span>`;
	row.querySelector( 'span' ).textContent = label;
	const box = row.querySelector( 'input' );
	box.checked = value;
	box.addEventListener( 'change', () => on_change( box.checked ) );
	section.appendChild( row );
	return { set: ( v ) => { box.checked = v; } };
}

// options is a list of display names; on_change receives the chosen name.
// Returns { set( value ), setOptions( names ) }.
export function addSelect( section, { label, options, value, on_change } ) {
	const row = document.createElement( 'div' );
	row.className = 'row';
	row.innerHTML = `<label></label><select></select>`;
	row.querySelector( 'label' ).textContent = label;
	const select = row.querySelector( 'select' );
	for ( const name of options ) {
		const option = document.createElement( 'option' );
		option.value = name;
		option.textContent = name;
		select.appendChild( option );
	}
	select.value = value;
	select.addEventListener( 'change', () => on_change( select.value ) );
	section.appendChild( row );
	return {
		set: ( v ) => { select.value = v; },
		// replaces the choices, keeping the current value when it is still one of them
		setOptions: ( names ) => {
			const current = select.value;
			select.innerHTML = '';
			for ( const name of names ) {
				const option = document.createElement( 'option' );
				option.value = name;
				option.textContent = name;
				select.appendChild( option );
			}
			select.value = names.includes( current ) ? current : names[ 0 ];
		},
	};
}

// A colour picker ( '#rrggbb' ). on_change receives the hex string.
export function addColour( section, { label, value, on_change } ) {
	const row = document.createElement( 'div' );
	row.className = 'row';
	row.innerHTML = `<label></label><input type="color" class="colour">`;
	row.querySelector( 'label' ).textContent = label;
	const picker = row.querySelector( 'input' );
	picker.value = value;
	picker.addEventListener( 'input', () => on_change( picker.value ) );
	section.appendChild( row );
	return { set: ( v ) => { picker.value = v; } };
}

// A full-width button; on_click is called when pressed. Returns { setEnabled( bool ) }.
export function addButton( section, { label, on_click } ) {
	const button = document.createElement( 'button' );
	button.className = 'panel-button';
	button.textContent = label;
	button.addEventListener( 'click', () => on_click() );
	section.appendChild( button );
	return {
		element: button,
		setEnabled: ( enabled ) => { button.disabled = !enabled; },
	};
}

export function setPanelStats( panel, text ) {
	panel.stats.textContent = text;
}
