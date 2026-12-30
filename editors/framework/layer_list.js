// ---------------------------------------------------------------------------
// Layer list widget shared by the editors. Shows a stack's layers as a tree with
// the top layer first (the last one applied), like Photoshop or Substance Painter.
// Groups show their layers indented underneath, and can be collapsed.
//	click: select          Ctrl+click: add / remove from the selection
//	Shift+click: select a range (within one list)          checkbox: show / hide
//	double-click name: rename
//	arrow on a group: collapse / expand
//	drag a row: drop on the top or bottom edge of another row to place it above / below,
//	            or on the middle of a group to put it inside (at the top)
// The list is redrawn from the data every time something changes, so the layer
// arrays stay the single source of truth.
//
// A layer is addressed by its path: the list of indices from the stack down,
// e.g. [ 2 ] = third layer of the stack, [ 2, 0 ] = first layer inside that group.
//
// Usage:
//	renderLayerList( container, layers, selected_paths, {
//		on_select: ( path, mode ) => {},          // mode: 'single', 'toggle' (Ctrl) or 'range' (Shift)
//		on_toggle: ( path, enabled ) => {},
//		on_rename: ( path, name ) => {}, on_collapse: ( path, collapsed ) => {},
//		on_move: ( from_path, to_parent_path, to_index ) => {},   // to_index = array position to insert at
//		describe: ( layer ) => 'short text shown under the name',
//	} );
// ---------------------------------------------------------------------------

export function renderLayerList( container, layers, selected_paths, handlers ) {
	container.innerHTML = '';
	container.classList.add( 'layer-list' );
	if ( layers.length === 0 ) {
		const empty = document.createElement( 'div' );
		empty.className = 'layer-empty';
		empty.textContent = 'No layers. Add one below.';
		container.appendChild( empty );
		return;
	}
	const selected_keys = new Set( ( selected_paths || [] ).map( ( path ) => path.join( '/' ) ) );
	addRows( container, layers, [], 0, selected_keys, handlers );
}

// Adds the rows for one list of layers (top first), then each open group's rows below it.
function addRows( container, layers, parent_path, depth, selected_keys, handlers ) {
	for ( let index = layers.length - 1; index >= 0; index-- ) {
		const layer = layers[ index ];
		const path = parent_path.concat( index );
		const is_group = layer.type === 'group';
		const row = document.createElement( 'div' );
		row.className = 'layer-row' + ( selected_keys.has( path.join( '/' ) ) ? ' selected' : '' ) + ( layer.enabled ? '' : ' disabled' ) + ( is_group ? ' group' : '' );
		row.style.paddingLeft = ( 8 + depth * 16 ) + 'px';
		row.draggable = true;
		row.innerHTML = `<span class="layer-arrow"></span><input type="checkbox" class="layer-visible" title="Show / hide"><div class="layer-text"><div class="layer-name"></div><div class="layer-info"></div></div>`;
		const arrow = row.querySelector( '.layer-arrow' );
		const checkbox = row.querySelector( '.layer-visible' );
		const name = row.querySelector( '.layer-name' );
		checkbox.checked = layer.enabled;
		name.textContent = layer.name;
		row.querySelector( '.layer-info' ).textContent = handlers.describe ? handlers.describe( layer ) : '';

		// groups: collapse / expand arrow
		if ( is_group ) {
			arrow.textContent = layer.collapsed ? '\u25b8' : '\u25be';
			arrow.title = layer.collapsed ? 'Expand' : 'Collapse';
			arrow.addEventListener( 'click', ( event ) => {
				event.stopPropagation();
				handlers.on_collapse( path, !layer.collapsed );
			} );
		}

		row.addEventListener( 'click', ( event ) => {
			let mode = 'single';
			if ( event.shiftKey ) {
				mode = 'range';
			} else if ( event.ctrlKey || event.metaKey ) {
				mode = 'toggle';
			}
			handlers.on_select( path, mode );
		} );
		checkbox.addEventListener( 'click', ( event ) => event.stopPropagation() );
		checkbox.addEventListener( 'change', () => handlers.on_toggle( path, checkbox.checked ) );

		// rename in place
		name.addEventListener( 'dblclick', ( event ) => {
			event.stopPropagation();
			const input = document.createElement( 'input' );
			input.type = 'text';
			input.className = 'layer-rename';
			input.value = layer.name;
			name.replaceWith( input );
			input.focus();
			input.select();
			const finish = () => handlers.on_rename( path, input.value.trim() || layer.name );
			input.addEventListener( 'blur', finish, { once: true } );
			input.addEventListener( 'keydown', ( key_event ) => {
				if ( key_event.key === 'Enter' ) {
					input.blur();
				} else if ( key_event.key === 'Escape' ) {
					input.value = layer.name;
					input.blur();
				}
			} );
		} );

		// drag and drop
		row.addEventListener( 'dragstart', ( event ) => {
			event.stopPropagation();
			event.dataTransfer.setData( 'text/plain', JSON.stringify( path ) );
			event.dataTransfer.effectAllowed = 'move';
		} );
		row.addEventListener( 'dragover', ( event ) => {
			event.preventDefault();
			const zone = dropZone( row, event, is_group );
			row.classList.toggle( 'drop-above', zone === 'above' );
			row.classList.toggle( 'drop-below', zone === 'below' );
			row.classList.toggle( 'drop-into', zone === 'into' );
		} );
		row.addEventListener( 'dragleave', () => {
			row.classList.remove( 'drop-above', 'drop-below', 'drop-into' );
		} );
		row.addEventListener( 'drop', ( event ) => {
			event.preventDefault();
			const zone = dropZone( row, event, is_group );
			row.classList.remove( 'drop-above', 'drop-below', 'drop-into' );
			const from_path = JSON.parse( event.dataTransfer.getData( 'text/plain' ) );
			if ( zone === 'into' ) {
				// inside the group, at the top
				handlers.on_move( from_path, path, layer.layers.length );
			} else {
				// "above" in the list means later in the array
				handlers.on_move( from_path, parent_path, zone === 'above' ? index + 1 : index );
			}
		} );
		container.appendChild( row );

		if ( is_group && !layer.collapsed ) {
			addRows( container, layer.layers, path, depth + 1, selected_keys, handlers );
		}
	}
}

// Where a drop lands on a row: top part = above, bottom part = below, middle of a group = into it.
function dropZone( row, event, is_group ) {
	const box = row.getBoundingClientRect();
	const t = ( event.clientY - box.top ) / box.height;
	if ( is_group && t > 0.3 && t < 0.7 ) {
		return 'into';
	}
	return t < 0.5 ? 'above' : 'below';
}
