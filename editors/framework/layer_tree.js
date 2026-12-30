// ---------------------------------------------------------------------------
// Layer tree edits shared by the editors: a list of layers where a layer of
// type 'group' holds its own `layers` list. Layers are addressed by path:
// [ i ] = layer i of the root list, [ i, j ] = layer j inside group i, and so on.
// These functions only change the lists; the editor redraws and records undo.
//
// Usage:
//	const layer = layerAt( root, [ 2, 0 ] );
//	const path = insertLayer( root, selected_path, new_layer );
//	const path = groupLayers( root, paths, ( layers ) => createGroup( layers ) );
// ---------------------------------------------------------------------------

// The list a path's layer sits in (the root list, or a group's list).
export function parentList( root, path ) {
	let list = root;
	for ( let i = 0; i < path.length - 1; i++ ) {
		list = list[ path[ i ] ].layers;
	}
	return list;
}

export function layerAt( root, path ) {
	if ( !path || path.length === 0 ) {
		return null;
	}
	const list = parentList( root, path );
	return list[ path[ path.length - 1 ] ] || null;
}

// Path of a layer object, or null.
export function pathOf( root, target ) {
	function search( list, prefix ) {
		for ( let i = 0; i < list.length; i++ ) {
			if ( list[ i ] === target ) {
				return prefix.concat( i );
			}
			if ( list[ i ].type === 'group' ) {
				const found = search( list[ i ].layers, prefix.concat( i ) );
				if ( found ) {
					return found;
				}
			}
		}
		return null;
	}
	return search( root, [] );
}

// Path of the top layer of the root list, or null when it is empty.
export function topPath( root ) {
	return root.length > 0 ? [ root.length - 1 ] : null;
}

// Adds a layer above the selected one (or at the top of the selected group, or at the top
// of the root list when nothing is selected). Returns the new layer's path.
export function insertLayer( root, selected_path, layer ) {
	const selected = layerAt( root, selected_path );
	if ( selected && selected.type === 'group' ) {
		selected.layers.push( layer );
		selected.collapsed = false;
	} else if ( selected ) {
		const list = parentList( root, selected_path );
		list.splice( selected_path[ selected_path.length - 1 ] + 1, 0, layer );
	} else {
		root.push( layer );
	}
	return pathOf( root, layer );
}

// Removes the layers at the given paths. Returns the path to select afterwards
// (a neighbour in the same list, else the parent group, else the top layer).
export function deleteLayers( root, paths ) {
	const doomed = paths.map( ( path ) => layerAt( root, path ) ).filter( ( layer ) => layer );
	if ( doomed.length === 0 ) {
		return null;
	}
	const first_path = paths[ 0 ];
	for ( const layer of doomed ) {
		const path = pathOf( root, layer );
		if ( path ) {
			parentList( root, path ).splice( path[ path.length - 1 ], 1 );
		}
	}
	const parent_path = first_path.slice( 0, -1 );
	const parent = layerAt( root, parent_path );
	const list = parent ? parent.layers : root;
	if ( list.length > 0 ) {
		return parent_path.concat( Math.min( first_path[ first_path.length - 1 ], list.length - 1 ) );
	}
	return first_path.length > 1 ? parent_path : topPath( root );
}

// Wraps the layers at the given paths (all in the same list) in a new group made by
// make_group( layers ), placed where the topmost one was. Returns the group's path,
// or null (with nothing changed) when the layers are in different lists.
export function groupLayers( root, paths, make_group ) {
	const valid = paths.filter( ( path ) => layerAt( root, path ) );
	if ( valid.length === 0 ) {
		return null;
	}
	const parent_key = valid[ 0 ].slice( 0, -1 ).join( '/' );
	if ( valid.some( ( path ) => path.slice( 0, -1 ).join( '/' ) !== parent_key ) ) {
		return null;
	}
	const list = parentList( root, valid[ 0 ] );
	const indices = valid.map( ( path ) => path[ path.length - 1 ] ).sort( ( a, b ) => a - b );
	const layers = indices.map( ( index ) => list[ index ] );
	// remove them from the top down so indices stay valid
	for ( let i = indices.length - 1; i >= 0; i-- ) {
		list.splice( indices[ i ], 1 );
	}
	const group = make_group( layers );
	list.splice( indices[ indices.length - 1 ] - ( indices.length - 1 ), 0, group );
	return pathOf( root, group );
}

// Replaces the group at path with its layers, in order. Returns the path to select,
// or undefined when the path is not a group.
export function ungroupLayer( root, path ) {
	const group = layerAt( root, path );
	if ( !group || group.type !== 'group' ) {
		return undefined;
	}
	const list = parentList( root, path );
	list.splice( path[ path.length - 1 ], 1, ...group.layers );
	return group.layers.length > 0 ? pathOf( root, group.layers[ group.layers.length - 1 ] ) : null;
}

// Moves a layer to position to_index of the list at to_parent_path (a group's path, or []
// for the root). Returns the layer's new path, or null when the move is not allowed.
export function moveLayer( root, from_path, to_parent_path, to_index ) {
	const moving = layerAt( root, from_path );
	const target_list = to_parent_path.length === 0 ? root : layerAt( root, to_parent_path ).layers;
	// a group cannot move inside itself
	if ( moving.type === 'group' && ( moving.layers === target_list || containsList( moving, target_list ) ) ) {
		return null;
	}
	// remember what sits at the target position, then remove the layer and re-insert it before that
	const anchor = target_list[ to_index ] || null;
	if ( anchor === moving ) {
		return null;
	}
	const from_list = parentList( root, from_path );
	from_list.splice( from_path[ from_path.length - 1 ], 1 );
	const index = anchor ? target_list.indexOf( anchor ) : target_list.length;
	target_list.splice( index, 0, moving );
	return pathOf( root, moving );
}

// True if list is the layer list of a group somewhere inside group (at any depth).
function containsList( group, list ) {
	for ( const layer of group.layers ) {
		if ( layer.type === 'group' && ( layer.layers === list || containsList( layer, list ) ) ) {
			return true;
		}
	}
	return false;
}

// The new selection after a click: 'single' selects just this layer, 'toggle' (Ctrl) adds or
// removes it, 'range' (Shift) selects every layer between the current one and this one in the
// same list. Returns { selected, multi }.
export function clickSelection( selected, multi, path, mode ) {
	const key = path.join( '/' );
	if ( mode === 'toggle' ) {
		const already = multi.some( ( p ) => p.join( '/' ) === key );
		const next = already ? multi.filter( ( p ) => p.join( '/' ) !== key ) : multi.concat( [ path ] );
		return { selected: already ? ( next[ next.length - 1 ] || null ) : path, multi: next };
	}
	const same_list = selected && selected.length === path.length && selected.slice( 0, -1 ).join( '/' ) === path.slice( 0, -1 ).join( '/' );
	if ( mode === 'range' && same_list ) {
		const parent = path.slice( 0, -1 );
		const from = Math.min( selected[ selected.length - 1 ], path[ path.length - 1 ] );
		const to = Math.max( selected[ selected.length - 1 ], path[ path.length - 1 ] );
		const next = [];
		for ( let i = from; i <= to; i++ ) {
			next.push( parent.concat( i ) );
		}
		return { selected: path, multi: next };
	}
	return { selected: path, multi: [ path ] };
}
