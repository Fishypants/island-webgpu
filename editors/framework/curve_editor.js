// ---------------------------------------------------------------------------
// A 2D curve editor on a canvas, for profiles and outlines in the editors (first used by the Fish
// Editor for body profiles and fin outlines).
//	drag a point: move it            double-click: add a point on the nearest segment
//	right-click a point: delete it   wheel: zoom      drag empty space: pan
// Each curve is a list of [ x, y ] points, edited in place. Two kinds:
//	'profile' - a value along 0..1: points stay in order of x, the first stays at x = 0 and the
//	            last at x = 1 (they move up and down only); drawn smooth through the points
//	'outline' - free points, drawn straight between them, with its first and last points joined
//	            back to the origin (a fin's root), shown as a dot
// `fill` draws the area under a profile mirrored round y = 0 (a body's width seen from above), or
// between two profiles (`fill_between`: a body seen from the side).
//
// Usage:
//	const editor = createCurveEditor( canvas, { on_change, on_commit } );
//	setCurves( editor, { curves: [ { points, type: 'profile', colour: '#ffb36b' } ], fill_between: [ 0, 1 ], smooth } );
//	// on_change(): points moved (while dragging); on_commit(): an edit finished (for undo)
// ---------------------------------------------------------------------------

const PICK_PIXELS = 9;     // how close the mouse must be to a point to grab it
const MIN_POINTS = 2;

export function createCurveEditor( canvas, { on_change, on_commit } ) {
	const editor = {
		canvas: canvas,
		on_change: on_change,
		on_commit: on_commit,
		curves: [],
		fill_between: null,   // [ a, b ]: fill between two profile curves
		fill_mirror: null,    // index: fill a profile mirrored round y = 0
		smooth: null,         // ( points, x ) -> y for drawing profiles smooth
		view: { x: 0.5, y: 0, scale: 400 },   // the middle of the canvas, and pixels per unit
		drag: null,           // { curve, point } or { pan: true, ... }
		hover: null,
	};
	canvas.addEventListener( 'pointerdown', ( event ) => pointerDown( editor, event ) );
	canvas.addEventListener( 'pointermove', ( event ) => pointerMove( editor, event ) );
	canvas.addEventListener( 'pointerup', ( event ) => pointerUp( editor, event ) );
	canvas.addEventListener( 'dblclick', ( event ) => addPoint( editor, event ) );
	canvas.addEventListener( 'contextmenu', ( event ) => {
		event.preventDefault();
		removePoint( editor, event );
	} );
	canvas.addEventListener( 'wheel', ( event ) => {
		event.preventDefault();
		editor.view.scale = Math.max( 40, Math.min( 8000, editor.view.scale * Math.exp( -event.deltaY * 0.001 ) ) );
		drawCurves( editor );
	}, { passive: false } );
	new ResizeObserver( () => drawCurves( editor ) ).observe( canvas );
	return editor;
}

// Shows new curves, framing them in the view.
export function setCurves( editor, { curves, fill_between, fill_mirror, smooth } ) {
	editor.curves = curves;
	editor.fill_between = fill_between || null;
	editor.fill_mirror = fill_mirror ?? null;
	editor.smooth = smooth || null;
	editor.drag = null;
	frameCurves( editor );
	drawCurves( editor );
}

// Fits the view round all the points (and the origin).
export function frameCurves( editor ) {
	let low = [ 0, 0 ];
	let high = [ 0, 0 ];
	for ( const curve of editor.curves ) {
		for ( const point of curve.points ) {
			low = [ Math.min( low[ 0 ], point[ 0 ] ), Math.min( low[ 1 ], point[ 1 ], -point[ 1 ] * ( editor.fill_mirror !== null ? 1 : 0 ) ) ];
			high = [ Math.max( high[ 0 ], point[ 0 ] ), Math.max( high[ 1 ], point[ 1 ] ) ];
		}
	}
	const width = Math.max( high[ 0 ] - low[ 0 ], 0.05 );
	const height = Math.max( high[ 1 ] - low[ 1 ], 0.05 );
	const rect = editor.canvas.getBoundingClientRect();
	editor.view.x = ( low[ 0 ] + high[ 0 ] ) * 0.5;
	editor.view.y = ( low[ 1 ] + high[ 1 ] ) * 0.5;
	editor.view.scale = Math.min( rect.width / ( width * 1.3 ), rect.height / ( height * 1.5 ) );
}

// Draws the grid, the fills, the curves and their points.
export function drawCurves( editor ) {
	const canvas = editor.canvas;
	const rect = canvas.getBoundingClientRect();
	const ratio = window.devicePixelRatio || 1;
	if ( canvas.width !== Math.round( rect.width * ratio ) || canvas.height !== Math.round( rect.height * ratio ) ) {
		canvas.width = Math.round( rect.width * ratio );
		canvas.height = Math.round( rect.height * ratio );
	}
	const context = canvas.getContext( '2d' );
	context.setTransform( ratio, 0, 0, ratio, 0, 0 );
	context.fillStyle = '#0d121b';
	context.fillRect( 0, 0, rect.width, rect.height );
	const screen = ( p ) => toScreen( editor, p );

	// grid every 0.1 (every 0.05 when zoomed in), the axes brighter
	const step = editor.view.scale > 1500 ? 0.01 : editor.view.scale > 300 ? 0.05 : 0.1;
	const top_left = toWorld( editor, [ 0, 0 ] );
	const bottom_right = toWorld( editor, [ rect.width, rect.height ] );
	context.lineWidth = 1;
	for ( let x = Math.floor( top_left[ 0 ] / step ) * step; x <= bottom_right[ 0 ]; x += step ) {
		context.strokeStyle = Math.abs( x ) < step * 0.5 ? 'rgba( 255, 255, 255, 0.3 )' : 'rgba( 255, 255, 255, 0.06 )';
		line( context, screen( [ x, top_left[ 1 ] ] ), screen( [ x, bottom_right[ 1 ] ] ) );
	}
	for ( let y = Math.floor( bottom_right[ 1 ] / step ) * step; y <= top_left[ 1 ]; y += step ) {
		context.strokeStyle = Math.abs( y ) < step * 0.5 ? 'rgba( 255, 255, 255, 0.3 )' : 'rgba( 255, 255, 255, 0.06 )';
		line( context, screen( [ top_left[ 0 ], y ] ), screen( [ bottom_right[ 0 ], y ] ) );
	}

	// fills: between two profiles, or one profile mirrored
	context.fillStyle = 'rgba( 255, 255, 255, 0.08 )';
	if ( editor.fill_between ) {
		const upper = sampleProfile( editor, editor.curves[ editor.fill_between[ 0 ] ].points );
		const lower = sampleProfile( editor, editor.curves[ editor.fill_between[ 1 ] ].points );
		fillShape( context, upper.concat( lower.reverse() ).map( screen ) );
	}
	if ( editor.fill_mirror !== null ) {
		const half = sampleProfile( editor, editor.curves[ editor.fill_mirror ].points ).map( ( p ) => [ p[ 0 ], p[ 1 ] * 0.5 ] );
		const other = half.map( ( p ) => [ p[ 0 ], -p[ 1 ] ] ).reverse();
		fillShape( context, half.concat( other ).map( screen ) );
	}

	// the curves and their points
	editor.curves.forEach( ( curve, c ) => {
		context.strokeStyle = curve.colour || '#ffb36b';
		context.lineWidth = 2;
		context.beginPath();
		let path = curve.type === 'profile' ? sampleProfile( editor, curve.points ) : curve.points;
		if ( curve.type === 'outline' ) {
			path = [ [ 0, 0 ] ].concat( path ).concat( [ [ 0, 0 ] ] );
			context.fillStyle = 'rgba( 255, 179, 107, 0.12 )';
			fillShape( context, path.map( screen ) );
		}
		path.forEach( ( p, i ) => {
			const s = screen( p );
			if ( i === 0 ) {
				context.moveTo( s[ 0 ], s[ 1 ] );
			} else {
				context.lineTo( s[ 0 ], s[ 1 ] );
			}
		} );
		context.stroke();
		curve.points.forEach( ( p, i ) => {
			const s = screen( p );
			const hot = editor.hover && editor.hover.curve === c && editor.hover.point === i;
			context.fillStyle = hot ? '#ffffff' : ( curve.colour || '#ffb36b' );
			context.beginPath();
			context.arc( s[ 0 ], s[ 1 ], hot ? 6 : 4.5, 0, Math.PI * 2 );
			context.fill();
		} );
		if ( curve.type === 'outline' ) {
			const s = screen( [ 0, 0 ] );
			context.strokeStyle = '#ffffff';
			context.lineWidth = 1.5;
			context.beginPath();
			context.arc( s[ 0 ], s[ 1 ], 5, 0, Math.PI * 2 );
			context.stroke();
		}
	} );
}

// ---- helpers ----

function toScreen( editor, p ) {
	const rect = editor.canvas.getBoundingClientRect();
	return [
		rect.width * 0.5 + ( p[ 0 ] - editor.view.x ) * editor.view.scale,
		rect.height * 0.5 - ( p[ 1 ] - editor.view.y ) * editor.view.scale,
	];
}

function toWorld( editor, s ) {
	const rect = editor.canvas.getBoundingClientRect();
	return [
		editor.view.x + ( s[ 0 ] - rect.width * 0.5 ) / editor.view.scale,
		editor.view.y - ( s[ 1 ] - rect.height * 0.5 ) / editor.view.scale,
	];
}

function mouseOf( editor, event ) {
	const rect = editor.canvas.getBoundingClientRect();
	return [ event.clientX - rect.left, event.clientY - rect.top ];
}

// A profile as many points along it (smooth when the editor has a smooth function).
function sampleProfile( editor, points ) {
	if ( !editor.smooth ) {
		return points.slice();
	}
	const out = [];
	for ( let i = 0; i <= 100; i++ ) {
		const x = i / 100;
		out.push( [ x, editor.smooth( points, x ) ] );
	}
	return out;
}

function line( context, a, b ) {
	context.beginPath();
	context.moveTo( a[ 0 ], a[ 1 ] );
	context.lineTo( b[ 0 ], b[ 1 ] );
	context.stroke();
}

function fillShape( context, path ) {
	context.beginPath();
	path.forEach( ( s, i ) => ( i === 0 ? context.moveTo( s[ 0 ], s[ 1 ] ) : context.lineTo( s[ 0 ], s[ 1 ] ) ) );
	context.closePath();
	context.fill();
}

// The point under the mouse, as { curve, point }, or null.
function pickPoint( editor, mouse ) {
	let best = null;
	let best_distance = PICK_PIXELS;
	editor.curves.forEach( ( curve, c ) => {
		curve.points.forEach( ( p, i ) => {
			const s = toScreen( editor, p );
			const distance = Math.hypot( s[ 0 ] - mouse[ 0 ], s[ 1 ] - mouse[ 1 ] );
			if ( distance < best_distance ) {
				best_distance = distance;
				best = { curve: c, point: i };
			}
		} );
	} );
	return best;
}

function pointerDown( editor, event ) {
	if ( event.button !== 0 ) {
		return;
	}
	const mouse = mouseOf( editor, event );
	const picked = pickPoint( editor, mouse );
	editor.canvas.setPointerCapture( event.pointerId );
	editor.drag = picked ? picked : { pan: true, mouse: mouse, view: { x: editor.view.x, y: editor.view.y } };
}

function pointerMove( editor, event ) {
	const mouse = mouseOf( editor, event );
	const drag = editor.drag;
	if ( !drag ) {
		const hover = pickPoint( editor, mouse );
		if ( JSON.stringify( hover ) !== JSON.stringify( editor.hover ) ) {
			editor.hover = hover;
			drawCurves( editor );
		}
		return;
	}
	if ( drag.pan ) {
		editor.view.x = drag.view.x - ( mouse[ 0 ] - drag.mouse[ 0 ] ) / editor.view.scale;
		editor.view.y = drag.view.y + ( mouse[ 1 ] - drag.mouse[ 1 ] ) / editor.view.scale;
		drawCurves( editor );
		return;
	}
	// moving a point: a profile's points keep their order, its ends stay at x = 0 and 1
	const curve = editor.curves[ drag.curve ];
	const points = curve.points;
	const world = toWorld( editor, mouse );
	const i = drag.point;
	let x = round3( world[ 0 ] );
	const y = round3( world[ 1 ] );
	if ( curve.type === 'profile' ) {
		if ( i === 0 ) {
			x = 0;
		} else if ( i === points.length - 1 ) {
			x = 1;
		} else {
			x = Math.min( Math.max( x, points[ i - 1 ][ 0 ] + 0.005 ), points[ i + 1 ][ 0 ] - 0.005 );
		}
	}
	points[ i ][ 0 ] = x;
	points[ i ][ 1 ] = y;
	drawCurves( editor );
	editor.on_change();
}

function pointerUp( editor, event ) {
	const drag = editor.drag;
	editor.drag = null;
	editor.canvas.releasePointerCapture( event.pointerId );
	if ( drag && !drag.pan ) {
		editor.on_commit();
	}
}

// Double-click: a new point on the nearest segment of the nearest curve.
function addPoint( editor, event ) {
	const mouse = mouseOf( editor, event );
	const world = toWorld( editor, mouse );
	let best = null;
	editor.curves.forEach( ( curve, c ) => {
		const points = curve.type === 'outline' ? [ [ 0, 0 ] ].concat( curve.points ).concat( [ [ 0, 0 ] ] ) : curve.points;
		for ( let k = 0; k + 1 < points.length; k++ ) {
			const distance = segmentDistance( world, points[ k ], points[ k + 1 ] );
			if ( !best || distance < best.distance ) {
				// in the outline's own list, the segment from point k - 1 to k (the origin is not a point)
				best = { curve: c, insert: curve.type === 'outline' ? k : k + 1, distance: distance };
			}
		}
	} );
	if ( !best ) {
		return;
	}
	const curve = editor.curves[ best.curve ];
	if ( curve.type === 'profile' ) {
		// in order of x, between its neighbours
		const x = round3( world[ 0 ] );
		let at = curve.points.findIndex( ( p ) => p[ 0 ] > x );
		if ( at <= 0 ) {
			return;
		}
		curve.points.splice( at, 0, [ x, round3( world[ 1 ] ) ] );
	} else {
		curve.points.splice( best.insert, 0, [ round3( world[ 0 ] ), round3( world[ 1 ] ) ] );
	}
	drawCurves( editor );
	editor.on_change();
	editor.on_commit();
}

// Right-click: deletes the point (never a profile's ends, never below MIN_POINTS).
function removePoint( editor, event ) {
	const picked = pickPoint( editor, mouseOf( editor, event ) );
	if ( !picked ) {
		return;
	}
	const curve = editor.curves[ picked.curve ];
	const is_end = curve.type === 'profile' && ( picked.point === 0 || picked.point === curve.points.length - 1 );
	if ( is_end || curve.points.length <= MIN_POINTS ) {
		return;
	}
	curve.points.splice( picked.point, 1 );
	editor.hover = null;
	drawCurves( editor );
	editor.on_change();
	editor.on_commit();
}

function segmentDistance( p, a, b ) {
	const ab = [ b[ 0 ] - a[ 0 ], b[ 1 ] - a[ 1 ] ];
	const length2 = ab[ 0 ] * ab[ 0 ] + ab[ 1 ] * ab[ 1 ];
	const t = length2 > 0 ? Math.max( 0, Math.min( 1, ( ( p[ 0 ] - a[ 0 ] ) * ab[ 0 ] + ( p[ 1 ] - a[ 1 ] ) * ab[ 1 ] ) / length2 ) ) : 0;
	return Math.hypot( p[ 0 ] - a[ 0 ] - ab[ 0 ] * t, p[ 1 ] - a[ 1 ] - ab[ 1 ] * t );
}

function round3( v ) {
	return Math.round( v * 1000 ) / 1000;
}
