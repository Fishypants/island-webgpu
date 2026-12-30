// ---------------------------------------------------------------------------
// Undo / redo for the editors, by snapshots: after every change the editor records
// a snapshot (a plain object, e.g. the asset as JSON text plus the selection).
// Changes that arrive in quick succession (dragging a slider) merge into one step,
// so one undo takes the whole drag back.
//
// Usage:
//	const history = createHistory();
//	resetHistory( history, snapshot );          // after New / Load
//	recordHistory( history, snapshot );         // after each change
//	const previous = undoHistory( history );    // null when there is nothing to undo
//	const next = redoHistory( history );        // null when there is nothing to redo
// Snapshots are compared by their `data` field (a string); recording the same data twice is ignored.
// ---------------------------------------------------------------------------

const MERGE_MS = 600;      // changes closer together than this become one undo step
const MAX_STEPS = 200;

export function createHistory() {
	return { steps: [], index: -1, last_time: 0 };
}

export function resetHistory( history, snapshot ) {
	history.steps = [ snapshot ];
	history.index = 0;
	history.last_time = 0;
}

export function recordHistory( history, snapshot ) {
	const current = history.steps[ history.index ];
	if ( current && current.data === snapshot.data ) {
		// nothing changed in the asset; keep the newer selection though
		history.steps[ history.index ] = snapshot;
		return;
	}
	// anything that was undone can no longer be redone
	history.steps.length = history.index + 1;
	const now = performance.now();
	if ( now - history.last_time < MERGE_MS && history.index > 0 ) {
		// part of the same gesture: replace the latest step
		history.steps[ history.index ] = snapshot;
	} else {
		history.steps.push( snapshot );
		if ( history.steps.length > MAX_STEPS ) {
			history.steps.shift();
		}
		history.index = history.steps.length - 1;
	}
	history.last_time = now;
}

export function undoHistory( history ) {
	if ( history.index <= 0 ) {
		return null;
	}
	history.index -= 1;
	history.last_time = 0;
	return history.steps[ history.index ];
}

export function redoHistory( history ) {
	if ( history.index >= history.steps.length - 1 ) {
		return null;
	}
	history.index += 1;
	history.last_time = 0;
	return history.steps[ history.index ];
}
