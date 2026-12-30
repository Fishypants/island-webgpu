// ---------------------------------------------------------------------------
// Orbit camera for editor previews: circles a target point.
//	drag: rotate around the target      mouse wheel: zoom in / out
// Built on the shared camera (shared/camera.js), so the matrices and the Frame
// uniforms are exactly the same as in the island.
//
// Usage:
//	const orbit = createOrbitCamera( { target: [ 0, 1.5, 0 ], distance: 4, yaw_degrees: 30, pitch_degrees: -15 } );
//	attachOrbitInput( orbit, canvas );
//	const matrices = getOrbitMatrices( orbit, aspect );   // also updates orbit.camera.position
// ---------------------------------------------------------------------------

import { createCamera, getCameraBasis, getCameraMatrices } from '../../shared/camera.js';

export function createOrbitCamera( { target, distance, yaw_degrees, pitch_degrees } ) {
	return {
		target: target,
		distance: distance,
		min_distance: 1.4,
		max_distance: 20,
		camera: createCamera( { position: [ 0, 0, 0 ], yaw_degrees: yaw_degrees, pitch_degrees: pitch_degrees, fov_degrees: 40 } ),
		dragging: false,
	};
}

export function attachOrbitInput( orbit, canvas ) {
	canvas.addEventListener( 'pointerdown', ( event ) => {
		orbit.dragging = true;
		canvas.setPointerCapture( event.pointerId );
		canvas.classList.add( 'dragging' );
	} );
	canvas.addEventListener( 'pointerup', ( event ) => {
		orbit.dragging = false;
		canvas.releasePointerCapture( event.pointerId );
		canvas.classList.remove( 'dragging' );
	} );
	canvas.addEventListener( 'pointermove', ( event ) => {
		if ( !orbit.dragging ) {
			return;
		}
		const camera = orbit.camera;
		camera.yaw += event.movementX * 0.006;
		camera.pitch -= event.movementY * 0.006;
		const limit = 85 * Math.PI / 180;
		camera.pitch = Math.max( -limit, Math.min( limit, camera.pitch ) );
	} );
	canvas.addEventListener( 'wheel', ( event ) => {
		event.preventDefault();
		orbit.distance = Math.max( orbit.min_distance, Math.min( orbit.max_distance, orbit.distance * Math.exp( event.deltaY * 0.001 ) ) );
	}, { passive: false } );
}

// Places the camera on its orbit (looking at the target) and returns its matrices.
export function getOrbitMatrices( orbit, aspect ) {
	const camera = orbit.camera;
	const forward = getCameraBasis( camera ).forward;
	for ( let i = 0; i < 3; i++ ) {
		camera.position[ i ] = orbit.target[ i ] - forward[ i ] * orbit.distance;
	}
	return getCameraMatrices( camera, aspect );
}
