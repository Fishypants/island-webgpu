// ---------------------------------------------------------------------------
// Fly camera with smooth mouse look and movement, in metres.
//	click the view: the mouse is captured and looks around; Esc or Tab frees it (Tab captures too)
//	W A S D / arrow keys: move      Q / E (or Ctrl / Space): down / up
//	Shift: move fast                mouse wheel: change flying speed
// The camera is a plain object; input handlers only record where it should go, and
// updateCamera glides it there once per frame.
//
// Usage:
//	const camera = createCamera( { position: [ 0, 25, 0 ], yaw_degrees: 60, pitch_degrees: -5, fov_degrees: 75 } );
//	attachCameraInput( camera, canvas, () => true );
//	updateCamera( camera, dt );
//	setCameraView( camera, [ 0, 25, 0 ], 60, -5 );   // jump somewhere
//	const matrices = getCameraMatrices( camera, width / height );
// ---------------------------------------------------------------------------

import { vec3Cross, vec3Normalize, mat4Multiply, mat4Invert, mat4PerspectiveReversedInfinite, mat4ViewRotation } from './math.js';

const LOOK_SPEED = 0.0025;                // radians per mouse count, at sensitivity 1
const PITCH_LIMIT = 89 * Math.PI / 180;
const MAX_MOUSE_STEP = 600;               // browsers now and then report a huge jump while the mouse is captured

export function createCamera( { position, yaw_degrees, pitch_degrees, fov_degrees } ) {
	const camera = {
		position: [ 0, 0, 0 ],
		yaw: 0,                     // radians; 0 looks down -z, positive turns right
		pitch: 0,                   // positive looks up
		fov_degrees: fov_degrees,   // vertical field of view
		near: 0.05,                 // metres
		speed: 5,                   // metres per second
		fast: 8,                    // x the speed while Shift is held
		sensitivity: 1,             // x how far the mouse turns the view
		look_smoothing: 0.1,        // seconds the view takes to catch up with the mouse (0 = at once)
		move_smoothing: 0.4,        // seconds to get up to speed and to come to rest
		keys: {},                   // currently held keys, by KeyboardEvent.code
		dragging: false,
	};
	setCameraView( camera, position, yaw_degrees, pitch_degrees );
	return camera;
}

// Puts the camera somewhere at once, at rest.
export function setCameraView( camera, position, yaw_degrees, pitch_degrees ) {
	camera.position = [ position[ 0 ], position[ 1 ], position[ 2 ] ];
	camera.yaw = yaw_degrees * Math.PI / 180;
	camera.pitch = pitch_degrees * Math.PI / 180;
	// where the mouse points, and the halfway step of the smoothing (see updateCamera)
	camera.look_target = [ camera.yaw, camera.pitch ];
	camera.look_between = [ camera.yaw, camera.pitch ];
	camera.velocity = [ 0, 0, 0 ];
	camera.velocity_between = [ 0, 0, 0 ];
}

// Hooks mouse and keyboard events to the camera. Keys typed into panel inputs are ignored.
// can_capture() says whether a click captures the mouse; when not (or when the browser refuses),
// dragging looks around instead.
export function attachCameraInput( camera, canvas, can_capture ) {
	const is_captured = () => document.pointerLockElement === canvas;
	const capture = async () => {
		document.activeElement.blur();   // so the keys go to the camera, not to the last slider used
		try {
			// the mouse's own movement, without the system's acceleration, where the browser can
			await canvas.requestPointerLock( { unadjustedMovement: true } );
		} catch ( error ) {
			try {
				await canvas.requestPointerLock();
			} catch ( refused ) {
				console.warn( 'The mouse was not captured:', refused.message );   // e.g. right after Esc; the click drags instead
			}
		}
	};
	canvas.addEventListener( 'pointerdown', ( event ) => {
		if ( is_captured() ) {
			return;
		}
		if ( can_capture() && event.pointerType === 'mouse' ) {
			capture();
		}
		camera.dragging = true;
		canvas.classList.add( 'dragging' );
	} );
	// (on the window, so a drag goes on over the panel and ends wherever the button is let go)
	window.addEventListener( 'pointerup', () => {
		camera.dragging = false;
		canvas.classList.remove( 'dragging' );
	} );
	window.addEventListener( 'pointermove', ( event ) => {
		if ( !camera.dragging && !is_captured() ) {
			return;
		}
		if ( Math.abs( event.movementX ) > MAX_MOUSE_STEP || Math.abs( event.movementY ) > MAX_MOUSE_STEP ) {
			return;
		}
		const target = camera.look_target;
		target[ 0 ] += event.movementX * LOOK_SPEED * camera.sensitivity;
		target[ 1 ] -= event.movementY * LOOK_SPEED * camera.sensitivity;
		target[ 1 ] = Math.max( -PITCH_LIMIT, Math.min( PITCH_LIMIT, target[ 1 ] ) );
	} );
	canvas.addEventListener( 'wheel', ( event ) => {
		event.preventDefault();
		camera.speed = Math.max( 0.25, Math.min( 2000, camera.speed * Math.exp( -event.deltaY * 0.001 ) ) );
	}, { passive: false } );
	window.addEventListener( 'keydown', ( event ) => {
		const tag = event.target.tagName;
		const is_slider = tag === 'INPUT' && event.target.type === 'range';
		// Tab: capture / free the mouse (typing in a text box keeps it)
		if ( event.code === 'Tab' && ( is_slider || ( tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA' ) ) ) {
			event.preventDefault();
			if ( is_captured() ) {
				document.exitPointerLock();
			} else if ( !event.repeat ) {
				capture();
			}
			return;
		}
		if ( tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' ) {
			return;
		}
		camera.keys[ event.code ] = true;
	} );
	window.addEventListener( 'keyup', ( event ) => {
		camera.keys[ event.code ] = false;
	} );
	// release everything when the window loses focus, so keys do not get stuck
	window.addEventListener( 'blur', () => {
		camera.keys = {};
	} );
}

// Turns and moves the camera for one frame. dt is in seconds.
// Both are smoothed twice in a row, each time closing part of the gap that is left: once alone would
// jerk into motion and only stop softly, twice starts softly too.
export function updateCamera( camera, dt ) {
	// the view follows the mouse
	const look_part = smoothingPart( camera.look_smoothing, dt );
	const between = camera.look_between;
	for ( let i = 0; i < 2; i++ ) {
		between[ i ] += ( camera.look_target[ i ] - between[ i ] ) * look_part;
	}
	camera.yaw += ( between[ 0 ] - camera.yaw ) * look_part;
	camera.pitch += ( between[ 1 ] - camera.pitch ) * look_part;

	// the held keys give the velocity to reach
	const keys = camera.keys;
	const basis = getCameraBasis( camera );
	let move_forward = 0;
	let move_right = 0;
	let move_up = 0;
	if ( keys.KeyW || keys.ArrowUp ) move_forward += 1;
	if ( keys.KeyS || keys.ArrowDown ) move_forward -= 1;
	if ( keys.KeyD || keys.ArrowRight ) move_right += 1;
	if ( keys.KeyA || keys.ArrowLeft ) move_right -= 1;
	if ( keys.KeyE || keys.Space ) move_up += 1;
	if ( keys.KeyQ || keys.ControlLeft || keys.ControlRight ) move_up -= 1;
	let speed = camera.speed;
	if ( keys.ShiftLeft || keys.ShiftRight ) {
		speed *= camera.fast;
	}
	const move_part = smoothingPart( camera.move_smoothing, dt );
	for ( let i = 0; i < 3; i++ ) {
		// forward / right follow the view; up / down is always world-vertical
		let wanted = ( basis.forward[ i ] * move_forward + basis.right[ i ] * move_right ) * speed;
		if ( i === 1 ) {
			wanted += move_up * speed;
		}
		camera.velocity_between[ i ] += ( wanted - camera.velocity_between[ i ] ) * move_part;
		camera.velocity[ i ] += ( camera.velocity_between[ i ] - camera.velocity[ i ] ) * move_part;
		camera.position[ i ] += camera.velocity[ i ] * dt;
	}
}

// How much of the remaining gap one of the two smoothing steps closes this frame (the same motion
// at any frame rate). seconds: what the two together lag behind.
function smoothingPart( seconds, dt ) {
	if ( seconds <= 0 ) {
		return 1;
	}
	return 1 - Math.exp( -dt / ( seconds * 0.5 ) );
}

// Unit forward / right / up vectors for the camera orientation.
export function getCameraBasis( camera ) {
	const cos_pitch = Math.cos( camera.pitch );
	const forward = [ Math.sin( camera.yaw ) * cos_pitch, Math.sin( camera.pitch ), -Math.cos( camera.yaw ) * cos_pitch ];
	const right = vec3Normalize( vec3Cross( forward, [ 0, 1, 0 ] ) );
	const up = vec3Cross( right, forward );
	return { forward: forward, right: right, up: up };
}

// Camera-relative view-projection matrix and its inverse (see lib/common.wgsl).
export function getCameraMatrices( camera, aspect ) {
	const basis = getCameraBasis( camera );
	const view = mat4ViewRotation( basis.forward, basis.right, basis.up );
	const projection = mat4PerspectiveReversedInfinite( camera.fov_degrees * Math.PI / 180, aspect, camera.near );
	const view_proj = mat4Multiply( projection, view );
	return { view_proj: view_proj, inv_view_proj: mat4Invert( view_proj ), basis: basis };
}
