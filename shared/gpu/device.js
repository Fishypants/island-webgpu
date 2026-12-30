// ---------------------------------------------------------------------------
// WebGPU startup: finds a GPU adapter, creates the device and configures the
// canvas. Also routes device errors to a callback, so problems show up on screen
// instead of only in the browser console.
//
// Usage:
//	const gpu = await initGpu( canvas, ( message ) => showError( message ) );
//	gpu.device, gpu.context, gpu.format
// ---------------------------------------------------------------------------

export async function initGpu( canvas, on_error ) {
	// WebGPU support and adapter
	if ( !navigator.gpu ) {
		throw new Error( 'WebGPU is not available in this browser.\nUse a recent Chrome, Edge, Firefox or Safari, and make sure hardware acceleration is turned on.' );
	}
	const adapter = await navigator.gpu.requestAdapter( { powerPreference: 'high-performance' } );
	if ( !adapter ) {
		throw new Error( 'No suitable graphics adapter was found for WebGPU.' );
	}
	// the terrain simulation uses large storage buffers (hundreds of MB at 4096 x 4096) and up to
	// 8 storage buffers in one shader, so ask for the adapter's real limits instead of the defaults
	const limits = adapter.limits;
	const device = await adapter.requestDevice( {
		label: 'island device',
		requiredLimits: {
			maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
			maxBufferSize: limits.maxBufferSize,
			maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
		},
	} );

	// report validation errors and device loss through the callback
	device.addEventListener( 'uncapturederror', ( event ) => {
		console.error( event.error );
		on_error( 'GPU error: ' + event.error.message );
	} );
	device.lost.then( ( info ) => {
		// 'destroyed' means we closed it on purpose, anything else is a real loss
		if ( info.reason !== 'destroyed' ) {
			on_error( 'The GPU device was lost: ' + info.message + '\nReload the page to restart.' );
		}
	} );

	// canvas: the preferred format is usually bgra8unorm (not sRGB), so shaders encode sRGB themselves
	const context = canvas.getContext( 'webgpu' );
	const format = navigator.gpu.getPreferredCanvasFormat();
	context.configure( { device: device, format: format, alphaMode: 'opaque' } );
	return { adapter: adapter, device: device, context: context, format: format };
}
