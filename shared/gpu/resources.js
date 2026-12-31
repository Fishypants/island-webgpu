// ---------------------------------------------------------------------------
// The one place that creates GPU resources. Every buffer, texture, sampler,
// shader, pipeline and bind group in the project goes through createResource,
// so labels, error checks and defaults are handled the same way everywhere.
//
// Always awaited (shader compiles and pipeline builds are asynchronous, and
// treating everything the same keeps call sites uniform).
//
// Usage:
//	const buffer = await createResource( device, 'buffer', { label: 'frame', size: 192, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST } );
//	const module = await createResource( device, 'shader', { label: 'sky', code: source } );
//	const pipeline = await createResource( device, 'render_pipeline', { label: 'sky', module: module, target_format: 'rgba16float' } );
//	const group = await createResource( device, 'bind_group', { label: 'sky', pipeline: pipeline, bindings: { 0: buffer, 1: texture } } );
//	const layout = await createResource( device, 'pipeline_layout', { label: 'terrain', bindings: [ 'uniform', 'storage', 'storage_texture:r32float' ] } );
//	const texture = await createResource( device, 'image_texture', { label: 'spray', url: 'assets/textures/spray.png' } );
// ---------------------------------------------------------------------------

export async function createResource( device, type, desc ) {
	switch ( type ) {

		// buffer: { label, size, usage, data (optional, written after creation) }
		case 'buffer': {
			const buffer = device.createBuffer( { label: desc.label, size: desc.size, usage: desc.usage } );
			if ( desc.data ) {
				device.queue.writeBuffer( buffer, 0, desc.data );
			}
			return buffer;
		}

		// texture: { label, width, height, format, usage, mip_levels (optional, default 1),
		//	layers (optional: makes a 2D array texture with this many layers),
		//	depth (optional: makes a 3D texture this many texels deep) }
		case 'texture': {
			return device.createTexture( {
				label: desc.label,
				size: [ desc.width, desc.height, desc.depth || desc.layers || 1 ],
				dimension: desc.depth ? '3d' : '2d',
				format: desc.format,
				usage: desc.usage,
				mipLevelCount: desc.mip_levels || 1,
			} );
		}

		// image_texture: { label, url } - an image file (PNG, JPEG) as an rgba8unorm texture with a full
		// mip chain (each level resized from the image by the browser, so it is filtered properly)
		case 'image_texture': {
			const response = await fetch( desc.url );
			if ( !response.ok ) {
				throw new Error( `image_texture: could not load '${ desc.url }' (${ response.status })` );
			}
			const blob = await response.blob();
			const image = await createImageBitmap( blob );
			const mip_levels = Math.floor( Math.log2( Math.max( image.width, image.height ) ) ) + 1;
			const texture = device.createTexture( {
				label: desc.label,
				size: [ image.width, image.height, 1 ],
				format: 'rgba8unorm',
				usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
				mipLevelCount: mip_levels,
			} );
			for ( let level = 0; level < mip_levels; level++ ) {
				const width = Math.max( 1, image.width >> level );
				const height = Math.max( 1, image.height >> level );
				const source = level === 0 ? image : await createImageBitmap( blob, { resizeWidth: width, resizeHeight: height, resizeQuality: 'high' } );
				device.queue.copyExternalImageToTexture( { source: source }, { texture: texture, mipLevel: level }, [ width, height ] );
			}
			return texture;
		}

		// sampler: { label, filter ('linear' or 'nearest'), address ('clamp-to-edge' or 'repeat'),
		//	anisotropy (optional, 1..16; needs filter 'linear'), compare (optional, e.g. 'less': a shadow map sampler) }
		case 'sampler': {
			const sampler_desc = {
				maxAnisotropy: desc.anisotropy || 1,
				label: desc.label,
				magFilter: desc.filter,
				minFilter: desc.filter,
				mipmapFilter: desc.filter,
				addressModeU: desc.address,
				addressModeV: desc.address,
				addressModeW: desc.address,
			};
			// compare: a depth comparison sampler (e.g. 'less' for shadow maps)
			if ( desc.compare ) {
				sampler_desc.compare = desc.compare;
			}
			return device.createSampler( sampler_desc );
		}

		// shader: { label, code } - fails with readable messages (file label, line, source text)
		case 'shader': {
			const module = device.createShaderModule( { label: desc.label, code: desc.code } );
			const info = await module.getCompilationInfo();
			const errors = info.messages.filter( ( message ) => message.type === 'error' );
			if ( errors.length > 0 ) {
				const lines = desc.code.split( '\n' );
				const report = errors.map( ( message ) => {
					const source_line = ( lines[ message.lineNum - 1 ] || '' ).trim();
					return `${ desc.label } line ${ message.lineNum }: ${ message.message }\n\t${ source_line }`;
				} );
				throw new Error( 'Shader compile failed\n' + report.join( '\n' ) );
			}
			return module;
		}

		// render_pipeline: { label, module, target_format, vertex_entry ('vs_main'), fragment_entry ('fs_main'),
		//	depth_format (optional, e.g. 'depth32float'), depth_compare ('greater' for reversed-Z), depth_write (true / false),
		//	topology (optional: 'triangle-list' (default) or 'line-list'), blend (optional: 'alpha' for see-through,
//	'premultiplied' for colour already multiplied by its alpha: particles),
		//	fragment_entry null for depth only, depth_bias_slope (optional),
		//	target_formats (a list, instead of target_format, for several targets; [] for a depth-only
		//	pass that still needs its fragment stage, as cut-out leaves do) }
		// No vertex buffers (vertices are built from the vertex index), no culling,
		// bind group layout taken from the shader.
		case 'render_pipeline': {
			const formats = desc.target_formats || [ desc.target_format ];
			const pipeline_desc = {
				label: desc.label,
				layout: 'auto',
				vertex: { module: desc.module, entryPoint: desc.vertex_entry || 'vs_main' },
				fragment: {
					module: desc.module,
					entryPoint: desc.fragment_entry || 'fs_main',
					targets: formats.map( ( format ) => ( { format: format } ) ),
				},
				primitive: { topology: desc.topology || 'triangle-list', cullMode: 'none' },
			};
			// fragment_entry: null = depth only (shadow maps): no fragment stage, no colour target
			if ( desc.fragment_entry === null ) {
				delete pipeline_desc.fragment;
			}
			if ( desc.blend === 'alpha' ) {
				pipeline_desc.fragment.targets[ 0 ].blend = {
					color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
					alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
				};
			}
			if ( desc.blend === 'premultiplied' ) {
				pipeline_desc.fragment.targets[ 0 ].blend = {
					color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
					alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
				};
			}
			if ( desc.depth_format ) {
				pipeline_desc.depthStencil = {
					format: desc.depth_format,
					depthCompare: desc.depth_compare,
					depthWriteEnabled: desc.depth_write,
					// depth_bias_slope: pushes depth away on slanted faces (shadow maps)
					depthBiasSlopeScale: desc.depth_bias_slope || 0,
				};
			}
			return device.createRenderPipelineAsync( pipeline_desc );
		}

		// compute_pipeline: { label, module, entry, layout (optional, from 'pipeline_layout'; default: taken from the shader) }
		case 'compute_pipeline': {
			return device.createComputePipelineAsync( {
				label: desc.label,
				layout: desc.layout || 'auto',
				compute: { module: desc.module, entryPoint: desc.entry },
			} );
		}

		// pipeline_layout: { label, bindings: list of binding types in binding order,
		//	storage (optional: the storage buffer bindings to keep, the others are left out) }
		// Binding types: 'uniform', 'storage' (read-write), 'read_only_storage', 'texture' (float),
		// 'unfilterable_texture', 'depth_texture', 'sampler', 'comparison_sampler', 'storage_texture:<format>' (write-only).
		// Texture types can end in ':2d-array' for array textures (e.g. 'storage_texture:rgba32float:2d-array')
		// or ':3d' for 3D ones.
		// null leaves that binding number unused.
		// One explicit layout lets several compute entry points share a single bind group,
		// even when each entry point only uses some of the bindings. Compute stage only.
		// Every GPU allows 8 storage buffers in one layout, but many (Macs: 10) not much more. A shader
		// with more than 8 gets several layouts, each with its own 'storage' list; the bind group
		// for each takes the same list.
		case 'pipeline_layout': {
			const entries = [];
			desc.bindings.forEach( ( binding_type, index ) => {
				if ( binding_type === null ) {
					return;
				}
				const is_storage = binding_type === 'storage' || binding_type === 'read_only_storage';
				if ( desc.storage && is_storage && !desc.storage.includes( index ) ) {
					return;
				}
				const parts = binding_type.split( ':' );
				const base = parts[ 0 ];
				const entry = { binding: index, visibility: GPUShaderStage.COMPUTE };
				const dimension = [ '2d-array', '3d' ].find( ( name ) => binding_type.endsWith( ':' + name ) ) || '2d';
				if ( base === 'uniform' ) {
					entry.buffer = { type: 'uniform' };
				} else if ( base === 'storage' ) {
					entry.buffer = { type: 'storage' };
				} else if ( base === 'read_only_storage' ) {
					entry.buffer = { type: 'read-only-storage' };
				} else if ( base === 'texture' ) {
					entry.texture = { sampleType: 'float', viewDimension: dimension };
				} else if ( base === 'unfilterable_texture' ) {
					entry.texture = { sampleType: 'unfilterable-float', viewDimension: dimension };
				} else if ( base === 'depth_texture' ) {
					entry.texture = { sampleType: 'depth', viewDimension: dimension };
				} else if ( base === 'sampler' ) {
					entry.sampler = { type: 'filtering' };
				} else if ( base === 'comparison_sampler' ) {
					entry.sampler = { type: 'comparison' };
				} else if ( base === 'storage_texture' ) {
					entry.storageTexture = { access: 'write-only', format: parts[ 1 ], viewDimension: dimension };
				} else {
					throw new Error( `pipeline_layout: unknown binding type '${ binding_type }'` );
				}
				entries.push( entry );
			} );
			const group_layout = device.createBindGroupLayout( { label: desc.label, entries: entries } );
			return device.createPipelineLayout( { label: desc.label, bindGroupLayouts: [ group_layout ] } );
		}

		// bind_group: { label, pipeline, group (default 0), bindings: { binding_number: resource },
		//	storage (optional: the same list as the pipeline's layout, the other storage buffers are left out) }
		// Buffers and textures can be passed directly; they are wrapped / viewed automatically.
		// To bind a single mip level, pass a texture view (texture.createView( { baseMipLevel, mipLevelCount: 1 } )).
		case 'bind_group': {
			const entries = [];
			for ( const key of Object.keys( desc.bindings ) ) {
				let resource = desc.bindings[ key ];
				const is_storage = resource instanceof GPUBuffer && ( resource.usage & GPUBufferUsage.STORAGE );
				if ( desc.storage && is_storage && !desc.storage.includes( Number( key ) ) ) {
					continue;
				}
				if ( resource instanceof GPUBuffer ) {
					resource = { buffer: resource };
				} else if ( resource instanceof GPUTexture ) {
					resource = resource.createView();
				}
				entries.push( { binding: Number( key ), resource: resource } );
			}
			return device.createBindGroup( {
				label: desc.label,
				layout: desc.pipeline.getBindGroupLayout( desc.group || 0 ),
				entries: entries,
			} );
		}

		default: {
			throw new Error( `createResource: unknown resource type '${ type }'` );
		}
	}
}
