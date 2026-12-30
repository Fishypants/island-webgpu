// ---------------------------------------------------------------------------
// Debug view of the leaf voxels: a ray per pixel walks through the grid until it meets a cell with
// leaves in it, or the ground. Drawn over the finished frame.
//	view 1  the cells, greener = more leaves
//	view 2  the sky each cell and the ground see: white = all of it, black = none
//	view 3  the sun that reaches them past the leaves
//	view 4  the sunlight bounced to them, in its colour (brightened)
// ---------------------------------------------------------------------------

// #include lib/common.wgsl
// #include lib/sky_voxels.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> sky_voxels : SkyVoxels;
@group( 0 ) @binding( 2 ) var sky_voxel_map : texture_3d<f32>;
@group( 0 ) @binding( 3 ) var sky_ground_map : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var lut_sampler : sampler;
@group( 0 ) @binding( 5 ) var<storage, read> density : array<u32>;   // leaf area per cell x 256
@group( 0 ) @binding( 6 ) var<storage, read> irradiance : array<vec4f, 2>;

const SHOWN_AREA : f32 = 0.4;   // cells with less leaf area (m2) stay empty

@vertex
fn vs_main( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	return fullscreen_position( vertex_index );
}

// What the chosen view shows at a place in the grid. plain: its colour in view 1.
fn shown_light( uvw : vec3f, plain : vec3f ) -> vec3f {
	switch u32( sky_voxels.view ) {
		case 2u: { return vec3f( sky_seen( sky_voxel_block( uvw, 0.0 ), vec3f( 0.0, 1.0, 0.0 ) ) ); }
		case 3u: { return vec3f( sky_voxel_block( uvw, 1.0 ).w ); }
		case 4u: { return sky_voxel_block( uvw, 1.0 ).rgb * 15.0; }
		default: { return plain; }
	}
}

@fragment
fn fs_main( @builtin( position ) frag : vec4f ) -> @location( 0 ) vec4f {
	let direction = view_ray( frag.xy, frame.resolution, frame.inv_view_proj );
	let grid = vec3f( SKY_VOXEL_CELLS, SKY_VOXEL_CELLS, SKY_VOXEL_LAYERS );
	var colour = vec3f( -1.0 );
	var last_cell = vec3i( -1 );
	var t = 0.3;
	for ( var i = 0; i < 700; i++ ) {
		let p = frame.cam_pos + direction * t;
		let uvw = sky_voxel_uvw( p, sky_ground_map, lut_sampler );
		let cell = vec3i( floor( uvw * grid ) );
		let across = all( cell.xy >= vec2i( 0 ) ) && all( cell.xy < vec2i( i32( SKY_VOXEL_CELLS ) ) );
		if ( across && uvw.z < 0.0 ) {
			// the ground
			colour = shown_light( vec3f( uvw.xy, 0.0 ), vec3f( 0.35, 0.28, 0.18 ) );
			break;
		}
		if ( across && cell.z < i32( SKY_VOXEL_LAYERS ) ) {
			let area = f32( density[ ( cell.z * 256 + cell.y ) * 256 + cell.x ] ) / 256.0;
			if ( area > SHOWN_AREA ) {
				// shaded by the side of the cell the ray came in through
				let came_from = last_cell - cell;
				let shade = select( select( 0.6, 0.78, came_from.x != 0 ), 1.0, came_from.z != 0 );
				let green = mix( vec3f( 0.25, 0.4, 0.12 ), vec3f( 0.02, 0.5, 0.05 ), saturate( area / 12.0 ) );
				colour = shown_light( ( vec3f( cell ) + 0.5 ) / grid, green ) * shade;
				break;
			}
		}
		last_cell = cell;
		t += max( 0.25, t * 0.008 );
	}
	if ( colour.x < 0.0 ) {
		discard;   // nothing there: the sky and sea stay
	}
	return vec4f( colour * irradiance[ 0 ].rgb.g * PI * 2.5, 1.0 );
}
