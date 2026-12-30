// ---------------------------------------------------------------------------
// Finding cells of the leaf voxels, shared by the shaders that fill them (sky_voxels_build.wgsl and
// sky_voxels_light.wgsl). Include lib/sky_voxels.wgsl first.
// ---------------------------------------------------------------------------

const CELLS : i32 = 256;           // columns per side
const LAYERS : i32 = 16;
const AREA_UNITS : f32 = 256.0;    // leaf area is kept as whole numbers: m2 x this

// Which entry of a per-column buffer a column is.
fn column_index( cell : vec2i ) -> u32 {
	let inside = clamp( cell, vec2i( 0 ), vec2i( CELLS - 1 ) );
	return u32( inside.y * CELLS + inside.x );
}

// The middle of a column, in metres.
fn column_xz( cell : vec2i ) -> vec2f {
	return ( vec2f( cell ) + 0.5 - 0.5 * SKY_VOXEL_CELLS ) * SKY_VOXEL_SIZE;
}

// The column a position is in (can be outside the grid).
fn column_at( xz : vec2f ) -> vec2i {
	return vec2i( floor( xz / SKY_VOXEL_SIZE + 0.5 * SKY_VOXEL_CELLS ) );
}

fn outside_grid( column : vec2i ) -> bool {
	return any( column < vec2i( 0 ) ) || any( column >= vec2i( CELLS ) );
}

// Which entry of a per-cell buffer a cell is.
fn cell_index( column : vec2i, layer : i32 ) -> u32 {
	return u32( max( layer, 0 ) ) * u32( CELLS * CELLS ) + column_index( column );
}

// How much one unit of leaf area in a cell dims a ray per metre. Leaves point every way, so a ray
// meets half their area.
fn dimming_per_unit() -> f32 {
	return 0.5 / ( SKY_VOXEL_SIZE * SKY_VOXEL_SIZE * SKY_VOXEL_SIZE * AREA_UNITS ) * sky_voxels.leaf_density;
}
