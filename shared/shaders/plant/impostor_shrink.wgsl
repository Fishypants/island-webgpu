// ---------------------------------------------------------------------------
// Halves the three pictures of a tree impostor (plant/impostor.wgsl) into the next mip level. The
// pictures are already multiplied by their coverage, so a plain average is right.
// ---------------------------------------------------------------------------

@group( 0 ) @binding( 0 ) var source_colour : texture_2d<f32>;
@group( 0 ) @binding( 1 ) var source_normal : texture_2d<f32>;
@group( 0 ) @binding( 2 ) var source_detail : texture_2d<f32>;

struct Pictures {
	@location( 0 ) colour : vec4f,
	@location( 1 ) normal : vec4f,
	@location( 2 ) detail : vec4f,
}

@vertex
fn vs_shrink( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	let x = f32( ( vertex_index << 1u ) & 2u );
	let y = f32( vertex_index & 2u );
	return vec4f( x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0 );
}

@fragment
fn fs_shrink( @builtin( position ) position : vec4f ) -> Pictures {
	let corner = vec2i( position.xy ) * 2;
	var out : Pictures;
	for ( var i = 0; i < 4; i++ ) {
		let at = corner + vec2i( i & 1, i >> 1u );
		out.colour += textureLoad( source_colour, at, 0 ) * 0.25;
		out.normal += textureLoad( source_normal, at, 0 ) * 0.25;
		out.detail += textureLoad( source_detail, at, 0 ) * 0.25;
	}
	return out;
}
