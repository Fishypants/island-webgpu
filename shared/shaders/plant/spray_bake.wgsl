// ---------------------------------------------------------------------------
// Takes the picture of a spray (a leafy twig, shared/generators/plant_spray.js) for the cards of
// trees. vs_spray / fs_spray draw its mesh flat from the front (z toward the viewer) into two
// targets: colour + alpha, and normal xy + light through + how open. vs_shrink / fs_shrink make
// each mip level from the one before it, colours weighted by alpha so empty texels do not count.
// ---------------------------------------------------------------------------

// #include plant/plant_albedo.wgsl

struct SprayBake {
	materials : array<vec4f, 40>,   // 4 plant materials, PLANT_MATERIAL_STRIDE vec4s each
	size : vec4f,                   // half width, height, depth to the front or back (m), -
	pad0 : vec4f,
}

@group( 0 ) @binding( 0 ) var<uniform> bake : SprayBake;
@group( 0 ) @binding( 1 ) var<storage, read> vertices : array<vec4f>;   // 5 per vertex, see shared/generators/plant.js
@group( 0 ) @binding( 2 ) var<storage, read> indices : array<u32>;
@group( 0 ) @binding( 3 ) var source_colour : texture_2d<f32>;
@group( 0 ) @binding( 4 ) var source_detail : texture_2d<f32>;

struct SprayOut {
	@builtin( position ) position : vec4f,
	@location( 0 ) normal : vec3f,
	@location( 1 ) along : f32,
	@location( 2 ) across : f32,
	@location( 3 ) front : f32,                          // 0 back .. 1 front of the spray
	@location( 4 ) @interpolate( flat ) random : f32,
	@location( 5 ) @interpolate( flat ) material : u32,
	@location( 6 ) @interpolate( flat ) blade : f32,
}

struct Picture {
	@location( 0 ) colour : vec4f,
	@location( 1 ) detail : vec4f,
}

@vertex
fn vs_spray( @builtin( vertex_index ) vertex_index : u32 ) -> SprayOut {
	let index = indices[ vertex_index ];
	let v0 = vertices[ index * 5u ];
	let v1 = vertices[ index * 5u + 1u ];
	let v2 = vertices[ index * 5u + 2u ];
	let v3 = vertices[ index * 5u + 3u ];
	let front = v0.z / bake.size.z * 0.5 + 0.5;
	var out : SprayOut;
	out.position = vec4f( v0.x / bake.size.x, v0.y / bake.size.y * 2.0 - 1.0, clamp( front, 0.001, 1.0 ), 1.0 );
	out.normal = v1.xyz;
	out.along = v1.w;
	out.across = v2.z;
	out.front = front;
	out.random = v2.w;
	out.material = u32( v0.w ) % 4u;
	out.blade = select( 0.0, 1.0, dot( v3.xyz, v3.xyz ) > 0.25 );
	return out;
}

@fragment
fn fs_spray( in : SprayOut ) -> Picture {
	let m = in.material * PLANT_MATERIAL_STRIDE;
	let veins = bake.materials[ m + 4u ];
	let facts = leaf_facts( in.random );
	var albedo = plant_albedo( bake.materials[ m ], bake.materials[ m + 1u ], bake.materials[ m + 2u ], bake.materials[ m + 3u ].w, veins, bake.materials[ m + 5u ].w, in.along, in.across, facts.x, 1.0, in.blade );
	var light_through = in.blade;   // 1 on fresh leaves .. 0.4 on dead ones, 0 on stems
	if ( in.blade > 0.5 ) {
		let yellow = bake.materials[ m + 6u ];
		let brown = bake.materials[ m + 7u ];
		let dried = leaf_drying( yellow, brown, bake.materials[ m + 8u ], facts, in.along, in.across );
		albedo = dried_albedo( albedo, yellow.rgb, brown.rgb, dried, facts.x );
		light_through = 1.0 - 0.6 * max( dried.x * 0.5, dried.y );
	}
	var n = normalize( in.normal );
	if ( n.z < 0.0 ) {
		n = -n;
	}
	var out : Picture;
	out.colour = vec4f( albedo, 1.0 );
	out.detail = vec4f( n.xy * 0.5 + 0.5, light_through, mix( 0.3, 1.0, smoothstep( 0.15, 0.75, in.front ) ) );
	return out;
}

@vertex
fn vs_shrink( @builtin( vertex_index ) vertex_index : u32 ) -> @builtin( position ) vec4f {
	let x = f32( ( vertex_index << 1u ) & 2u );
	let y = f32( vertex_index & 2u );
	return vec4f( x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0 );
}

@fragment
fn fs_shrink( @builtin( position ) position : vec4f ) -> Picture {
	let corner = vec2i( position.xy ) * 2;
	let last = vec2i( textureDimensions( source_colour ) ) - 1;
	var colour = vec3f( 0.0 );
	var detail = vec4f( 0.0 );
	var plain_colour = vec3f( 0.0 );
	var plain_detail = vec4f( 0.0 );
	var alpha = 0.0;
	for ( var i = 0; i < 4; i++ ) {
		let at = min( corner + vec2i( i & 1, i >> 1u ), last );
		let c = textureLoad( source_colour, at, 0 );
		let d = textureLoad( source_detail, at, 0 );
		colour += c.rgb * c.a;
		detail += d * c.a;
		plain_colour += c.rgb;
		plain_detail += d;
		alpha += c.a;
	}
	var out : Picture;
	if ( alpha > 0.001 ) {
		// averaging alone blurs leaves and gaps into one solid shape, so push the alpha away from the
		// cutoff (0.45, see plant.wgsl) in every level
		out.colour = vec4f( colour / alpha, saturate( ( alpha * 0.25 - 0.45 ) * 1.35 + 0.45 ) );
		out.detail = detail / alpha;
	} else {
		out.colour = vec4f( plain_colour * 0.25, 0.0 );
		out.detail = plain_detail * 0.25;
	}
	return out;
}
