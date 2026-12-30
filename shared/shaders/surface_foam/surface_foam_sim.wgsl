// ---------------------------------------------------------------------------
// Surface foam particles: the simulation (island/surface_foam.js). One pass, one thread
// per particle, over a fixed pool that lives in a window around the camera:
//	- a live particle is carried by the shore simulation's water velocity and kept on its
//	  surface; it dies at the end of its life, when it leaves the window, or when the water
//	  under it drains away
//	- a dead particle tries one random spot in the window each frame and is placed there with
//	  a chance that follows the foam the shore simulation carries there, so the particles
//	  gather where the foam is and none are spent on clear water
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include lib/terrain_common.wgsl
// #include surface_foam/surface_foam_params.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> foam : SurfaceFoamParams;
@group( 0 ) @binding( 2 ) var<storage, read_write> particles : array<FoamParticle>;
@group( 0 ) @binding( 3 ) var sim_map : texture_2d<f32>;     // shore simulation: level, velocity x / z, depth
@group( 0 ) @binding( 4 ) var sim_foam : texture_2d<f32>;    // shore simulation foam: amount, fresh, place on the wave
@group( 0 ) @binding( 5 ) var map_sampler : sampler;
@group( 0 ) @binding( 6 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 7 ) var shore_map : texture_2d<f32>;   // w = distance from the waterline (m, - out at sea)

// Inside the part of the band where the water surface is fully the simulated one (0..1).
fn fully_simulated( uv : vec2f ) -> f32 {
	let distance = textureSampleLevel( shore_map, map_sampler, uv, 0.0 ).w;
	return smoothstep( -foam.band * 0.6, -foam.band * 0.45, distance );
}

fn inside_map( uv : vec2f ) -> bool {
	return all( uv >= vec2f( 0.0 ) ) && all( uv <= vec2f( 1.0 ) );
}

@compute @workgroup_size( 64 )
fn cs_update( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= foam.count ) {
		return;
	}
	var p = particles[ id.x ];
	let dt = foam.dt;
	if ( p.age < p.life ) {
		// alive: carried by the water, on its surface
		let uv = terrain_uv( info, p.position.xz );
		var alive = inside_map( uv );
		if ( alive ) {
			let state = textureSampleLevel( sim_map, map_sampler, uv, 0.0 );
			p.position.x += state.y * foam.follow * dt;
			p.position.z += state.z * foam.follow * dt;
			p.position.y = state.x;
			alive = state.w > 0.003 && fully_simulated( uv ) > 0.2;
		}
		// out of the window (a little past it, so they do not pop at its edge)
		alive = alive && length( p.position.xz - frame.cam_pos.xz ) < foam.radius * 1.1;
		p.age = select( p.life, p.age + dt, alive );
		particles[ id.x ] = p;
		return;
	}
	// dead: try one random spot in the window around the camera (uniform over its area)
	let r = hash_to_unit( pcg3d( vec3u( id.x, foam.frame_seed, 11u ) ) );
	let angle = r.x * 2.0 * PI;
	let xz = frame.cam_pos.xz + vec2f( cos( angle ), sin( angle ) ) * sqrt( r.y ) * foam.radius;
	let uv = terrain_uv( info, xz );
	if ( !inside_map( uv ) ) {
		return;
	}
	let state = textureSampleLevel( sim_map, map_sampler, uv, 0.0 );
	let carried = textureSampleLevel( sim_foam, map_sampler, uv, 0.0 );
	// placed with a chance that follows the foam here (the lingering amount, and the fresh foam)
	let amount = max( carried.r, carried.g );
	let chance = saturate( amount * foam.density ) * smoothstep( 0.005, 0.03, state.w ) * fully_simulated( uv );
	if ( r.z >= chance ) {
		return;
	}
	let q = hash_to_unit( pcg3d( vec3u( id.x, foam.frame_seed, 29u ) ) );
	p.position = vec3f( xz.x, state.x, xz.y );
	p.age = 0.0;
	p.life = foam.life * ( 0.5 + q.x );
	p.size = mix( foam.size_min, foam.size_max, q.y * q.y );
	p.rotation = q.z * 2.0 * PI;
	p.variant = floor( fract( q.x * 17.0 + q.z * 5.0 ) * 3.999 );
	particles[ id.x ] = p;
}
