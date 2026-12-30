// ---------------------------------------------------------------------------
// Spray particles: the simulation (island/spray.js). Two passes per frame:
//	cs_emit    random points around the camera are tried; where the water surface is steep (a
//	           wave's front, the face of a bore) and there is foam, a particle is made there with
//	           its centre on the water surface, moving with the water (follow), plus a small
//	           burst up and a random spread. New particles take the next slots of a ring buffer
//	           (an atomic counter), so the oldest are reused first and nothing is ever allocated.
//	cs_update  every live particle: gravity, air drag toward the wind, moved, aged, spun, and how
//	           much sunlight reaches it (the terrain's and the rocks' shadows, eased over time). With
//	           stick, a particle also rides the water: pulled toward the water's height and
//	           velocity where it is, so it travels along the wave front and dresses its edge.
// ---------------------------------------------------------------------------

// #include sky/atmosphere.wgsl
// #include lib/terrain_common.wgsl
// #include spray/spray_params.wgsl
// #include lib/cloud_shadow.wgsl
// #include lib/shadows.wgsl

@group( 0 ) @binding( 0 ) var<uniform> frame : Frame;
@group( 0 ) @binding( 1 ) var<uniform> spray : SprayParams;
@group( 0 ) @binding( 2 ) var<storage, read_write> particles : array<Particle>;
@group( 0 ) @binding( 3 ) var<storage, read_write> next_slot : atomic<u32>;
@group( 0 ) @binding( 4 ) var sim_map : texture_2d<f32>;     // shore simulation: level, velocity x / z, depth
@group( 0 ) @binding( 5 ) var sim_foam : texture_2d<f32>;    // shore simulation foam: amount, fresh, place on the wave
@group( 0 ) @binding( 6 ) var map_sampler : sampler;
@group( 0 ) @binding( 7 ) var<uniform> info : TerrainInfo;
@group( 0 ) @binding( 8 ) var shore_map : texture_2d<f32>;   // w = distance from the waterline (m, - out at sea)
@group( 0 ) @binding( 9 ) var height_map : texture_2d<f32>;  // the terrain (for its shadow)
@group( 0 ) @binding( 10 ) var<uniform> shadow_info : ShadowInfo;
@group( 0 ) @binding( 11 ) var shadow_map : texture_depth_2d_array;
@group( 0 ) @binding( 12 ) var shadow_sampler : sampler_comparison;
@group( 0 ) @binding( 13 ) var cloud_shadow_map : texture_2d<f32>;   // island/clouds.js (lib/cloud_shadow.wgsl)

// Inside the part of the band where the water surface is fully the simulated one (the outer 40 %
// blends to the open sea's waves, whose height the simulation does not know). 0..1.
fn fully_simulated( uv : vec2f ) -> f32 {
	let distance = textureSampleLevel( shore_map, map_sampler, uv, 0.0 ).w;
	return smoothstep( -spray.band * 0.6, -spray.band * 0.45, distance );
}

@compute @workgroup_size( 64 )
fn cs_emit( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= spray.tries ) {
		return;
	}
	// a random point in a disc around the camera (uniform over its area)
	let r = hash_to_unit( pcg3d( vec3u( id.x, spray.frame_seed, 7u ) ) );
	let angle = r.x * 2.0 * PI;
	let distance = sqrt( r.y ) * spray.radius;
	let xz = frame.cam_pos.xz + vec2f( cos( angle ), sin( angle ) ) * distance;
	let uv = terrain_uv( info, xz );
	if ( any( uv < vec2f( 0.0 ) ) || any( uv > vec2f( 1.0 ) ) ) {
		return;
	}
	let foam = textureSampleLevel( sim_foam, map_sampler, uv, 0.0 );
	let state = textureSampleLevel( sim_map, map_sampler, uv, 0.0 );
	let speed = length( state.yz );
	// how steep the water surface is here (the wave's front, the bore face): the height difference
	// across a cell either way
	let texel = 1.0 / vec2f( textureDimensions( sim_map ) );
	let cell = info.terrain_size * texel.x;
	let dx = textureSampleLevel( sim_map, map_sampler, uv + vec2f( texel.x, 0.0 ), 0.0 ).x - textureSampleLevel( sim_map, map_sampler, uv - vec2f( texel.x, 0.0 ), 0.0 ).x;
	let dz = textureSampleLevel( sim_map, map_sampler, uv + vec2f( 0.0, texel.y ), 0.0 ).x - textureSampleLevel( sim_map, map_sampler, uv - vec2f( 0.0, texel.y ), 0.0 ).x;
	let steep = length( vec2f( dx, dz ) ) / ( 2.0 * cell );
	// spray only where the white foam of a breaking wave is: fresh foam (just made by the breaking),
	// on the upper part of the wave, on a steep surface, in water, where the surface is the simulated one
	let strength = smoothstep( spray.threshold, spray.threshold + 0.2, foam.g ) * smoothstep( 0.4, 0.7, foam.b ) * smoothstep( 0.05, 0.25, steep ) * smoothstep( 0.03, 0.1, state.w ) * fully_simulated( uv );
	if ( r.z >= strength ) {
		return;
	}
	// a new particle in the next slot of the ring
	let slot = atomicAdd( &next_slot, 1u ) % spray.count;
	let q = hash_to_unit( pcg3d( vec3u( id.x, spray.frame_seed, 91u ) ) );
	let s = hash_to_unit( pcg3d( vec3u( id.x, spray.frame_seed, 173u ) ) );
	var p : Particle;
	p.position = vec3f( xz.x, state.x, xz.y );   // centre on the water surface
	let random_dir = normalize( q * 2.0 - 1.0 + vec3f( 0.0, 0.0, 1e-4 ) );
	p.velocity = vec3f( state.y, 0.0, state.z ) * spray.follow + vec3f( 0.0, spray.burst_up * ( 0.5 + 0.5 * s.x ), 0.0 ) + random_dir * spray.spread * s.x;
	p.age = 0.0;
	p.life = spray.life * ( 1.0 - spray.life_random * s.y );
	p.size = mix( spray.size_min, spray.size_max, s.z );
	p.rotation = q.x * 2.0 * PI;
	p.spin = ( q.y * 2.0 - 1.0 ) * spray.spin;
	p.variant = floor( q.z * 3.999 );
	p.sun_light = 1.0;
	particles[ slot ] = p;
}

@compute @workgroup_size( 64 )
fn cs_update( @builtin( global_invocation_id ) id : vec3u ) {
	if ( id.x >= spray.count ) {
		return;
	}
	var p = particles[ id.x ];
	if ( p.age >= p.life ) {
		return;
	}
	let dt = spray.dt;
	p.velocity.y -= spray.gravity * dt;
	// air drag pulls the spray toward moving with the wind
	let air = vec3f( spray.wind.x, 0.0, spray.wind.y ) * spray.wind_push;
	p.velocity = air + ( p.velocity - air ) * exp( -spray.drag * dt );
	// riding the water: pulled toward the water's velocity and height where the particle is now
	// (within the shore simulation; elsewhere it flies free)
	let uv = terrain_uv( info, p.position.xz );
	if ( spray.stick > 0.0 && all( uv >= vec2f( 0.0 ) ) && all( uv <= vec2f( 1.0 ) ) ) {
		let state = textureSampleLevel( sim_map, map_sampler, uv, 0.0 );
		if ( state.w > 0.02 && fully_simulated( uv ) > 0.5 ) {
			let pull = 1.0 - exp( -spray.stick * 8.0 * dt );
			let water_velocity = vec3f( state.y * spray.follow, p.velocity.y, state.z * spray.follow );
			p.velocity = mix( p.velocity, water_velocity, pull );
			p.position.y = mix( p.position.y, state.x, pull );
		}
	}
	p.position += p.velocity * dt;
	p.rotation += p.spin * dt;
	// sunlight: the darker of the terrain's shadow (heightfield march) and the rocks' (shadow maps),
	// eased toward the new value so a particle does not flicker crossing a shadow edge
	var light = 1.0;
	if ( info.shadows > 0.5 && frame.sun_dir.y > 0.0 ) {
		let height = terrain_height( height_map, info, p.position.xz );
		let start = vec3f( p.position.x, max( p.position.y, height + 0.2 ), p.position.z );
		light = terrain_shadow( height_map, info, start, frame.sun_dir );
		let rel = p.position - frame.cam_pos;
		light = min( light, cascade_shadow( rel, frame.sun_dir, length( rel ) ) );
	} else if ( frame.sun_dir.y <= 0.0 ) {
		light = 0.0;
	}
	light *= cloud_shadow( p.position, frame.sun_dir );
	p.sun_light = mix( p.sun_light, light, 1.0 - exp( -10.0 * dt ) );
	p.age += dt;
	particles[ id.x ] = p;
}
