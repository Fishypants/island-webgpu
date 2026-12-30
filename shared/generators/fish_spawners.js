// ---------------------------------------------------------------------------
// Fish spawners (assets/terrain/fish_spawners.json, edited in the island's Objects tab): where
// fish live and how many. Like the rock generators, a list the island loads at startup; species
// files (assets/fish/) only say what a fish is, the spawners say where it spawns.
// Each spawner:
//	name, enabled, seed
//	pool              up to MAX_SPAWNER_POOL entries { species: file, weight }: a school is one
//	                  species, picked by weight
//	density_scale     metres across one blob of the spawner's density noise
//	density_threshold 0..1: noise below this gives no fish (higher = fewer, smaller patches)
//	amount            x the density
//	depth             [ min, max ] water depth at the spot (m)
//	shore             [ min, max ] distance out to sea from the coast (m)
//	above_seabed      [ min, max ] the school's height above the seabed (m); the species' own
//	                  depth band still applies
//	slope             steepest seabed slope (degrees)
//	cap               the most of Max fish this spawner may use (0..1)
//	school_size       [ min, max ] fish per school, or [ 0, 0 ] for the species' own range
//
// On the GPU (fish/fish_sim.wgsl) each spawner is SPAWNER_STRIDE vec4s:
//	[ 0 ] enabled, seed, density scale, density threshold
//	[ 1 ] amount, cap, pool count, -
//	[ 2 ] depth min, depth max, shore min, shore max
//	[ 3 ] above seabed min, max, steepest slope (degrees), -
//	[ 4 ] school size min, max (0 = the species'), -, -
//	[ 5 ] the pool's species numbers (4)
//	[ 6 ] the pool's weights (4)
//
// Usage:
//	const data = upgradeFishSpawners( await loadLibraryFile( 'terrain', 'fish_spawners.json' ) );
//	const files = fishSpawnerSpecies( data );                  // every species file the pools use
//	const floats = packFishSpawners( data, files );           // Float32Array for the GPU
//	data.spawners.push( createFishSpawner( 'Spawner 2', 'reef_fish.json' ) );
// ---------------------------------------------------------------------------

export const MAX_SPAWNERS = 16;
export const MAX_SPAWNER_POOL = 4;
export const SPAWNER_STRIDE = 7;

export function createFishSpawner( name, species_file ) {
	return {
		name: name,
		enabled: true,
		seed: 1,
		pool: [ { species: species_file, weight: 1 } ],
		density_scale: 120,
		density_threshold: 0.45,
		amount: 1,
		depth: [ 1, 40 ],
		shore: [ 0, 300 ],
		above_seabed: [ 0.5, 20 ],
		slope: 90,
		cap: 0.5,
		school_size: [ 0, 0 ],
	};
}

// Fills in anything an older file is missing.
export function upgradeFishSpawners( data ) {
	const spawners = ( data && data.spawners ) || [];
	return {
		spawners: spawners.map( ( spawner ) => Object.assign( createFishSpawner( spawner.name || 'Spawner', 'silver_baitfish.json' ), spawner ) ),
	};
}

// Every species file the spawners' pools use (enabled or not), each once, in order.
export function fishSpawnerSpecies( data ) {
	const files = [];
	for ( const spawner of data.spawners ) {
		for ( const entry of spawner.pool ) {
			if ( entry.species && !files.includes( entry.species ) ) {
				files.push( entry.species );
			}
		}
	}
	return files;
}

// The spawners for the GPU, with each pool entry as its species' number in `species_files`.
export function packFishSpawners( data, species_files ) {
	const floats = new Float32Array( MAX_SPAWNERS * SPAWNER_STRIDE * 4 );
	data.spawners.slice( 0, MAX_SPAWNERS ).forEach( ( spawner, index ) => {
		const base = index * SPAWNER_STRIDE * 4;
		const pool = spawner.pool.slice( 0, MAX_SPAWNER_POOL );
		const numbers = [ 0, 0, 0, 0 ];
		const weights = [ 0, 0, 0, 0 ];
		pool.forEach( ( entry, k ) => {
			numbers[ k ] = Math.max( species_files.indexOf( entry.species ), 0 );
			weights[ k ] = entry.weight;
		} );
		floats.set( [
			spawner.enabled ? 1 : 0, spawner.seed, spawner.density_scale, spawner.density_threshold,
			spawner.amount, spawner.cap, pool.length, 0,
			spawner.depth[ 0 ], spawner.depth[ 1 ], spawner.shore[ 0 ], spawner.shore[ 1 ],
			spawner.above_seabed[ 0 ], spawner.above_seabed[ 1 ], spawner.slope, 0,
			spawner.school_size[ 0 ], spawner.school_size[ 1 ], 0, 0,
			numbers[ 0 ], numbers[ 1 ], numbers[ 2 ], numbers[ 3 ],
			weights[ 0 ], weights[ 1 ], weights[ 2 ], weights[ 3 ],
		], base );
	} );
	return floats;
}
