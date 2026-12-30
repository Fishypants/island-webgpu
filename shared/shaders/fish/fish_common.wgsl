// ---------------------------------------------------------------------------
// What the fish simulation (fish/fish_sim.wgsl) and drawing (fish/fish.wgsl) share: the layout of
// the fish slots, the schools and the species table (island/fish.js fills the species table).
// ---------------------------------------------------------------------------

const MAX_FISH : u32 = 16384u;         // fish slots in the buffers (the Max fish setting uses part of them)
const BLOCK_SIZE : u32 = 32u;          // fish slots per school block
const MAX_SPECIES : u32 = 16u;
const SPECIES_STRIDE : u32 = 10u;       // vec4s per species in the species table
const SLOT_STRIDE : u32 = 4u;          // vec4s per fish slot

// One fish slot is SLOT_STRIDE vec4s:
//	[ 0 ] position xyz, size (m)
//	[ 1 ] velocity xyz, its own random 0..1 (swim phase)
//	[ 2 ] species, alive (0 / 1), how far it has faded in (0..1), its second random
//	[ 3 ] bank (radians, leaning into its turn), tail beat phase (beats, wrapped 0..1), -, -
// One school block is 4 vec4s:
//	[ 0 ] centre xyz (the middle of its fish), alive (0 / 1)
//	[ 1 ] goal xyz (where it is heading), species
//	[ 2 ] heading xyz (unit), fish in the school
//	[ 3 ] spawned this frame (0 / 1), school radius (m), its spawner, -

// The species table, SPECIES_STRIDE vec4s each:
//	[ 0 ] -  (the look comes from the fish materials, fish/fish.wgsl)
//	[ 1 ] -
//	[ 2 ] length min, length max (m), swim speed (m/s), swim wave amplitude (lengths)
//	[ 3 ] swim wave length (lengths), tail beats per length swum, depth band top, bottom (m below the surface)
//	[ 4 ] school size min, max, school radius min, max (m)
//	[ 5 ] -  (where fish spawn comes from the fish spawners, fish/fish_sim.wgsl)
//	[ 6 ] first vertex of its mesh, vertices in its mesh, -, -
//	[ 7 ] sight (m), personal space (lengths), alignment, cohesion
//	[ 8 ] separation, goal pull, turn rate (radians per second), acceleration (m/s per second)
//	[ 9 ] flee distance (m from the camera), flee strength, -, -
