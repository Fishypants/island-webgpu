// ---------------------------------------------------------------------------
// Plants (DESIGN.md 4.10): the plant file (assets/plants/<name>.json) and its mesh.
// A plant is a list of levels. Level 0 grows from the root; every later level grows along every
// part of the level before it. A part is a centre line (bent by gravity, wobble and twist) made
// into a tube (round or flattened, optionally several wound strands, ending in a rounded tip or
// an open top with a dark throat, as for sponges), a blade (a flat ribbon with a fold) or a card
// (a cut-out picture of a whole leafy twig, for trees: see shared/generators/plant_spray.js).
// Cards take part of their normal from a blob field: a soft ball on every bunch of cards, melted
// together, so the crown shades as full rounded masses of leaves instead of flat cards.
// buildPlantMesh makes one LOD of the mesh, with the sway data the plant shader needs
// (shared/shaders/plant/plant.wgsl). Random numbers come from the part's place in the plant, so
// every LOD (and every rebuild) puts the same parts in the same places.
//
// Usage:
//	const plant = upgradePlant( await loadLibraryFile( 'plants', 'giant_kelp.json' ) );
//	const mesh = buildPlantMesh( plantVariant( plant, 1 ), 0, spray );   // spray (from measureSpray): only for plants with cards
//	// mesh.vertices (Float32Array, PLANT_VERTEX_FLOATS per vertex), mesh.indices (Uint32Array),
//	// mesh.materials (file per material number), mesh.reach, mesh.footprint, mesh.height
// ---------------------------------------------------------------------------

export const PLANT_LOD_COUNT = 6;         // must match ROCK_LOD_COUNT (shared scatter buckets)
export const PLANT_VERTEX_FLOATS = 20;    // 5 vec4s, see plant/plant.wgsl
export const MAX_PLANT_MATERIALS = 4;
export const MAX_LEVELS = 5;
export const LEVEL_TYPES = [ 'tube', 'blade', 'card' ];
export const PLANT_FORMS = [ 'small', 'bush', 'tree' ];
export const ARRANGEMENTS = [ 'spiral', 'alternate', 'flat', 'feather' ];

// Detail of each LOD: share of segments, share of sides, and from which LOD blades are thinned.
const LOD_SEGMENTS = [ 1, 0.7, 0.5, 0.35, 0.25, 0.15 ];
const LOD_SIDES = [ 1, 0.8, 0.6, 0.5, 0.4, 0.3 ];
const LOD_CARD_SEGMENTS = [ 1, 0.5, 0.5, 0.5, 0.5, 0.5 ];   // cards, both ways: not below 2, unless fewer are asked for
export const PLANT_PIVOT_FLOATS = 8;      // 2 vec4s per pivot, see plant/plant_wind.wgsl
const GOLDEN_ANGLE = 2.39996;

export function createPlant( name, material ) {
	return {
		name: name,
		seed: 1,
		// small: simple sway, no shadow (kelp, corals). bush and tree: wind with gusts, shadows, and an
		// impostor far away; bushes use smaller pictures and their own LOD distances
		form: 'small',
		// amount: the stalk's bend; flutter / flutter_speed: the ripple along the blades;
		// blade_sway / blade_lag: how far blades bend from where they attach, and how many
		// seconds they trail behind the stalk. Trees: amount bends the trunk, limb_sway and
		// branch_sway swing the limbs and branches from where they join, blade_sway the leaves;
		// limb_bend: 0 = limbs swing stiffly (wood), 1 = they bend along their length (palm fronds)
		sway: { amount: 1, flutter: 1, flutter_speed: 1, blade_sway: 0.6, blade_lag: 0.8, limb_sway: 1, branch_sway: 1, limb_bend: 0 },
		// soft_normals: tube normals bent toward pointing out from the middle of the plant (0 = true
		// cylinders, 1 = the whole clump shaded as one rounded shape); base_shade: how much darker
		// each part is toward its base and on deeper levels (1 = full, 0 = none).
		// Cards only: blob_normals: how much of the rounded shape's normal comes from the blob field
		// (0 = the flat card, 1 = all blob); leaf_normals: how far the leaves in the picture tilt away
		// from that shape (its normal map: 0 = off, 1 = as modelled, more = exaggerated); blob_size: x the size of the balls (small = lumpy, large = one
		// smooth crown); crown_shade: how much darker leaves are deep inside the crown.
		// up_normals: turns the blob normals up, so the plant is lit like the ground it covers (grass).
		// Bushes and trees: sheen: the waxy shine on the side of the leaves that faces the sky
		shading: { soft_normals: 0, base_shade: 1, blob_normals: 0.7, up_normals: 0, leaf_normals: 1, blob_size: 1, crown_shade: 0.8, sheen: 0.4 },
		levels: [ createPlantLevel( 'blade', material ) ],
	};
}

export function createPlantLevel( level_type, material ) {
	return {
		name: { tube: 'stalk', blade: 'blades', card: 'leaves' }[ level_type ],
		type: level_type,
		count: level_type === 'tube' ? 1 : 12,
		base_spread: 0.1,         // level 0: radius of the disc the roots stand on (metres)
		from: 0.1,                // where along the parent the children start (0 .. 1)
		to: 1,
		length: level_type === 'tube' ? 2 : 0.5,
		length_random: 0.2,
		length_falloff: 0,        // shorter toward the parent's tip (0 .. 1)
		length_peak: 0,           // where along the parent the children are longest; they get shorter both ways from there
		gather: 0,                // how far the children move together to the end of their range (1 = all there), as the fronds of a palm
		radius: 0.02,             // tube
		taper: 0.4,               // tube: tip radius as a share of the base (above 1 flares out, as a sponge)
		flatness: 0,              // tube: 0 round .. 1 flat (an oval cross-section, for paddle-shaped branches)
		bulge: 0,                 // tube: a swelling, x the radius (below 0: a waist)
		bulge_at: 0,              // tube: where along it the swelling is (0 .. 1)
		bulge_size: 0.1,          // tube: how far it reaches (share of the length)
		flare: 0,                 // tube: how much thicker the base is where it joins its parent or the ground (x the radius)
		flare_size: 0.12,         // tube: how far the flare reaches (share of the length)
		lumps: 0,                 // tube: uneven thickness from noise (share of the radius)
		lump_size: 0.35,          // tube: metres from lump to lump (longer along the tube)
		open_top: false,          // tube: an open top with a dark throat (sponges) instead of a rounded tip
		width: 0.03,              // blade
		width_peak: 0.4,          // blade: where it is widest (0 base .. 1 tip)
		base_width: 0,            // blade: how wide it already is where it attaches (share of the width)
		tears: 0,                 // blade: splits from the edge toward the midrib, as in banana leaves (share of the segments that tear)
		lobes: 0,                 // blade: how far the two sides of its base reach back past where it attaches (share of the length), for heart and arrow shapes
		angle: level_type === 'tube' ? 5 : 30,
		angle_random: 10,
		angle_falloff: 0,         // closer to the parent's direction toward its tip (0 .. 1), for a rounded top
		lift: 0,                  // feather children: raised out of the parent's plane (degrees), making a V with their pair
		lift_tip: 0,              // the same at the parent's tip (below 0 they hang)
		arrangement: 'spiral',
		gravity: 0,               // -1 floats up .. 1 droops
		wobble: 5,                // degrees of random bending per metre (small, quick)
		crooked: 0,               // how far it wanders off its line, in smooth bends (degrees)
		crooked_size: 0.4,        // metres from bend to bend
		twist: 0,                 // turns along its length
		strands: 1,               // tube: wound strands
		strand_twist: 1,          // tube: turns of the strands along the length
		ruffle: 0,                // blade: edge wave height (metres)
		ruffle_size: 8,           // blade: edge waves per metre
		segments: level_type === 'card' ? 4 : 12,
		sides: 6,
		spray: '',                // card: the plant file whose picture is on the cards
		bend_width: level_type === 'card' ? 35 : 0,   // card, blade: how far it bends round from its left to its right edge (degrees, the sides go down; below 0 up)
		bend_length: 0,           // card, blade: how far it bends from its base to its tip (degrees, the tip goes down)
		segments_across: 2,       // card, blade: subdivisions across it (segments: along it)
		face_sun: 0,              // card, blade: how far it turns its face up to the sun (0 as it grew .. 1 fully)
		roll_random: level_type === 'card' ? 25 : 0,   // card, and feather children: random turn about its own length (degrees)
		material: material,
		flutter: level_type === 'tube' ? 0.1 : 1,
		sink: 0,                  // children only: how far the base sinks into the parent (0 on its surface, 1 at its centre)
	};
}

// Fills in anything missing (older files, hand-written files) with the defaults.
export function upgradePlant( plant ) {
	const material = ( plant.levels && plant.levels[ 0 ] && plant.levels[ 0 ].material ) || 'new_material.json';
	const fresh = createPlant( plant.name || 'plant', material );
	const result = Object.assign( {}, fresh, plant );
	// older files: a tree setting (or, before that, cards) instead of the form
	if ( plant.form === undefined ) {
		const has_cards = ( plant.levels || [] ).some( ( level ) => level.type === 'card' );
		result.form = ( plant.tree === undefined ? has_cards : plant.tree ) ? 'tree' : 'small';
	}
	delete result.tree;
	result.sway = Object.assign( {}, fresh.sway, plant.sway || {} );
	result.shading = Object.assign( {}, fresh.shading, plant.shading || {} );
	result.levels = ( plant.levels || fresh.levels ).map( ( level ) => {
		const full = Object.assign( createPlantLevel( level.type || 'blade', material ), level );
		// older files: a droop of the sides (its slope at the edge) instead of the bend across a card
		if ( full.cup !== undefined ) {
			if ( level.bend_width === undefined ) {
				full.bend_width = Math.round( 2 * Math.atan( 2 * full.cup ) * 180 / Math.PI );
			}
			delete full.cup;
		}
		return full;
	} );
	return result;
}

// Variant v of a plant: the same plant with another seed.
export function plantVariant( plant, variant ) {
	return Object.assign( {}, plant, { seed: plant.seed + variant * 7919 } );
}

// The spray (a plant file) on a plant's cards, or '' when it has none. One per plant.
export function plantSprayFile( plant ) {
	const level = plant.levels.find( ( item ) => item.type === 'card' && item.spray );
	return level ? level.spray : '';
}

// Bushes and trees: they have the wind with gusts, cast shadows in the island and turn into
// impostors far away.
export function hasImpostor( plant ) {
	return plant.form === 'bush' || plant.form === 'tree';
}

// The plant materials a plant uses, in material number order.
export function plantMaterialFiles( plant ) {
	const files = [];
	for ( const level of plant.levels ) {
		if ( !files.includes( level.material ) && files.length < MAX_PLANT_MATERIALS ) {
			files.push( level.material );
		}
	}
	return files;
}

// Builds one LOD of a plant: walks the levels part by part, making each part's centre line and
// then its geometry, and placing its children along it.
// spray (measureSpray in plant_spray.js) gives the cards their outlines; without it cards are skipped.
// Each vertex (PLANT_VERTEX_FLOATS): [ 0 ] position xyz, material number + 4 x level
//                                          (+ 32 x ( picture + 1 ) on cards, + 256 x pivot number)
//                                    [ 1 ] normal xyz, place along its own part (0 .. 1)
//                                    [ 2 ] path length from the root, length along its own part,
//                                          place across a blade (-1 .. 1), random per part
//                                          (on blades packed with its age, see packLeaf)
//                                    [ 3 ] flutter direction xyz (the way a blade or card faces),
//                                          the level's flutter
//                                    [ 4 ] cards: the picture's right-hand direction xyz (tubes: the way
//                                          the tube runs, for the rings of a trunk; blades of bushes
//                                          and trees: the blob field's normal); how open
//                                          to the sky it is (1 outside the crown .. 0 deep inside)
// mesh.pivots (PLANT_PIVOT_FLOATS each): where a tree's limbs and branches swing from in the wind:
// [ 0 ] the joint xyz, the pivot number of the branch it grows on (0 = the trunk)
// [ 1 ] the way it points xyz, its length. Pivot 0 is unused: a part with pivot 0 only bends with
// the trunk. Every LOD has the same pivots, so the wind does not jump between them.
// On cards [ 1 ] is the blob field's normal and place along / across are the picture's coordinates.
export function buildPlantMesh( plant, lod, spray ) {
	const vertices = [];
	const indices = [];
	const materials = plantMaterialFiles( plant );
	// far LODs drop the smallest branch levels: the last tube level from LOD 3, the last two from
	// LOD 5 (blade levels are thinned instead, see keepEvery; level 0 always stays)
	const levels = plant.levels.slice( 0, MAX_LEVELS );
	const drop = lod >= 5 ? 2 : ( lod >= 3 ? 1 : 0 );
	for ( let d = 0; d < drop && levels.length > 1 && levels[ levels.length - 1 ].type === 'tube'; d++ ) {
		levels.pop();
	}
	const card_level = levels.findIndex( ( level ) => level.type === 'card' );
	const pivots = [ 0, 0, 0, 0, 0, 1, 0, 1 ];
	const bounds = { reach: 0.1, footprint: 0.05, height: 0.1 };
	// the vertices of tubes (first, end), for the soft normals at the end
	const tube_ranges = [];
	// the vertices of leaves (first, end, how many side by side, large: see the blob field), and the middles of the leaves on
	// each parent (for the blobs). Leaves are cards, and the blades of bushes and trees
	const leaf_ranges = [];
	const blade_blobs = hasImpostor( plant ) && plant.shading.blob_normals > 0;
	const bunches = {};
	if ( levels.length === 0 ) {
		return finish( vertices, indices, materials, bounds, pivots );
	}

	// the parts still to grow: level 0's roots first, each part adds its children
	const todo = [];
	const root_level = levels[ 0 ];
	const root_keep = keepEvery( root_level, lod, plant );
	for ( let i = 0; i < root_level.count; i++ ) {
		if ( i % root_keep !== 0 ) {
			continue;
		}
		const r = random3( plant.seed, 0, i );
		// spread over a disc (square root for an even spread), leaning out from its centre
		const spread_angle = root_level.type === 'card' ? ( i + r[ 0 ] * 0.4 ) * GOLDEN_ANGLE : r[ 0 ] * Math.PI * 2;
		const spread_distance = Math.sqrt( r[ 1 ] ) * root_level.base_spread;
		const base = [ Math.cos( spread_angle ) * spread_distance, 0, Math.sin( spread_angle ) * spread_distance ];
		let spread = r[ 2 ] * 2 - 1;
		if ( root_level.type === 'card' ) {
			// a few large cards (a bush) are spread evenly instead: round it by the golden angle, and
			// from upright to leaning, so there are no gaps from any side or from above
			spread = 2 * ( i + 0.5 ) / root_level.count - 1;
		}
		const tilt = ( root_level.angle + spread * root_level.angle_random ) * Math.PI / 180;
		// (a single tree leans toward its +z, so the island can turn it, e.g. to lean over the water)
		const heading = root_level.count > 1 ? spread_angle : ( hasImpostor( plant ) ? Math.PI * 0.5 : r[ 0 ] * Math.PI * 2 );
		const direction = [ Math.cos( heading ) * Math.sin( tilt ), Math.cos( tilt ), Math.sin( heading ) * Math.sin( tilt ) ];
		let root_side = [ -Math.sin( heading ), 0, Math.cos( heading ) ];
		if ( root_level.type === 'card' ) {
			// (Face sun only turns these about their own length, so the bush keeps its shape: without
			// any roll their faces are as far up as they get)
			const roll = ( random3( plant.seed + 57, 0, i )[ 0 ] * 2 - 1 ) * root_level.roll_random * ( 1 - root_level.face_sun ) * Math.PI / 180;
			root_side = add( scale( root_side, Math.cos( roll ) ), scale( cross( direction, root_side ), Math.sin( roll ) ) );
		}
		todo.push( { level: 0, id: i, base: base, direction: direction, side: root_side, path: 0, length_scale: 1, keep: root_keep, sunk: 0, pivot: 0, continues: false, parent_radius: 0, age: leanOf( direction ), luck: random3( plant.seed + 83, 0, i )[ 0 ], place: 1 } );
	}

	for ( let next_part = 0; next_part < todo.length; next_part++ ) {
		const part = todo[ next_part ];
		let level = levels[ part.level ];
		// the thick join is never thicker than most of the parent, or it would look like a knob
		if ( level.flare > 0 && part.parent_radius > 0 ) {
			const largest = Math.max( part.parent_radius * 0.75 / level.radius - 1, 0 );
			level = Object.assign( {}, level, { flare: Math.min( level.flare, largest ) } );
		}
		const r = random3( plant.seed, part.level + 1, part.id );
		// the part's whole length: what shows, plus the base sunk into its parent (part.sunk metres)
		// thinned cards get bigger to keep the fullness (large ones from the ground less, or the bush would grow)
		const thinned = level.type === 'card' ? Math.pow( part.keep, part.level === 0 ? 0.15 : 0.5 ) : 1;
		const visible = Math.max( 0.01, level.length * thinned * part.length_scale * ( 1 + ( r[ 0 ] * 2 - 1 ) * level.length_random ) );
		const length = visible + part.sunk;
		const segment_share = level.type === 'card' ? LOD_CARD_SEGMENTS[ lod ] : LOD_SEGMENTS[ lod ];
		const fewest = level.type === 'card' ? Math.min( 2, level.segments ) : 2;
		const segments = Math.max( fewest, Math.round( level.segments * segment_share ) );

		// 1. the centre line: step along the direction, bending it by gravity and wobble; the frame
		// (side, normal) is carried along each step, then turned by the twist. Every LOD walks it in
		// the same steps, or the whole plant would shift when the LOD changes
		const line_steps = Math.max( segments, Math.round( level.segments ) );
		const line_points = [];
		const line_tangents = [];
		const line_sides = [];
		let point = part.base.slice();
		let direction = normalize( part.direction );
		let side = normalize( reject( part.side, direction ) );
		const step = length / line_steps;
		for ( let s = 0; s <= line_steps; s++ ) {
			const t = s / line_steps;
			const turn = level.twist * t * Math.PI * 2;
			const normal = cross( direction, side );
			// crooked: smooth noise turns the way it runs here to the sides, without changing where
			// the whole part is headed, so it wanders about its line as real wood does. Straight at
			// the base, so it leaves its parent at the angle it was given
			let running = direction;
			if ( level.crooked > 0 ) {
				const place = t * length / Math.max( level.crooked_size, 0.01 );
				const amount = Math.min( place * 2, 1 ) * level.crooked * Math.PI / 180;
				const across = noise3( plant.seed + 71, place, part.id * 1.37, part.level * 9.1 ) + 0.5 * noise3( plant.seed + 72, place * 2.7, part.id * 1.37, part.level * 9.1 );
				const upward = noise3( plant.seed + 73, place, part.id * 1.37, part.level * 9.1 ) + 0.5 * noise3( plant.seed + 74, place * 2.7, part.id * 1.37, part.level * 9.1 );
				running = normalize( add( direction, add( scale( side, across * amount * 1.6 ), scale( normal, upward * amount * 1.6 ) ) ) );
			}
			const twisted_side = normalize( reject( add( scale( side, Math.cos( turn ) ), scale( normal, Math.sin( turn ) ) ), running ) );
			line_points.push( point.slice() );
			line_tangents.push( running );
			line_sides.push( twisted_side );
			if ( s === line_steps ) {
				break;
			}
			// gravity bends toward down (+) or up (-), more where the part is level
			const bend_amount = level.gravity * step * 0.9;
			let next = add( direction, [ 0, -bend_amount, 0 ] );
			// the bend along a card or blade: an even arc, away from its face
			if ( level.type !== 'tube' && level.bend_length !== 0 ) {
				const arc = level.bend_length * Math.PI / 180 / line_steps;
				next = add( next, add( scale( direction, Math.cos( arc ) - 1 ), scale( normal, Math.sin( arc ) ) ) );
			}
			// wobble: a random sideways bend per step, from the part's random numbers and the step
			const w = random3( plant.seed + 31, part.level * 1000 + s, part.id );
			const wobble = level.wobble * Math.PI / 180 * step;
			next = add( next, scale( side, ( w[ 0 ] * 2 - 1 ) * wobble ) );
			next = add( next, scale( normal, ( w[ 1 ] * 2 - 1 ) * wobble ) );
			const old_direction = direction;
			direction = normalize( next );
			// carry the side along (parallel transport: remove the part along the new direction)
			side = normalize( reject( side, direction ) );
			if ( length3( side ) < 0.5 ) {
				side = normalize( reject( cross( old_direction, [ 0, 1, 0 ] ), direction ) );
			}
			point = add( point, scale( level.crooked > 0 ? running : direction, step ) );
		}

		// this LOD's points along it (closer together near the base when it flares there)
		const places = [];
		const points = [];
		const tangents = [];
		const sides = [];
		for ( let s = 0; s <= segments; s++ ) {
			const crowding = levels[ part.level ].type === 'tube' && levels[ part.level ].flare > 0 ? 1.5 : 1;
			places.push( Math.pow( s / segments, crowding ) );
			const place = places[ s ] * line_steps;
			const before = Math.min( line_steps - 1, Math.floor( place ) );
			const f = place - before;
			const tangent = normalize( mix3( line_tangents[ before ], line_tangents[ before + 1 ], f ) );
			points.push( mix3( line_points[ before ], line_points[ before + 1 ], f ) );
			tangents.push( tangent );
			sides.push( normalize( reject( mix3( line_sides[ before ], line_sides[ before + 1 ], f ), tangent ) ) );
		}

		// a tree's limbs and branches (or fronds) swing from their joint. The twigs that carry cards
		// go along with their branch, and a tube that carries on from its parent's tip with its parent
		let pivot = part.pivot;
		const swings = card_level > 0 ? part.level <= card_level - 2 : hasImpostor( plant );
		if ( level.type === 'tube' && part.level > 0 && swings && !part.continues ) {
			const along_it = add( points[ segments ], scale( points[ 0 ], -1 ) );
			const pointing = normalize( along_it );
			pivot = pivots.length / PLANT_PIVOT_FLOATS;
			pivots.push( points[ 0 ][ 0 ], points[ 0 ][ 1 ], points[ 0 ][ 2 ], part.pivot, pointing[ 0 ], pointing[ 1 ], pointing[ 2 ], length3( along_it ) );
		}

		// 2. the geometry
		// the material number, with the level above it (material + 4 x level: plant.wgsl darkens
		// deeper levels, as the inside of a bush)
		let material = Math.max( 0, materials.indexOf( level.material ) ) + part.level * 4 + pivot * 256;
		const random = level.type === 'blade' ? packLeaf( r[ 1 ], part.age, part.luck, part.place ) : r[ 1 ];
		const width_scale = Math.sqrt( part.keep );   // thinned blades get wider to keep the fullness
		// far LODs of a tree leave out the thin branches (their cards stay where they are): the
		// twigs holding the cards from LOD 2, the branches holding the twigs from LOD 4
		const steps_to_cards = card_level - part.level;
		const hidden = card_level > 0 && part.level > 0 && ( ( lod >= 2 && steps_to_cards === 1 ) || ( lod >= 4 && steps_to_cards === 2 ) );
		if ( level.type === 'tube' && hidden ) {
			// (no geometry)
		} else if ( level.type === 'tube' ) {
			const tube_first = vertices.length / PLANT_VERTEX_FLOATS;
			const strand_count = lod >= 3 ? 1 : Math.max( 1, Math.round( level.strands ) );
			const ring = Math.max( 3, Math.round( level.sides * LOD_SIDES[ lod ] ) );
			// one strand carries the whole radius; several share it (each thinner, wound round the line)
			const strand_radius = level.radius * ( strand_count > 1 ? 0.6 : 1 ) * ( lod >= 3 && level.strands > 1 ? 1.3 : 1 );
			for ( let k = 0; k < strand_count; k++ ) {
				const first = vertices.length / PLANT_VERTEX_FLOATS;
				// the radius at a place along the tube and an angle round it: the profile, made uneven
				// by noise on the tube's surface: more so at a trunk's foot, as its roots, and not where a
				// branch joins its parent, or its base would stick out of the other side
				const start = part.sunk / length;
				const uneven = level.lumps > 0 && lod < 4;
				const shaped = uneven || level.bulge !== 0 || level.flare !== 0;
				const lump_size = Math.max( level.lump_size, 0.02 );
				const radiusAt = ( t, a ) => {
					const radius = strand_radius * tubeProfile( level, t, start );
					if ( !uneven ) {
						return radius;
					}
					const x = Math.cos( a ) * level.radius / lump_size * 2.6 + part.id * 3.7;
					const y = Math.sin( a ) * level.radius / lump_size * 2.6 + part.level * 5.3;
					const z = t * length / ( lump_size * 2 ) + random * 50;
					const noise = noise3( plant.seed, x, y, z ) + 0.5 * noise3( plant.seed + 9, x * 2.3, y * 2.3, z * 2.3 );
					// (an open top keeps its rim round, or its lip would not fit)
					const amount = level.lumps * ( part.level === 0 ? 1 + flareAt( level, t, start ) : Math.min( Math.max( t - start, 0 ) * 8, 1 ) ) * ( level.open_top ? 1 - t : 1 );
					return radius * Math.max( 1 + amount * noise, 0.3 );
				};
				for ( let s = 0; s <= segments; s++ ) {
					const t = places[ s ];
					const normal_axis = cross( tangents[ s ], sides[ s ] );
					// the strand's centre: round the centre line, turning along it
					let centre = points[ s ];
					if ( strand_count > 1 ) {
						const around = k / strand_count * Math.PI * 2 + level.strand_twist * t * Math.PI * 2;
						const offset = level.radius * 0.55 * ( 1 - ( 1 - level.taper ) * t );
						centre = add( centre, add( scale( sides[ s ], Math.cos( around ) * offset ), scale( normal_axis, Math.sin( around ) * offset ) ) );
					}
					for ( let j = 0; j <= ring; j++ ) {
						const a = j / ring * Math.PI * 2;
						// flattened: an oval, thinner across the normal axis (its normal leans the other way)
						const thin = 1 - Math.min( level.flatness, 0.9 );
						const out = add( scale( sides[ s ], Math.cos( a ) ), scale( normal_axis, Math.sin( a ) * thin ) );
						let out_normal = normalize( add( scale( sides[ s ], Math.cos( a ) * thin ), scale( normal_axis, Math.sin( a ) ) ) );
						const radius = radiusAt( t, a );
						if ( shaped ) {
							// lean the normal by how the radius changes along the tube and round it
							const widening = ( radiusAt( t + 0.01, a ) - radiusAt( t - 0.01, a ) ) / ( 0.02 * length );
							const turning = ( radiusAt( t, a + 0.1 ) - radiusAt( t, a - 0.1 ) ) / ( 0.2 * Math.max( radius, 1e-4 ) );
							const round = add( scale( sides[ s ], -Math.sin( a ) ), scale( normal_axis, Math.cos( a ) ) );
							out_normal = normalize( add( out_normal, add( scale( tangents[ s ], -widening ), scale( round, -turning ) ) ) );
						}
						const position = add( centre, scale( out, radius ) );
						pushVertex( vertices, position, material, out_normal, t, part.path + length * t, length * t, 0, random, [ 0, 0, 0 ], level.flutter, tangents[ s ], 1 );
						bounds.reach = Math.max( bounds.reach, length3( position ) );
						bounds.height = Math.max( bounds.height, position[ 1 ] );
					}
				}
				for ( let s = 0; s < segments; s++ ) {
					for ( let j = 0; j < ring; j++ ) {
						const a = first + s * ( ring + 1 ) + j;
						const b = a + ring + 1;
						indices.push( a, b, a + 1, a + 1, b, b + 1 );
					}
				}
				// the end: a rounded tip, or (open top) a rolled lip and a dark throat
				const tip_radius = strand_radius * tubeProfile( level, 1, part.sunk / length );
				const tangent = tangents[ segments ];
				let tip_centre = points[ segments ];
				if ( strand_count > 1 ) {
					const normal_axis = cross( tangent, sides[ segments ] );
					const around = k / strand_count * Math.PI * 2 + level.strand_twist * Math.PI * 2;
					const offset = level.radius * 0.55 * level.taper;
					tip_centre = add( tip_centre, add( scale( sides[ segments ], Math.cos( around ) * offset ), scale( normal_axis, Math.sin( around ) * offset ) ) );
				}
				let rim = first + segments * ( ring + 1 );
				if ( level.open_top ) {
					// Open top: the wall has a thickness. A rounded lip rolls over from the outside of
					// the last ring to the inside (half a circle, its normals turning from outward,
					// through up, to inward), an inner wall runs down the throat (normals facing the
					// middle), and a fan closes its bottom. across goes from 0 on the lip to -2 at the
					// bottom, so plant.wgsl darkens the throat deeper in.
					const wall = tip_radius * 0.2;
					const depth = tip_radius * 1.5;
					const lip_steps = lod >= 2 ? 2 : 3;
					const normal_axis = cross( tangent, sides[ segments ] );
					const thin = 1 - Math.min( level.flatness, 0.9 );
					// rings after the rim: the lip (angle 0 is the outside, PI the inside), then the
					// bottom of the inner wall
					const rings = [];
					for ( let step = 1; step <= lip_steps; step++ ) {
						const angle = step / lip_steps * Math.PI;
						rings.push( { radius: tip_radius - wall + wall * Math.cos( angle ), height: wall * Math.sin( angle ), turn: Math.cos( angle ), lift: Math.sin( angle ), across: step === lip_steps ? -1 : 0 } );
					}
					rings.push( { radius: tip_radius - wall * 2, height: -depth, turn: -1, lift: 0, across: -2 } );
					for ( const lip of rings ) {
						const ring_first = vertices.length / PLANT_VERTEX_FLOATS;
						for ( let j = 0; j <= ring; j++ ) {
							const a = j / ring * Math.PI * 2;
							const out = add( scale( sides[ segments ], Math.cos( a ) ), scale( normal_axis, Math.sin( a ) * thin ) );
							const out_normal = normalize( add( scale( sides[ segments ], Math.cos( a ) * thin ), scale( normal_axis, Math.sin( a ) ) ) );
							const position = add( add( tip_centre, scale( out, lip.radius ) ), scale( tangent, lip.height ) );
							const normal = normalize( add( scale( out_normal, lip.turn ), scale( tangent, lip.lift ) ) );
							pushVertex( vertices, position, material, normal, 1, part.path + length, length, lip.across, random, [ 0, 0, 0 ], level.flutter );
						}
						for ( let j = 0; j < ring; j++ ) {
							indices.push( rim + j, ring_first + j, rim + j + 1, rim + j + 1, ring_first + j, ring_first + j + 1 );
						}
						rim = ring_first;
					}
					// the bottom of the throat, facing up
					const centre_index = vertices.length / PLANT_VERTEX_FLOATS;
					const bottom = add( tip_centre, scale( tangent, -depth ) );
					pushVertex( vertices, bottom, material, tangent, 1, part.path + length, length, -2, random, [ 0, 0, 0 ], level.flutter );
					for ( let j = 0; j < ring; j++ ) {
						indices.push( rim + j, centre_index, rim + j + 1 );
					}
				} else {
					// rounded tip: a fan to one vertex just past the end
					const centre_index = vertices.length / PLANT_VERTEX_FLOATS;
					const cap = add( tip_centre, scale( tangent, tip_radius * 0.7 ) );
					pushVertex( vertices, cap, material, tangent, 1, part.path + length, length, 0, random, [ 0, 0, 0 ], level.flutter );
					for ( let j = 0; j < ring; j++ ) {
						indices.push( rim + j, centre_index, rim + j + 1 );
					}
				}
			}
			tube_ranges.push( [ tube_first, vertices.length / PLANT_VERTEX_FLOATS ] );
		} else if ( level.type === 'card' ) {
			// card: a grid along the centre line, cut to the outline of its spray picture (from the left
			// to the right edge in every row), bent round across its width. Mirrored at random.
			if ( !spray ) {
				continue;
			}
			const picture = Math.floor( r[ 2 ] * spray.outlines.length ) % spray.outlines.length;
			const outline = spray.outlines[ picture ];
			const mirror = r[ 1 ] < 0.5 ? -1 : 1;
			const half_width = length * spray.half_width / spray.height;
			material += 32 * ( picture + 1 );
			const first = vertices.length / PLANT_VERTEX_FLOATS;
			const rows = outline.length;
			const columns = Math.max( Math.min( 2, level.segments_across ), Math.round( level.segments_across * segment_share ) );
			const half_bend = level.bend_width * 0.5 * Math.PI / 180;
			for ( let s = 0; s <= segments; s++ ) {
				const t = s / segments;
				// the widest the picture gets between the rows before and after this one, so the
				// straight edges between card rows never cut into the leaves
				let left = 1;
				let right = -1;
				const from_row = Math.max( 0, Math.floor( ( s - 1 ) / segments * rows ) );
				const to_row = Math.min( rows - 1, Math.floor( ( s + 1 ) / segments * rows ) );
				for ( let row = from_row; row <= to_row; row++ ) {
					left = Math.min( left, outline[ row ][ 0 ] );
					right = Math.max( right, outline[ row ][ 1 ] );
				}
				if ( left > right ) {
					left = 0;
					right = 0;
				}
				const normal = cross( sides[ s ], tangents[ s ] );
				for ( let j = 0; j <= columns; j++ ) {
					const across = left + ( right - left ) * j / columns;
					const x = across * mirror;
					const arc = bendAcross( x, half_width, half_bend );
					const angle = arc.angle;
					const position = add( add( points[ s ], scale( sides[ s ], arc.sideways ) ), scale( normal, -arc.down ) );
					const face = add( scale( normal, Math.cos( angle ) ), scale( sides[ s ], Math.sin( angle ) ) );
					const picture_right = scale( add( scale( sides[ s ], Math.cos( angle ) ), scale( normal, -Math.sin( angle ) ) ), mirror );
					pushVertex( vertices, position, material, face, t, part.path + length * t, length * t, across, random, face, level.flutter, picture_right, 1 );
					bounds.reach = Math.max( bounds.reach, length3( position ) );
					bounds.height = Math.max( bounds.height, position[ 1 ] );
				}
			}
			for ( let s = 0; s < segments; s++ ) {
				for ( let j = 0; j < columns; j++ ) {
					const a = first + s * ( columns + 1 ) + j;
					const b = a + columns + 1;
					indices.push( a, b, a + 1, a + 1, b, b + 1 );
				}
			}
			// (the large cards of a bush read the blob field at every vertex, small ones once per row)
			leaf_ranges.push( [ first, vertices.length / PLANT_VERTEX_FLOATS, columns + 1, part.level === 0 ] );
			// its middle, with the other cards on the same parent
			const bunch = Math.floor( part.id / 64 );
			if ( !bunches[ bunch ] ) {
				bunches[ bunch ] = [];
			}
			bunches[ bunch ].push( { middle: points[ Math.round( segments / 2 ) ], size: length * 0.5 } );
		} else {
			// blade: columns across it (with a fold down the middle at the near LODs), wavy edges
			// (fewer from the next LODs on, but one that is bent across, torn or has lobes keeps its middle until LOD 3)
			const flat_from = plant.form === 'bush' ? 1 : 2;
			let strips = level.segments_across;
			if ( lod >= flat_from ) {
				strips = ( level.bend_width !== 0 || level.lobes > 0 || level.tears > 0 ) && lod < 3 ? Math.min( 2, strips ) : 1;
			}
			const columns = [];
			for ( let j = 0; j <= strips; j++ ) {
				columns.push( -1 + 2 * j / strips );
			}
			const half_bend = level.bend_width * 0.5 * Math.PI / 180;
			const ruffle = lod >= 3 ? 0 : level.ruffle;
			const first = vertices.length / PLANT_VERTEX_FLOATS;
			// the rows across the leaf, base to tip. A torn row is there twice: the end of the piece
			// before the tear, and the start of the piece after it. Per side (left, right): gap = how far
			// its edge moves along the leaf, sag = how far this piece hangs (x half the width)
			const rows = [];
			let sag = [ 0, 0 ];
			for ( let s = 0; s <= segments; s++ ) {
				const place = Math.round( s / segments * level.segments );   // the same tears in every LOD
				const chance = random3( plant.seed + 91, part.id, place );
				const amount = random3( plant.seed + 92, part.id, place );
				const torn = [ 0, 1 ].map( ( side ) => lod < 3 && s > 0 && s < segments && chance[ side ] < level.tears );
				if ( torn[ 0 ] || torn[ 1 ] ) {
					const gap = torn.map( ( is_torn ) => is_torn ? ( 0.1 + 0.25 * amount[ 2 ] ) / level.segments : 0 );
					rows.push( { s: s, gap: [ -gap[ 0 ], -gap[ 1 ] ], sag: sag } );
					sag = sag.map( ( old, side ) => torn[ side ] ? amount[ side ] * 0.55 : old );
					rows.push( { s: s, gap: gap, sag: sag, after_tear: true } );
				} else {
					rows.push( { s: s, gap: [ 0, 0 ], sag: sag } );
				}
			}
			for ( const row of rows ) {
				const s = row.s;
				const t = s / segments;
				const half_width = level.width * 0.5 * width_scale * bladeProfile( t, level.width_peak, level.base_width );
				const normal = cross( sides[ s ], tangents[ s ] );
				const wave = Math.sin( ( length * t * level.ruffle_size + r[ 1 ] * 4 ) * Math.PI * 2 );
				for ( const across of columns ) {
					const edge = Math.abs( across );
					// the fold lifts the edges a little; the ruffle waves them up and down
					const lift = edge * ( half_width * 0.25 + ruffle * wave * ( 0.3 + 0.7 * t ) * ( across > 0 ? 1 : -1 ) );
					const arc = bendAcross( across, half_width, half_bend );
					// the lobes: the base swept back, most at the edges, less and less toward the tip
					const side = across > 0 ? 1 : 0;
					const back = level.lobes * length * edge * ( 1 - t ) * ( 1 - t ) - row.gap[ side ] * length * edge;
					const position = add( add( add( points[ s ], scale( sides[ s ], arc.sideways ) ), scale( normal, lift - arc.down - row.sag[ side ] * half_width * edge * edge ) ), scale( tangents[ s ], -back ) );
					const bent_normal = normalize( add( scale( normal, Math.cos( arc.angle ) ), scale( sides[ s ], Math.sin( arc.angle ) - across * 0.25 ) ) );
					pushVertex( vertices, position, material, bent_normal, t, part.path + length * t, length * t, across, random, normal, level.flutter );
					bounds.reach = Math.max( bounds.reach, length3( position ) );
					bounds.height = Math.max( bounds.height, position[ 1 ] );
				}
			}
			const across_count = columns.length;
			for ( let r = 0; r < rows.length - 1; r++ ) {
				if ( rows[ r + 1 ].after_tear ) {
					continue;   // the tear itself
				}
				for ( let j = 0; j < across_count - 1; j++ ) {
					const a = first + r * across_count + j;
					const b = a + across_count;
					indices.push( a, b, a + 1, a + 1, b, b + 1 );
				}
			}
			if ( blade_blobs ) {
				leaf_ranges.push( [ first, vertices.length / PLANT_VERTEX_FLOATS, across_count, false ] );
				const bunch = Math.floor( part.id / 64 );
				if ( !bunches[ bunch ] ) {
					bunches[ bunch ] = [];
				}
				bunches[ bunch ].push( { middle: points[ Math.round( segments / 2 ) ], size: length * 0.5 } );
			}
		}
		if ( part.level === 0 ) {
			const base_size = level.type === 'tube' ? level.radius : level.width * 0.5;
			bounds.footprint = Math.max( bounds.footprint, Math.hypot( part.base[ 0 ], part.base[ 2 ] ) + base_size );
		}

		// 3. the children: spread along this part, going round it by the arrangement
		const child_index = part.level + 1;
		if ( child_index >= levels.length ) {
			continue;
		}
		const child = levels[ child_index ];
		const keep = keepEvery( child, lod, plant );
		for ( let i = 0; i < child.count; i++ ) {
			// (feather children are thinned in pairs, or one side would go)
			if ( ( child.arrangement === 'feather' ? Math.floor( i / 2 ) : i ) % keep !== 0 ) {
				continue;
			}
			const id = part.id * 64 + i;
			const c = random3( plant.seed, child_index + 10, id );
			// where along the parent: evenly spread from .. to, nudged a little
			let along = child.from + ( child.to - child.from ) * Math.min( 1, Math.max( 0, ( i + 0.5 + ( c[ 0 ] - 0.5 ) * 0.6 ) / child.count ) );
			if ( child.arrangement === 'feather' ) {
				// left and right in pairs, in the parent's plane, each lying in that plane too (so its
				// own feather children carry on in it), turned a little about its length at random
				const pair = Math.floor( i / 2 );
				const pairs = Math.ceil( child.count / 2 );
				along = child.from + ( child.to - child.from ) * ( pair + 0.5 + ( c[ 0 ] - 0.5 ) * 0.3 ) / pairs;
			}
			// gathered: they sit closer to the end, but keep the angle and length of their old place
			const place = along + ( child.to - along ) * child.gather;
			// from / to count along the visible length (past any base sunk into this part's parent)
			const along_whole = ( part.sunk + place * visible ) / length;
			const s_float = along_whole * line_steps;
			const s = Math.min( line_steps - 1, Math.floor( s_float ) );
			const f = s_float - s;
			const at = mix3( line_points[ s ], line_points[ s + 1 ], f );
			const tangent = normalize( mix3( line_tangents[ s ], line_tangents[ s + 1 ], f ) );
			const parent_side = normalize( reject( mix3( line_sides[ s ], line_sides[ s + 1 ], f ), tangent ) );
			const parent_normal = cross( tangent, parent_side );
			// round the parent: golden angle, left / right, or left / right in the parent's plane
			let around = 0;
			if ( child.arrangement === 'spiral' ) {
				around = i * GOLDEN_ANGLE + c[ 1 ] * 0.4;
			} else if ( child.arrangement === 'alternate' ) {
				around = ( i % 2 ) * Math.PI + ( c[ 1 ] - 0.5 ) * 0.4;
			} else {
				around = ( i % 2 ) * Math.PI;
			}
			const in_plane = child.arrangement === 'flat' || child.arrangement === 'feather';
			const out = in_plane ? scale( parent_side, Math.cos( around ) ) : add( scale( parent_side, Math.cos( around ) ), scale( parent_normal, Math.sin( around ) ) );
			const angle = ( child.angle * ( 1 - child.angle_falloff * along ) + ( c[ 2 ] * 2 - 1 ) * child.angle_random ) * Math.PI / 180;
			// feather children can be raised out of the parent's plane, by an angle that changes along it
			let raised = out;
			let plane_normal = parent_normal;
			if ( child.arrangement === 'feather' ) {
				const lift = ( child.lift + ( child.lift_tip - child.lift ) * along ) * Math.PI / 180;
				raised = add( scale( out, Math.cos( lift ) ), scale( parent_normal, Math.sin( lift ) ) );
				plane_normal = add( scale( parent_normal, Math.cos( lift ) ), scale( out, -Math.sin( lift ) ) );
			}
			let direction = normalize( add( scale( tangent, Math.cos( angle ) ), scale( raised, Math.sin( angle ) ) ) );
			// a blade lies with its face toward the parent's axis; a flat child keeps the parent's plane
			let child_side = child.arrangement === 'flat' ? parent_normal : normalize( cross( direction, out ) );
			if ( child.arrangement === 'feather' ) {
				child_side = normalize( cross( direction, plane_normal ) );
			}
			// a card lies flat, its face to the sky (sprays of leaves turn to the light)
			if ( child.type === 'card' ) {
				const level_side = cross( direction, [ 0, 1, 0 ] );
				child_side = length3( level_side ) > 0.05 ? normalize( level_side ) : child_side;
			}
			if ( child.type === 'card' || child.arrangement === 'feather' ) {
				const roll = ( random3( plant.seed + 57, child_index, id )[ 0 ] * 2 - 1 ) * child.roll_random * Math.PI / 180;
				child_side = add( scale( child_side, Math.cos( roll ) ), scale( cross( direction, child_side ), Math.sin( roll ) ) );
			}
			// Face sun: leaves swing about where they join until their face points up. The face and
			// straight up span the plane they swing in; the part of each axis in that plane turns
			if ( child.face_sun > 0 && child.type !== 'tube' ) {
				let face = cross( child_side, direction );
				if ( face[ 1 ] < 0 ) {
					child_side = scale( child_side, -1 );
					face = scale( face, -1 );
				}
				const toward_up = reject( [ 0, 1, 0 ], face );
				if ( length3( toward_up ) > 1e-3 ) {
					const across = normalize( toward_up );
					const swing = Math.acos( Math.min( face[ 1 ], 1 ) ) * child.face_sun;
					const turn = ( v ) => {
						const along_face = dot( v, face );
						const along_across = dot( v, across );
						const turned = add( scale( face, along_face * Math.cos( swing ) - along_across * Math.sin( swing ) ), scale( across, along_face * Math.sin( swing ) + along_across * Math.cos( swing ) ) );
						return add( add( v, scale( add( scale( face, along_face ), scale( across, along_across ) ), -1 ) ), turned );
					};
					direction = turn( direction );
					child_side = turn( child_side );
				}
			}
			// the child starts on this part's surface, then sinks back along its own direction: sink 1
			// reaches this part's centre line (the radius over the sine of the angle it leaves at,
			// capped at 4 radii for shallow angles). It grows longer by the same amount, so its tip
			// stays where it was.
			const parent_radius = level.type === 'tube' ? level.radius * tubeProfile( level, along_whole, part.sunk / length ) : 0;
			const sunk = child.sink * parent_radius / Math.max( Math.sin( angle ), 0.25 );
			let start = add( add( at, scale( out, parent_radius ) ), scale( direction, -sunk ) );
			// a single child from the very tip carries on from the middle of it (a palm's green sleeve
			// on its trunk)
			const continues = child.type === 'tube' && child.count === 1 && child.from >= 1;
			if ( continues ) {
				start = add( at, scale( direction, -sunk ) );
			}
			// how old it is (for the drying of the leaves): fronds and stems by how far they lean, as new
			// ones grow up from the middle and sink with the years. The leaflets of a frond, and the
			// one leaf on a stem, share the age and the luck of what they grow on
			const own_age = child.arrangement !== 'feather' && child.count > 1;
			todo.push( {
				age: own_age ? leanOf( direction ) : part.age,
				luck: own_age ? random3( plant.seed + 83, child_index, id )[ 0 ] : part.luck,
				place: child.arrangement === 'feather' ? along : 1,
				level: child_index,
				id: id,
				base: start,
				direction: direction,
				side: child_side,
				path: part.path + length * along_whole,
				length_scale: 1 - child.length_falloff * ( along < child.length_peak ? 1 - along / child.length_peak : ( along - child.length_peak ) / Math.max( 1 - child.length_peak, 0.01 ) ),
				keep: keep,
				sunk: sunk,
				pivot: pivot,
				continues: continues,
				parent_radius: parent_radius,
			} );
		}
	}

	// 4. the blob field: one soft ball per bunch of cards, in the middle of them and about as big as
	// the bunch. The field at a point is the sum of the balls, each fading as exp( -distance^2 /
	// radius^2 ); its slope points out of the leaves, so it is the normal of the melted-together
	// shape. How much of the field is still left a step further out tells how deep inside a leaf is.
	const balls = Object.values( bunches ).map( ( cards ) => {
		let centre = [ 0, 0, 0 ];
		for ( const card of cards ) {
			centre = add( centre, scale( card.middle, 1 / cards.length ) );
		}
		let radius = 0;
		for ( const card of cards ) {
			radius = Math.max( radius, length3( add( card.middle, scale( centre, -1 ) ) ) + card.size );
		}
		return { centre: centre, radius: radius * plant.shading.blob_size };
	} );
	const field = ( p, near_balls ) => {
		let total = 0;
		let x = 0;
		let y = 0;
		let z = 0;
		for ( const ball of near_balls ) {
			const dx = p[ 0 ] - ball.centre[ 0 ];
			const dy = p[ 1 ] - ball.centre[ 1 ];
			const dz = p[ 2 ] - ball.centre[ 2 ];
			const q = ( dx * dx + dy * dy + dz * dz ) / ( ball.radius * ball.radius );
			if ( q > 5 ) {
				continue;
			}
			const w = Math.exp( -q );
			const slope = w / ball.radius;
			total += w;
			x += dx * slope;
			y += dy * slope;
			z += dz * slope;
		}
		return { total: total, out: [ x, y, z ] };
	};
	const mean_radius = balls.reduce( ( sum, ball ) => sum + ball.radius, 0 ) / Math.max( balls.length, 1 );
	for ( const [ range_first, range_end, columns, large ] of leaf_ranges ) {
		// only the balls that can reach this leaf (its middle row's middle, give or take its size)
		const middle_row = Math.floor( ( range_end - range_first ) / columns / 2 );
		const m = ( range_first + middle_row * columns + ( columns >> 1 ) ) * PLANT_VERTEX_FLOATS;
		const near_balls = balls.filter( ( ball ) => {
			const dx = vertices[ m ] - ball.centre[ 0 ];
			const dy = vertices[ m + 1 ] - ball.centre[ 1 ];
			const dz = vertices[ m + 2 ] - ball.centre[ 2 ];
			const reach = ball.radius * 2.24 + mean_radius * 2;   // 2.24 = square root of 5, where the ball ends
			return dx * dx + dy * dy + dz * dz < reach * reach;
		} );
		// small leaves: worked out in the middle of each row and shared by the whole row. Large
		// cards: at every vertex, so each one shades as a piece of the ball
		const shared_by = large ? 1 : columns;
		for ( let v = range_first; v < range_end; v += shared_by ) {
			const middle = ( v + ( shared_by >> 1 ) ) * PLANT_VERTEX_FLOATS;
			const p = [ vertices[ middle ], vertices[ middle + 1 ], vertices[ middle + 2 ] ];
			const here = field( p, near_balls );
			const normal = normalize( here.out );
			const further = field( add( p, scale( normal, mean_radius ) ), near_balls );
			const open = 1 - Math.min( 1, further.total / Math.max( here.total, 1e-4 ) );
			for ( let j = 0; j < shared_by; j++ ) {
				const o = ( v + j ) * PLANT_VERTEX_FLOATS;
				// cards keep it as their normal; blades have their own there, so they keep it in the
				// picture's direction, which they do not use
				const place = vertices[ o + 3 ] % 256 >= 32 ? 4 : 16;
				vertices[ o + place ] = normal[ 0 ];
				vertices[ o + place + 1 ] = normal[ 1 ];
				vertices[ o + place + 2 ] = normal[ 2 ];
				vertices[ o + 19 ] = open;
			}
		}
	}

	// 5. soft normals: each tube vertex's normal bent toward the direction out from the middle of
	// the plant, so the clump shades as one rounded shape instead of many dark-sided cylinders.
	// Near the middle that direction is unreliable (it could point back into a branch), so the bend
	// fades out within a quarter of the plant's reach from it. Tubes have no cap where they join
	// their parent, so nothing there gets bent inward.
	const soft = plant.shading.soft_normals;
	if ( soft > 0 ) {
		const middle = [ 0, bounds.height * 0.4, 0 ];
		const near = Math.max( bounds.reach * 0.25, 1e-3 );
		for ( const [ range_first, range_end ] of tube_ranges ) {
			for ( let v = range_first; v < range_end; v++ ) {
				const o = v * PLANT_VERTEX_FLOATS;
				const offset = [ vertices[ o ] - middle[ 0 ], vertices[ o + 1 ] - middle[ 1 ], vertices[ o + 2 ] - middle[ 2 ] ];
				const distance = length3( offset );
				if ( distance < 1e-5 ) {
					continue;
				}
				const amount = soft * Math.min( distance / near, 1 );
				const normal = [ vertices[ o + 4 ], vertices[ o + 5 ], vertices[ o + 6 ] ];
				const bent = normalize( add( scale( normal, 1 - amount ), scale( offset, amount / distance ) ) );
				vertices[ o + 4 ] = bent[ 0 ];
				vertices[ o + 5 ] = bent[ 1 ];
				vertices[ o + 6 ] = bent[ 2 ];
			}
		}
	}
	return finish( vertices, indices, materials, bounds, pivots );
}

// How many of a level's parts the LOD keeps: all of them near, then every 2nd, 4th, 8th blade
// (cards one LOD sooner; tubes are kept: they carry the plant's shape).
function keepEvery( level, lod, plant ) {
	// the leaves of bushes: every 2nd from LOD 2, as there are so many bushes
	if ( level.type === 'blade' && plant.form === 'bush' ) {
		return lod < 2 ? 1 : 1 << ( lod - 1 );
	}
	if ( level.type === 'card' ) {
		// (a bush has only a few large cards: it keeps them all until its impostor takes over)
		const thin_from = plant.form === 'bush' ? 3 : 2;
		return lod < thin_from ? 1 : 1 << ( lod - thin_from + 1 );
	}
	if ( level.type !== 'blade' || lod < 3 || level.count < 4 ) {
		return 1;
	}
	return 1 << Math.min( lod - 2, 3 );
}

// Tube radius along its length, as a share of its radius: the taper, the bulge and the flare. start:
// where it comes out of its parent (0 .. 1 along it).
function tubeProfile( level, t, start ) {
	const distance = ( t - level.bulge_at ) / Math.max( level.bulge_size, 0.01 );
	return ( 1 - ( 1 - level.taper ) * t ) * ( 1 + level.bulge * Math.exp( -distance * distance ) ) * ( 1 + flareAt( level, t, start ) );
}

// The flare: thickest where the tube comes out of its parent, falling off quickly, then slowly.
function flareAt( level, t, start ) {
	return level.flare * Math.exp( -3 * Math.max( t - start, 0 ) / Math.max( level.flare_size, 0.01 ) );
}

// The bend across a card or blade: an arc as long as the part is wide. x: the place across it
// (-1 .. 1), half_bend: the angle at its edges. Gives how far round the arc that place is, how far
// to the side, and how far down.
function bendAcross( x, half_width, half_bend ) {
	if ( Math.abs( half_bend ) < 0.01 ) {
		return { angle: 0, sideways: x * half_width, down: 0 };
	}
	const angle = x * half_bend;
	const radius = half_width / half_bend;
	return { angle: angle, sideways: radius * Math.sin( angle ), down: radius * ( 1 - Math.cos( angle ) ) };
}

// Blade width along its length: 0 at both ends, 1 at its widest (at `peak`).
// base: starts this wide instead, and widens evenly up to there.
function bladeProfile( t, peak, base ) {
	const p = Math.min( 0.95, Math.max( 0.05, peak ) );
	if ( base > 0 && t < p ) {
		return base + ( 1 - base ) * t / p;
	}
	const x = t < p ? t / p * 0.5 : 0.5 + ( t - p ) / ( 1 - p ) * 0.5;
	return Math.pow( Math.sin( Math.PI * x ), 0.7 ) * ( t < 0.999 ? 1 : 0.15 ) + ( t < 0.02 ? 0.25 : 0 );
}

// How far a direction leans from straight up: 0 upright .. 1 level or hanging.
function leanOf( direction ) {
	return Math.min( Math.acos( Math.min( Math.max( direction[ 1 ], -1 ), 1 ) ) / ( Math.PI * 0.5 ), 1 );
}

// A leaf's random number (0 .. 1), age, luck and place along its frond in one number: the whole part
// holds the last three in 16 steps each. Read back by leaf_facts in plant/plant_albedo.wgsl.
function packLeaf( random, age, luck, place ) {
	const steps = ( v ) => Math.round( Math.min( Math.max( v, 0 ), 1 ) * 15 );
	return steps( age ) + steps( luck ) * 16 + steps( place ) * 256 + Math.min( random, 0.999 );
}

function pushVertex( vertices, position, material, normal, along, path, local, across, random, flutter_dir, flutter, right, open ) {
	vertices.push(
		position[ 0 ], position[ 1 ], position[ 2 ], material,
		normal[ 0 ], normal[ 1 ], normal[ 2 ], along,
		path, local, across, random,
		flutter_dir[ 0 ], flutter_dir[ 1 ], flutter_dir[ 2 ], flutter,
		right ? right[ 0 ] : 0, right ? right[ 1 ] : 0, right ? right[ 2 ] : 0, right ? open : 1,
	);
}

function finish( vertices, indices, materials, bounds, pivots ) {
	return {
		vertices: new Float32Array( vertices ),
		indices: new Uint32Array( indices ),
		vertex_count: vertices.length / PLANT_VERTEX_FLOATS,
		index_count: indices.length,
		materials: materials,
		pivots: new Float32Array( pivots ),
		reach: bounds.reach,
		footprint: Math.max( bounds.footprint, 0.05 ),
		height: bounds.height,
	};
}

// Smooth noise, -1 .. 1: a random number at every whole point, blended between them.
function noise3( seed, x, y, z ) {
	const cell = [ Math.floor( x ), Math.floor( y ), Math.floor( z ) ];
	const blend = [ x - cell[ 0 ], y - cell[ 1 ], z - cell[ 2 ] ].map( ( f ) => f * f * ( 3 - 2 * f ) );
	let total = 0;
	for ( let corner = 0; corner < 8; corner++ ) {
		const i = corner & 1;
		const j = ( corner >> 1 ) & 1;
		const k = corner >> 2;
		const weight = ( i ? blend[ 0 ] : 1 - blend[ 0 ] ) * ( j ? blend[ 1 ] : 1 - blend[ 1 ] ) * ( k ? blend[ 2 ] : 1 - blend[ 2 ] );
		total += weight * random3( seed + ( cell[ 2 ] + k ) * 101, cell[ 0 ] + i, cell[ 1 ] + j )[ 0 ];
	}
	return total * 2 - 1;
}

// Three random numbers (0 .. 1) from a seed and two whole numbers (a small integer hash).
function random3( seed, a, b ) {
	let h = ( Math.imul( seed | 0, 0x9e3779b1 ) ^ Math.imul( a | 0, 0x85ebca6b ) ^ Math.imul( b | 0, 0xc2b2ae35 ) ) >>> 0;
	const result = [];
	for ( let i = 0; i < 3; i++ ) {
		h = Math.imul( h ^ ( h >>> 16 ), 0x7feb352d );
		h = Math.imul( h ^ ( h >>> 15 ), 0x846ca68b );
		h = ( h ^ ( h >>> 16 ) ) >>> 0;
		result.push( h / 4294967296 );
		h = ( h + 0x6d2b79f5 ) >>> 0;
	}
	return result;
}

function add( a, b ) {
	return [ a[ 0 ] + b[ 0 ], a[ 1 ] + b[ 1 ], a[ 2 ] + b[ 2 ] ];
}

function scale( a, s ) {
	return [ a[ 0 ] * s, a[ 1 ] * s, a[ 2 ] * s ];
}

function dot( a, b ) {
	return a[ 0 ] * b[ 0 ] + a[ 1 ] * b[ 1 ] + a[ 2 ] * b[ 2 ];
}

function cross( a, b ) {
	return [ a[ 1 ] * b[ 2 ] - a[ 2 ] * b[ 1 ], a[ 2 ] * b[ 0 ] - a[ 0 ] * b[ 2 ], a[ 0 ] * b[ 1 ] - a[ 1 ] * b[ 0 ] ];
}

function length3( a ) {
	return Math.sqrt( dot( a, a ) );
}

function normalize( a ) {
	const l = length3( a );
	return l > 1e-8 ? scale( a, 1 / l ) : [ 0, 1, 0 ];
}

// a with its part along unit vector n removed
function reject( a, n ) {
	return add( a, scale( n, -dot( a, n ) ) );
}

function mix3( a, b, f ) {
	return [ a[ 0 ] + ( b[ 0 ] - a[ 0 ] ) * f, a[ 1 ] + ( b[ 1 ] - a[ 1 ] ) * f, a[ 2 ] + ( b[ 2 ] - a[ 2 ] ) * f ];
}
