# Island WebGPU - Design Document

A real-time, fully procedural tropical island in the browser: a limestone karst island with
an eroded jungle interior, undercut coastal cliffs, sea caves, surrounded by
clear water, reefs, kelp and fish. You can fly from the sky, over the jungle, and down
through the surface to the seabed.

Everything is generated on the GPU at startup from settings made in three companion editors
(materials, plants, rocks), which share one framework and one code base with the island.

Follow-up to Cloudscape (WebGL2, single file). This project is larger, so it is multi-file
and built on WebGPU.

Status and planned work: see section 5a.

Concept images: `concepts/` (tropical limestone island, undercut cliffs, sea arch, jungle,
clear turquoise water over reef). The inland lagoon and the boardwalks/stairs/lookout in
the concepts are **not** in scope.

---

## 1. Goals and principles

- **Photoreal where possible.** Physically based shading, consistent lighting between all systems.
- **Everything procedural.** No downloaded textures or models; the scene is generated on the GPU at startup.
- **One place for each operation.** One noise library, one layer evaluator, one SDF evaluator,
  one plant generator, one scatter system, one probe sampler, one editor framework. Editors
  and the island share code rather than having two implementations that drift apart.
- **Settings are data.** Materials, plants and rocks are plain JSON (dicts and lists). The
  island regenerates assets from the JSON with the same code the editors use, so what you see
  in an editor is exactly what you get in the island.
- **Readable, boring code.** Long, well-commented functions are preferred over many tiny ones.
  A novice should be able to follow the flow.
- **Built in phases.** Each phase produces something visible and testable on its own.

## 2. Platform: WebGPU

Chosen over WebGL2 for compute shaders, storage buffers and indirect drawing, which nearly
every major system here benefits from (erosion, FFT, scattering, boids, probes, Hi-Z, LOD
selection). Reference point: Abyssal Garden (WebGPU, WGSL, no engine) renders millions of
kelp leaves at high frame rates, so the target density is realistic.

| | WebGL2 | WebGPU (chosen) |
|---|---|---|
| Shader language | GLSL | WGSL |
| Compute shaders | No | Yes |
| Tessellation | No | No |
| Storage buffers / read-write textures | No | Yes |
| Support | Everywhere | Chrome, Edge, Firefox, Safari (Firefox Linux/Android and Intel Macs still in progress) |

Consequences:
- Cloudscape's GLSL is ported to WGSL (same maths, new syntax).
- No tessellation: geometry density comes from camera-relative grids, clipmaps and LODs.
- Shader source stays ASCII-only.

## 3. Pages and project layout

Five pages: the island at the root, and one sub folder per editor.

```
IslandWebGPU/
  index.html              the island demo
  island/                 island systems (JS side)
  editors/
    framework/            shared editor framework (4.2)
    material/             index.html + Material Editor code (4.3)
    plant/                index.html + Plant Editor code (4.10)
    fish/                 index.html + Fish Editor code (4.18)
    rock/                 index.html + Rock Editor code (4.7)
  shared/
    gpu/                  device setup, pipeline/bind-group helpers, render targets
    shaders/
      lib/                shared WGSL: noise, math, color, PBR, SH, SDF
      terrain/  ocean/  underwater/  sky/  clouds/  rocks/  plants/  fish/  gi/  post/
    generators/           shared by editors and island: materials, plants, rocks, LODs
  assets/
    materials/  plants/  plant_materials/  rocks/  fish/  fish_materials/  terrain/
  concepts/
  docs/
```

- Plain ES modules, no build step, no frameworks. Served from a local static server during
  development (modules do not load from file://).
- Anything used by more than one page lives in `shared/`; each page folder only holds code
  specific to that page.

## 3a. World scale and targets

- **Units: metres** throughout, at true scale: a person is about 1.8 m tall (Display >
  Scale reference shows a person-sized box). Sky and cloud code (kilometres in Cloudscape) is
  converted. The open-sea waves, the water's light absorption and everything moving under
  gravity are real physics in these units.
- **Island size:**
  - terrain domain (island + surrounding seabed to the drop-off): 800 m x 800 m
  - island radius: about 160 m (about 320 m across)
  - highest point: about 32 m (plus cliffs)
  - near-shore depth about 2.4 m, shelf about 4 m deep and 40 m wide, deep water about 24 m
  - ocean: extends to the horizon beyond the terrain domain (FFT ocean, deep-water colour)
- **Heightmap resolution:** 2048 x 2048 over 800 m (about 0.4 m per texel). The erosion runs
  under real gravity, with its time step and sediment settings set for that cell size.
- **Shore simulation:** 1024 x 1024 cells over the terrain (about 0.8 m each).
- **Target hardware:** runs fast on an RTX 5080 at the highest settings. Lower-end hardware
  is handled by the quality presets (4.16).

## 3b. Coordinates and precision

- **World geometry is flat**, in metres, y up. Planet curvature over the 2 km terrain domain is
  about 0.3 m at the edge, so terrain, rocks, plants and fish ignore it.
- **The sky is spherical.** The atmosphere and the cloud layer use planet-centred kilometres
  (sea level at radius 6360 km). This is needed for correct horizon light paths, sunsets, the
  atmosphere LUTs, and a cloud layer that curves down to a finite horizon.
- **Precision rule:** anything seen up close is positioned in camera-relative metres. The
  planet-centred kilometre coordinates are used only for sky and lighting maths: a 32-bit
  float only resolves about 0.5 m at 6360 km, which is invisible in lighting but makes
  surfaces jitter.
- **Ocean horizon:** distant ocean rings are lowered by distance^2 / ( 2 * planet radius ) in
  the vertex shader so the ocean meets the spherical atmosphere at a true horizon line.
- Camera matrices are camera-relative (rotation + projection only) with reversed-Z and an
  infinite far plane.

## 3c. Development setup

- `start_server.bat` runs `serve.ps1`, a small PowerShell static server (built into Windows,
  nothing to install), at http://localhost:8000. Caching is disabled. Other platforms:
  `python -m http.server`.
- Shaders are `.wgsl` files. A line `// #include lib/noise.wgsl` (path relative to
  `shared/shaders/`) is replaced by that file; each file is included at most once.
  Handled by `shared/gpu/shader_loader.js`.
- All GPU resources are created through one function, `createResource( device, type, desc )`
  in `shared/gpu/resources.js`.
- Code style for JS and WGSL: tabs, spaces inside brackets, single-quoted strings in JS,
  long well-commented functions, plain objects and arrays.
- Releases: a single-file build script (everything stitched into one double-clickable HTML
  per page) is added when the project is first published.

## 4. Systems

### 4.1 Terrain generation

1. **Base shape:** coastline from two domain warps (large shape + bays and headlands) plus
   small noise (coves, points). One continuous coast profile across the waterline: beach
   rising toward about 3 m, then hybrid-multifractal hills and ridged karst toward the
   interior; underwater a smooth drop to the near-shore depth (about 6 m), a gentle shelf,
   then the drop-off to deep water. Beach steepness varies along the coast.
2. **Erosion (compute):** chosen for speed and good results:
   - Hydraulic: grid-based "pipe model" water and sediment flow (Mei et al. 2007). Fully
     parallel on the GPU, stable, and directly produces the flow, sediment and wetness masks.
   - Thermal: talus slope relaxation for scree and cliff bases, interleaved with hydraulic.
   - Optional later: a short droplet pass for fine gullies if the grid result looks too soft.
   - Shore blur after erosion: heights within +- N m of sea level (default 5) blend toward a
     blurred copy (radius default 3 m), removing erosion ripples at the waterline.
   - Sediment that reaches the sea is carried away (dumping it at the waterline built a lip).
3. **Global masks**, produced by the simulation and analysis passes:
   - flow / water accumulation
   - sediment deposition
   - wetness
   - slope
   - curvature (convex / concave)
   - altitude and depth bands
   - cavity / AO
   - talus (from thermal erosion)
   - shoreline distance and gradient (from the shoreline SDF, 4.5)
   - rock occupancy (from placed rocks, 4.7)
4. **Static sky-visibility / horizon bake** (one time, after erosion and rock placement):
   per-texel AO and optionally bent normals, including the rock SDFs so the ground under
   overhangs is occluded. Provides sharp local occlusion that the probe GI cannot.
5. Mask preview / debug view for every mask.

The terrain stays a heightfield. Overhangs, arches, caves and cliff walls are rock meshes (4.7).

### 4.1a Terrain rendering (implemented)

- **CDLOD:** a quadtree over the terrain (node sizes 819.2 m down to 6.4 m: 0.1 m quads within
  about 19 m of the camera, 0.2 m within 38 m, doubling beyond), chosen on the CPU each frame;
  each node is an instance of one 64 x 64 quad grid built from the vertex index. Vertices morph toward the next coarser grid near the end of their LOD range, so
  levels meet without cracks or popping. (Chosen over nested clipmap rings: simpler, and it
  fits a terrain with a fixed edge.)
- Heights in an r32float texture, filtered by hand (32-bit float filtering is optional in WebGPU).
- **Material displacement (close up):** each terrain material rule has a displacement (metres)
  and a pattern size (x the material's tile size). Within about 22-34 m of the camera the vertex
  shader blends the materials' height maps by their rule weights and pushes the ground up along
  its normal (soft dunes on the beach sand); its slope tilts the shading
  normal. It depends only on the vertex's final position, so patches of different levels match
  at their edges, and it uses the height map's mip for the expected mesh spacing, so detail
  fades instead of crawling. On walls (from 30 - 45 degrees) the height map is laid from the sides
  like the texture, pushes in and out around the wall, and reaches 60 - 90 m; the slope is left to
  the normal map. The sun shadow does not know about it. Objects (scatter, fish,
  bubbles) still sit on the undisplaced heightfield.
- Depth buffer: depth32float, reversed-Z. The sky / sea background is a fullscreen pass at the
  far plane, drawn after the terrain where nothing else was drawn.
- Placeholder shading (until phase 4): grey, heightfield sun shadows, sky light with the AO
  bake, placeholder sea with absorption and Fresnel, aerial perspective. Mask debug views.
- Live regeneration from the panel (shape, coast, erosion settings, resolution 1024 / 2048 / 4096).

### 4.1b Terrain shading (implemented)

- Placement rules in `assets/terrain/terrain_materials.json` (up to 8 materials): height, slope and
  shoreline-distance ranges with soft fades, wetness / flow / curvature boosts, breakup noise,
  strength. Edited live in the island panel and saved through the local server.
- Materials are built at load with the shared evaluator (1024 px, full mips) into four texture
  arrays (albedo, normal, ORM, height); one layer per material. "Reload materials" rebuilds them
  after editing in the Material Editor (and the rocks' materials; new files show up in the list too).
  The Editor buttons at the top of the island's panel open each editor in its own browser tab.
- Per pixel: weights for every material, the strongest 4 sampled and height-blended.
- Overgrown rock (`overgrow` in the rules file, `overgrown_slope` in `terrain_rules.wgsl`): higher up the
  island the rules see a gentler slope than there is, by patches, so soil and then grass climb up
  the rock. The grass tufts, the reflections and the bounced light use the same slope. In the shading
  they also gather where the rock's normal map faces up (a rock is a material whose slope range reaches 90).
- Tile repeat: every material is laid twice, the second copy moved by part of a tile, and one noise
  mask shows either (Break-up size and blend, on terrain and rocks). Nothing is turned, so ripples keep
  their direction, and away from the blend only one copy is read (4 texture reads, plus 1 for
  distance). The displacement uses the same two copies. Also macro colour variation, and a
  1/5-scale copy blended in with distance.
  - Replaced a triangle grid of three turned copies: it cut the ripples into patches.
  - Texture size (per rule): a larger tile on the terrain only. Limestone needs about 3 x on
    cliffs, its 1.2 m tile showed as rows of dimples.
- Granite (`granite.json`, on the cliffs in place of limestone): big leaning polygon slabs, smaller broken
  pieces, warp, slope blur (Min) for the worn edges, then lumps and grain. Limestone stays in the library.
- Soil stays 12 - 18 m from the coast: it used to win the slopes between sand and cliff, as a dark band.
- Wet shore (`lib/wetness.wgsl`, `wet` in the rules file): darker and smoother by height, on terrain and rocks alike.
  Dry above the start height, fully wet at the wet height, and a long fade to dry at the end height
  under the water. The shine is left out under the sea. No extra texture reads. The Wet sand material
  rule is still in the list, switched off.
- Triplanar mapping on slopes steeper than a set angle (default 40 degrees).
- PBR shading (shared lib/pbr.wgsl), heightfield sun shadows, AO bake.
- Debug view "Materials" shows the dominant material.
- To revisit during the tweaking phase: rule set and material looks.

### 4.2 Shared editor framework

All three editors are built on one framework:
- 3D viewport with orbit camera, preview shapes, wireframe and LOD toggles
- the same lighting, PBR shading, sky and wind/current as the island
- parameter panel (sliders, typed values, colour pickers, dropdowns)
- layer/stack list UI (used by the material and rock editors)
- JSON save / load, presets. Save writes straight into `assets/<type>/` through the local server
  (`serve.ps1`: `/api/save`, asks before overwriting) and keeps `assets/<type>/index.json` up to
  date; without the server it downloads instead. The library lists the folder (`/api/list`),
  falling back to `index.json`.
- Undo / redo (Ctrl+Z / Ctrl+Y) by snapshots; slider drags merge into one step.
- Layer list: tree with groups, drag and drop, multi-select (Ctrl / Shift click)
- 2D texture/channel views

Each editor page only adds its own generator and parameters.

**Materials are shared across all assets.** Materials made in the Material Editor are used by
the terrain, seabed, rocks, corals, plants (bark, leaves, fronds) and fish. Plant and rock
definitions reference materials by name.

### 4.2a Panels (implemented)

`shared/panel.js`, used by the island and both editors:
- **Tabs** across the top (island: Scene, Terrain, Objects, Display); the open tab is remembered.
- **Frames:** collapsible sections with a header bar (like Maya's frameLayout). They nest, and
  each remembers whether it was open (localStorage, keyed by its path), as does the panel width
  (drag its right edge).
- **Item lists** for generators, volumes, placed objects and terrain material slots: click to
  select, tick to enable, double-click to rename, Add / Duplicate / Remove / Up / Down.
- A banner over the view while placing with the mouse; Esc stops.

### 4.3 Material Editor

**Model: linked layer stacks.**
- A material is a set of **named stacks**: typically `height`, `albedo`, `roughness`,
  `metallic`, `normal`, plus optional helper stacks (for example `moss_mask`).
- Each stack is an ordered list of layers (and groups of layers). Each layer has:
  - a generator or filter
  - a blend mode: normal, multiply, screen, overlay, add, subtract, min, max, height blend
  - opacity
  - an optional mask (another stack, or a terrain/asset mask in the island)
  - per-layer adjustments: warp, levels, invert, then blur (applied to the layer's own value;
    warp pushes the layer around by a tiling noise field, its seed from the layer)
- **Groups:** folders of layers built on their own (starting from black), so filters inside
  only affect the group; the group blends in with its own blend, opacity, mask and adjustments.
- Every blend result is clamped to 0..1. Mipmaps for every output; normal maps are averaged
  without renormalising and the lost detail widens roughness on smaller mips (Toksvig).
- Filter sizes are in pixels at 1024 and grain is per tile, so results do not depend on resolution.
- **Warp filter:** distorts everything below it in its list. Direction from noise, or from an
  optional input stack (along or across that stack's slope, as far as the slope is steep), so the
  warp follows another stack's shapes. Or straight along an angle by the input's value.
- **Slope blur:** follows its own slope, or that of an input stack. A noise as the input sends every
  texel its own way, which chips and wears the edges (Min mode eats them away).
- **Shape info:** reads the bottom scatter layer of another stack and gives every shape a random value,
  a slope of its own, or its distance from the seams. The evaluator repeats that layer's settings and
  seed, so the two always match. As the input of an along-the-angle warp it shifts the layer
  lines block by block; multiplied in, it tints and tilts the blocks or cuts the cracks.
- **Fill:** the smooth surface of sand settled on the stack so far, in dents and on ledges. Blend it over
  the rock with max; filled minus rock is the mask for its colour, roughness and pebbles.
- **Fractal noise** has a stretch (sideways or upright), for layer lines.
- `cliff_rock.json` uses all of them, and is the example to copy from.
- **Stack Input layer:** samples the result of another stack. This is how stacks are
  cloned, chained and fed into each other (for example the `normal` stack starts with a
  Stack Input of `height`, then Normal-from-Height, then detail normals).
- The evaluator orders stacks by their references, rejects circular references, and
  evaluates each stack once. One evaluator, shared with the island.

**Workflow: height first.** New materials start from a template where the shape lives in
`height`, and the other channels derive from it (normal from height; albedo and roughness
masked by height, cavity and curvature). Referencing albedo for normals is still allowed.

**Outputs:** albedo, normal, roughness, metallic, height, AO, plus a packed ORM texture
(R = AO, G = roughness, B = metallic). Leaf/frond materials also output alpha and
translucency.

**Preview:** 2D channel views plus a 3D viewport (sphere, plane, rounded cube) with height
displacement or parallax and a rotating light.

**Upgrade path:** a node-graph view can be drawn over the same data later if needed,
without changing saved materials.

### 4.4 Noise and filter library (shared WGSL)

Everything tileable (periodic) where used for textures. Substance-style looks (grunge,
clouds, crystals, spots) are built as layer-stack **presets**, not as custom code.

1. **Primitives:** value, gradient (Perlin), simplex, Worley / Voronoi (F1, F2, F2-F1, cell
   ID), Gaussian (blurred white noise), Gabor / anisotropic, blue noise.
2. **Fractal modes:** fBm, ridged, billow / turbulence, hybrid multifractal.
3. **Warps:** domain warp, directional warp, vector warp.
4. **Scatter / splat** (FX-Map equivalent): stamp shapes (dots, streaks, SDF pebbles, leaf
   shapes) on a jittered grid with random rotation, scale and value. Also polygons (3 - 8 sides, bevel
   from a flat slab to a pyramid, irregularity), a tilt that slopes every shape's top to a random side,
   a set angle, and a grid stretch (cells and shapes taller than wide, so long slabs still fill the tile).
   Overlapping shapes keep the highest value, so one slab lies over another.
5. **Filters:** levels, curve, blur, slope blur, edge detect, normal-from-height,
   curvature-from-height, AO-from-height.

The same library drives terrain, rock SDF detail, plant noise and leaf shapes.

### 4.5 Ocean surface

Pass 1 (open water) is **implemented**: `island/ocean.js`, `shared/shaders/ocean/ocean_fft.wgsl`,
`shared/shaders/ocean/ocean_render.wgsl`, the Ocean tab in the island panel.

- **Waves:** FFT ocean (Tessendorf) in compute, three cascades of 256 x 256 tiling 250 m, 40 m
  and 7 m, each keeping its own band of wave numbers (no doubling up). Phillips spectrum from
  the wind (speed, direction, how much the waves follow the wind), scaled to give real sea
  heights at wave height 1x. The starting spectrum is rebuilt only when the wind changes;
  each frame: time step, 4 inverse FFTs per cascade (two real results packed per complex
  FFT; shared-memory 256-point FFT, one row or column per workgroup), then the final maps.
- **Maps per cascade** (rgba16float arrays with full mip chains, rebuilt each frame by a
  2 x 2 downsample pass): displacement (x, y, z, foam coverage), slopes (dy/dx, dy/dz, dx/dx,
  dz/dz), slopes squared (for the lighting's roughness).
- **Choppiness:** horizontal displacement toward the crests (sharp peaks, wide troughs).
- **Geometry:** 12 camera-centred square rings of 128 x 128 quads, from 0.25 m spacing out to
  about 65 km. Each ring is snapped to twice its spacing; its odd vertices slide onto their
  even neighbours near its outer edge (geomorph), and it reads the wave maps at the mip that
  matches its spacing, blending to the outer ring's mip at the edge, so the seams match.
  The finer ring's area is collapsed out of each ring. Waves calm down in water shallower
  than the calm depth (terrain height lookup) and stop at the shore. Cascades fade out with
  distance (30 km, 4 km, 800 m).
- **Lighting:** Bruneton, Neyret, Holzschuch (2010). Waves too small for a pixel become slope
  variance (from the mips of the slopes and slopes squared; a faded cascade adds its whole
  variance), and the sun glint (Gaussian slopes, Smith shadowing), Fresnel and sky reflection
  are averaged over it, so brightness holds from near to far. At low angles the sky is
  reflected from facets tilted toward the camera (no white horizon band). Glancing mirror
  blends the averaged Fresnel toward the plain Fresnel, so grazing water mirrors more.
  Reflections: the cubemap and SSR (see 4.13).
- **Backlight (light through the waves):** two terms, tinted by the water's own absorption over
  2.5 m: through the wave (the view ray bent into the water against the sun flattened to the
  horizon, to a sharpness power; fades as the sun sets) and ambient scatter (soft, scaled by the
  sun's height). Both ramp from troughs (none) to crests (full) over the crest height range
  around sea level, and only show when the water is seen at a low angle (backlight view angle).
- **Seen through the water:** the scene (terrain, rocks, sky) is drawn first; colour and depth
  are copied, then the water is drawn on top and reads the copies. Light is absorbed along the
  path through the water (red first: clear, then turquoise, then deep blue; clarity scales
  it) and deep water scatters some back. Three kinds of refraction, added together: swell
  (the two big cascades, blurred: the seabed sways with each wave), edge (wave faces turned
  away from the camera, (1 - n.v)^3) and ripple (every wave). A bend that lands on something
  in front of the water falls back to no bend.
- **Foam:** each cascade folds (Jacobian) near its crests -> fresh foam coverage, which lingers
  and fades in a per-texel buffer; mostly taken from the two big cascades. Coverage is turned
  into foam through a pattern: a Material Editor material (default `ocean_foam.json`; its
  height is the pattern, its normal map lights the foam's bumps), warped by slow noise in the
  shader so it never tiles visibly. As foam fades, a cut-off rises through the pattern's
  height, so the low parts go first and the ridges last (edge sharpness = width of the cut).
- **Ocean tab:** Wind (speed, direction, along the wind), Waves (height, choppiness, calm
  depth), Foam (threshold, amount, fade, opacity, normal strength, pattern scale, edge
  sharpness, pattern warp, pattern material + reload), Reflections (cubemap on / size / faces
  per frame / terrain shadows, SSR on / steps / distance / thickness / smoothness / strength,
  glancing mirror), Water look (clarity, swell / edge / ripple refraction, backlight, backlight
  sharpness, crest height range, backlight view angle, ambient scatter, show ocean).
- The sky background still draws a flat far sea where nothing else was drawn.
- Not yet: underwater view of the surface (phase 7), caustics, glowing foam.

**Pass 2 (implemented): the shore simulation.** A shallow-water simulation over the terrain
square (`island/shore_sim.js`, `ocean/shore_sim.wgsl`, 2048 x 2048 cells, about 1 m each):
- Only a band along the coast is simulated (waterline out to the band width). Just outside it
  the water is driven by the open sea itself (the FFT heights x sea drive, plus a swell along the
  wind with sets), so the waves you see out at sea are what runs up the beach. Further out: still.
- **Open sea blend:** the open sea gives way to the simulation over a long stretch, from up to
  1.4 x the band width beyond the band (slider), where the driven cells follow the open sea's height anyway. The big waves hand over by
  60 % of the band; the small chop calms down all the way to the waterline. (Over only the band's outer
  part the end of the chop and the sun glitter showed as a line round the island.)
- Momentum solver (Chentanez and Muller 2010): depth at cell centres, velocity on cell faces,
  semi-Lagrangian advection, upwind height update, gravity, bottom friction, dry faces, a quarter
  cell per step speed cap, seepage of water stranded on land. Breaking damping takes the flow
  out where a wave is tall for its depth with a steep face (otherwise waves bounce back out to sea).
- Foam is carried by the water like a dye (`cs_foam`): made at breaking water and bores; fresh
  (solid) foam fades within about an eighth of a swell period, the lingering amount over the
  "fade before next wave" part of it. Each cell also keeps its recent crest and trough level,
  which gives where the water is on its wave (0 trough .. 1 crest).
- The water surface (`ocean_render.wgsl` `shore_surface`) reads the output with a cubic B-spline
  filter: level, flow and depth. Breaking is found from the simulated water; the curl pushes the
  lip forward along the flow (capped so the mesh never folds). Solid foam = fresh foam x (place
  on the wave ^ crest falloff), so it is white on the lip and gone before the trough; the web
  foam is the older foam. Both foam patterns slide with the water (two-phase flow map).
- Also from the simulation: contact foam where the water meets the ground (by water depth, noise
  breakup, only where the water moves), churned milky white water, the soft water edge, and
  refraction scaled by the water's depth.
- The surf's shading normal is measured across a wider step than the mesh ("normal smoothing",
  1.5-2 m): measured close up, the 1 m simulation's steep fronts shaded as jagged dark teeth.
- Resolution tests: doubling the simulation to 4096 (0.5 m cells) cost about 4x the memory
  (~1.2 GB) and frame time for little visible gain, so it stays at 2048. The water mesh rings
  went from 128 to 256 quads per side (0.5 m triangles at 60-120 m), with one ring fewer.
  A finer simulation window around the camera remains an option if close-ups need it.

**Spray particles** (`island/spray.js`, `spray/spray_sim.wgsl`, `spray_render.wgsl`):
- GPU only: up to 256k particles in one buffer used as a ring (an atomic counter hands out
  slots, so the oldest are reused first); two compute passes (emit, update) and one instanced
  draw. Settings go up as one small uniform per frame.
- Emitted at random points around the camera (300 m), only where the shore simulation has fresh
  foam on the upper part of a wave, on a steep surface, inside the fully simulated part of the
  band. A particle starts with its centre on the water surface, with the water's velocity
  ("follow the wave") plus a burst up and a random speed.
- Moves with gravity, air drag toward the wind, and optionally rides the water ("stick"):
  pulled toward the water's height and velocity where it is, so spray travels along the front
  and hides the wave's lip.
- Sunlight per particle (terrain heightfield shadow and the rocks' shadow cascades), eased over
  time. Drawn as camera-facing quads from a 2 x 2 grayscale texture (`assets/textures/spray.png`):
  edge sharpness (contrast), puff shading (a sphere normal across the quad, so splashes read
  against the white foam), backlight glow toward the sun.
- Soft particles: fade as each pixel goes under the simulated water level (half in the water
  dissolves into it) and where it meets the ground (scene depth copied before the water).
  No depth test against the water. Premultiplied alpha, unsorted.

**Foam particles** (`island/surface_foam.js`, `surface_foam/surface_foam_sim.wgsl`, `..._render.wgsl`):
- Bubble clumps riding the water surface near the camera, on top of the foam patterns.
- A fixed pool (up to 256k) living in a window around the camera (80 m). Live particles are
  carried by the simulation's water velocity and kept on its surface; dead ones (end of life,
  outside the window, drained away) try one random spot per frame and are placed with a chance
  following the carried foam there, so they gather where the foam is.
- Flat quads on the surface, tilted to its slope, from a 2 x 2 texture of bubble clumps
  (`assets/textures/foam_bits.png`); pulled slightly toward the camera in depth so they sit on
  the water without flickering while wave crests in front still hide them. Fade with life,
  the foam under them, the window's edge, and contact with the ground.

- Wet sand: see Wet shore (4.1b).

- Ocean only: no inland lakes or other water bodies.

### 4.6 Underwater

**Above / below transition:**
- Water height under the camera is computed every frame. When the surface cuts through the
  near plane, the screen is split: above-water shading over the line, underwater below it,
  with a thin meniscus line.
- When the camera last went under and came up is kept on the GPU next to the water level
  (`cs_water_level`), so nothing has to be read back.
- **Dive bubbles** (`dive_bubble` in `ocean/bubbles.wgsl`): a swarm that starts all around the camera,
  is dragged along for a second, then left behind to swirl, rise and pop.
- **Water on the lens** (`post/lens_water.wgsl`, in the final pass, so it stays sharp): after surfacing
  a sheet of water runs off the picture, then drops and runners with trails until the glass is dry.
  Worked out per pixel from the time since surfacing; costs nothing while the lens is dry.

**Underwater rendering:**
- **Medium:** per-wavelength absorption (red lost first, then green) plus in-scattering,
  instead of a flat fog colour.
- **Surface from below:** Snell's window (sky visible in a cone overhead), total internal
  reflection outside it, wave distortion.
- **God rays:** volumetric light shafts from the surface, shadowed by clouds, cliffs, the arch
  and rocks (reuses the shadowed volumetrics from Cloudscape).
- **Caustics** on the seabed, rocks, corals and plants. While the camera is above the water they
  have their own strength and size (Caustics from above, Caustic size from above).
- **Particles:** drifting particulates (specks) and rising bubbles.
- **Reef bubbles** (`ocean/bubbles.wgsl`): vents on the reef (spots around the camera where the
  reef mask is high enough) let out streams of bubbles: steady trickles, bursts, and now and then
  a burp of a few big ones. Bubbles spiral as they rise, grow toward the surface, flatten when big, are pulled out of shape by a smooth noise,
  and pop at the surface. Each is drawn as a lens over a copy of the scene: the scene behind it
  upside down and slightly magnified, a bright rim where light glances off its edge, and a
  highlight from above. Underwater only.

**Underwater life and density:**
- Reef (corals, sponges, rocks) and kelp near the island.
- Density fades with distance from shore (shoreline SDF): less and less "stuff" further out,
  eventually open sand / deep water.
- Seabed materials from the Material Editor (sand ripples, rubble, reef rock).

**Fish:**
- Fish schools simulated as boids in compute: separation, alignment, cohesion, plus
  avoidance of the terrain (heightfield) and rocks (SDFs), and staying below the surface.
- Swim animation is a vertex-shader wave along the body (no skeleton).
- A few procedural fish body types, materials from the Material Editor.
- No large creatures (mantas, whales and so on) for now.

### 4.7 Rocks, cliffs and the arch

The island's coastline is mostly cliff, so rocks are a primary system.

**Rock Editor (`editors/rock/`):**
- A rock is an **SDF stack** (the layer-stack idea applied to shapes):
  - **Shape layers:** primitives (ellipsoid, box, capsule, torus for arches), each with an
    operation (smooth union, smooth subtract, intersect), a blend radius and a transform.
  - **Detail layers:** noise displacement from the shared library, fracture planes (the SDF
    cut by a few random planes, so rocks read as broken stone rather than blobs), strata (flattened layers),
    pitting (inverted Worley holes for the limestone honeycomb), erosion-style rounding of
    tops and sharpening of undersides.
  - **Material:** a Material Editor material, with curvature, cavity and top-facing masks
    for moss and staining.
- Presets: boulder, beach rock, limestone chunk, sea stack, arch, rubble pile, brain coral,
  table coral, sponge. (Branching corals come from the Plant Editor.)
- Meshing: surface nets in compute, normals from the SDF.

**Rock Editor as implemented (phases 5a / 5b):**
- Files: `shared/generators/rock_layers.js` (layer types, the one table the editor UI, packing
  and shader ids come from), `shared/generators/rock_mesh.js` (GPU builder),
  `shared/generators/mesh_decimate.js` (LODs and Facet), `shared/shaders/rock/rock_mesh.wgsl`
  (SDF + surface nets), `shared/shaders/rock/rock_preview.wgsl`, `editors/rock/rock_editor.js`,
  presets in `assets/rocks/`.
- Rock JSON: `{ name, grid, extent, main_material, top_material, top_amount, top_sharpness,
  top_noise, lod_fractions, layers }`. The volume is a cube of +-extent metres. Grids (cells
  across the volume): low 40, medium 64 (the default, and the scattered presets), small 96,
  hero 160 (arch, sea stack).
- Layers: shapes (ellipsoid, rounded box, capsule, cylinder, torus) combine by union, smooth
  union, subtract, smooth subtract or intersect with a blend radius; details (noise
  displacement, fracture planes, strata, pitting, grow / shrink, undercut) reshape the rock so
  far. Every layer has a position and rotation (X then Y then Z). Groups build into their own
  slot (flattened to PUSH / POP instructions, 6 levels deep, 64 instructions max) and combine
  back with the group's op.
- Two-step layers (top level only, one of each per rock; built in layer order before the full
  build):
  - **Facet:** the layers below are meshed and decimated to its triangle count; the full build
    measures the signed distance to that low-poly mesh (nearest triangle, inside / outside from
    the winding number) and blends toward it.
  - **Smooth:** the layers below are evaluated on the grid and blurred (3D Gaussian, one axis per
    pass); the full build reads the blurred volume (trilinear) and blends toward it. Blurring needs
    neighbouring values, which a point-by-point SDF cannot give cheaply, hence the stored grid.
  Layers above either still apply at full precision.
- Meshing, all compute: SDF at every grid point (border forced outside so meshes close), one
  vertex per surface cell (average of edge crossings, AO from the SDF along the normal, mesh
  bounds via atomics), quads from sign-changing edges, then a clamp pass. The counters buffer is
  also the indirect draw arguments; drawing pulls indices and vertices from storage buffers
  (which also gives barycentrics for the wireframe).
- LODs: 6. LOD 0 from the grid; LOD 1 - 5 read back and decimated on the CPU (quadric error
  metrics, half-edge collapses, flip checks), each from the one before, to the rock's
  lod_fractions of LOD 0 (default 50 / 25 / 12 / 6 / 3 %). Each LOD has its own vertices.
- Normals: from each LOD's own triangles (area-weighted face normals). The SDF gradient carries
  detail finer than the grid that the mesh cannot show; shading from it looked noisy, worse on
  decimated LODs. Fine surface detail comes from the materials' normal maps.
- Shading: main material triplanar in rock space, top material on upward faces, mixed by the
  normal, 3D noise and both height maps. Materials are baked with the shared material array
  (`shared/generators/material_array.js`), sampled with `lib/material_sampling.wgsl`; the
  terrain uses the same two files.
- 3D noise (Perlin, Worley, fractal) lives in `lib/noise3d.wgsl`.
- Layer tree edits (insert, delete, group, ungroup, move, click selection) live in
  `editors/framework/layer_tree.js`.

**Rocks in the island as implemented (phase 5b):** see 4.9 for placement.
- `island/scatter.js` builds every rock file a generator's pool uses (times its variants, which
  shift every layer seed) and their materials (own array, 512 px, up to 6), places instances,
  culls and draws. Rocks stand on their lowest point (from the mesh bounds), then sink by a
  fraction of their size.
- Drawing: one indirect draw per bucket (one mesh at one LOD) through `rock/rock_world.wgsl`:
  rock shading as in the editor, instance tint, darkening at the ground contact line, the
  terrain's heightfield shadow and the object shadow cascades (4.17), sky light with the baked
  AO, placeholder sea, aerial perspective.
- LOD by distance compared with size: the next LOD each time the distance doubles past 12
  sizes, times the "Rock and plant detail distance" setting. Trees have their own distances
  (`TREE_SWITCHES` in scatter.wgsl) and dissolve from one LOD into the next (4.10).

**Coastline cliff band (generated by the island):**
- Built from the coastline: the shoreline SDF is pushed out into a rock-wall SDF with
  varying height, an undercut notch at the waterline, and sea caves cut where noise allows.
- Its look (profile, undercut, pitting, cave frequency) is a Rock Editor preset.
- Split into chunks along the coast, each with its own LODs, with stitching or skirts
  between neighbouring chunks at different LODs.
- The heightfield handles the jungle-covered top; the cliff band handles the walls.

**Reef (part of the terrain; the Reef frame in the Terrain tab, applied by Regenerate):**
A coral reef as in the reference: a low, lumpy floor of rounded mounds and sand channels in a
ring around the island, with most of the look coming from what is scattered on it. The mounds are
the main terrain itself (no second mesh: no seams, and the terrain's LOD, shadows, caustics,
material rules, fish avoidance and scatter heights all just work).
1. **Reef pass (`cs_reef`, terrain generation, after the cliffs):** a footprint from sparse noise
   (Coverage, Patch size, Edge breakup) inside the reef ring (Reef start / end, metres out from the
   coast, with a falloff where the height rises and dies down; and a depth range), giving rounded
   mounds (Height min / max, varying patch to patch, Roundness) topped with lumps (cellular
   noise: Lumps, Lump size, the coral heads' scale), sand channels between. It writes the
   **reef mask** (0..1 rock cover), kept in the AO texture's second channel.
2. **Displacement along the normal (terrain vertex shader):** on the reef, vertices are pushed in
   or out along the ground's normal by a 3D noise, plus a little sideways (Displacement,
   Displacement size), so the rock swells and caves in: lips and undercuts on the sides, bumps on
   top. Scaled by the reef mask, so it fades out where the reef meets the seabed. One function
   of world position (`lib/reef_displace.wgsl`), so every LOD agrees and the scatter places objects
   on the displaced surface; pixel shading still uses the undisplaced ground's normals.
3. **Materials:** terrain material rules get a Reef weight (+ on the reef, - off it, as wetness),
   e.g. reef rock on the mounds and sand in the channels.
4. **Scatter on top:** generators get a Reef mask control (+ only on the reef, - off it), for
   flat-topped rock plates, coral heads and coral plants.

**Corals (from the reference):** the reef's mass is made of instanced corals in its purples,
pinks, ochres and teals:
- **Dome / brain corals** (Rock Editor): squashed spheres, ridged or bumpy surfaces, 0.3 - 1.5 m.
- **Table / plate corals** (Rock Editor): flat wide plates, wavy edges, sometimes on a short stalk;
  stacked tiers for the big ones.
- **Branching and fan corals, tube and barrel sponges** (Plant Editor, rigid: sway and flutter 0),
  after Abyssal Garden's: branching tubes recursing a few levels (fan corals in one plane), with
  rounded tips; tube sponges as clusters of flaring tubes and barrel sponges as one wide flaring
  tube, both with open tops and dark throats. Red-orange and pink palettes with purple / orange
  accents (the material's variation colour), pale tips, a faint glow, and darker inner levels.
  Kept low poly (4 - 9 sides, 2 - 4 segments; far LODs drop the smallest branch levels), so the
  reef can be dense.
- **Reef slabs** (Rock Editor): flat-topped rock blocks that build up the reef's shape.
Later: bushy corals (round clumps of short spikes), encrusting patches, polyp bumps.

**Phase 5c as implemented:**
- **Terrain cliffs** (`cs_cliffs` in terrain_gen.wgsl, after the shoreline distance and before the
  masks, so it runs after erosion): coverage noise picks stretches of coast; seaward of the face
  the land is cut to a low platform, the face rises over a width set by steepness, and behind it
  the ground is lifted to the land a little inland or to Cliff height (varied along the coast),
  fading back into the hills over a distance that grows with the lift. Optional ledges step the
  face. Controls: coverage, cliff height, min height, steepness, distance from shore, ledges,
  variation. The inland direction comes from the nearest coast cell, so narrow headlands get a
  seam between their two sides (kept: it reads as a cleft).
- **Sand into cliffs:** the beach fades smoothly up into the foot of the cliffs (`sand_cover` in
  terrain_render.wgsl). One setting: Sand blend (materials, Look), how far up it fades out.
  `cs_beach_height` (terrain_gen.wgsl) gives the height of the beach below, up to 3 m from it, in
  ao_map.z. The blended sand is as wet as that beach, and the rock's displacement grows over the blend.
- **Granite rocks:** `granite_boulder`, `granite_block` and `granite_slab`, in `granite_smooth.json` (the
  cliffs' colours without their drawn slabs); the older rocks and the arch use it too, without bedding.
  Generators "Cliff boulders" (large, wedged against the foot of the cliffs) and "Cliff stones" (small,
  straying further out) replace "Cliff base chunks". They use two controls every generator has:
  Near cliffs (metres, looks for a wall that rises above the spot) and Hug the cliff (how fast they thin out).
- **Cliff rock generators:** presets `cliff_slab` (flat bedded block lying on the face) and
  `overhang` (a lip with an undercut, pointing +z); generators "Cliff faces" (slopes 55 - 90
  degrees, aligned to the surface, sunk in) and "Overhangs" (steep ridges, Face downslope = 1);
  "Cliff base chunks" retuned to hollows at the foot of slopes.
- **Face downslope** (generator control): turns objects' +z toward where the ground falls away.
- **Face the water** (generator control): turns them toward the nearest shore, by the shore distance
  6 m either side (the slope of a beach is too uneven). A single tree leans toward its +z, so the
  beach palms lean over the water.
- **Placed objects** (`assets/terrain/placed_objects.json`, Placed objects frame): one rock file at
  a position, turn, tilts, scale, on the ground with a sink (or at a set height), and a clear
  radius. `cs_place_fixed` writes them into the instance list before the generators and marks the
  clear radius with an occupancy bit every generator keeps away from. Moved with the mouse.

**Phase 5c plan (agreed):** a "Placed objects" list in the island (one rock file at a position,
rotation and scale each, placed with the mouse like volumes; uses the rock rendering, LODs and
shadows; clears scatter around itself) for the arch, sea stacks and landmarks. Cliffs from both
directions: the terrain carves steep rock faces into high coast, and rock pieces along the face add
overhangs, the waterline notch and broken detail a heightmap cannot make.

**Scatter rocks** (shared scatter system, 4.9):
- talus mask (base of slopes)
- cliff bases (slope + concave curvature)
- shoreline bands (beach boulders, rocks in the shallows)
- flow channels
- underwater reef zones

**Rock / terrain contact:**
- The rock shader samples the terrain heightmap and blends albedo and normals into the
  terrain material near the contact line, so rocks look buried, not placed.
- Dirt / moss band above the contact line.
- Rocks write a rock-occupancy mask at generation time (damp soil around bases, optional
  slight terrain settling).
- Scatter rocks are sunk into the ground by a random depth.

**Vegetation on rocks:** each rock feature bakes an upward-facing "top" height map so the
scatter system can place plants on top of the arch, cliff tops and large rocks.

### 4.8 Light between the plants (leaf voxels)

The light of the sky depends on where you stand: less of it reaches the ground under a tree or the
inside of a thicket. Plants stay where they are, so this is worked out once per placement
(`island/sky_voxels.js`, `shaders/sky_voxels/`) and drawing only reads one 3D texture.

**Sky visibility (built)**
1. **Leaf points:** each plant mesh is gathered into a short list of points with the leaf area around
   them (real triangle areas; half for cards, as they have gaps). Rocks use their surface, as solid.
2. **Voxels:** 256 x 256 columns x 16 layers of 1.5 m over the island (384 m), following the ground.
   Every placed object adds its points' leaf area to the cells around them. Objects standing in the
   sea are left out, so the light under the water does not change.
3. **Visibility:** 32 rays per cell over the upper half of the sky. Leaves dim a ray bit by bit
   (Beer-Lambert), the ground stops it. Kept as spherical harmonics (2 bands), so a plant beside a
   thicket is dark on that side only.
4. **Use:** `sky_visibility( world, n )` in `lib/sky_voxels.wgsl` multiplies the sky light of the
   terrain, rocks, plants and impostors. The editors leave it off (strength 0).
- Settings (Display > Light between plants): Shade strength, Darkest (what is left in the deepest shade),
  Leaf density, and a Debug view of the voxels or the visibility.
- Crown shade (4.10) still darkens the inside of each plant, finer than the voxels can; keep it low,
  as the two add up.

**Sun and bounce (built)**
1. **Sunlight per cell:** a ray toward the sun through the same voxels, with hills in the way too.
2. **Light of the ground per column:** the average colour of the terrain materials there (same rules
   as the terrain shader) x how it faces the sun x the sunlight that gets there. The seabed counts
   too, seen through its water.
3. **One bounce:** 24 rays all around each cell collect what the sunny leaves, rocks and ground throw
   back. Green under the canopy, warm beside the sand.
- When: after a placement, and when the sun or the leaf density changes. Sun and ground in one frame,
  then one layer of the grid per frame (16), so nothing stalls. Nothing runs while the sun stands still.
- Kept for a white sun; the shaders multiply the sun's colour and the clouds' shadow in
  (`bounced_sun( world, n )` in `lib/sky_voxels.wgsl`).
- The 3D texture holds three blocks of 16 layers (sky, bounce colour, bounce side), so the shaders
  need no new bindings: the terrain is one texture below the WebGPU limit of 16.
- All leaves throw back the same green, all rocks the same grey. Not under the sea.
- Settings (Display > Light between plants): Bounced light, and debug views Sunlight and Bounced light.

Later, maybe: screen-space ambient occlusion for contact shadows finer than a voxel.

### 4.9 Scatter system (shared)

One compute scatter system places plants, rocks, corals and kelp:
- Rules per asset type, read from the masks: slope, altitude / depth, wetness, curvature,
  talus, shoreline distance, rock occupancy, plus rock-top surfaces.
- Density falloff with distance from shore for underwater life.
- Frustum and LOD culling per instance on the GPU, indirect draws.
- Rules live in the island, not in the asset definition, so the same asset can be placed by
  different rules.

**As implemented (phase 5b), rocks first:**
- Files: `shared/generators/scatter_generators.js` (the data, and GENERATOR_PARAMS: the one table
  the panel, the GPU packing and the volumes come from), `shared/shaders/scatter/scatter.wgsl`
  (placement, cull, picking), `island/scatter.js`, `island/scatter_panel.js`,
  `shared/shaders/scatter/volume_outline.wgsl`, data in `assets/terrain/generators.json`.
- **Generators** (a list, run top to bottom): object pool (rock files with weights), variants,
  seed, density (per 100 m2), min spacing, clumping, scale range and bias, random tilt, align to
  surface, sinking, brightness and tint, height / slope / shore distance ranges with fades, noise
  mask, preferences for wetness / water flow / curvature, keep away from other generators (with
  a clearance), draw distance.
- **Influence volumes** (a list, applied in order): sphere or box (rotated around y), falloff,
  which generators they affect (none ticked = all), and overrides of any local control
  (multiply, or set = blend toward a value), fading out over the falloff. Pool weights are
  controls too, so a volume can change the mix. Placed with the mouse (a GPU ray march against
  the heightfield); outlines drawn while the panel is open.
- **Placement** (per generator): a grid sized so one object per cell gives the highest density
  the generator can reach (volumes included); one jittered candidate per cell, kept with
  probability local density / highest density times clumping and the masks; rejected near an
  excluded generator's objects (occupancy grid, one bit per generator) or within min spacing +
  0.7 x both bounding radii of its own objects. Cells are decided in stride x stride interleaved
  rounds, so candidates deciding together never miss each other.
- **Per frame:** cull per instance (draw distance, frustum, LOD), plus one cull per shadow
  cascade; per bucket indirect args and visible lists; up to 262,144 instances, 80 meshes, 31 generators.
- Terrain info is written by generateTerrain itself, so placement straight after a rebuild sees
  the new terrain; placement also rebinds the terrain's textures after a resolution change.

**Grass (built): grown around the camera** (`island/grass.js`, `shaders/grass/grass_grow.wgsl`)
- There are too many tufts to store, so none are: every frame a compute pass walks the cells of a grid
  around the camera (one tuft at most per cell) and each cell works out the same tuft every time.
- It grows where the terrain shows its grass material, by the terrain's own rules, and thins out onto
  the soil around it. Tufts shrink into the ground toward the end of the distance.
- The tuft is a normal plant (`grass.json`: 6 bent cards with the picture of `grass_blades.json`),
  drawn by the plant shader: same wind, sheen, shade and bounce. 36 triangles near, then 24, 12, 8.
- Upward normals (Plant Editor, shading) light it like the ground it covers.
- It takes on some of the ground's colour, more far away, so its end does not show.
- Dry tufts: a share of the tufts turns straw-coloured, some more than others.
- No shadows of its own, and not in the leaf voxels.
- Settings: Objects > Grass. At most 384 cells per side: very dense grass over a very long distance
  gets thinner.

### 4.10 Plants and the Plant Editor

One plant system for everything that grows: kelp, seagrass and sea fans now, palms, ferns and
trees later. A plant is a plant; the only difference between one under the water and one above it
is how it moves (see Motion below), picked by where its base stands.

**Plant file** (`assets/plants/<name>.json`, plain JSON, built by `shared/generators/plant.js`):
a name, a seed, how strongly it sways, and a **list of levels**. Level 0 grows from the root;
every later level grows along every part of the level before it. Each level:
- **type:** `tube` (stalks, stems, branches, sponges: round or flattened, with sides, ending in a
  rounded tip or an open top: a rounded lip rolling over into an inner wall and a dark throat; the
  tip radius can flare above the base) or
  `blade` (kelp blades, seagrass, fronds: a flat ribbon with a soft fold down the middle)
- **count** per parent (level 0: from the root, spread over a small disc), and where along the
  parent they sit (from / to)
- **length** (metres) with a random share, shorter toward the parent's tip by a falloff
- **radius** with taper (tube) or **width** with where it is widest (blade)
- **angle** from the parent with a random share, and how children go round the parent:
  `spiral` (golden angle), `alternate` (left / right) or `flat` (in one plane, for sea fans)
- **gravity** (-1 floats up, as kelp does, .. +1 droops), **wobble** (random bending), **twist**
- **strands** (tube): several thin strands wound round the centre line, like a kelp stipe
- **ruffle** (blade): wavy edges, amount and size
- **sink** (child levels): how far each part's base sinks into its parent (0 on the surface, 1 at
  the parent's centre line), hiding the seam; the part grows longer by the same amount so its tip
  stays put, and its own children still sit along its visible length
- **segments**, **sides**, the **material**, and **flutter** (0 stiff .. 1 floppy)

**Shading** (per plant): **soft normals** bend tube normals toward pointing out from the middle of
the plant, so a coral clump shades as one rounded shape instead of many dark-sided cylinders (the
bend fades out near the middle; tubes are open where they join their parent, so nothing there
points inward). **Base shading** scales how much darker parts get toward their base and on deeper
levels.

**Size class** (plant setting): small (simple sway, no shadow: kelp, corals), bush or tree. Bushes and
trees have the wind with gusts, cast shadows in the island and turn into an impostor far away.
- **Bushes, the main cover** (`bush.json`): 26 large bent cards growing straight from the ground, each a
  picture of a whole branch with twigs and about 1100 small leaves (`bush_branch.json`), cut out by its
  alpha in the opaque pass. Spread evenly round and from upright to leaning, each turned about its own
  length (Roll random). The mip levels of the pictures sharpen their alpha, so gaps between leaves stay
  open at a distance; a picture with too many leaves still turns into a solid shape, so leave gaps in it.
  Cards seen edge-on thin out and vanish instead of showing as slivers.
  One blob ball covers the whole bush, read at every vertex of these large cards, and part of it also
  goes into the shine and the light through the leaves (all cards), or those would show the flat cards.
- **Face sun** (cards and blades, 0 .. 1): leaves swing about where they join until their face points up.
  Cards that grow from the ground only turn about their own length, so a bush keeps its shape. Fully up
  leaves a crown thin from the side, so 0.3 to 0.4 looks best. Palms leave it at 0.
- **Crooked, Crooked size** (all parts): smooth noise makes a part wander about its line, as real wood
  does, without changing where it is headed. (Wobble is a small, quick jitter.)
- **Broadleaf bushes** (`broadleaf_bush.json`), as accents: real low-poly leaves on thin stems, shaded by the blob field like
  the cards of trees, so a few leaves read as one mound (darker inside: Crown shade). Their pictures
  are 64 texels each (about 4 MB per variant). LODs end at 6, 12 and 22 times their size, then the
  impostor. Only bushes nearer than that cast shadows.
- **Fern** (`fern.json`): 18 cards growing from one point, each a picture of a whole frond
  (`fern_frond.json`: a stem, side leaves in pairs, and about 2000 leaflets), arched by Bend along. A
  narrow spray like this gets a picture half as wide, so it takes half the memory.
- **Hosta** (`hosta.json`): 22 stalks with one large real leaf each. **Bend across** and
  **Subdivisions across** work on blades as on cards (below 0 the sides curl up). **Ribs** (plant
  material): the leaf bulges up between its veins, as a bump in the shading only; it fades out where a
  rib is thinner than a pixel.
- **Banana** (`banana.json`): a trunk, leaf stalks gathered at its top, and one large blade on each.
  **Tears** (blades): at random rows the leaf splits from the edge to the midrib and each piece hangs a
  little on its own; the same tears in LODs 0 to 2.
- **Elephant ear** (`elephant_ear.json`): built like the hosta. **Lobes at the base** (blades) sweep the
  base back past the stalk into a heart or arrow shape.
- **Side veins** (plant material): veins branch off a midrib instead of running along the leaf; Veins
  below 0 draws them pale. Ribs follow whichever veins are used.
- **Bare patches:** the generator's Noise mask (how strong), Noise size, Noise threshold (how much
  stays bare) and Noise edge softness.

**Trees:**  Broadleaf trees use a third part type, the **card**: a cut-out picture of a whole leafy
twig. **Palms** use real leaflets (blades) instead: few enough (about 30 000 triangles near), with
clean outlines, no overdraw from cut-outs, and sunlight glowing through each one.
- **Palm levels** (`sleeve_palm.json`): trunk, green sleeve (one tube that starts at the trunk's very
  tip carries straight on from it), fronds, leaflets.
- **Gather at the end:** fronds all sit at the top of the sleeve but keep the angle and length of
  their old place along it, so the lowest hang out and the youngest stand up.
- **Longest at:** children longest part-way along (the outline of a frond). **Raised into a V /
  Raised at the tip:** feather children lifted out of the frond's plane, changing along it.
- **Bulge, Bulge at, Bulge size** (tubes): a swelling, for a trunk's foot, a sleeve, a bottle palm.
- **Trunk rings, Rings per metre** (plant material): scars of old leaves, uneven, with bumps; they
  fade out where they would be thinner than a pixel.
- Leaflets are thinned in pairs, and lit by the same leaf light as the cards.
- **Limb bend** (wind): 0 = limbs swing stiffly, 1 = they bend along their whole length, the end a
  little behind the base, with ripples running along the leaflets, so fronds stream in the wind.
- Presets: `sleeve_palm` (short, curved, for the beach) and `tall_palm` (13 m, above the forest).
- **Thicker at the join, Join size** (tubes): the base flares where it leaves the ground or its
  parent, never to more than 3/4 of the parent's thickness.
- **Lumps, Lump size** (tubes): noise pushes the surface in and out, as real vertices with matching
  normals, so trunks are not even cylinders. Stronger in a trunk's foot (roots), none at a join.
- **Saturation** (generator control, for plants and rocks): of all its objects, 1 = as made, 0 =
  grey; also of the light through leaves. **Hue variation, Saturation variation:** every object
  gets its own, packed into its instance (`lib/colour_vary.wgsl`). On trees only the leaves change.
- Every LOD walks its centre lines in the same steps, so nothing shifts when the LOD changes.
- **Sprays** (`shared/generators/plant_spray.js`): the picture comes from another plant file, the
  spray, modelled with real leaves in the Plant Editor. It is drawn from the front into two
  texture arrays when it is needed (4 versions, 1024 x 1024, with mip levels): colour + alpha, and
  normal + light through + how open. Nothing is saved to disk. One spray per plant.
- **Cut close:** each card is a bent strip cut to the outline measured from the spray's mesh, so
  little of it is empty (less overdraw). Bend along and Bend across curve it both
  ways in even arcs (degrees); Subdivisions along and across set its grid at the nearest LOD (half of
  that from LOD 1, not below 2 x 2 unless set lower).
- **Blob normals:** a soft ball sits on every bunch of cards, melted together into one field. The
  field's slope is the normal of the rounded masses of leaves; Blob normals blends the flat card
  toward it (70 % to start), which gives the rounded shape. The field also tells how deep inside the crown a leaf is, which darkens the inside.
- **Leaf normal strength:** the spray's picture holds a normal map of its leaves. It is laid over that
  rounded shape as a detail normal, so each leaf tilts away from it and catches its own light (0 = off,
  1 = as modelled, up to 2 = exaggerated). The impostors are made with it too.
- **Sheen (top side)** (bushes and trees): a waxy shine on leaves that face the sky: a soft highlight
  from the sun, and the sky mirrored at flat angles. Undersides stay matte. It comes on top of the
  material's Roughness, which acts on both sides. Impostors have it too.
- **feather** arrangement: children in pairs left and right, lying in the parent's plane, for
  leaves made of leaflets. **Angle less toward tip** rounds the top of a crown.
- **Bark** (plant material): cracks, patches and bumps along tubes.
- **Shadows:** above the water plants take the object shadows. vs_shadow / fs_shadow in plant.wgsl
  draw them into the cascades (cut out by the alpha), in the editor and in the island. In the
  island only trees cast shadows; the other plants do not.
- **Wind** (`plant/plant_wind.wgsl`): in layers, slow and heavy to quick and light. The trunk leans
  and sways, more toward the top. Every limb and branch has a **pivot** (its joint, the way it
  points, its length, and the branch it grows on); it swings about its joint, with its own phase,
  slower when longer, and carries everything that grows on it. The swing grows from nothing at the
  joint, so nothing tears. The leaves bend and flutter on top. Gusts are soft patches of noise that
  travel with the wind over the island, so they roll through a forest. Sliders: Trunk, Limb,
  Branch and Leaf sway, Flutter; all scale with the island's wind speed. Every LOD has the same
  pivots.
- **Impostor** (`shared/generators/plant_impostor.js`, `plant/impostor.wgsl`): the last LOD of a
  tree is one flat card with pictures of it from 8 x 8 directions over the upper half sphere (192
  texels each, about 38 MB per tree variant), taken when the tree is built. They hold colour,
  normals, ambient light, light through and depth, not lighting: the card is lit every frame by the
  same function as the mesh (`plant/plant_lighting.wgsl`). Each pixel mixes the 3 nearest pictures,
  looked up where the ray meets the stored depth, and writes that depth. It also casts shadows.
  One pixel averages many leaves, so the length of the averaged normals (how much they agree)
  softens the light: without that the shaded side of far trees came out too dark. To compare it with
  the mesh, look at the lit and the shaded side apart; averages over a whole tree hide it.
  Far away the shadow maps are too coarse for a plant to shade itself, and far bushes cast none, so the
  impostor works its own shade out: the sun fades with the way through the ball of leaves
  (BUSH_SELF_SHADE, TREE_SELF_SHADE in `plant_impostor.js`), and half the waxy sheen is left out
  (SHEEN_SHARE). Both were set by drawing the same view with meshes (detail distance 4 x) and
  with impostors (0.25 x), toward the sun and away from it, and matching the brightness.
- **Tree LODs** end at 2, 4, 7 and 11 times the tree's size; LOD 4 is skipped, then the impostor. Over
  the last 15 % of each range both LODs draw, each leaving out the other's pixels in a scattered
  pattern. How far along that is travels in the upper bits of the visible list (trees only).

**Vertex data** (20 floats): position + material (+ 256 x pivot number); normal + how far along its own part (0 .. 1);
path length from the root (metres, along the chain of parts), length along its own part, place
across a blade (-1 .. 1), a random number per part; the flutter direction (across a blade) + the
level's flutter; for cards the picture's right-hand direction (for tubes the way they run) + how open to the sky. Every LOD carries the same data, so sway does not jump between LODs.

**Motion** (`shared/shaders/plant/plant.wgsl`, one function, two inputs). The whole plant bends
as a chain: the sideways push at a point grows with its path length from the root to the power
1.25, and the point drops a little as it bends so stalks keep their length.
- **Under the water** (the base is below sea level): a slow back-and-forth surge on the swell's
  period plus a steady lean along the current, as a wave that travels up the stalk (so a 20 m
  kelp column ripples like a rope instead of tipping as one stiff piece), with a second faster
  harmonic, a phase that drifts across the bed so waves roll through a kelp forest, and more
  movement in shallow water. Blades also bend on their own from where they attach (Blade sway),
  following the surge a little behind the stalk (Blade lag) so they stream and trail, and flutter
  with a wave running along them (Flutter, Flutter speed).
- **Above the water:** simple wind: sway along the wind with slow gusts, and leaf flutter. Trees
  have their own wind with pivots (above).
The current follows the wind direction; strength, surge and surge period are in the island's
Objects tab (Plant motion), and each plant scales them by its own sway amount.

**Plant materials** (`assets/plant_materials/<name>.json`, `shared/generators/plant_material.js`):
base and tip colours (blended along each part), a variation colour on a share of the plants
(e.g. brown kelp among green), dried tips (below), translucency with its tint (light through a blade from behind),
roughness, darker edges and veins along blades. A plant uses up to 4.

**Dried tips** (`leaf_drying` in `plant/plant_albedo.wgsl`): blades turn yellow, then brown, from the
tip (and the edges) inward with a ragged front. Old fronds go first and farthest: a frond's age is how
far it leans from upright, plus some luck of its own, and its leaflets share it. Age, luck and place
along the frond are packed with the blade's random number (`packLeaf` in `plant.js`), so the vertices
did not grow. The drier, the rougher, and the waxy sheen fades with it (half gone on yellow, all of it
on brown). On the palms, broad leaves, ferns, bushes, grass and trees; the pictures of sprays and impostors get
it too.

**Textures on corals and sponges:** a plant material can name a Material Editor material (`texture`, with
its size, colour and bump strength; tubes only). It is laid on from three sides at the point where it is on
the plant before the plant moves (`textured` in `plant/plant.wgsl`, which samples as the terrain and rocks
do), so it sways along. Middle grey keeps the plant's own colours, so one texture serves every colour.
Up to 4 at 512 px (`syncMaterialArray` finds them layers). `coral_polyps` on the branching, fan and
budding corals and the sea fans, `sponge_pores` on the sponges; the domes are rocks with `coral_brain`.
**Reload materials** picks up changes to all of them.

**In the island:** plants are placed by the same scatter generators as the rocks (4.9): a
generator is either a rock or a plant generator, and a plant generator's pool picks plant files.
All the generator controls apply (density, clumping, height, slope, shore, noise and masks,
volumes, keep-away). Plants are drawn through the same culling and LOD buckets as the rocks, with
the plant shader. A plant has two sizes: its footprint (spacing between plants) and its reach
(culling and LOD distance).

**Plant Editor (`editors/plant/`):** same framework as the Fish Editor: Plant (name, seed,
sway), a Levels list with the selected level's controls, Material (the selected level's plant
material), and a Preview with the motion (under / above water, current, surge, wind) and a
LOD picker. The preview uses the island's plant shader. Save writes the plant and any changed
materials.

**Underwater presets:** giant kelp (a 3-strand stipe with buoyant ruffled blades), seagrass (a clump of
long thin blades), sea fan (flat rigid branching tubes), corals and sponges. Land plants: see 5a.

### 4.11 LODs

LODs are mostly **regenerated** from the same definitions at lower detail:
- **Rocks and SDF corals:** LOD 0 meshed with surface nets; LOD 1 - 5 decimated from it (quadric
  error metrics) to per-rock triangle fractions, normals from each LOD's own triangles. (Coarser
  grids were tried first; below a third of the grid they lost the shape.)
- **Plants:** the generator builds all 6 LODs directly: fewer segments and sides, strands merged
  into one stalk, blade folds and ruffles dropped, then every 2nd / 4th / 8th blade kept (wider, so
  the plant keeps its fullness). Sway data is kept on every LOD so sway does not jump. Trees
  also have an impostor (4.10).
- **Impostors** (far distance): octahedral impostors (atlas of views with normals and depth),
  built for trees; later palms and large rocks, lit through the same path including probes.
- **Terrain and ocean:** clipmaps.
- **Cliff band:** chunked LODs with stitching or skirts.
- **Fish:** fewer body segments at distance, then culled past a fade distance.
- **Switching:** GPU per-instance LOD selection by screen size, short dithered cross-fades
  smoothed by TAA. LOD distances tuned per asset to avoid silhouette popping.

### 4.12 Sky, clouds and weather (from Cloudscape)

**Clouds: implemented** (island/clouds.js, shared/shaders/clouds/, settings in the Clouds tab).
Ported from Cloudscape, with Cloudscape's model and units (km, planet centre at
( 0, -ATMO_RG, 0 )).

Atmosphere (already in place before the clouds):
- Hillaire (2020) atmosphere: transmittance and multi-scattering LUTs, sky irradiance at two
  heights rebuilt every frame.

Noise (cloud_noise.wgsl, baked once and again when a noise type changes):
- Shape noise 128^3 (Perlin-Worley by default), detail noise 64^3 (Alligator by default), both
  mipmapped; weather map 512^2 (r = coverage, g = cloud type); curl map 128^2.

Cloud model (cloud_model.wgsl, shared by the march and the reflection capture):
- Schneider (Horizon / Nubis): weather map coverage and type, height profile per type, shape
  eroded by two detail octaves (mid, fine) with curl distortion.
- Lighting: two-lobe Henyey-Greenstein phase (silver lining), powder term (weaker looking away
  from the sun), optional Nubis in-scatter probability (Crease shade), top/bottom sky ambient.
- **Multiple scattering** (Wrenninge octaves): four octaves, each with half the optical depth of
  the one before and half the phase eccentricity. The Multi-scatter setting blends the higher
  octaves toward isotropic scattering and slows their energy falloff (0.5 to 0.7). This is what
  keeps the side facing away from the sun bright. One place: cloud_octave_phases and
  cloud_scatter.

Passes (cloud_march.wgsl, every frame):
- **cs_shadow:** cloud shadow map, a fixed 1024^2 square of sea level, +-25 km around the
  island (renderer.cloud_shadow_map, owned by the renderer). Each texel holds the sunlight that
  gets through the cloud layer. Shadows on the ground scales it.
- **cs_cover (sky dimming):** one workgroup averages the shadow map and darkens the ground sky
  irradiance (irradiance[ 0 ]) in place, after it was rebuilt for the frame. Every receiver
  then gets flatter light under heavy cover with no change of its own. Auto exposure reads the
  same value, so it partly compensates.
- **cs_march:** low resolution (quality preset scale), stops at the scene depth, aerial
  perspective in front of the clouds. Also adds the sun shafts (below).
- **cs_temporal:** reprojection with depth-aware history and a 3 x 3 neighbourhood clamp.
- **Composite:** bilateral (depth-aware) upsample, premultiplied blend over the HDR target,
  after the water and before the tonemap.

Cloud shadows on receivers (lib/cloud_shadow.wgsl): a point is followed down the sun's
direction to sea level and the map is read with a manual bilinear textureLoad. Used by the
terrain, rocks, ocean sun light, spray lighting and the reflection capture. Outside the
square: no cloud shadow.

Reflections: the reflection cube's sky uses a cheap cloud march (cloud_sky, 32 steps, mid
detail octave only), so the clouds show in the water.

**Sun shafts** (sun_shafts in cloud_march.wgsl, marched in cs_march, 24 steps out to 30 km or
the cloud base). Two parts, both following the cloud shadow map through the air:
- Removed: the sunlight the real atmosphere scatters in air that a cloud shadows. The scene
  and sky already contain the fully lit version, so it is subtracted. Strength scales it,
  clamped to the lit amount so the result never goes negative.
- Added: Shaft haze, extra haze only the shafts see (same height falloff as the scene's haze,
  Mie phase, no extinction), lit only where the sun gets through. Always positive. This is
  what makes the beams read without fogging the scene.
- Clouds only cast shafts for now; the island's ridges do not (see open questions).

Still to do:
- **Weather:** weather-map-driven storm cells that build and decay, rain shafts under heavy
  cells, lightning (short in-cloud light flashes).
- **Rain wetness:** darkens albedo and lowers roughness on terrain, rocks and plants (SSR then
  shows wet surfaces).
- Ambient from the sky SH / reflection cubemap.

### 4.13 Reflections

Ocean reflections are **implemented** (`island/reflections.js`,
`shared/shaders/reflection/reflection_capture.wgsl`, SSR in `ocean/ocean_render.wgsl`).

- **Reflection cubemap:** HDR cube around the camera (128 / 256 / 512 per face, 256 default)
  with the sky and terrain only (no rocks, no placed objects). Each pixel marches the
  heightfield (steps grow with height above the ground, then refined); terrain colour is
  every material weighted by the shared rules (`terrain/terrain_rules.wgsl`, also used by
  the terrain shader) at its average colour (a small mip), lit by the sun with the heightfield
  shadow and the sky, with aerial perspective. Rays reaching the sea first get the simple sea
  colour; the sky has no sun disk (the water draws its own glint). One face per frame (1-6
  adjustable); all six are redrawn when the sun / haze changes, the terrain is regenerated or
  the camera moves more than 150 m. Its mip chain (2 x 2 averages) gives blurrier levels for
  rough water, chosen from the slope variance.
- **Ocean SSR (inside the ocean shader):** the reflected ray, following a smoothed normal (the
  waves at a blurrier mip, smoothness adjustable, so neighbouring rays stay coherent), is
  marched against the scene depth copy with steps growing quadratically, refined by bisection;
  the hit colour is read filtered from the scene colour copy. Fades at the screen edges,
  toward the end of its distance and on rough water (where the blurred cube wins).
- **Still to do (phase 12):** general SSR for other surfaces with Hi-Z tracing and a blurred
  (mipped) scene colour, TAA-friendly jitter, clouds in the cube.
- Main beneficiaries: water, rain-wet surfaces, glossy leaves.

### 4.14 Post and image quality

- **TAA (built)** (`shared/taa.js`, `post/taa.wgsl`): the camera moves by part of a pixel every frame
  (8 places), and each picture is blended with the last one.
  - Follows the camera only, from the depth. Leaves, fish and waves do not report their motion: the
    last picture is pulled into the range of colours seen around the pixel now, which removes trails.
  - Keeps less of the last picture while the view moves, and adds sharpening after the blending.
  - The clouds keep the steady camera (they smooth themselves), and the lens flare takes the small
    move out again.
  - The lens and the final pass read `renderer.picture`: the TAA picture, or the scene without it.
- **Resolution cap (built)**: 900p, 1080p, 1440p (default) or native. The finished picture gets at most
  that many pixels, in the window's own shape, and the browser stretches it over the window.
  - The render scale works inside it: 80 % of a 2560 x 1440 picture draws the scene at 2048 x 1152. So TAA always
    rebuilds by the same amount, whatever the screen, and the lens effects cost less on big screens.
  - The panel and text are page elements and stay sharp.
- **Render scale (built)**: the scene is drawn 50 - 100 % of the canvas each way, and TAA rebuilds it at
  full size (more small camera moves, and new pixels count by how close they fell). `renderer.size` is
  the scene, `renderer.output_size` the canvas. Lens, bloom and flare work at full size.
  - Textures are read as sharp as at full size: every gradient is multiplied by `frame.texture_scale`.
  - Without TAA the final pass stretches the scene with a bicubic filter.
  - 80 % by default. 75 % measured 20+ fps more than full size, and is hard to tell apart. Below about 65 % the thin
    leaves break up.
  - Settings: Display > Resolution and anti-aliasing.
- **Lens effects (built)**, carried over from Cloudscape (`shared/lens.js`, `post/bloom.wgsl`,
  `post/tonemap.wgsl`): bloom, lens flare, distortion, chromatic aberration, vignette, contrast,
  saturation, sharpen, letterbox. All but bloom run in the final pass. Settings: Scene > Lens.
  - The flare (`shared/lens_flare.js`, `post/flare.wgsl`) is drawn at half resolution: glow, streak,
    starburst, circles with bright rims cut off toward the edges, a ring and a thin haze. Edge flash:
    near the edge of the picture it brightens and smears along it, then fades outside.
  - It is hidden by whatever stands in front of the sun (scene depth) and by the clouds (their
    shadow on the camera), and follows changes over about 0.1 s so nothing pops.
  - The same under the water, but no flare.
  - Desaturate the brights: takes colour out of the bright parts only, as film highlights do.
  - Distortion is 0 by default: bending the finished picture loses fine detail in the rows that fall
    between its pixels, which showed as faint horizontal bands. When it is on, a bicubic filter and
    sharpening that depends on the row keep the bands faint.
  - Tone mapping is ACES (Hill's fit, `aces` in `lib/common.wgsl`), before contrast and saturation.
  - Off unless a page writes the settings, so the editors show the plain picture.
- **Eye adaptation (built)** (`shared/eye_adaptation.js`, `post/eye_adaptation.wgsl`): an offset in stops on
  top of the exposure from the time of day and the depth under the water. Settings: Scene > Eye adaptation.
  - One workgroup reads 48 x 32 points of the picture (the middle counts more), leaves out the darkest
    10 % and brightest 5 %, and moves the offset part of the way: 2 s into light or shade.
  - The picture is measured against the daylight on open ground, so the time of day and cloud cover keep
    their look. Open beach and sea are about neutral, deep jungle gets the full +1.5 EV
    (strength 1 by default, so the limits of -1.0 and +1.5 EV do the holding back).
  - Neutral is higher when the sun is low: the sky then outshines the ground in every view.
  - Fades out in the first half metre under the water, which has its own adaptation.
  - Nothing is read back to the CPU. The editors never write the offset, so it stays zero there.
- Dynamic resolution.

### 4.15 Startup and loading screen

Generating everything at startup will take a while, so loading gets a proper screen:
- **Staged generation** in a fixed order, each stage reporting progress:
  1. shared noise textures
  2. materials (all definitions)
  3. terrain base shape, erosion, masks
  4. shoreline SDF, cliff band, rocks and their LODs
  5. leaf atlas, plants and their LODs, impostors
  6. scatter (plants, rocks, corals, kelp), fish
  7. AO / horizon bake, first full probe update
  8. sky / atmosphere LUTs, cloud noise
- **Display:** overall progress bar, current stage name and per-stage progress, and an
  estimated time.
- **Responsiveness:** work is split into small GPU submissions so the page and the loading
  screen stay animated (no frozen tab).
- **Reveal:** a fade into the first frame once everything (including the first probe
  update) is ready, so nothing pops in.
- **Errors:** clear message if WebGPU is unavailable or the device is lost.
- **No caching.** Everything is regenerated on every load. Revisit (for example browser
  caching keyed by the definition JSON) only if generation times turn out too long.
- **Generation is always full quality.** Quality settings never change what is generated.

### 4.16 Quality settings

Quality presets (built, `island/quality.js`; Display > Quality): Low, Medium, High and Ultra change only
how the generated scene is drawn. Each sets the same few normal settings, which can still be changed
by hand afterwards (the dropdown then shows Custom): resolution cap, render scale, cloud quality, water
detail, the distance where rocks and plants get simpler, shadow distance, and grass density and
distance. High is the settings' defaults, so it follows when they change. The browser remembers the choice.

### 4.17 Shadows (implemented)

- **Terrain:** heightfield march toward the sun (soft, reaches the horizon, cheap). Kept for the
  terrain even with shadow maps: cascades would mean drawing the terrain 4 more times per frame
  and still only reach a few hundred metres. If it ever shows up in profiling, it can be baked
  into a horizon map per sun direction.
- **Objects (rocks now, plants later):** 4 cascaded shadow maps, 2048 x 2048, depth32float, out to
  600 m by default ("Object shadow distance"). Practical split (lambda 0.75), a bounding sphere
  per slice (stable size), the sun view snapped to whole texels (no edge crawl), slope-scaled
  bias plus a normal offset, 3 x 3 filtered compare, blend band between cascades.
- Casters are culled per cascade on the GPU and draw two LODs coarser than on screen
  (`rock/rock_shadow.wgsl`, depth only). Receivers (terrain, rocks) take the darker of the
  heightfield shadow and the cascades (`lib/shadows.wgsl`, `lib/shadow_info.wgsl`,
  `island/shadows.js`).

### 4.18 Fish and the Fish Editor

Schools of fish around the reef, made from species files written by the Fish Editor. Built in
four steps, the runtime first (so the editor writes exactly what the runtime needs):

1. **Body builder and rendering** - fish bodies made from a species file, drawn instanced, with
   the swimming animation and shading; fish swim on simple paths to check the look.
2. **GPU schooling (boids)** - flocking, terrain avoidance, depth bands, wandering schools,
   scattering away from the camera.
3. **Tuning** - fish counts, schools, performance.
4. **Fish Editor** - body profiles, fins with modifiers, materials, species and behaviour.

**Species file** (`assets/fish/<name>.json`, plain JSON): body + fins + materials + behaviour.
The island loads the species files and builds the meshes at startup (no mesh assets).

**Body** - lofted from nose to tail along the fish's length from two curves:
- side profile: top and bottom edges (height, and the arch of the back / belly line)
- top profile: width along the body
- each slice is an ellipse fitted to that slice's height and width, centred on the side
  profile's midline (so back and belly can differ)
- length, and the number of slices / points around each slice (mesh resolution, LODs)
- an optional "pinch" slider (sharper back / belly ridge, squarer bodies) may be added later

**Fins** - a 2D outline drawn in a profile editor, attached at a point along the body with an
angle: tail, dorsal, anal, pectoral (left and right mirrored), pelvic. Modifiers applied in
order: bend (curl along or across), twist (along the length), ripple / noise (wavy edges and
membrane), spines (ridges with membrane between), edge taper. Each fin also says how it moves
when swimming (follows the body wave, flutters, folds when gliding). Until the editor exists,
fins are a simple flat tail.

**Materials** - layered controls (no node graph to start): base colour from back to belly,
silver / iridescent flank, pattern layers (stripes, bars, spots, mottling) with colour, scale,
rotation and region mask, fin translucency, scale pattern strength, roughness. Saved on their
own and assigned to the body or to single fins, so one material can be used by many species.

**Swimming** - a wave travelling down the body, small at the head and large at the tail; the
tail beat follows the fish's speed (fast when bursting, slow when gliding); the body leans into
turns.

**Shading** - countershading (dark back, light belly), a silver flank that flashes as a fish
turns toward the sun, patterns and scales from the material. Lit by the water light at the
fish's depth (caustics and god rays included) and fogged like everything else underwater.

**Schooling (GPU boids)** - a compute pass moves all fish each frame:
- each fish follows its neighbours' heading, keeps its spacing and stays with its school
  (neighbours found through a spatial grid)
- steers away from the seabed and rocks using the terrain height map, and keeps to its
  species' depth band
- each school heads for a goal that wanders slowly around the reef
- fish scatter away from the camera when it comes close, then regroup

**Behaviour per species** - size range, school size, swim speed, depth band, how skittish.
The species file's `boids` settings: sight (m), personal space (body lengths), alignment,
cohesion, separation, goal pull, turn rate (radians per second), acceleration (m/s per second),
flee distance (m from the camera inside which it swims away) and flee strength.

**Spawning around the camera** - fish are only simulated near the camera, like the people and
cars of an open-world game. A fixed pool of slots on the GPU (Max fish, default 4000) is split
into school blocks of up to 32 fish:
- a block whose school is past the despawn distance is freed; a free block tries a random point
  in the spawn shell around the camera (between the inner and outer spawn distances), and spawns
  a whole school there if the water is right
- each species has a density in the world from procedural noise (its own scale, threshold and
  seed; no painted maps), times its habitat (water deep enough for its depth band). A point is
  accepted by the total density there, and the species picked weighted by each one's density;
  the same places always favour the same fish
- school sizes come from the species file; schools bigger than a block form by blocks of the
  same species merging (the boids)
- spawn inner / outer and despawn distances are separate sliders (not tied to the fog), so
  quality presets (high / medium / low) can set them later
- each species draws once, indirectly, from a list of its live fish made on the GPU
Fish spawners (built): where fish live is no longer in the species files. Like the rock
generators, a list in the island's Objects tab saved as `assets/terrain/fish_spawners.json`
(`shared/generators/fish_spawners.js`), each with: a pool of up to 4 species with weights,
density noise (patch size, threshold, amount, seed), water depth range, distance out from the
coast, height above the seabed, steepest seabed slope, a share of Max fish (its cap, counted on
the GPU each frame) and an optional school size. The island loads only the species the pools use
(no registering); a free school block takes the spawner with the most density at its spot (by
weight), then a species from its pool; each species' depth band still applies. Up to 16
spawners and 16 species.

**Cost** - one instanced draw per species and LOD; full mesh near, simpler mesh further out;
nothing drawn past the underwater fog.

**Fish Editor** (`editors/fish/`) - its own page with a live preview: the fish swimming in
place, underwater lighting, a turntable view. Edits body profiles, fins, materials, and the
species' behaviour, and saves the species JSON.
Built: body profiles and fin outlines are edited as curves in a pane under the preview
(`editors/framework/curve_editor.js`); fins are a list (type, place on the body, angle, bend,
twist, ripple, follow, flutter, material); fish materials are their own files in
`assets/fish_materials/` (`shared/generators/fish_material.js`: back / belly colours, silver,
roughness, translucency, scales, up to 4 pattern layers), picked by name for the body and each
fin. The preview draws with the island's fish shader. Save writes the species and every material
changed since it was loaded.

## 5. Phases

1. **Foundation** - WebGPU device, render loop, camera, helpers, shared WGSL library (noise, maths, SDF), loading screen shell, placeholder sky (Cloudscape atmosphere only, no clouds) so phases 2-7 are judged under a real sun and sky.  **Done.** Noise library: value, Perlin, simplex (not tileable), Worley (F1, F2, F2-F1, cell id), Gabor, fBm / ridged / billow / hybrid, domain warp. Blue noise, Gaussian noise, scatter/splat and filters moved to phase 3.
2. **Terrain** - base shape and seabed, erosion, masks, mask preview.  **Done.**
3. **Editor framework + Material Editor** - shared framework, linked stacks, evaluator, noise/filter library, presets, previews, JSON export.  Starter presets: sand, wet sand, limestone, soil, grass / moss, reef rock.  **Done.**
4. **Terrain shading** - mask-driven blending, height blend, triplanar, materials from JSON.  **Done** (first pass; tune later).
5. **Rock Editor + rocks** - SDF stacks, surface nets, LODs, cliff band, hero arch, scatter rocks, contact blending, AO bake.  Split into 5a (Rock Editor, **done**), 5b (generators, volumes, rocks in the island, object shadows, **done**) and 5c (placed objects, terrain cliffs, cliff generators, **built**; the hero arch was dropped).
6. **Ocean** - FFT, clipmap geometry, shoreline SDF, near-shore waves, clear water, caustics, foam.  Pass 1 (open water: FFT, rings, lighting, refraction, foam) **done**; reflections **done**; pass 2 (shore simulation, surf foam) **done**; caustics **done**.
7. **Underwater** - transition, medium, Snell's window, god rays, particles, seabed.  **Done** (first pass).
8. **Sky and clouds** - port Cloudscape to WGSL, octave multi-scatter, weather, rain, lightning, wetness.  Clouds, cloud shadows, reflections, multi-scatter, sun shafts and sky dimming **done**; weather, rain, lightning and wetness to do.
9. **Global illumination** - leaf voxels (4.8) instead of a probe grid.  **Done.**
10. **Plant Editor** - level-based generator, leaf atlas, wind attributes, archetype presets, LODs, impostors.  Underwater plants, trees, palms and bushes **done**; ferns, hostas, bananas and grass **done**; a few more plants **to do later** (5a).
11. **Foliage and reef** - scatter layers, rock-top scatter, kelp and current, corals, fish (4.18).  Fish, Fish Editor, corals, kelp, reef and island plant cover **built**; ferns, hostas, bananas and grass **done**; a few more plants **to do later** (5a).
12. **Polish** - SSR with cubemap fallback, TAA, fog and atmosphere tie-in, post, loading polish, performance.

Notes:
- Milestones: A = phases 1-4 (the island exists), B = 5-7 (coastline and water),
  C = 8-9 (light and atmosphere), D = 10-12 (life and polish).
- Each phase ends with something viewable in the browser, is planned in detail before code is
  written, and updates this document when signed off.
- Materials tuned in phase 4 are expected to need a re-tune once GI lands in phase 9.

## 5a. Progress and planned work

**Built**
- Terrain with detail down to 10 cm (it stays at that), terrain materials, cliffs, rocks, placed objects.
- Ocean: open water, shore waves, foam, reflections, caustics, fog and glow, saturation from above.
- Underwater: fog, sun shafts, particles, bubbles, reef on the seabed, corals, sponges, kelp, seagrass.
- Fish: schooling, spawners, Fish Editor.
- Sky and clouds, cloud shadows, object shadows.
- Lens effects from Cloudscape (4.14).
- Wet shore on terrain and rocks (4.1b).
- Granite cliffs with displacement, boulders at their foot, and the beach blended into them.
- TAA, render scale, resolution cap and eye adaptation (4.14).
- Light between the plants from leaf voxels: sky visibility, sunlight and one bounce (4.8).
- Editors for materials, rocks, fish and plants, with triangle counts.
- Land plants, all with LODs, wind, impostors and per-instance colour changes:

| Plant | File | Made of |
|---|---|---|
| Lorito tree | `lorito_tree` | wood, and cards of leafy twigs |
| Beach palm, tall palm | `sleeve_palm`, `tall_palm` | real leaflets |
| Bush (main cover) | `bush` | 26 large bent cards |
| Broadleaf bush (accent) | `broadleaf_bush` | real leaves |
| Fern | `fern` | one bent card per frond |
| Hosta | `hosta` | real leaves with ribs |
| Banana | `banana` | real torn leaves |
| Elephant ear | `elephant_ear` | real heart-shaped leaves |
| Jungle grass (around the camera, 4.9) | `grass` | 6 bent cards per tuft |

**More plants, to do later (the island is full enough for now)**
1. Hand-leaf bush (like fatsia, a lighter green).
2. Flowering bushes: pink, and pale yellow.
3. Beach grass: taller and paler, where the sand meets the plants (maybe; there are dry tufts now).

**After those**
- "Grows from" setting in the Plant Editor: any level can grow from any other. Needs more than
  5 levels and 4 materials per plant.
- Palm fruit clusters, and fronds that are dead and hang down (their colour is done: dried tips).

**Rendering, to do**
- Maybe: screen-space ambient occlusion for fine contact shadows.
- Weather: rain, lightning, wetness (phase 8).
- **Sea fog (built):** `island/sea_fog.js`, `sky/sea_fog.wgsl`: a low fog bank in a ring around the
  island that melts the water's horizon into the sky (Scene > Sea fog). Its colour is the clear sky's
  just above the horizon, its thickness along a ray is worked out exactly; one fullscreen blend after
  the clouds.
- **Camera (built):** `shared/camera.js`: a click captures the mouse (Tab or Esc frees it); look and
  movement are each smoothed twice in a row, so they start and stop softly. H hides every overlay.
- SSR for surfaces other than the ocean (phase 12).

## 6. Open questions

- None blocking. Island size, heightmap resolution and erosion settings are starting values
  to tune while iterating.
- General SSR (other surfaces, Hi-Z) is still in the polish phase; the ocean has its own SSR.
- Sun shafts from the terrain (ridges shadowing the air): tried with a sun shadow ceiling map,
  removed; the difference was too small to justify the cost.

## 7. Out of scope (for now)

- Inland lakes or lagoons.
- Boardwalks, stairs, lookouts and other man-made structures.
- Large sea creatures (mantas, whales and so on).

## 8. References

- Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique" (2020).
- Schneider, "The Real-time Volumetric Cloudscapes of Horizon: Zero Dawn" (2015) and "Nubis" (2017).
- Wrenninge et al., multiple-scattering octave approximation (Oz: The Great and Volumetric, 2013).
- Tessendorf, "Simulating Ocean Water" (2001).
- Bruneton, Neyret, Holzschuch, "Real-time Realistic Ocean Lighting using Seamless Transitions from Geometry to BRDF" (2010).
- Mei, Decaudin, Hu, "Fast Hydraulic Erosion Simulation and Visualization on GPU" (2007).
- Jump Flooding Algorithm (Rong and Tan, 2006).
- Reynolds, "Flocks, Herds, and Schools" (boids, 1987).
- Surface Nets (Gibson, 1998).
- Octahedral impostors (as used in Fortnite / UE ImposterBaker).
- Pivot Painter (Unreal Engine) and SpeedTree wind.
- Substance 3D Designer node library (noise and filter reference).
- Abyssal Garden (github.com/Noniv/abyssal-garden): WebGPU underwater scene, density and technique reference.
