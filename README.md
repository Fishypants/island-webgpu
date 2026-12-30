# Island WebGPU

**A fully procedural tropical island, running in real time in your browser.**

Fly over the jungle, follow the waves as they break and run up the beach, then dive under the surface to the reef. The terrain, rocks, plants, corals, fish, clouds and materials are all generated on your graphics card when the page loads. There are no 3D models, no scanned textures, no game engine and no libraries: just JavaScript and WebGPU shaders.

**[Launch the live demo](https://Fishypants.github.io/island-webgpu/)** &nbsp;|&nbsp; **[Watch the trailer](https://youtu.be/PCp8lV9UalA)**

[![The island from above](screenshots/island_webgpu_screen_00.jpg)](https://youtu.be/PCp8lV9UalA)

| | |
|---|---|
| ![A sheltered bay](screenshots/island_webgpu_screen_01.jpg) | ![Cliffs and beaches along the coast](screenshots/island_webgpu_screen_02.jpg) |
| ![A sandbar below the granite peak](screenshots/island_webgpu_screen_03.jpg) | ![Inside the jungle](screenshots/island_webgpu_screen_04.jpg) |
| ![A fish passing the reef in shafts of light](screenshots/island_webgpu_screen_05.jpg) | ![Sunset over the bay](screenshots/island_webgpu_screen_06.jpg) |

## Highlights

- **An FFT ocean that becomes a live shoreline simulation**, so the waves you see out at sea are the ones that break and wash up the sand
- **Voxel global illumination** for the jungle: soft shade under the canopy, and sunlight bouncing green off the leaves and warm off the sand
- **A GPU-eroded island** with cliffs, beaches and a reef
- **A jungle of generated plants**: palms, trees, banana plants, ferns and more, with layered wind and up to 262,144 placed objects
- **A complete underwater world**: coral reef, kelp, schooling fish, light shafts, caustics and bubbles
- **Volumetric clouds and a physically based sky**, from noon to sunset
- **Four built-in editors** for materials, plants, rocks and fish

## Try it

1. Open the [live demo](https://Fishypants.github.io/island-webgpu/) on a desktop computer, in a recent version of **Chrome** or **Edge**. Other browsers with WebGPU support may work too.
2. Wait while the island is built. The first visit takes longest, because your browser has to compile all the shaders.
3. Click the view to capture the mouse, and fly with `W` `A` `S` `D`. Don't forget to go underwater.

A dedicated graphics card is strongly recommended. If it runs slowly, open the **Display** tab and pick a lower **Quality** preset.

### Running it locally

1. Click the green **Code** button at the top of this page, choose **Download ZIP**, and unzip it. (Or clone the repository.)
2. Start a small local web server. Browsers block pages like this one when they are opened straight from disk, so double-clicking `index.html` won't work.
   - **Windows:** double-click `start_server.bat`. It opens the island in your browser, with nothing to install. If Windows warns you about the file, click **More info**, then **Run anyway**.
   - **Mac, Linux or Windows with Python 3:** run `python3 -m http.server 8000` in the project folder (on Windows, `python`), then open <http://localhost:8000>.
3. Make sure it opened in Chrome or Edge. If not, copy the address over.
4. When you're done, close the server window to stop it.

The editors can save straight into the project when you use `start_server.bat`. Anywhere else, including the live demo, saving downloads the file instead.

## Controls

| | Keyboard and mouse |
|---|---|
| Look around | Click the view to capture the mouse; `Tab` or `Esc` frees it |
| Fly | `W` `A` `S` `D` (or the arrow keys) |
| Down / up | `Q` / `E` (or `Ctrl` / `Space`) |
| Fly faster | Hold `Shift` |
| Change flying speed | Mouse wheel |
| Hide / show the whole interface | `H` |
| Noise viewer | `N` |

Almost everything can be changed live from the settings panel: time of day, wind, waves, clouds, fog, plant placement, camera, lens and more.

## How it works

### Ocean

- **Open sea:** FFT waves (Tessendorf) in three cascades of 256 x 256, tiling at 250 m, 40 m and 7 m, driven by wind speed and direction. Drawn on camera-centred rings that reach to the horizon.
- **Shoreline:** a real-time shallow water simulation (after Chentanez and Muller) on a 1024 x 1024 grid with cells of about 0.8 m. It runs in a band along the coast and is driven by the open sea around it. Waves steepen, break, run up the real slope of the beach and drain back down.
- **Foam, spray and mist:** the simulation makes foam where water breaks and carries it along like a dye. GPU particles add spray, mist and clumps of bubbles that ride the surface.
- **Light:** sun glint and reflections stay consistent from the nearest ripple to the horizon (Bruneton et al.). Reflections combine screen-space ray marching with a live cubemap. Water absorbs red light first, so it shifts from clear to turquoise to deep blue, and sunlight glows through the wave crests.

### Underwater

- The waterline is worked out per pixel, so waves can cut right across the lens.
- Colour is lost with depth and distance, with light shafts, caustics, drifting specks and the sky seen through the surface from below.
- **Fish** are boids simulated in compute shaders, in schools that keep to the depths and places that suit their species. Their bodies are generated from profile curves.
- Kelp and corals sway with the swell, and vents on the reef let out streams of wobbling bubbles.
- Dive in and a swarm of bubbles follows you down. Come back up and water runs off the lens, leaving drops that refract the scene.

### Lighting

- **Voxel global illumination:** every plant and rock adds its leaf area to a 256 x 256 x 16 voxel grid that follows the ground. Rays through the grid work out how much sky reaches each cell and from which side, then how much sun, then one bounce of light from sunlit leaves, rocks and ground. It updates when the sun moves, one layer per frame, so there is no hitch.
- **Shadows:** four cascaded shadow maps for plants and rocks, soft ray-marched shadows for the terrain, and cloud shadows drifting over everything.
- **Exposure:** the camera adapts like an eye when you move between the open beach, the deep jungle and the water, entirely on the GPU.

### Terrain

- The island is shaped from noise at 2048 x 2048, then eroded in compute shaders: flowing water that carries sediment (Mei et al.) and crumbling slopes.
- The simulation also produces masks such as wetness, water flow and curvature, which decide where sand, soil, grass and rock go.
- Drawn with a quadtree of detail levels that morph into each other, down to 10 cm triangles with displacement up close.

### Plants

- One level-based generator grows everything from palms to kelp. Each plant is a small text file.
- **Wind** is layered: trunks lean, each branch swings about its own joint, and leaves flutter, with gusts rolling across the island.
- **Leaves** let light through, have a waxy sheen, and dry out to yellow and brown from the tips.
- Leaf cards borrow their shading from soft blobs around each clump, for full, rounded foliage.
- **Far away**, trees and bushes become octahedral impostors: one card with pictures from 64 directions, still lit in real time.
- **Grass** is never stored. It is grown around the camera every frame.

### Rocks

- Rocks are modelled as signed distance fields on the GPU, meshed with surface nets, then simplified into six levels of detail.

### Placement

- Compute shaders scatter all of it by height, slope, distance from the shore, wetness and noise, while keeping objects from overlapping. The GPU then does the culling and picks the level of detail for each object.

### Materials

- Sand, rock, soil, foam and coral come from layered noise, shapes and filters, in a format inspired by Substance Designer. They are built when the page loads.

### Sky and image

- Clouds and atmosphere come from my earlier project, [Cloudscape](https://github.com/Fishypants/cloudscape): ray-marched volumetric clouds with multiple scattering, a precomputed atmosphere, and sun shafts.
- A low bank of sea fog melts the horizon into the sky.
- Temporal anti-aliasing rebuilds the picture at full resolution from a smaller one, followed by bloom, lens flare, chromatic aberration, vignette and ACES tone mapping.

## The editors

Everything on the island was made with four editors, which are included. Open them from the buttons at the top of the settings panel.

| Editor | What it does |
|---|---|
| **Material** | Builds tiling materials from stacks of noise, shapes and filters. Stacks can feed into each other. |
| **Plant** | Grows plants level by level: trunk, branches, stems, leaves |
| **Rock** | Sculpts rocks and corals from distance field layers |
| **Fish** | Shapes bodies and fins with curves, and sets colours, patterns and schooling behaviour |

## Project layout

```
index.html      the island
island/         island code: ocean, terrain, placement, clouds, fish, panels
editors/        the material, plant, rock and fish editors
shared/         generators, GPU helpers, camera, panel, and all shaders (WGSL)
assets/         materials, plants, rocks, fish and placement rules, as JSON
DESIGN.md       the working design document, in much more detail
```

The only image files used are three small sprites for spray, mist and foam.

## References

- Tessendorf, *Simulating Ocean Water* (2001)
- Bruneton, Neyret, Holzschuch, *Real-time Realistic Ocean Lighting* (2010)
- Chentanez, Muller, *Real-time Simulation of Large Bodies of Water with Small Scale Details* (2010)
- Mei, Decaudin, Hu, *Fast Hydraulic Erosion Simulation and Visualization on GPU* (2007)
- Hillaire, *A Scalable and Production Ready Sky and Atmosphere Rendering Technique* (2020)
- Schneider, *The Real-time Volumetric Cloudscapes of Horizon: Zero Dawn* (2015) and *Nubis* (2017)
- Garland, Heckbert, *Surface Simplification Using Quadric Error Metrics* (1997)
- Reynolds, *Flocks, Herds, and Schools* (1987)
- [Abyssal Garden](https://github.com/Noniv/abyssal-garden), an inspiration for the underwater scene

## License

[MIT](LICENSE): free to use, change and share, including in your own projects.
