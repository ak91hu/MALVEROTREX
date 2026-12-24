# MALVEROTREX

A browser driving game on the real streets of Budapest. You are locked in the cab of the **MALVERO TREX**, an electric pickup, and almost everything around you breaks: walls, shop fronts, lamp posts, trams, parked cars and your own truck.

**Play it in the browser: [malverotrex.pages.dev](https://malverotrex.pages.dev)**

Or keep it: the whole game is also one file, [`index.html`](index.html) (about 42 MB). Download it, open it in a current Chrome or Edge, and drive. There is nothing to install, and that file loads nothing from the network.

## What is in it

- **The real map.** About 4 x 4 km of Budapest around the Danube: street layout, building footprints and heights, bridges, tram lines, trees, lamps and terrain come from open data. The Parliament, the Chain Bridge, the Basilica, Buda Castle, Heroes' Square and more stand where they should.
- **Streets with their small things.** Overhead wires above the tram lines, lamps slung between the houses, posters, graffiti tags, service boxes and house numbers on the walls, grain in asphalt and plaster, trees with real leaf shapes.
- **Damage that adds up.** Metal dents where it is hit, paint chips to primer and bare steel, windscreens craze before they burst, bonnets and doors work loose and fly off. Sliding wheels leave tyre marks on the road.
- **Buildings that open up.** Facades lose plaster, then bricks. Take out enough of a ground floor and the building comes down.
- **A living street.** Traffic that obeys the lights, trams on their rails, buses, parked cars, and pedestrians who jump clear.
- **People and vehicles that hold up close.** Twelve different pedestrians with real faces, eyes that blink, hair and clothes. The truck, cars, van and tram have real panels, lamps, windows and interiors, and still come apart piece by piece.
- **Recorded sound.** Engines, tyres on asphalt and setts, brakes, crashes, breaking glass and masonry, sirens, bells and the city around you are real recordings, placed in the street with echo and distance.
- **Two challenges.** City sprint sends you from landmark to landmark against the clock. Rampage gives you 90 seconds to break as much as you can.
- Day, golden hour and night, and four graphics levels: Low, Medium, High and Ultra.

## Controls

| Key | Action |
| --- | --- |
| W A S D or arrows | Drive and steer |
| Space | Handbrake |
| Shift | Boost |
| F | Quick repair |
| R | Back on the road |
| C | Change camera |
| X | Look back |
| Mouse drag | Look around |
| H | Horn |
| L | Headlights |
| T | Start a city sprint |
| M | Radio (Danube FM) on or off |
| Esc | Pause |

Gamepads and touch screens work too.

## Requirements

A browser with WebGPU: current Chrome or Edge on Windows, macOS or Android. Without WebGPU the game falls back to WebGL 2.

The game picks a graphics level for your GPU at the first start; you can change it in the menu. As long as you leave the choice to the game, it also lowers the picture size when the GPU cannot keep up. Low and Medium draw fewer pixels and rebuild a sharp picture from several frames, so they suit laptops with integrated graphics.

With WebGPU the shaders are compiled behind the loading bar. The first start takes longer that way, but there is no long freeze once you are driving.

## Building

You need Node.js 22.

```
npm ci
npm run build                    # dist/index.html, the single file
npm run build -- --dev           # dist/dev.html, not minified
node tools/bundle.mjs --pages    # dist/pages/, for web hosting: assets as separate files
npm test                         # map, geometry and driving checks, no GPU needed
```

The `index.html` in the root of the repository is a copy of the finished `dist/index.html`.

The heavy work runs on GitHub Actions: map, facades, textures, vehicles, people, sounds, the bundle and the browser tests. Every push that touches the game builds it, runs the checks and takes pictures in a real browser; [`tools/set.txt`](tools/set.txt) lists the picture sets.

| Path | Contents |
| --- | --- |
| `index.html` | The finished game in one file |
| `src/` | The game's source |
| `assets/` | Generated map, models, people, textures, sounds and radio songs |
| `tools/` | Generators, bundler and tests |
| `.github/workflows/` | `data`, `city`, `facades`, `textures`, `models`, `vehicles`, `people` and `audio` make the assets, `build` makes and tests the game |

## Credits

- Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database Licence (ODbL). `assets/city.json.gz` is a derived database under the same licence.
- Terrain: [Terrain Tiles on AWS](https://registry.opendata.aws/terrain-tiles/) (Mapzen; for this area Copernicus EU-DEM).
- Surface scans: [ambientCG](https://ambientcg.com). Skies: [Poly Haven](https://polyhaven.com). Both CC0.
- Pedestrians: bodies, clothes, hair and skins from [MakeHuman](http://www.makehumancommunity.org) and its community asset packs, CC0 parts only.
- Vehicles: adapted from these models, all under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Badges and lettering were removed, the bodies were cut into breakable parts, thinned and given new materials.
  - Truck: [Ford ranger raptor](https://sketchfab.com/3d-models/fffd6f07668a467095718c5e062348e2) by haraldina
  - Saloon: [Mercedes E Class W212](https://sketchfab.com/3d-models/119c5e10733142b197aa53b86f6aeb04) by better_peter
  - Hatchback: [2017 Mini Countryman](https://sketchfab.com/3d-models/8d5fd459a54d4a529c2be4c7ac444b01) by razor24
  - Off-roader and patrol car: [2011 Dacia (Renault) Duster](https://sketchfab.com/3d-models/30bc2e09de66426bb67be72c95fa2476) by razor24
  - Van: [2014 Fiat Ducato](https://sketchfab.com/3d-models/8a651ad182414bb0a8b6c6d8d5bd7c01) by razor24
  - Tram: [Tatra T3](https://sketchfab.com/3d-models/2c08e2e39ace45569c45a2fdbb4052c0) by SimonStrikesBack
- Sounds: recordings from [FSD50K](https://zenodo.org/records/4060432) (Freesound), CC0 clips only; the clip numbers are in [`tools/build_audio.py`](tools/build_audio.py).
- Radio, all CC0 from [OpenGameArt](https://opengameart.org): "Cyberpunk Moonlight Sonata v2" by joth, "Night Prowler" by Section 31, "Bartender" by TAD, "Synthwave 421k" by cynicmusic.
- [three.js](https://threejs.org) (MIT), [Rapier](https://rapier.rs) (Apache-2.0), [earcut](https://github.com/mapbox/earcut) (ISC), [meshoptimizer](https://github.com/zeux/meshoptimizer) (MIT, asset building), Saira typeface (SIL OFL 1.1).

The MALVERO TREX and every business in the game are fictional. This project is not affiliated with any car maker or game publisher.
