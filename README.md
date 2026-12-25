# MALVEROTREX

A browser driving game on the real streets of Budapest. You are locked in the cab of the **MALVERO TREX**, an electric pickup, and almost everything around you breaks: walls, shop fronts, lamp posts, trams, parked cars and your own truck.

**Play it in the browser: [malverotrex.pages.dev](https://malverotrex.pages.dev)**

[![Gameplay video: the truck crashes into a parked car](media/gameplay.jpg)](https://github.com/ak91hu/MALVEROTREX/releases/download/gameplay-video/malverotrex-gameplay-1080p.mp4)

**Gameplay video** (1:14, 60 fps): [1080p](https://github.com/ak91hu/MALVEROTREX/releases/download/gameplay-video/malverotrex-gameplay-1080p.mp4) or [4K](https://github.com/ak91hu/MALVEROTREX/releases/download/gameplay-video/malverotrex-gameplay-4k.mp4). Everything in it is rendered by the game itself, on Ultra.

Or keep it: the whole game is also one file, [`index.html`](index.html) (about 42 MB). Download it, open it in a current Chrome or Edge, and drive. There is nothing to install, and that file loads nothing from the network.

## What is in it

- **The real map.** About 4 x 4 km of Budapest around the Danube: street layout, building footprints and heights, bridges, tram lines, trees, lamps and terrain come from open data. The Parliament, the Chain Bridge, the Basilica, Buda Castle, Heroes' Square and more stand where they should.
- **A city to the horizon.** Every house, road, tree and parked car of the map is drawn as far as you can see, with the Buda hills and the suburbs behind them and a Danube that mirrors the sky.
- **Fronts built by rules.** Each house follows its own order of string courses, pilasters, corner blocks, ashlar, brick or coloured panels: solid pieces close by, the same lines further off.
- **Streets with their small things.** Overhead wires above the tram lines, lamps slung between the houses, posters, graffiti tags, service boxes and house numbers on the walls, grain in asphalt and plaster, trees with real leaf shapes.
- **Damage that adds up.** Bodywork crumples where it is hit: the nose folds up, the cabin holds, paint chips to primer and bare steel, windscreens craze before they burst, doors and bumpers work loose and tear off. A smashed radiator steams. Fire is rare: it takes a very hard hit, starts seconds later and grows slowly. Sliding wheels leave tyre marks on the road.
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
| Esc | Menu: pause, restart, leave to the main menu |

The Menu button at the top right opens the same screen. Restart and leaving ask for a second press, and both put the whole city back together.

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

Every push to `main` that touches the game also publishes it to [malverotrex.pages.dev](https://malverotrex.pages.dev) (workflow `deploy`). That needs two repository secrets: `CLOUDFLARE_API_TOKEN`, a token with the permission *Cloudflare Pages: Edit*, and `CLOUDFLARE_ACCOUNT_ID`.

| Path | Contents |
| --- | --- |
| `index.html` | The finished game in one file |
| `src/` | The game's source |
| `assets/` | Generated map, models, people, textures, sounds and radio songs |
| `tools/` | Generators, bundler and tests |
| `.github/workflows/` | `data`, `city`, `facades`, `textures`, `models`, `vehicles`, `people` and `audio` make the assets, `build` makes and tests the game, `deploy` publishes `main`, `film` makes the gameplay video |

## The gameplay video

`tools/film.mjs` films the shots in `tools/film_shots.mjs` frame by frame on the game's own clock, picture and sound, so a slow machine drops nothing. `tools/film_cut.mjs` cuts them to the music. The workflow `film` runs both; `tools/film.json` says what to film.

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
