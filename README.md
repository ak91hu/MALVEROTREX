# MALVEROTREX

A browser driving game on the real streets of Budapest. You are locked in the cab of the **MALVERO TREX**, an electric pickup, and almost everything around you breaks: walls, shop fronts, lamp posts, trams, parked cars and your own truck.

The whole game is one file, [`index.html`](index.html). Download it, open it in a current Chrome or Edge, and drive. There is nothing to install and nothing is loaded from the network.

## What is in it

- **The real map.** About 4 x 4 km of Budapest around the Danube: street layout, building footprints and heights, bridges, tram lines, trees, lamps and terrain come from open data. The Parliament, the Chain Bridge, the Basilica, Buda Castle, Heroes' Square and more stand where they should.
- **Damage that adds up.** Metal dents where it is hit, paint chips to primer and bare steel, windscreens craze before they burst, bonnets and doors work loose and fly off.
- **Buildings that open up.** Facades lose plaster, then bricks. Take out enough of a ground floor and the building comes down.
- **A living street.** Traffic that obeys the lights, trams on their rails, buses, parked cars, and pedestrians who jump clear.
- **Two challenges.** City sprint sends you from landmark to landmark against the clock. Rampage gives you 90 seconds to break as much as you can.
- Day, golden hour and night, and four graphics levels.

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
| M | Radio |
| Esc | Pause |

Gamepads and touch screens work too.

## Requirements

A browser with WebGPU: current Chrome or Edge on Windows, macOS or Android. The game picks a graphics level for your GPU at the first start; you can change it in the menu.

## Building

Everything heavy runs on GitHub Actions: map, facades, textures, vehicle models, the final bundle and the browser tests.

```
npm ci
npm run build   # dist/index.html
npm test        # map, geometry and driving checks, no GPU needed
```

| Path | Contents |
| --- | --- |
| `src/` | The game |
| `assets/` | Generated map, models and textures |
| `tools/` | Generators, bundler and tests |
| `.github/workflows/` | One workflow per generator, plus `build` |

## Credits

- Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the Open Database Licence (ODbL). `assets/city.json.gz` is a derived database under the same licence.
- Terrain: [Terrain Tiles on AWS](https://registry.opendata.aws/terrain-tiles/) (Mapzen; for this area Copernicus EU-DEM).
- Surface scans: [ambientCG](https://ambientcg.com). Skies: [Poly Haven](https://polyhaven.com). Both CC0.
- [three.js](https://threejs.org) (MIT), [Rapier](https://rapier.rs) (Apache-2.0), [earcut](https://github.com/mapbox/earcut) (ISC), Saira typeface (SIL OFL 1.1).

The MALVERO TREX, the other vehicles and every business in the game are fictional. This project is not affiliated with any car maker or game publisher.
