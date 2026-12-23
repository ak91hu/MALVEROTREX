// Builds street and building geometry off the main thread.
import { City } from './city.js';
let city; onmessage = ({ data: m }) => { if (m.city) { city = new City(m.city); postMessage({ ready: 1 }); return; } const g = city.tileGround(m.k), b = city.tileBuildings(m.k), i = m.k % city.N, j = (m.k / city.N) | 0, tr = []; city.surface(city.x0 + (i + .5) * city.T, city.z0 + (j + .5) * city.T); const s = city.surf.get(m.k).slice(); tr.push(s.buffer); for (const o of [g, b]) if (o) for (const k in o) tr.push(o[k].buffer); postMessage({ k: m.k, g, b, s }, tr); };
