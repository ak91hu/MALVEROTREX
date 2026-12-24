// The streets, terrain, buildings, bridges and river of central Budapest, built tile by tile from OpenStreetMap data.
import earcut from 'earcut';
import { hash, clamp, english } from './util.js';

const Q = 20, W = 2048;
export const MOD = { pediment: 0, segment: 1, entab: 2, arch: 3, double: 4, simple: 5, balcony: 6, baroque: 7, baroqueS: 8, court: 9, panel: 10, loggia: 11, curtain: 12, strip: 13, blank: 14, church: 15, ashlar: 16, shoparch: 17, gate: 18, rustwin: 19, shop: [20, 21, 22, 28, 29], rustblank: 23, barground: 24, modground: 25, panground: 26, garage: 27 };
export const KIND = { wall: 0, roofRed: 2, roofDark: 3, roofFlat: 4, trim: 5, brick: 6, inner: 7, slab: 8, stone: 9, copper: 10, gold: 11, zinc: 12, glass: 13, core: 14, furn: 15 };
const faded = c => { const l = c[0] * .3 + c[1] * .59 + c[2] * .11; return c.map((v, i) => clamp(l + (v - l) * .74 + [.012, .004, -.012][i], 0, 1)); };
const PAL = [[.80, .68, .50], [.84, .66, .34], [.80, .52, .32], [.62, .56, .48], [.86, .83, .75], [.60, .60, .58], [.60, .66, .52], [.78, .60, .54], [.55, .43, .34], [.66, .36, .28]];
const lin = v => Math.pow(v, 2.2);

export const inside = (o, x, z) => { let c = false; for (let a = 0, d = o.length - 2; a < o.length; d = a, a += 2) if ((o[a + 1] > z) !== (o[d + 1] > z) && x < (o[d] - o[a]) * (z - o[a + 1]) / (o[d + 1] - o[a + 1]) + o[a]) c = !c; return c; };
export class City {
  constructor(D) {
    this.D = D; this.x0 = D.x0; this.z0 = D.z0; this.N = D.nt; this.T = D.tile; this.x1 = D.x0 + D.nt * D.tile; this.z1 = D.z0 + D.nt * D.tile;
    const H = this.H = new Float32Array(D.gn * D.gn); let a = 0; for (let i = 0; i < H.length; i++) { a += D.h[i]; H[i] = a / Q; } D.h = null;
    this.names = D.names.map(english); this.surf = new Map(); this.tiles = [];
    this.bridges = D.bridges.map((b, i) => { const L = [0]; for (let k = 1; k < b.line.length; k++) L.push(L[k - 1] + Math.hypot(b.line[k][0] - b.line[k - 1][0], b.line[k][1] - b.line[k - 1][1])); const xs = b.line.map(p => p[0]), zs = b.line.map(p => p[1]); return { ...b, id: i, L, len: L.at(-1), box: [Math.min(...xs) - 16, Math.min(...zs) - 16, Math.max(...xs) + 16, Math.max(...zs) + 16], en: english(b.name) }; });
    this.initBuildings(); this.initGraph();
  }
  dec(r) { const o = new Float32Array(r.length); let x = 0, z = 0; for (let i = 0; i < r.length; i += 2) { x += r[i]; z += r[i + 1]; o[i] = x / Q + this.x0; o[i + 1] = z / Q + this.z0; } return o; }
  terrain(x, z) {
    const n = this.D.gn, fx = clamp((x - this.x0) / 16, 0, n - 1.001), fz = clamp((z - this.z0) / 16, 0, n - 1.001), i = fx | 0, j = fz | 0, u = fx - i, v = fz - j, H = this.H, k = j * n + i;
    return (H[k] * (1 - u) + H[k + 1] * u) * (1 - v) + (H[k + n] * (1 - u) + H[k + n + 1] * u) * v;
  }
  deckY(b, s) { const t = clamp(s / b.len, 0, 1); return b.ha + (b.hb - b.ha) * t + b.rise * Math.pow(Math.sin(Math.PI * t), .8) + .06; }
  onDeck(x, z) { // nearest point along a bridge axis, or null
    for (const b of this.bridges) {
      if (x < b.box[0] || z < b.box[1] || x > b.box[2] || z > b.box[3]) continue;
      let best = 1e9, s = 0, side = 0;
      for (let k = 1; k < b.line.length; k++) { const [ax, az] = b.line[k - 1], [bx, bz] = b.line[k], ex = bx - ax, ez = bz - az, l = b.L[k] - b.L[k - 1]; let t = ((x - ax) * ex + (z - az) * ez) / (l * l); if ((t < 0 && k === 1) || (t > 1 && k === b.line.length - 1)) continue; t = clamp(t, 0, 1); const dx = x - ax - ex * t, dz = z - az - ez * t, d = Math.hypot(dx, dz); if (d < best) { best = d; s = b.L[k - 1] + l * t; side = (dx * -ez + dz * ex) / l; } }
      if (best <= b.half + .1) return { b, s, side };
    } return null;
  }
  surface(x, z) { // 0 road, 1 pavement, 2 grass, 3 pond, 4 river
    const i = Math.floor((x - this.x0) / this.T), j = Math.floor((z - this.z0) / this.T); if (i < 0 || j < 0 || i >= this.N || j >= this.N) return 1;
    const k = j * this.N + i; let s = this.surf.get(k);
    if (!s) {
      const R = 512, c = this.cv || (this.cv = new OffscreenCanvas(R, R).getContext('2d', { willReadFrequently: true })), tx = this.x0 + i * this.T, tz = this.z0 + j * this.T; c.fillStyle = 'rgb(160,0,0)'; c.fillRect(0, 0, R, R);
      [[1, 40], [2, 80], [3, 120], [0, 0]].forEach(([l, v]) => { c.fillStyle = `rgb(${v},0,0)`; for (const p of this.D.t[k][l]) { c.beginPath(); for (const r of p) { const q = this.dec(r); for (let m = 0; m < q.length; m += 2) c[m ? 'lineTo' : 'moveTo']((q[m] - tx) * 2, (q[m + 1] - tz) * 2); c.closePath(); } c.fill('evenodd'); } });
      const d = c.getImageData(0, 0, R, R).data; s = new Uint8Array(R * R); for (let m = 0; m < s.length; m++) s[m] = Math.round(d[m * 4] / 40); this.surf.set(k, s); if (this.surf.size > 90) this.surf.delete(this.surf.keys().next().value);
    }
    return s[clamp(((z - this.z0 - j * this.T) * 2) | 0, 0, 511) * 512 + clamp(((x - this.x0 - i * this.T) * 2) | 0, 0, 511)];
  }
  mound(b) { // the heap a fallen building leaves
    const o = b.rings[0], M = 4, D = Math.max(1.1, b.rad / 34), x0 = b.cx - b.rad - M, z0 = b.cz - b.rad - M, n = Math.ceil((b.rad + M) * 2 / D) + 1, h = new Float32Array(n * n), top = Math.min(2.5, .9 + b.h * .055); for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const x = x0 + i * D, z = z0 + j * D; let d = 1e9; for (let a = 0, e = o.length - 2; a < o.length; e = a, a += 2) { const ex = o[a] - o[e], ez = o[a + 1] - o[e + 1], t = clamp(((x - o[e]) * ex + (z - o[e + 1]) * ez) / (ex * ex + ez * ez || 1), 0, 1); d = Math.min(d, Math.hypot(x - o[e] - ex * t, z - o[e + 1] - ez * t)); } if (!inside(o, x, z)) d = -d; const t = clamp((d + 3.4) / 9, 0, 1), f = t * t * (3 - 2 * t); if (f > 0) h[j * n + i] = f * top * (.62 + .3 * Math.sin(x * .41 + b.i) * Math.sin(z * .37) + .16 * Math.sin(x * 1.3) * Math.sin(z * 1.1 + 2) + .30 * (hash(i, j * 7 + b.i) - .5)) + f * .12; }
    const m = { x0, z0, D, n, h, x1: x0 + (n - 1) * D, z1: z0 + (n - 1) * D }; (this.mounds ||= []).push(m); const P = new Float32Array(n * n * 3), I = []; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const k = j * n + i, x = x0 + i * D, z = z0 + j * D; P[k * 3] = x; P[k * 3 + 1] = this.terrain(x, z) + (h[k] > 0 ? .13 + h[k] : -.3); P[k * 3 + 2] = z; if (i && j) { const q = [k - n - 1, k - n, k - 1, k]; if (h[q[0]] + h[q[1]] + h[q[2]] + h[q[3]] > .02) I.push(q[0], q[2], q[1], q[1], q[2], q[3]); } } return { position: P, index: new Uint32Array(I) };
  }
  heap(x, z) { let r = 0; for (const m of this.mounds) if (x > m.x0 && z > m.z0 && x < m.x1 && z < m.z1) { const u = (x - m.x0) / m.D, v = (z - m.z0) / m.D, i = u | 0, j = v | 0, a = u - i, c = v - j, k = j * m.n + i, H = m.h; r = Math.max(r, a + c < 1 ? H[k] + (H[k + 1] - H[k]) * a + (H[k + m.n] - H[k]) * c : H[k + m.n + 1] + (H[k + m.n] - H[k + m.n + 1]) * (1 - a) + (H[k + 1] - H[k + m.n + 1]) * (1 - c)); } return r; }
  ground(x, z, y = 1e3, out = this._g || (this._g = { h: 0, s: 0, deck: null })) { // drivable height under a point
    const d = this.onDeck(x, z); if (d) { const h = this.deckY(d.b, d.s), on = Math.abs(d.side) > d.b.road ? .14 : 0; if (y > h - 2.2) { out.h = h + on; out.s = on ? 1 : 0; out.deck = d.b; return out; } }
    const s = this.surface(x, z); out.s = s; out.deck = null; out.h = s === 4 ? -6 : this.terrain(x, z) + (s === 0 ? 0 : s === 3 ? -.5 : .13); if (this.mounds && s !== 4) out.h += this.heap(x, z); return out;
  }

  // ------------------------------------------------------------------ buildings
  initBuildings() {
    const D = this.D, B = this.B = [], n = D.b.length; let cells = 0; const walls = [], riv = D.river.flatMap(o => o.map(r => this.dec(r))), wet = (x, z) => { let c = false; for (const r of riv) for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if ((r[i + 1] > z) !== (r[j + 1] > z) && x < (r[j] - r[i]) * (z - r[i + 1]) / (r[j + 1] - r[i + 1]) + r[i]) c = !c; return c; };
    for (let i = 0; i < n; i++) {
      const b = D.b[i], rings = b.r.map(r => this.dec(r)), h = b.h / 10, s = b.s, m = (b.m || 0) / 10, par = s === 0 ? .7 : s === 1 ? .4 : .35, lv = Math.max(1, m ? Math.round((h - m) / 3.9) : b.l), H = h - m, gh = lv === 1 ? Math.max(1.5, H - par) : Math.min({ 0: 4.6, 1: 3.9, 3: 4.2, 4: 3.6, 5: 5, 6: 3.4, 7: 3.2 }[s], H * .6), fh = lv > 1 ? (H - gh - par) / (lv - 1) : 4;
      let cx = 0, cz = 0; const o = rings[0]; for (let k = 0; k < o.length; k += 2) { cx += o[k]; cz += o[k + 1]; } cx /= o.length / 2; cz /= o.length / 2; let rad = 0; for (let k = 0; k < o.length; k += 2) rad = Math.max(rad, Math.hypot(o[k] - cx, o[k + 1] - cz)); if (wet(cx, cz) || this.onDeck(cx, cz)) { b.r = null; continue; } // moored boats and bridge towers are not houses
      const tint = b.rgb !== undefined ? [(b.rgb >> 16) / 255, (b.rgb >> 8 & 255) / 255, (b.rgb & 255) / 255] : PAL[b.c].map((v, q) => clamp(v * (1 + (hash(i, q) - .5) * .06 + (hash(i, 9) - .5) * .16), 0, 1));
      const q = { i: B.length, rings, h: H, m, y: b.y / 10 + m, s, lv, gh, fh, k: b.k, ins: b.i, d: (b.d || 0) / 10, rh: b.rh ? b.rh / 10 : 0, tint: faded(tint).map(lin), cx, cz, rad, lm: b.lm, part: b.pt, w0: walls.length, wn: 0, ground: 0, broken: 0, state: 0, c: 0 };
      rings.forEach((r, ri) => { const nv = r.length / 2; for (let k = 0; k < nv; k++) { const f = +b.f[ri][k], e = (k + 1) % nv, ax = r[k * 2], az = r[k * 2 + 1], bx = r[e * 2], bz = r[e * 2 + 1], L = Math.hypot(bx - ax, bz - az); if (L < .15) continue; const nb = Math.max(1, Math.round(L / (s === 5 ? 4.6 : 3.3))); walls.push({ ax, az, bx, bz, L, nx: (bz - az) / L, nz: -(bx - ax) / L, b: q.i, f, nb, base: cells, id: walls.length }); cells += nb * lv; if (!m && f !== 2) q.ground += nb; } });
      q.wn = walls.length - q.w0; B.push(q); b.r = null;
    }
    this.walls = walls; this.cellH = Math.ceil(cells / W); this.cells = new Uint8Array(W * this.cellH * 4); this.cellCount = cells; this.dirty = new Set();
    for (const b of B) for (let w = b.w0; w < b.w0 + b.wn; w++) this.dress(b, walls[w]);
    const S = 64; this.gs = S; this.gw = Math.ceil((this.x1 - this.x0) / S) + 2; this.wallGrid = new Map(); this.bGrid = new Map();
    const put = (g, k, v) => { const a = g.get(k); a ? a.push(v) : g.set(k, [v]); };
    for (const w of walls) { const i0 = Math.floor((Math.min(w.ax, w.bx) - this.x0) / S), i1 = Math.floor((Math.max(w.ax, w.bx) - this.x0) / S), j0 = Math.floor((Math.min(w.az, w.bz) - this.z0) / S), j1 = Math.floor((Math.max(w.az, w.bz) - this.z0) / S); for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) put(this.wallGrid, j * this.gw + i, w); }
    this.bTile = Array.from({ length: this.N * this.N }, () => []); for (const b of B) { const i = clamp(((b.cx - this.x0) / this.T) | 0, 0, this.N - 1), j = clamp(((b.cz - this.z0) / this.T) | 0, 0, this.N - 1); this.bTile[j * this.N + i].push(b); }
    const bt = this.bldData = new Float32Array(1024 * Math.ceil(n * 2 / 1024) * 4); for (const b of B) { const o = b.i * 8; bt.set([...b.tint, 0, b.gh, b.fh, b.lv, b.y], o); }
  }
  dress(b, w) { // choose the facade module of every bay
    const C = this.cells, seed = b.i, r = k => hash(seed, k), set = (row, col, m) => { C[(w.base + row * w.nb + col) * 4] = m; }, nb = w.nb, cw = w.L / nb, M = MOD, part = w.f === 1 || w.f === 2, blank = part || cw < 1.9;
    const up = [[M.pediment, M.entab, M.simple], [M.segment, M.simple, M.arch], [M.entab, M.pediment, M.simple], [M.arch, M.double, M.simple], [M.pediment, M.segment, M.simple], [M.double, M.entab, M.simple]][(r(1) * 6) | 0], shop = M.shop, gate = (nb * (r(2) < .6 ? .5 : r(3))) | 0, midBal = r(4) < .6, risalit = r(5) < .5 ? 1 : 2;
    for (let row = 0; row < b.lv; row++) for (let col = 0; col < nb; col++) {
      let m; const e = Math.min(col, nb - 1 - col), mid = Math.abs(col - (nb - 1) / 2) < 1;
      if (blank) m = b.s === 0 || b.s === 1 ? (part ? M.blank : row ? M.ashlar : M.rustblank) : part ? M.blank : M.ashlar;
      else if (b.s === 5) m = row === 0 && hash(col, seed) < .3 ? M.ashlar : M.church;
      else if (b.s === 3) m = row === 0 ? M.modground : r(6) < .55 ? M.curtain : M.strip;
      else if (b.s === 4) m = row === 0 ? (w.f === 0 && r(7) < .35 ? shop[(hash(col, seed) * 5) | 0] : M.panground) : (r(8) < .5 && (col + ((r(9) * 3) | 0)) % 3 === 0) ? M.loggia : M.panel;
      else if (b.s === 7) m = row === 0 && w.f === 0 ? M.garage : M.blank;
      else if (w.f === 3 || b.lm === 'keleti') m = b.lm ? (row ? M.arch : M.rustwin) : M.court;
      else if (b.s === 1 || b.s === 6) m = row === 0 ? (col === gate && nb > 2 ? M.gate : M.barground) : r(10) < .4 ? M.baroqueS : M.baroque;
      else if (row === 0) m = nb > 2 && col === gate ? M.gate : b.lm ? M.rustwin : r(11) < .62 ? shop[(hash(col * 3 + 1, seed) * 5) | 0] : r(12) < .6 ? M.shoparch : M.rustwin;
      else { m = b.lv > 2 && row === b.lv - 1 ? up[2] : row === 1 ? up[0] : up[(row & 1) ? 0 : 1]; if (row < b.lv - 1 && (midBal && mid && nb > 3 && row === 1 || risalit === 1 && e === 1 && nb > 5 && row < 3)) m = M.balcony; }
      set(row, col, m);
    }
  }
  setCell(id, v) { if (this.cells[id * 4 + 1] >= v) return false; this.cells[id * 4 + 1] = v; this.dirty.add((id / W) | 0); return true; }
  wallsNear(x, z, r, fn) { const S = this.gs, i0 = Math.floor((x - r - this.x0) / S), i1 = Math.floor((x + r - this.x0) / S), j0 = Math.floor((z - r - this.z0) / S), j1 = Math.floor((z + r - this.z0) / S), st = ++this._st || (this._st = 1); for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) { const a = this.wallGrid.get(j * this.gw + i); if (a) for (const w of a) if (w.f !== 2 && w.st !== st) { w.st = st; fn(w); } } }

  geoB() { return { p: [], n: [], a: [], b: [], i: [], v: 0 }; }
  quad(g, P, n, A, B) { const v = g.v; for (let k = 0; k < 4; k++) { g.p.push(P[k][0], P[k][1], P[k][2]); g.n.push(n[0] * 127, n[1] * 127, n[2] * 127, 0); g.a.push(...A[k]); g.b.push(...B); } g.i.push(v, v + 1, v + 2, v, v + 2, v + 3); g.v += 4; }
  meshB(g) { return { position: new Float32Array(g.p), normal: new Int8Array(g.n), aA: new Float32Array(g.a), aB: new Float32Array(g.b), index: g.v > 65535 ? new Uint32Array(g.i) : new Uint16Array(g.i) }; }
  sideLamps() { // the map lacks lamps in many side streets: fill the dark stretches
    if (this._sl) return this._sl; const o = this._sl = [], g = new Set(), k = (x, z) => Math.floor(x / 14) * 4096 + Math.floor(z / 14), near = (x, z) => { for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) if (g.has(k(x + i * 14, z + j * 14))) return true; return false; }; this.eachN(this.D.lamps, 2, (x, z) => g.add(k(x, z)));
    for (const e of this.edges) { if (e.br || e.c > 6 || e.len < 24) continue; let sd = hash(e.i, 77) < .5 ? 1 : -1; for (let s = 11; s < e.len - 9; s += 27, sd = -sd) { const p = this.at(e, s, sd * (e.w / 2 + .55)); if (near(p.x, p.z)) continue; o.push([p.x, p.z, Math.atan2(p.dz, p.dx)]); g.add(k(p.x, p.z)); } } return o;
  }
  face(b, w, g) { const y = b.y, top = y + b.h, lo = b.m ? y : y - 3; this.quad(g, [[w.ax, lo, w.az], [w.ax, top, w.az], [w.bx, top, w.bz], [w.bx, lo, w.bz]], [w.nx, 0, w.nz], [[0, lo - y, w.base, w.nb], [0, b.h, w.base, w.nb], [w.nb, b.h, w.base, w.nb], [w.nb, lo - y, w.base, w.nb]], [b.i, KIND.wall, w.L / w.nb, this.eave(b, w)]); }
  eave(b, w) { return b.k < 2 && w.f !== 1 && (b.s < 2 || b.s === 5) || b.k === 5 && w.f !== 1 ? (w.f === 0 && b.s === 0 ? .86 : .5) : 0; } // depth of the cornice over a wall
  bare(b) { // fire walls that show once the house next door is gone
    const g = this.geoB(), o = b.rings[0], ti = clamp(((b.cx - this.x0) / this.T) | 0, 0, this.N - 1), tj = clamp(((b.cz - this.z0) / this.T) | 0, 0, this.N - 1); for (let j = tj - 1; j <= tj + 1; j++) for (let i = ti - 1; i <= ti + 1; i++) for (const q of this.bTile[j * this.N + i] || []) { if (q === b || q.state || Math.hypot(q.cx - b.cx, q.cz - b.cz) > q.rad + b.rad + 2) continue; for (let k = q.w0; k < q.w0 + q.wn; k++) { const w = this.walls[k]; if (w.f === 2 && [.1, .3, .5, .7, .9].some(t => inside(o, w.ax + (w.bx - w.ax) * t + w.nx * .9, w.az + (w.bz - w.az) * t + w.nz * .9))) { w.f = 1; this.face(q, w, g); } } }
    return g.v ? this.meshB(g) : null;
  }
  building(b, g) {
    const top = b.y + b.h, Z = [0, 0, 0, 0];
    for (let q = b.w0; q < b.w0 + b.wn; q++) { const w = this.walls[q]; if (w.f === 2) continue; const n = [w.nx, 0, w.nz]; this.face(b, w, g); 
      const ev = this.eave(b, w); if (ev) { // moulded eaves, mitred round the corners, with the roof covering and gutter on top
        this.mitre(b, w); const pr = ev > .6 ? [[0, -1], [.10, -.96], [.12, -.70], [.15, -.64], [.30, -.50], [.34, -.34], [.72, -.34], [.72, -.16], [.80, -.10], [.86, 0], [.86, .06]] : [[0, -.46], [.12, -.42], [.16, -.30], [.40, -.25], [.42, -.10], [.50, -.03], [.50, .05]], tx = (w.bx - w.ax) / w.L, tz = (w.bz - w.az) / w.L, seg = (d0, h0, d1, h1, k) => { const l = Math.hypot(d1 - d0, h1 - h0), nn = [w.nx * (h1 - h0) / l, (d0 - d1) / l, w.nz * (h1 - h0) / l], at = (e, d, h) => { const s = d * (e ? w.mB : -w.mA), x = e ? w.bx : w.ax, z = e ? w.bz : w.az; return [x + tx * s + w.nx * d, top + h, z + tz * s + w.nz * d]; }; this.quad(g, [at(0, d0, h0), at(0, d1, h1), at(1, d1, h1), at(1, d0, h0)], nn, [Z, Z, Z, Z], [b.i, k, 1, 0]); };
        for (let k = 1; k < pr.length; k++) seg(...pr[k - 1], ...pr[k], KIND.trim); seg(ev, .06, ev + .10, .05, KIND.zinc); seg(ev + .10, .05, ev + .12, .17, KIND.zinc); seg(ev + .12, .17, ev + .02, .15, KIND.zinc); seg(ev + .02, .15, 0, .30, b.k === 0 || b.s === 5 ? KIND.zinc : this.roofKind(b));
      } }
    this.roof(b, g, top);
  }
  roofKind(b) { return b.s === 3 || b.s === 4 || b.s === 7 || b.k === 0 ? KIND.roofFlat : b.k === 5 || b.lm === 'parliament' || b.s === 5 || hash(b.i, 31) < .16 ? KIND.roofDark : KIND.roofRed; }
  mitre(b, w) { // how far a ledge runs past each end of the wall to meet the one round the corner, per metre of depth
    if (w.mA !== undefined) return; const W = this.walls, at = (x, z, end) => { for (let q = b.w0; q < b.w0 + b.wn; q++) { const o = W[q]; if (o === w || o.f === 2) continue; if (Math.hypot((end ? o.ax : o.bx) - x, (end ? o.az : o.bz) - z) < .2) { const k = (end ? 1 : -1) / w.L, c = o.nx * w.nx + o.nz * w.nz, s = o.nx * (w.bx - w.ax) * k + o.nz * (w.bz - w.az) * k; return clamp(s / (1 + Math.max(c, -.6)), -1.2, 1.2); } } return 0; };
    w.mA = at(w.ax, w.az, 0); w.mB = at(w.bx, w.bz, 1);
  }
  solid(g, b, C, y0, y1, k, cap = k, c = 0) { for (let e = 0; e < 4; e++) { const A = C[e], E = C[(e + 1) % 4], l = Math.hypot(E[0] - A[0], E[1] - A[1]), Z = [0, 0, 0, 0]; this.quad(g, [[A[0], y0, A[1]], [A[0], y1, A[1]], [E[0], y1, E[1]], [E[0], y0, E[1]]], [(E[1] - A[1]) / l, 0, -(E[0] - A[0]) / l], [Z, Z, Z, Z], [b.i, k, 1, c]); } const Z = [0, 0, 0, 0]; this.quad(g, [0, 3, 2, 1].map(i => [C[i][0], y1, C[i][1]]), [0, 1, 0], [Z, Z, Z, Z], [b.i, cap, 1, c]); }
  dormers(b, g, top, rise) { // roof windows along the street side
    const s = rise / b.d, d0 = .75, h = 1.45, d1 = d0 + h / s; if (b.s > 1 || b.lm || b.d < 2.4 || d1 > b.d - .1 || hash(b.i, 61) > .55) return; const Z = [0, 0, 0, 0], q = (P, n, k) => this.quad(g, P, n, [Z, Z, Z, Z], [b.i, k, 1, 0]);
    for (let i = b.w0; i < b.w0 + b.wn; i++) { const w = this.walls[i]; if (w.f !== 0 || w.L < 9) continue; const tx = (w.bx - w.ax) / w.L, tz = (w.bz - w.az) / w.L, n = Math.floor((w.L - 5) / 5.2), at = (u, d, y) => [w.ax + tx * u - w.nx * d, top + y, w.az + tz * u - w.nz * d], N = [w.nx, 0, w.nz], T = [tx, 0, tz], M = [-tx, 0, -tz];
      for (let k = 0; k < n; k++) { const u = w.L / 2 + (k - (n - 1) / 2) * 5.2, a = u - .62, c = u + .62, y0 = d0 * s - .15, y1 = d0 * s + h, f = d0 - .02; q([at(a, d0, y0), at(a, d0, y1), at(c, d0, y1), at(c, d0, y0)], N, KIND.trim); q([at(a + .16, f, y0 + .45), at(a + .16, f, y1 - .16), at(u - .03, f, y1 - .16), at(u - .03, f, y0 + .45)], N, KIND.glass); q([at(u + .03, f, y0 + .45), at(u + .03, f, y1 - .16), at(c - .16, f, y1 - .16), at(c - .16, f, y0 + .45)], N, KIND.glass);
        q([at(a, d1, y1), at(a, d1, y1), at(a, d0, y1), at(a, d0, y0)], M, KIND.zinc); q([at(c, d0, y0), at(c, d0, y1), at(c, d1, y1), at(c, d1, y1)], T, KIND.zinc); const e = .14, o = d0 - .2, p = .34, sl = Math.hypot(p, .62 + e), nl = [(-tx * p) / sl, (.62 + e) / sl, (-tz * p) / sl], nr = [(tx * p) / sl, (.62 + e) / sl, (tz * p) / sl], d2 = d0 + (h + p) / s; q([at(a - e, o, y1 - .03), at(a - e, d1, y1 - .03), at(u, d2, y1 + p), at(u, o, y1 + p)], nl, KIND.zinc); q([at(u, o, y1 + p), at(u, d2, y1 + p), at(c + e, d1, y1 - .03), at(c + e, o, y1 - .03)], nr, KIND.zinc); q([at(a - e, o, y1 - .03), at(u, o, y1 + p), at(u, o, y1 + p), at(c + e, o, y1 - .03)], N, KIND.trim); } }
  }
  roof(b, g, top) {
    const R = b.rings, hs = b.i, kind = this.roofKind(b), Z = [0, 0, 0, 0];
    const tri = (P, k) => { const [a, c, d] = P, ux = c[0] - a[0], uy = c[1] - a[1], uz = c[2] - a[2], vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2]; let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1, s = ny < 0 ? -1 : 1, v = g.v; nx *= s / l; ny *= s / l; nz *= s / l; for (const p of s > 0 ? [a, c, d] : [a, d, c]) { g.p.push(...p); g.n.push(nx * 127, ny * 127, nz * 127, 0); g.a.push(...Z); g.b.push(b.i, k, 1, 0); } g.i.push(v, v + 1, v + 2); g.v += 3; };
    const fill = (rings, hf, k) => { const f = [], h = []; rings.forEach((r, i) => { if (i) h.push(f.length / 2); for (const v of r) f.push(v); }); const t = earcut(f, h); for (let i = 0; i < t.length; i += 3) tri([t[i], t[i + 1], t[i + 2]].map(q => [f[q * 2], hf(q), f[q * 2 + 1]]), k); };
    if ((b.k === 1 || b.k === 5) && b.ins) {
      const rise = b.k === 5 ? Math.min(3.6, b.d * 1.6 + 1) : b.rh || Math.min(4.6, b.d * .72), ins = b.ins.map(p => p.map(r => this.dec(r))), n0 = R.reduce((a, r) => a + r.length / 2, 0), holes = []; b.ridge = rise;
      for (const p of ins) holes.push(p[0]); const isl = ins.flatMap(p => p.slice(1)); // courtyards sit inside the inset's own holes
      const f = [], h = [], lvl = []; const push = (r, y) => { for (let i = 0; i < r.length; i += 2) { f.push(r[i], r[i + 1]); lvl.push(y); } };
      if (R.length === 1 || !isl.length) { push(R[0], top); for (let i = 1; i < R.length; i++) { h.push(f.length / 2); push(R[i], top); } for (const r of holes) { h.push(f.length / 2); push(r, top + rise); } const t = earcut(f, h); for (let i = 0; i < t.length; i += 3) tri([t[i], t[i + 1], t[i + 2]].map(q => [f[q * 2], lvl[q], f[q * 2 + 1]]), kind); }
      else { // ring-shaped block: outer slope, then one slope per courtyard
        const band = (o, os, hh) => { const ff = [], hl = [], ll = []; const pp = (r, y) => { for (let i = 0; i < r.length; i += 2) { ff.push(r[i], r[i + 1]); ll.push(y); } }; pp(o, os); for (const [r, y] of hh) { hl.push(ff.length / 2); pp(r, y); } const t = earcut(ff, hl); for (let i = 0; i < t.length; i += 3) tri([t[i], t[i + 1], t[i + 2]].map(q => [ff[q * 2], ll[q], ff[q * 2 + 1]]), kind); };
        band(R[0], top, holes.map(r => [r, top + rise])); const inside = (r, x, z) => { let c = false; for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if ((r[i + 1] > z) !== (r[j + 1] > z) && x < (r[j] - r[i]) * (z - r[i + 1]) / (r[j + 1] - r[i + 1]) + r[i]) c = !c; return c; };
        for (const o of isl) { const hh = R.slice(1).filter(r => inside(o, r[0], r[1])).map(r => [r, top]); band(o, top + rise, hh); } for (const r of R.slice(1)) if (!isl.some(o => inside(o, r[0], r[1]))) fill([r], () => top, kind);
      }
      for (const p of ins) fill(p, () => top + rise, b.k === 5 ? KIND.roofFlat : kind);
      if (b.k === 1) this.dormers(b, g, top, rise);
      if (b.s < 2 && !b.lm) for (let c = 0; c < 2 + (hash(hs, 40) * 4 | 0); c++) { const r = ins[(hash(hs, c + 50) * ins.length) | 0][0], n = r.length / 2, k = (hash(hs, c + 60) * n) | 0, j = (k + 1) % n, t = hash(hs, c + 80), x = r[k * 2] + (r[j * 2] - r[k * 2]) * t, z = r[k * 2 + 1] + (r[j * 2 + 1] - r[k * 2 + 1]) * t, l = Math.hypot(r[j * 2] - r[k * 2], r[j * 2 + 1] - r[k * 2 + 1]) || 1, ux = (r[j * 2] - r[k * 2]) / l, uz = (r[j * 2 + 1] - r[k * 2 + 1]) / l, w = .45 + hash(hs, c + 70) * .75, d = .32, y0 = top + rise - 1.4, y1 = top + rise + 1.1 + hash(hs, c) * .9, box = (w, d, a, b0) => [[-w, -d], [w, -d], [w, d], [-w, d]].map(([p, q]) => [x + ux * (p + a) - uz * q, z + uz * (p + a) + ux * q]); this.solid(g, b, box(w, d, 0), y0, y1, KIND.brick, KIND.roofFlat); this.solid(g, b, box(w + .08, d + .08, 0), y1 - .22, y1 - .08, KIND.trim); for (let p = -w + .22; p <= w - .1; p += .42) this.solid(g, b, box(.11, .11, p), y1, y1 + .38, KIND.brick, KIND.roofFlat); }
    } else if (b.k >= 2 && b.k <= 4) { // spires, domes and onion caps: rings scaled toward the centre
      const r = R[0], rh = b.rh || (b.k === 2 ? b.rad * 1.5 : b.rad), st = b.k === 2 ? 1 : 9, prof = t => b.k === 2 ? [1 - t, t * rh] : b.k === 3 ? [Math.cos(t * Math.PI / 2), Math.sin(t * Math.PI / 2) * rh] : [Math.max(0, (1 + .28 * Math.sin(t * Math.PI * 1.1)) * (1 - Math.pow(t, 1.7))), t * rh], kd = b.k === 2 ? kind : b.lm === 'parliament' ? KIND.roofRed : KIND.copper;
      for (let s = 0; s < st; s++) { const [k0, h0] = prof(s / st), [k1, h1] = prof((s + 1) / st), at = (i, k, h) => [b.cx + (r[i] - b.cx) * k, top + h, b.cz + (r[i + 1] - b.cz) * k]; for (let i = 0; i < r.length; i += 2) { const j = (i + 2) % r.length; tri([at(i, k0, h0), at(j, k0, h0), at(j, k1, h1)], kd); if (k1 > .001) tri([at(i, k0, h0), at(j, k1, h1), at(i, k1, h1)], kd); } }
      const tip = top + rh, w = Math.min(.35, b.rad * .1), a = w * 5; for (let e = 0; e < 4; e++) { const c = Math.cos(e * Math.PI / 2), s = Math.sin(e * Math.PI / 2), c2 = Math.cos((e + 1) * Math.PI / 2), s2 = Math.sin((e + 1) * Math.PI / 2); tri([[b.cx + c * w, tip - w, b.cz + s * w], [b.cx + c2 * w, tip - w, b.cz + s2 * w], [b.cx, tip + a, b.cz]], KIND.gold); }
    } else { fill(R, () => top, kind);
      if (!b.lm && b.rad > 7 && (b.s === 3 || b.s === 4 || b.s === 0)) for (let c = 0; c < 2 + (hash(hs, 41) * 4 | 0); c++) { const a = hash(hs, c + 90) * 6.28, l = hash(hs, c + 95) * b.rad * .5, x = b.cx + Math.cos(a) * l, z = b.cz + Math.sin(a) * l; if (!inside(R[0], x, z) || R.slice(1).some(r => inside(r, x, z))) continue; const big = c === 0, w = big ? 2.1 : .7 + hash(hs, c + 97) * .5, d = big ? 1.7 : .6, h = big ? 2.5 : 1 + hash(hs, c + 99) * .5, W0 = this.walls[b.w0], ux = (W0.bx - W0.ax) / W0.L, uz = (W0.bz - W0.az) / W0.L; this.solid(g, b, [[-w, -d], [w, -d], [w, d], [-w, d]].map(([p, q]) => [x + ux * p - uz * q, z + uz * p + ux * q]), top - .1, top + h, big ? KIND.trim : KIND.zinc, big ? KIND.roofFlat : KIND.zinc); } }
  }
  interior(b) { // inner faces and floor slabs, built the first time a building is breached
    const g = this.geoB(), Z = [0, 0, 0, 0], y = b.y, th = .32;
    for (let q = b.w0; q < b.w0 + b.wn; q++) { const w = this.walls[q], ox = -w.nx * th, oz = -w.nz * th; this.quad(g, [[w.bx + ox, y - .5, w.bz + oz], [w.bx + ox, y + b.h, w.bz + oz], [w.ax + ox, y + b.h, w.az + oz], [w.ax + ox, y - .5, w.az + oz]], [-w.nx, 0, -w.nz], [[w.nb, -.5, w.base, w.nb], [w.nb, b.h, w.base, w.nb], [0, b.h, w.base, w.nb], [0, -.5, w.base, w.nb]], [b.i, KIND.inner, w.L / w.nb, 0]);
      for (let k = 1; k < 6; k++) { const e = th * k / 5.4, sx = w.nx * e, sz = w.nz * e; this.quad(g, [[w.ax - sx, y - .5, w.az - sz], [w.ax - sx, y + b.h, w.az - sz], [w.bx - sx, y + b.h, w.bz - sz], [w.bx - sx, y - .5, w.bz - sz]], [w.nx, 0, w.nz], [[0, -.5, w.base, w.nb], [0, b.h, w.base, w.nb], [w.nb, b.h, w.base, w.nb], [w.nb, -.5, w.base, w.nb]], [b.i, KIND.core, w.L / w.nb, k / 6]); }
      const tx = (w.bx - w.ax) / w.L, tz = (w.bz - w.az) / w.L; for (let l = 1; l < b.lv; l++) { const yy = y + b.gh + (l - 1) * b.fh, sx = w.nx * .22, sz = w.nz * .22; this.quad(g, [[w.ax - sx, yy - .35, w.az - sz], [w.ax - sx, yy, w.az - sz], [w.bx - sx, yy, w.bz - sz], [w.bx - sx, yy - .35, w.bz - sz]], [w.nx, 0, w.nz], [Z, Z, Z, Z], [b.i, KIND.slab, 1, 2]); }
      for (let l = 0; l < b.lv && w.f === 0; l++) for (let c = 0; c < w.nb; c++) { const s = w.base * .13 + l * w.nb + c, t = hash(s, 71), e = 1.3 + hash(s, 72) * 1.6, m = (c + .25 + hash(s, 73) * .5) * w.L / w.nb, x = w.ax + tx * m - w.nx * e, z = w.az + tz * m - w.nz * e, y0 = l ? y + b.gh + (l - 1) * b.fh : y + .16, box = (hw, hd, h0, h1, col, off = 0) => this.solid(g, b, [[-hw, off - hd], [hw, off - hd], [hw, off + hd], [-hw, off + hd]].map(([p, q]) => [x + tx * p - tz * q, z + tz * p + tx * q]), y0 + h0, y0 + h1, KIND.furn, KIND.furn, col); if (t > .72 || !inside(b.rings[0], x - w.nx * 1.4, z - w.nz * 1.4) || b.rings.slice(1).some(r => inside(r, x - w.nx, z - w.nz))) continue; const k = hash(s, 74); t < .2 ? box(.55, .27, 0, 2.05, k * .5) : t < .36 ? (box(.95, .4, 0, .42, .5 + k * .5), box(.95, .11, .42, .85, .5 + k * .5, .3)) : t < .55 ? (box(.62, .42, .70, .75, k * .5), box(.05, .05, 0, .7, k * .5), box(.2, .2, 0, .46, k * .4, .72)) : (box(.72, 1, .12, .5, .5 + k * .5), box(.72, .05, .1, .95, k * .5, 1.02)); } }
    const f = [], h = []; b.rings.forEach((r, i) => { if (i) h.push(f.length / 2); f.push(...r); }); const t = earcut(f, h);
    for (let l = 0; l <= b.lv; l++) for (const [dy, s] of l ? [[0, 1], [-.35, -1]] : [[0, 1]]) { const yy = l === 0 ? y + .16 : l === b.lv ? y + b.h - .1 + dy : y + b.gh + (l - 1) * b.fh + dy, v = g.v; for (let i = 0; i < f.length; i += 2) { const dx = b.cx - f[i], dz = b.cz - f[i + 1], d = Math.hypot(dx, dz) || 1; g.p.push(f[i] + dx / d * .2, yy, f[i + 1] + dz / d * .2); g.n.push(0, 127 * s, 0, 0); g.a.push(...Z); g.b.push(b.i, KIND.slab, 1, 0); } for (let i = 0; i < t.length; i += 3) { const [A, B, C] = [t[i], t[i + 1], t[i + 2]], cr = (f[B * 2] - f[A * 2]) * (f[C * 2 + 1] - f[A * 2 + 1]) - (f[B * 2 + 1] - f[A * 2 + 1]) * (f[C * 2] - f[A * 2]); (cr < 0) === (s > 0) ? g.i.push(v + A, v + B, v + C) : g.i.push(v + A, v + C, v + B); } g.v += f.length / 2; }
    const w = this.walls[b.w0]; if (w && b.rad > 7) { const tx = (w.bx - w.ax) / w.L, tz = (w.bz - w.az) / w.L; const cut = (px, pz, dx, dz) => { const X = []; for (const r of b.rings) for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) { const ex = r[i] - r[j], ez = r[i + 1] - r[j + 1], den = dx * ez - dz * ex; if (Math.abs(den) < 1e-6) continue; const s = ((r[j] - px) * ez - (r[j + 1] - pz) * ex) / den, u = ((r[j] - px) * dz - (r[j + 1] - pz) * dx) / den; if (u >= 0 && u < 1) X.push(s); } X.sort((a, c) => a - c); for (let i = 0; i + 1 < X.length; i += 2) if (X[i + 1] - X[i] > 1.2) { const A = [px + dx * (X[i] + .3), pz + dz * (X[i] + .3)], C = [px + dx * (X[i + 1] - .3), pz + dz * (X[i + 1] - .3)]; for (const s of [1, -1]) { const [P, E] = s > 0 ? [A, C] : [C, A], n = [dz * s, 0, -dx * s], y0 = y + b.gh, y1 = y + b.h - .2; if (b.lv > 1) this.quad(g, [[P[0] + n[0] * .06, y0, P[1] + n[2] * .06], [P[0] + n[0] * .06, y1, P[1] + n[2] * .06], [E[0] + n[0] * .06, y1, E[1] + n[2] * .06], [E[0] + n[0] * .06, y0, E[1] + n[2] * .06]], n, [Z, Z, Z, Z], [b.i, KIND.slab, 1, 1]); } } }; for (let s = -b.rad + 3; s < b.rad; s += 6.6) cut(b.cx + tx * s, b.cz + tz * s, -tz, tx); for (let s = -b.rad + 4; s < b.rad; s += 5.5) cut(b.cx - tz * s, b.cz + tx * s, tx, tz); }
    return this.meshB(g);
  }
  tileBuildings(k) { const L = this.bTile[k]; if (!L.length) return null; const g = this.geoB(); for (const b of L) this.building(b, g); return this.meshB(g); }

  // ------------------------------------------------------------------ ground
  tileGround(k) {
    const D = this.D, T = this.T, tx = this.x0 + (k % this.N) * T, tz = this.z0 + ((k / this.N) | 0) * T, S = 16, P = [], Nn = [], L = [], I = [], map = new Map(), self = this;
    const cas = (x, z) => { const c = -1080 + (z + 120) * .42; return z > -760 && z < 620 && Math.abs(x - c) < 250; };
    const vert = (x, z, dy, l, nx = 0, ny = 0, nz = 0) => { const key = nx || nz ? null : (Math.round((x - tx) * 40) * 65536 + Math.round((z - tz) * 40)) * 16 + l; if (key !== null) { const o = map.get(key); if (o !== undefined) return o; } const i = L.length, h = self.terrain(x, z); if (!nx && !nz) { const e = 4; nx = (self.terrain(x - e, z) - self.terrain(x + e, z)) / (2 * e); nz = (self.terrain(x, z - e) - self.terrain(x, z + e)) / (2 * e); const q = 1 / Math.hypot(nx, 1, nz); nx *= q; nz *= q; ny = q; } P.push(x, h + dy, z); Nn.push(nx * 127, ny * 127, nz * 127, 0); L.push(l); if (key !== null) map.set(key, i); return i; };
    const clip = (p, ax, v, keep) => { const o = []; for (let i = 0; i < p.length; i++) { const a = p[i], b = p[(i + 1) % p.length], da = (a[ax] - v) * keep, db = (b[ax] - v) * keep; if (da >= 0) o.push(a); if ((da > 0 && db < 0) || (da < 0 && db > 0)) { const t = da / (da - db); const q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]; q[ax] = v; o.push(q); } } return o; };
    const OFF = [0, .13, .14, -.3]; const tile = D.t[k];
    for (let l = 0; l < 4; l++) for (const poly of tile[l]) {
      const f = [], h = []; poly.forEach((r, i) => { if (i) h.push(f.length / 2); const q = this.dec(r); for (const v of q) f.push(v); }); const t = earcut(f, h);
      for (let q = 0; q < t.length; q += 3) {
        const tri = [0, 1, 2].map(m => [f[t[q + m] * 2], f[t[q + m] * 2 + 1]]), cast = cas(tri[0][0], tri[0][1]) && l < 2 ? 8 : l, x0 = Math.min(tri[0][0], tri[1][0], tri[2][0]), x1 = Math.max(tri[0][0], tri[1][0], tri[2][0]);
        for (let i = Math.floor((x0 - tx) / S + 1e-4); i <= Math.floor((x1 - tx) / S - 1e-4); i++) {
          let p = clip(tri, 0, tx + i * S, 1); if (p.length > 2) p = clip(p, 0, tx + (i + 1) * S, -1); if (p.length < 3) continue; let z0 = 1e9, z1 = -1e9; for (const c of p) { z0 = Math.min(z0, c[1]); z1 = Math.max(z1, c[1]); }
          for (let j = Math.floor((z0 - tz) / S + 1e-4); j <= Math.floor((z1 - tz) / S - 1e-4); j++) { let c = clip(p, 1, tz + j * S, 1); if (c.length > 2) c = clip(c, 1, tz + (j + 1) * S, -1); if (c.length < 3) continue; const id = c.map(v => vert(v[0], v[1], OFF[l], cast)); for (let m = 2; m < id.length; m++) { const A = c[0], B = c[m - 1], C = c[m], cr = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]); if (Math.abs(cr) < 1e-5) continue; cr < 0 ? I.push(id[0], id[m - 1], id[m]) : I.push(id[0], id[m], id[m - 1]); } }
        }
      }
      if (l === 0) for (const r of poly) { // granite kerbs
        const q = this.dec(r), n = q.length; let ar = 0; for (let i = 0; i < n; i += 2) { const j = (i + 2) % n; ar += q[i] * q[j + 1] - q[j] * q[i + 1]; } const sg = r === poly[0] ? (ar > 0 ? 1 : -1) : (ar > 0 ? -1 : 1);
        for (let i = 0; i < n; i += 2) { const j = (i + 2) % n, ax = q[i], az = q[i + 1], bx = q[j], bz = q[j + 1]; if (Math.abs(ax - bx) < .06 && (Math.abs(ax - tx) < .06 || Math.abs(ax - tx - T) < .06) || Math.abs(az - bz) < .06 && (Math.abs(az - tz) < .06 || Math.abs(az - tz - T) < .06)) continue; const len = Math.hypot(bx - ax, bz - az); if (len < .05) continue; const ox = (bz - az) / len * sg, oz = -(bx - ax) / len * sg, st = Math.ceil(len / 8);
          for (let s = 0; s < st; s++) { const x0 = ax + (bx - ax) * s / st, z0 = az + (bz - az) * s / st, x1 = ax + (bx - ax) * (s + 1) / st, z1 = az + (bz - az) * (s + 1) / st, a = vert(x0, z0, -.05, 4, -ox, 0, -oz), b = vert(x0, z0, .145, 4, -ox, 0, -oz), c = vert(x1, z1, .145, 4, -ox, 0, -oz), d = vert(x1, z1, -.05, 4, -ox, 0, -oz), e = vert(x0, z0, .145, 4, 1e-6, 1, 0), f2 = vert(x0 + ox * .24, z0 + oz * .24, .145, 4, 1e-6, 1, 0), g2 = vert(x1 + ox * .24, z1 + oz * .24, .145, 4, 1e-6, 1, 0), h2 = vert(x1, z1, .145, 4, 1e-6, 1, 0); if (sg > 0) I.push(a, c, b, a, d, c, e, g2, f2, e, h2, g2); else I.push(a, b, c, a, c, d, e, f2, g2, e, g2, h2); } }
      }
    }
    const inT = (x, z) => x >= tx && x < tx + T && z >= tz && z < tz + T;
    const strip = (x0, z0, x1, z1, w, l, dy) => { if (!inT((x0 + x1) / 2, (z0 + z1) / 2)) return; const len = Math.hypot(x1 - x0, z1 - z0); if (len < .05) return; const ox = -(z1 - z0) / len * w / 2, oz = (x1 - x0) / len * w / 2, st = Math.ceil(len / 6), dk = this.onDeck((x0 + x1) / 2, (z0 + z1) / 2); const V = (x, z) => { const i = vert(x, z, dy, l, 1e-6, 1, 0); if (dk) { const d = this.onDeck(x, z); if (d) P[i * 3 + 1] = this.deckY(d.b, d.s) + dy; } return i; }; for (let s = 0; s < st; s++) { const u = s / st, v = (s + 1) / st, ax = x0 + (x1 - x0) * u, az = z0 + (z1 - z0) * u, bx = x0 + (x1 - x0) * v, bz = z0 + (z1 - z0) * v, a = V(ax - ox, az - oz), b = V(ax + ox, az + oz), c = V(bx + ox, bz + oz), d = V(bx - ox, bz - oz); I.push(a, b, c, a, c, d); } };
    this.strip = strip; for (const e of this.eTile[k]) this.markings(e, strip); for (const c of this.crossTile[k]) { const [x, z, a, w] = c, dx = Math.cos(a), dz = Math.sin(a); for (let s = -w / 2 + .5; s < w / 2 - .2; s += 1) strip(x - dz * s - dx * 1.8, z + dx * s - dz * 1.8, x - dz * s + dx * 1.8, z + dx * s + dz * 1.8, .5, 5, .022); }
    for (const r of this.rails) for (let i = 0; i + 3 < r.length; i += 2) { const mx = (r[i] + r[i + 2]) / 2, mz = (r[i + 1] + r[i + 3]) / 2; if (!inT(mx, mz)) continue; const L2 = Math.hypot(r[i + 2] - r[i], r[i + 3] - r[i + 1]), ox = -(r[i + 3] - r[i + 1]) / L2, oz = (r[i + 2] - r[i]) / L2; if (L2 < .05) continue; const up = this.surface(mx, mz) === 0 || this.onDeck(mx, mz) ? 0 : .13; strip(r[i], r[i + 1], r[i + 2], r[i + 3], 2.3, 7, .008 + up); for (const s of [-.72, .72]) { strip(r[i] + ox * s, r[i + 1] + oz * s, r[i + 2] + ox * s, r[i + 3] + oz * s, .16, 9, .014 + up); strip(r[i] + ox * s, r[i + 1] + oz * s, r[i + 2] + ox * s, r[i + 3] + oz * s, .07, 6, .02 + up); } }
    return L.length ? { position: new Float32Array(P), normal: new Int8Array(Nn), aL: new Float32Array(L), index: L.length > 65535 ? new Uint32Array(I) : new Uint16Array(I) } : null;
  }
  markings(e, strip) {
    if (e.c > 4 || e.lanes < 2 || e.len < 14) return; const n = e.lanes, lw = 3.1, a0 = this.deg[e.a] > 2 ? 9 : 0, a1 = this.deg[e.b] > 2 ? 9 : 0; if (e.len < a0 + a1 + 6) return;
    for (let l = 1; l < n; l++) { const off = (l - n / 2) * lw, center = !e.one && l === (n >> 1), solid = center && n > 2; for (let s = a0; s < e.len - a1; s += solid ? 6 : 9) { const p = this.at(e, s, off), q = this.at(e, Math.min(e.len - a1, s + (solid ? 6 : 3)), off); strip(p.x, p.z, q.x, q.z, .13, 5, .02); if (solid) { const p2 = this.at(e, s, off + .26), q2 = this.at(e, Math.min(e.len - a1, s + 6), off + .26); strip(p2.x, p2.z, q2.x, q2.z, .13, 5, .02); } } }
    for (const [end, dir] of [[1, 1], [0, -1]]) { if (!(end ? a1 : a0) || (e.one && !end)) continue; const s = end ? e.len - 7.5 : 7.5, w = n * lw / 2, p = this.at(e, s, end ? (e.one ? -w : 0) : -w), q = this.at(e, s, end ? w : 0); strip(p.x, p.z, q.x, q.z, .4, 5, .021); }
  }

  // ------------------------------------------------------------------ street graph
  initGraph() {
    const D = this.D, nd = this.nodes = []; for (let i = 0; i < D.nodes.length; i += 2) nd.push({ x: D.nodes[i] / Q + this.x0, z: D.nodes[i + 1] / Q + this.z0, out: [] });
    this.deg = new Uint8Array(nd.length); this.edges = D.edges.map((e, i) => { const m = this.dec(e[8]), p = [nd[e[0]].x, nd[e[0]].z, ...m, nd[e[1]].x, nd[e[1]].z], S = [0]; for (let k = 2; k < p.length; k += 2) S.push(S[k / 2 - 1] + Math.hypot(p[k] - p[k - 2], p[k + 1] - p[k - 1])); this.deg[e[0]]++; this.deg[e[1]]++; const o = { i, a: e[0], b: e[1], c: e[2], lanes: e[3], one: e[4], w: e[5] / 10, name: e[6], br: e[7], p, S, len: S.at(-1) }; nd[e[0]].out.push(o); if (!e[4]) nd[e[1]].out.push(o); return o; });
    this.eTile = Array.from({ length: this.N ** 2 }, () => []); const tk = (x, z) => clamp(((z - this.z0) / this.T) | 0, 0, this.N - 1) * this.N + clamp(((x - this.x0) / this.T) | 0, 0, this.N - 1);
    this.eGrid = new Map(); for (const e of this.edges) { const s = new Set(); for (let d = 0; d <= e.len + 20; d += 20) { const p = this.at(e, Math.min(d, e.len), 0); s.add(tk(p.x, p.z)); const g = Math.floor((p.x - this.x0) / 64) + Math.floor((p.z - this.z0) / 64) * 128; const a = this.eGrid.get(g); a ? (a.includes(e) || a.push(e)) : this.eGrid.set(g, [e]); } for (const k of s) this.eTile[k].push(e); }
    this.crossTile = Array.from({ length: this.N ** 2 }, () => []); this.eachN(D.cross, 4, (x, z, a, w) => this.crossTile[tk(x, z)].push([x, z, a * Math.PI / 180, w / 10])); this.rails = D.rails.map(r => this.dec(r)); this.tk = tk;
  }
  eachN(a, n, f) { for (let i = 0; i < a.length; i += n) f(a[i] / Q + this.x0, a[i + 1] / Q + this.z0, a[i + 2], a[i + 3]); }
  at(e, s, off, o = {}) { const S = e.S; let k = 1; while (k < S.length - 1 && S[k] < s) k++; const l = S[k] - S[k - 1] || 1, t = (s - S[k - 1]) / l, i = k * 2, dx = (e.p[i] - e.p[i - 2]) / l, dz = (e.p[i + 1] - e.p[i - 1]) / l; o.x = e.p[i - 2] + dx * l * t - dz * off; o.z = e.p[i - 1] + dz * l * t + dx * off; o.dx = dx; o.dz = dz; return o; }
  nearestEdge(x, z, max = 60, maxC = 6) { let b = null, bd = max; const gi = Math.floor((x - this.x0) / 64), gj = Math.floor((z - this.z0) / 64); const gr = Math.min(6, Math.ceil(max / 64)); for (let j = gj - gr; j <= gj + gr; j++) for (let i = gi - gr; i <= gi + gr; i++) { if (i < 0 || j < 0) continue; const a = this.eGrid.get(i + j * 128); if (a) for (const e of a) { if (e.c > maxC) continue; for (let k = 2; k < e.p.length; k += 2) { const ax = e.p[k - 2], az = e.p[k - 1], ex = e.p[k] - ax, ez = e.p[k + 1] - az, l2 = ex * ex + ez * ez || 1, t = clamp(((x - ax) * ex + (z - az) * ez) / l2, 0, 1), d = Math.hypot(x - ax - ex * t, z - az - ez * t); if (d < bd) { bd = d; b = { e, d, s: e.S[k / 2 - 1] + Math.sqrt(l2) * t }; } } } } return b; }
  route(x0, z0, x1, z1) { // shortest drivable path, A*
    const a = this.nearestEdge(x0, z0, 200), b = this.nearestEdge(x1, z1, 200); if (!a || !b) return null; const goal = this.nodes[b.e.a], D = new Map([[a.e.b, 0]]), P = new Map(), open = [[0, a.e.b]], h = n => Math.hypot(this.nodes[n].x - goal.x, this.nodes[n].z - goal.z), done = new Set(); if (!a.e.one) { D.set(a.e.a, 0); open.push([0, a.e.a]); }
    while (open.length) { let m = 0; for (let i = 1; i < open.length; i++) if (open[i][0] < open[m][0]) m = i; const [, n] = open.splice(m, 1)[0]; if (done.has(n)) continue; done.add(n); if (n === b.e.a || n === b.e.b) { const pts = [[x1, z1]]; let c = n; pts.push([this.nodes[c].x, this.nodes[c].z]); while (P.has(c)) { const [pn, e] = P.get(c), L = []; for (let i = 0; i < e.p.length; i += 2) L.push([e.p[i], e.p[i + 1]]); if (e.a === pn) L.reverse(); pts.push(...L); c = pn; } pts.push([x0, z0]); return pts.reverse(); } for (const e of this.nodes[n].out) { const o = e.a === n ? e.b : e.a, d = D.get(n) + e.len * (e.c < 4 ? .8 : e.c === 6 ? 1.6 : 1); if (d < (D.get(o) ?? 1e9)) { D.set(o, d); P.set(o, [n, e]); open.push([d + h(o) * .8, o]); } } } return null;
  }
}
