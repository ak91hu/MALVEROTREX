// Shared state, maths helpers, asset decoding.
import * as THREE from 'three/webgpu';

export const G = { t: 0, dt: 0, q: null, cam: null, scene: null, renderer: null, city: null, player: null, score: 0, events: [] };
export * from './util.js';
import { clamp, lerp, smooth, hash } from './util.js';
let seed = 12345;
export const rnd = (a = 1, b) => { seed = (Math.imul(seed, 1664525) + 1013904223) | 0; const v = (seed >>> 0) / 4294967296; return b === undefined ? v * a : a + v * (b - a); };
export const pick = a => a[(rnd() * a.length) | 0];
export const V3 = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);

// Many shapes of one material as one scene object: shared vertex and index buffers, copies packed shape after shape, so the renderer prepares and binds only once. Without WebGPU each shape stays its own object.
export class Batch {
  constructor(scene, geos, caps, mat, lay, shadow) { // lay: [name, size, offset] of the values a copy carries after its stride, or null for plain matrices
    const S = this.S = lay ? lay[0] : 16; this.parts = geos.map((g, i) => ({ n: 0, cap: caps[i], a: new Float32Array(caps[i] * S), s: 0, c: g.index.count }));
    this.sets = (G.webgpu ? [geos.map((_, i) => i)] : geos.map((_, i) => [i])).map(L => {
      const g = lay ? new THREE.InstancedBufferGeometry() : new THREE.BufferGeometry(), at = new Map(), src = [], cap = L.reduce((s, i) => s + caps[i], 0); let nv = 0, ni = 0; for (const i of L) { const P = geos[i].attributes.position; if (!at.has(P.array)) { at.set(P.array, nv); src.push(geos[i]); nv += P.count; } this.parts[i].s = ni; ni += geos[i].index.count; }
      for (const k in src[0].attributes) { const a = src[0].attributes[k], out = new a.array.constructor(nv * a.itemSize); let p = 0; for (const o of src) { out.set(o.attributes[k].array, p); p += o.attributes[k].array.length; } g.setAttribute(k, new THREE.BufferAttribute(out, a.itemSize, a.normalized)); }
      const ix = new (nv > 65535 ? Uint32Array : Uint16Array)(ni); for (const i of L) { const s = geos[i].index.array, v = at.get(geos[i].attributes.position.array), p = this.parts[i].s; for (let j = 0; j < s.length; j++) ix[p + j] = s[j] + v; } g.setIndex(new THREE.BufferAttribute(ix, 1));
      let m, b; if (lay) { b = new THREE.InstancedInterleavedBuffer(new Float32Array(cap * S), S); for (const [k, n, o] of lay.slice(1)) g.setAttribute(k, new THREE.InterleavedBufferAttribute(b, n, o)); m = new THREE.Mesh(g, mat); } else { m = new THREE.InstancedMesh(g, mat, cap); b = m.instanceMatrix; b.clone = () => b; }
      m.batch = G.webgpu; m._multiDrawBytesPerElement = 1; m._mergedDrawStarts = []; m._mergedDrawCounts = []; m._mergedDrawInstanceCounts = []; m.frustumCulled = m.visible = false; m.castShadow = shadow; m.receiveShadow = true; scene.add(m); return { m, b, L: L.map(i => this.parts[i]) };
    });
  }
  begin() { for (const p of this.parts) p.n = 0; }
  flush() { const S = this.S; for (const { m, b, L } of this.sets) { let n = 0, d = 0; for (const p of L) if (p.n) { b.array.set(p.a.subarray(0, p.n * S), n * S); m._mergedDrawStarts[d] = p.s; m._mergedDrawCounts[d] = p.c; m._mergedDrawInstanceCounts[d++] = p.n; n += p.n; } m._mergedDrawCount = d; m.visible = n > 0; if (m.isInstancedMesh) m.count = n; else m.geometry.instanceCount = n; if (n) { b.clearUpdateRanges(); b.addUpdateRange(0, n * S); b.needsUpdate = true; } } }
}

// Quality tiers. Low is tuned for integrated graphics.
export const TIERS = {
  low: { grass: 15, kit: 60, kitN: 20, name: 'Low', px: 1.1e6, up: .66, lod: 380, tex: 512, fac: 512, far: 1500, bRad: 1150, casc: 1, sm: 1024, smFar: 80, ao: false, taa: true, bloom: false, blur: false, cars: 14, peds: 14, carR: 110, treeR: 170, propR: 90, lamR: 150, debris: 36, parts: 0.35, relief: false, detail: 0, envRes: 256, reflect: 0 },
  medium: { grass: 20, kit: 90, kitN: 45, name: 'Medium', lod: 480, px: 1.9e6, up: .74, tex: 512, fac: 512, far: 2600, bRad: 2000, casc: 2, sm: 1024, smFar: 140, ao: false, taa: true, bloom: true, blur: false, cars: 22, peds: 26, carR: 150, treeR: 240, propR: 120, lamR: 220, debris: 60, parts: 0.6, relief: false, detail: 45, envRes: 256, reflect: 0 },
  high: { grass: 30, kit: 140, kitN: 80, name: 'High', lod: 640, px: 2.1e6, up: 1, tex: 1024, fac: 512, far: 4200, bRad: 3200, casc: 3, sm: 1536, smFar: 210, ao: true, taa: true, bloom: true, blur: true, cars: 34, peds: 46, carR: 190, treeR: 340, propR: 150, lamR: 300, debris: 100, parts: 1, relief: true, detail: 85, envRes: 256, reflect: 1 },
  ultra: { grass: 38, kit: 190, kitN: 130, name: 'Ultra', lod: 900, px: 3.7e6, up: 1, tex: 1024, fac: 512, far: 6000, bRad: 5000, casc: 3, sm: 2048, smFar: 260, ao: true, taa: true, bloom: true, blur: true, cars: 44, peds: 70, carR: 240, treeR: 440, propR: 190, lamR: 380, debris: 150, parts: 1.4, relief: true, detail: 130, envRes: 512, reflect: 2 },
};

const net = new Map();
export async function download(ui) { // hosted build only: the assets are files next to the page instead of text inside it
  const L = [...document.querySelectorAll('link[data-n]')], all = L.reduce((s, l) => s + +l.dataset.n, 0), mb = n => (n / 1e6).toFixed(0); if (!all) return; const stop = new AbortController(); let got = 0, t = 0;
  await Promise.all(L.map(async l => { const res = await fetch(l.href, { signal: stop.signal }); if (!res.ok) throw new Error(l.id + ' ' + res.status); const a = new Uint8Array(+l.dataset.n), rd = res.body.getReader(); let o = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; a.set(value, o); o += value.length; got += value.length; if (!stop.signal.aborted && performance.now() - t > 50) { t = performance.now(); ui.load(got / all * .5, `Downloading the city, ${mb(got)} of ${mb(all)} MB`); } } net.set(l.id, a); l.remove(); })).catch(e => { stop.abort(); throw Object.assign(new Error('The download was interrupted. Check your connection and reload the page.', { cause: e }), { net: true }); }); ui.from = .5;
}
const b64 = id => { if (net.has(id)) { const a = net.get(id); net.delete(id); return a; } const s = document.getElementById(id).textContent; const b = atob(s.trim()); const a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); document.getElementById(id).remove(); return a; };
export async function gunzip(id) { const s = new Blob([b64(id)]).stream().pipeThrough(new DecompressionStream('gzip')); return await new Response(s).arrayBuffer(); }
export async function image(id) { return createImageBitmap(new Blob([b64(id)], { type: 'image/webp' }), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); }
function pixels(img, sx, sy, sw, sh, w, h) {
  const c = new OffscreenCanvas(w, h), x = c.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' }); x.imageSmoothingQuality = 'high';
  x.drawImage(img, sx, sy, sw, sh, 0, 0, w, h); return x.getImageData(0, 0, w, h).data;
}
function arrayTex(data, w, h, n, srgb, aniso) {
  const t = new THREE.DataArrayTexture(data, w, h, n); t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = aniso; t.needsUpdate = true; return t;
}
// Atlas rows start at the top of the image while texture v runs upward, so tiles are flipped when unpacked.
const flip = (src, w, h, dst, off, ch) => { for (let y = 0; y < h; y++) { let s = (h - 1 - y) * w * 4, d = off + y * w * 4; for (let x = 0; x < w; x++, s += 4, d += 4) for (const [from, to] of ch) dst[d + to] = src[s + from]; } };
export async function loadTextures(q, step) {
  const T = {}, R = q.tex, N = 12, mc = new Uint8Array(R * R * 4 * N).fill(255), mn = new Uint8Array(R * R * 4 * N).fill(255);
  for (let i = 0; i < N; i++) {
    const [a, b] = await Promise.all([image('mc' + i), image('mn' + i)]);
    flip(pixels(a, 0, 0, a.width, a.height, R, R), R, R, mc, i * R * R * 4, [[0, 0], [1, 1], [2, 2]]); flip(pixels(b, 0, 0, b.width, b.height, R, R), R, R, mn, i * R * R * 4, [[0, 0], [1, 1], [2, 2]]);
    a.close(); b.close(); if (step) await step((i + 1) / N * 0.6);
  }
  T.mc = arrayTex(mc, R, R, N, true, q.relief ? 8 : 4); T.mn = arrayTex(mn, R, R, N, false, q.relief ? 4 : 2);
  const F = q.fac, L = 30, cols = 7, fa = new Uint8Array(F * F * 4 * L), fn = new Uint8Array(F * F * 4 * L), imgs = await Promise.all(['fa', 'fn', 'fm'].map(image));
  for (let i = 0; i < L; i++) {
    const x = (i % cols) * 512, y = ((i / cols) | 0) * 512, p = imgs.map(m => pixels(m, x, y, 512, 512, F, F)), o = i * F * F * 4;
    flip(p[0], F, F, fa, o, [[0, 0], [1, 1], [2, 2]]); flip(p[2], F, F, fa, o, [[0, 3]]); flip(p[1], F, F, fn, o, [[0, 0], [1, 1], [2, 2]]); flip(p[2], F, F, fn, o, [[1, 3]]);
    if (step && i % 6 === 5) await step(0.6 + i / L * 0.3);
  }
  imgs.forEach(m => m.close()); T.fa = arrayTex(fa, F, F, L, true, 8); T.fn = arrayTex(fn, F, F, L, false, 4);
  for (const t of [T.fa, T.fn]) t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  const plain = async (id, srgb, rep = true, mip = true) => { const im = await image(id), w = im.width, h = im.height, d = new Uint8Array(w * h * 4); flip(pixels(im, 0, 0, w, h, w, h), w, h, d, 0, [[0, 0], [1, 1], [2, 2], [3, 3]]); im.close(); const t = new THREE.DataTexture(d, w, h, THREE.RGBAFormat); t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.wrapS = t.wrapT = rep ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = mip ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; t.generateMipmaps = mip; t.anisotropy = 4; t.needsUpdate = true; return t; };
  [T.chips, T.cracks, T.water, T.leafc, T.leafa] = await Promise.all([plain('chips'), plain('cracks', false, false), plain('waterN'), plain('leafc', true, false), plain('leafa', false, false)]);
  { const im = await image('skin'), R2 = q.tex >= 1024 ? 1024 : 512, n = 5, a = new Uint8Array(R2 * R2 * 4 * n), b = new Uint8Array(R2 * R2 * 4 * n).fill(255); for (let i = 0; i < n; i++) { const l = pixels(im, 0, i * 1024, 1024, 1024, R2, R2), r = pixels(im, 1024, i * 1024, 1024, 1024, R2, R2), o = i * R2 * R2 * 4; for (let k = 0; k < l.length; k += 4) { a[o + k] = l[k]; a[o + k + 1] = l[k + 1]; a[o + k + 2] = l[k + 2]; a[o + k + 3] = r[k]; b[o + k] = r[k + 1]; b[o + k + 1] = r[k + 2]; } } im.close(); T.skin = arrayTex(a, R2, R2, n, false, 4); T.slope = arrayTex(b, R2, R2, n, false, 4); for (const t of [T.skin, T.slope]) t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; }
  { const n = 12, a = new Uint8Array(R * R * 4 * n); for (let i = 0; i < n; i++) { const im = await image('people' + i); flip(pixels(im, 0, 0, im.width, im.height, R, R), R, R, a, i * R * R * 4, [[0, 0], [1, 1], [2, 2], [3, 3]]); im.close(); } T.people = arrayTex(a, R, R, n, true, 4); T.people.wrapS = T.people.wrapT = THREE.ClampToEdgeWrapping; }
  T.sky = {}; T.plain = plain; T.noise = noiseTex(); if (step) await step(1); return T;
}
function noiseTex() { // tileable value noise in four octave bands
  const R = 256, d = new Uint8Array(R * R * 4); for (let c = 0; c < 4; c++) { const n = [4, 8, 16, 64][c], g = new Float32Array(n * n).map((_, i) => hash(i, c * 77 + 5)); for (let y = 0; y < R; y++) for (let x = 0; x < R; x++) { let v = 0, a = 0.6; for (let o = 0; o < 2; o++) { const m = n * (1 + o), u = x / R * m, w = y / R * m, i = u | 0, j = w | 0, fu = smooth(0, 1, u - i), fw = smooth(0, 1, w - j), S = (p, q) => g[((q % m) % n) * n + ((p % m) % n)]; v += a * lerp(lerp(S(i, j), S(i + 1, j), fu), lerp(S(i, j + 1), S(i + 1, j + 1), fu), fw); a = 0.4; } d[(y * R + x) * 4 + c] = v * 255; } }
  const t = new THREE.DataTexture(d, R, R, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t;
}
export async function loadModels() {
  const buf = await gunzip('models'), n = new DataView(buf).getUint32(0, true), H = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), base = 4 + n, M = {};
  for (const h of H) {
    let o = base + h.off; const p = new Int16Array(buf.slice(o, o + h.nv * 6)); o += h.nv * 6; const nr = new Int8Array(buf.slice(o, o + h.nv * 3)); o += h.nv * 3; const mat = new Uint8Array(buf.slice(o, o + h.nv)); o += h.nv; const part = new Uint8Array(buf.slice(o, o + h.nv)); o += h.nv; const occ = new Uint8Array(buf.slice(o, o + h.nv)); o += h.nv; o += (4 - (h.nv * 12) % 4) % 4;
    const idx = h.nv > 65535 ? new Uint32Array(buf.slice(o, o + h.ni * 4)) : new Uint16Array(buf.slice(o, o + h.ni * 2)), pos = new Float32Array(h.nv * 3), nor = new Float32Array(h.nv * 3);
    for (let i = 0; i < h.nv * 3; i++) { pos[i] = p[i] * h.scale; nor[i] = nr[i] / 127; }
    M[h.name] = { ...h, pos, nor, mat, part, occ, idx, pid: Object.fromEntries(h.parts.map((a, i) => [a[0], i])) };
  }
  return M;
}
export async function loadPeople() { // two levels of detail per person, sharing one set of vertices
  const buf = await gunzip('people'), n = new DataView(buf).getUint32(0, true), H = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))); return H.map(h => { let o = 4 + n + h.off; const take = (A, c) => { const r = new A(buf, o, c); o += r.byteLength; o += (4 - o % 4) % 4; return r; }; return { ...h, pos: take(Int16Array, h.nv * 4), nor: take(Int8Array, h.nv * 4), uv: take(Uint16Array, h.nv * 2), bone: take(Uint8Array, h.nv * 4), wt: take(Uint8Array, h.nv * 4), idx: [take(Uint16Array, h.i0), take(Uint16Array, h.i1)] }; });
}
