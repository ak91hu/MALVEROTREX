// Node materials: streets, facades with parallax and breakable cells, car paint with chips, glass, props, water, sky.
import * as THREE from 'three/webgpu';
import { Fn, If, normalGeometry, abs, fwidth, normalViewGeometry, positionView, saturate, sign, attribute, cameraPosition, clamp, cos, dFdx, dFdy, dot, exp, float, floor, fract, int, ivec2, length, max, min, mix, modelWorldMatrix, mod, normalWorldGeometry, normalLocal, normalize, positionLocal, positionWorld, positionGeometry, positionPrevious, pow, reflect, select, sin, smoothstep, step, texture, textureLoad, transformNormalToView, uniform, varying, vec2, vec3, vec4, fog, normalView, positionViewDirection, faceDirection, uv, instanceColor, log2, Loop, Break, mrt, sqrt, cross, time, screenUV, viewportDepthTexture } from 'three/tsl';
import { G } from './core.js';
import { openingTex } from './kit.js';

export const U = {
  sun: uniform(new THREE.Vector3(.5, .7, .4)), sunCol: uniform(new THREE.Color(1, 1, 1)), night: uniform(0), haze: uniform(new THREE.Color(.6, .7, .8)), hazeSun: uniform(new THREE.Color(1, .9, .7)), hazeD: uniform(.00022), exposure: uniform(1), t: uniform(0),
  shake: uniform(0), wet: uniform(0), ped: uniform(0), carPos: uniform(new THREE.Vector4(0, -99, 0, 0)), lampTint: uniform(new THREE.Color(1, .72, .42)), beam: uniform(new THREE.Vector4(1, 0, 0, 0)), wind: uniform(1),
};
const h21 = p => fract(sin(dot(p, vec2(12.9898, 78.233))).mul(43758.5453)), h11 = p => fract(sin(p.mul(91.3458)).mul(47453.5453));
let T, q, LAMP;
const mcS = (uvN, l, g) => { const t = texture(T.mc, uvN).depth(int(l)); return g ? t.grad(g[0], g[1]) : t; };
const mnS = (uvN, l, g) => { const t = texture(T.mn, uvN).depth(int(l)); return g ? t.grad(g[0], g[1]) : t; };
const noise = p => texture(T.noise, p);
// Vertex-animated shapes report the camera's motion only; see-through ones leave the motion and normal buffers alone.
export const still = p => Fn((_, b) => { const v = vec3(p).toVar(); if (b.needsPreviousData()) positionPrevious.assign(v); return v; })();
export const clear = m => { if (G.q.ao) m.mrtNode = mrt({ normal: vec4(0), velocity: vec4(0) }); else if (G.q.taa) m.mrtNode = mrt({ velocity: vec4(0) }); return m; };
const fixed = m => { if (G.q.up < 1) m.mrtNode = mrt({ velocity: vec4(9, 9, 0, 1) }); return m; }; // never moves: the resolve pass works out its motion from the camera
const grads = p => [dFdx(p), dFdy(p)];

// Street lamps live in a coarse light grid texture so hundreds can glow at night without real lights.
export function lampGrid(city) {
  const S = 512, d = new Uint8Array(S * S * 4), sx = (city.x1 - city.x0) / S, D = city.D; const add = (x, z, r, a) => { const cx = (x - city.x0) / sx, cz = (z - city.z0) / sx, R = Math.ceil(r / sx); for (let j = -R; j <= R; j++) for (let i = -R; i <= R; i++) { const u = (cx | 0) + i, v = (cz | 0) + j; if (u < 0 || v < 0 || u >= S || v >= S) continue; const dx = (u + .5 - cx) * sx, dz = (v + .5 - cz) * sx, e = Math.max(0, 1 - (dx * dx + dz * dz) / (r * r)), k = (v * S + u) * 4; d[k] = Math.min(255, d[k] + e * e * a); } };
  city.eachN(D.lamps, 2, (x, z) => add(x, z, 17, 170)); for (const [x, z] of city.sideLamps()) add(x, z, 15, 130); const t = new THREE.DataTexture(d, S, S, THREE.RGBAFormat); t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  LAMP = { t, x0: city.x0, z0: city.z0, w: city.x1 - city.x0 }; return t;
}
const lampAt = p => texture(LAMP.t, p.xz.sub(vec2(LAMP.x0, LAMP.z0)).div(LAMP.w)).level(0).r;
// Light spilled by lamps and by the player's headlights; added as emission on top of the lit surface colour.
const spill = (alb, p, n) => {
  const lamp = lampAt(p).mul(1.15).mul(smoothstep(18, 1, p.y.sub(U.carPos.y))).mul(n.y.mul(.55).add(.6)), d = p.sub(U.carPos.xyz), dl = length(d).max(.5), f = dot(d.div(dl), U.beam.xyz), cone = smoothstep(.86, .985, f).mul(U.beam.w).div(dl.mul(dl).mul(.012).add(1)).mul(smoothstep(1.5, 4, dl));
  return alb.mul(U.lampTint.mul(lamp.mul(.55)).add(vec3(1, .95, .86).mul(cone.mul(4.2).mul(dot(n, d.div(dl).negate()).max(.34))))).mul(U.night);
};
// Aerial perspective applied inside every material from world position.
export const hazeNode = () => { const v = positionWorld.sub(cameraPosition), d = length(v), s = pow(max(dot(v.div(d.max(.01)), U.sun), 0), 8); return fog(mix(U.haze, U.hazeSun, s.mul(.6)), float(1).sub(exp(d.mul(U.hazeD).negate())).clamp(0, .93)); };
const finish = m => m;
const own = c => c.div(max(vec3(instanceColor), .002)); // three.js multiplies colorNode by instanceColor; these shaders place that colour themselves
const std = (o = {}) => finish(new THREE.MeshStandardNodeMaterial(o));

// ---------------------------------------------------------------- ground
function groundMat() {
  const m = std(); const L = floor(attribute('aL', 'float').add(.5)).toVarying(), l = floor(L.add(.5)), P = positionWorld, xz = P.xz;
  const pick = a => { let e = float(a[a.length - 1]); for (let i = a.length - 2; i >= 0; i--) e = select(l.lessThan(i + .5), float(a[i]), e); return e; };
  const lay = pick([0, 2, 4, 11, 9, 0, 9, 9, 3, 9]), sc = pick([.26, .5, .32, .3, .8, .26, .7, .28, .45, .5]), nstr = pick([1, 1, 1.2, 1, .5, .8, .2, .8, 1.3, .3]);
  const N0 = noise(xz.mul(.011)), N1 = noise(xz.mul(.073)), u0 = xz.mul(sc);
  const c0 = mcS(u0, lay), n0 = mnS(u0, lay), isRoad = l.lessThan(.5).or(l.equal(5)), isGreen = l.equal(2);
  const lay2 = select(isGreen, float(11), select(l.equal(0), float(1), select(l.equal(1), float(2), lay))), u1 = select(l.equal(1), u0, xz.mul(select(isGreen, float(.21), float(.19)))).add(.37), lite = G.q.name === 'Low', c1 = lite ? c0 : mcS(u1, lay2), n1 = lite ? n0 : mnS(u1, lay2);
  const w = select(l.equal(0), smoothstep(.52, .64, N0.r.mul(.65).add(N1.g.mul(.35))).mul(.85), select(isGreen, smoothstep(.56, .68, N0.g.mul(.6).add(N1.g.mul(.4))), float(0)));
  let alb = lite ? c0.rgb : mix(c0.rgb, c1.rgb, w); const nn = lite ? n0.rgb : mix(n0.rgb, n1.rgb, w), macro = N0.b.mul(.5).add(N1.r.mul(.5)).sub(.5);
  alb = alb.mul(macro.mul(.55).add(1));
  alb = select(l.equal(1), alb.mul(vec3(1.0, .965, .90)).mul(N1.a.sub(.5).mul(.22).add(1)), alb); const gpx = length(vec2(fwidth(xz.x), fwidth(xz.y))).max(.0008);
  alb = select(isRoad, alb.mul(.82), select(isGreen, alb.mul(mix(vec3(.60, .72, .46), vec3(.80, .74, .50), smoothstep(.45, .75, N1.r.mul(.6).add(N0.a.mul(.4))))), alb));
  // oil-darkened lanes and tar-sealed joints
  const cv = N0.b.add(noise(xz.mul(.9)).a.sub(.5).mul(.006)).sub(.5), cw2 = fwidth(cv).max(.0004), tar = smoothstep(cw2.add(.0022), cw2.mul(.4).add(.0008), abs(cv)).mul(clamp(float(.003).div(cw2), 0, 1)).mul(smoothstep(.40, .55, N0.a)).mul(select(l.equal(0), float(.5), float(0))); alb = alb.mul(float(1).sub(tar));
  // resurfaced stretches with a sealed edge, drain covers, drips
  const rq = xz.div(12), ri = floor(rq), rh = h21(ri.add(3.1)), ra = h21(ri.add(9.7)).mul(3.1416), r0 = fract(rq).sub(.5).mul(12).sub(vec2(h21(ri.add(1.3)), h21(ri.add(5.9))).sub(.5).mul(5)), rp = vec2(r0.x.mul(cos(ra)).add(r0.y.mul(sin(ra))), r0.y.mul(cos(ra)).sub(r0.x.mul(sin(ra)))), rd = abs(rp).sub(vec2(h11(rh.mul(7.7)).mul(1.9).add(1), h11(rh.mul(3.3)).mul(.5).add(.35))), pd = max(rd.x, rd.y).add(noise(xz.mul(.47)).b.sub(.5).mul(.05)), pon = select(l.equal(0).and(rh.lessThan(.46)), float(1), float(0)), resurf = smoothstep(gpx, gpx.negate(), pd).mul(pon), seam = smoothstep(gpx.add(.012), gpx.mul(.5).add(.004), abs(pd)).mul(clamp(float(.02).div(gpx), 0, 1)).mul(pon);
  alb = mix(alb, alb.mul(mix(vec3(.66, .67, .69), vec3(1.16, 1.15, 1.12), step(.6, h11(rh.mul(11.3))))), resurf).mul(float(1).sub(seam.mul(.6)));
  const cq = xz.div(19), ci = floor(cq), ch = h21(ci), cp = fract(cq).sub(.5).mul(19).sub(vec2(ch.sub(.5), h21(ci.add(7.3)).sub(.5)).mul(13)), cr = length(cp), cw = gpx, lid = smoothstep(cw, cw.negate(), cr.sub(.34)).mul(select(isRoad.and(ch.lessThan(.62)), float(1), float(0))), rim = smoothstep(cw.add(.018), cw.mul(.3), abs(cr.sub(.325))).mul(lid), stud = sin(cp.x.mul(78)).mul(sin(cp.y.mul(78))).mul(clamp(float(.012).div(cw), 0, 1));
  alb = mix(alb, vec3(.085, .080, .074).mul(stud.mul(.45).add(1)).mul(float(1).sub(rim.mul(.8))), lid); alb = alb.mul(float(1).sub(smoothstep(.95, .3, cr).mul(float(1).sub(lid)).mul(select(isRoad.and(ch.lessThan(.62)), float(.22), float(0)))));
  const drip = smoothstep(.66, .80, noise(xz.mul(.83)).b.mul(.6).add(noise(xz.mul(.19)).r.mul(.4))).mul(select(isRoad, float(.20), select(l.equal(1), float(.10), float(0)))); alb = alb.mul(float(1).sub(drip));
  const wear = smoothstep(.54, .74, noise(xz.mul(.61)).a.mul(.5).add(N1.a.mul(.5))), paint = select(l.equal(5), float(.93).sub(wear.mul(.55)).sub(smoothstep(.10, .03, c0.g).mul(.35)), float(0)); alb = mix(alb, vec3(.60, .60, .57), paint);
  alb = select(l.equal(6), vec3(.36, .35, .34), select(l.equal(9), vec3(.022), select(l.equal(7), alb.mul(vec3(.72, .70, .68)), select(l.equal(4), alb.mul(vec3(1.02, .99, .93)), alb))));
  const graze = smoothstep(.16, .03, normalize(cameraPosition.sub(P)).y).mul(U.wet.oneMinus()); // low sun along a dry street: the grain hides its own mirror
  const rough = select(l.equal(6), float(.28), clamp(select(l.equal(1).or(isGreen), nn.b.mul(.3).add(.66), nn.b.mul(1.02)).sub(U.wet.mul(select(isRoad, float(.42), float(.2))).mul(smoothstep(.35, .7, N0.r))).sub(drip.mul(.5)).sub(lid.mul(.35)), .08, 1));
  const nx = nn.r.mul(2).sub(1).mul(nstr), nz = nn.g.mul(2).sub(1).mul(nstr), up = normalWorldGeometry, fade = smoothstep(140, 20, length(P.sub(cameraPosition)));
  const wn = normalize(up.add(vec3(nx, 0, nz).mul(fade.mul(.85).mul(abs(up.y)))));
  m.colorNode = alb; m.roughnessNode = mix(rough, float(1), graze.mul(.85)); m.metalnessNode = select(l.equal(6), float(.9), float(0)); m.normalNode = transformNormalToView(wn);
  m.emissiveNode = spill(alb, P, wn); m.aoNode = float(1).sub(select(l.equal(9), float(.6), float(0))).mul(canyon(P, 0)).mul(float(1).sub(skyAt(P).g.mul(.75))); m.side = THREE.FrontSide; return m;
}

// Openness to the sky: heights of the real footprints, blurred. Streets between tall houses get less skylight than squares.
let SKY, OPEN;
export function skyMap(city) {
  const k = 3, W = Math.ceil((city.x1 - city.x0) / k), H = Math.ceil((city.z1 - city.z0) / k), mk = () => new OffscreenCanvas(W, H).getContext('2d', { willReadFrequently: true }), a = mk(), b = mk(), c = mk(); a.fillStyle = '#000'; a.fillRect(0, 0, W, H); a.globalCompositeOperation = 'lighten';
  for (const o of city.B) { const h = Math.min(255, (o.m + o.h) * 5) | 0; a.fillStyle = `rgb(${h},255,0)`; a.beginPath(); for (const r of o.rings) { for (let i = 0; i < r.length; i += 2) a[i ? 'lineTo' : 'moveTo']((r[i] - city.x0) / k, (r[i + 1] - city.z0) / k); a.closePath(); } a.fill('evenodd'); }
  b.filter = 'blur(4px)'; b.drawImage(a.canvas, 0, 0); c.filter = 'blur(.8px)'; c.drawImage(a.canvas, 0, 0); const p = b.getImageData(0, 0, W, H).data, q = c.getImageData(0, 0, W, H).data, d = new Uint8Array(W * H * 2); for (let i = 0; i < W * H; i++) { d[i * 2] = p[i * 4]; d[i * 2 + 1] = q[i * 4 + 1]; }
  const t = new THREE.DataTexture(d, W, H, THREE.RGFormat); t.unpackAlignment = 1; t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true; SKY = { t, x0: city.x0, z0: city.z0, w: W * k, h: H * k };
}
const skyAt = p => texture(SKY.t, p.xz.sub(vec2(SKY.x0, SKY.z0)).div(vec2(SKY.w, SKY.h))).level(0), canyon = (p, y) => exp(skyAt(p).r.mul(51).sub(float(y).mul(.8)).max(0).mul(-.062));

// ---------------------------------------------------------------- buildings
export const KC = uniform(new THREE.Vector3(0, 0, -1)); // centre and radius of the solid facade pieces
const DROP = 30; // module of the bracket row under the eaves
function buildingMat(city, inner, kit) {
  const m = std(), lite = q.name === 'Low', cell = i => { const k = int(i.add(.5)); return textureLoad(city.cellTex, ivec2(k.mod(2048), k.div(2048))); }, bld = (id, k) => { const i = int(floor(id.add(.5))).mul(2).add(k); return textureLoad(city.bldTex, ivec2(i.mod(1024), i.div(1024))); };
  const fall = (pl, id) => { const c0 = bld(id, 0).w.sub(1).max(0).toVar(), b1 = bld(id, 1), lean = c0.mul(c0).mul(pl.y.sub(b1.w).max(0)).mul(.16), a = id.mul(2.4); return vec3(pl.x.add(cos(a).mul(lean)), pl.y.sub(c0.mul(c0).mul(b1.x.add(b1.y.mul(b1.z)).add(12))), pl.z.add(sin(a).mul(lean))); }; // collapse: the shell drops as fast as things fall and leans over while it goes
  const P = positionWorld, up = vec3(0, 1, 0), dist = length(P.sub(cameraPosition));
  let bid, N, WN, R, kind, isWall, isInner, isCore, idx, col, row, u, v, fv, cw, eave, code, B0, B1, aA, aF, aB, geoN, depth, beside;
  if (kit) {
    const A = attribute('iA', 'vec4'), I = attribute('iB', 'vec4'), Q = attribute('iC', 'vec4'), pg = attribute('position', 'vec3'), kM = attribute('kM', 'vec4'), w = length(I.xy), r2 = I.xy.div(w), n2 = vec2(r2.y.negate(), r2.x);
    const ctr = A.xz.add(I.xy.mul(.5)), s = smoothstep(KC.z, KC.z.mul(.82), length(ctr.sub(KC.xy))), d = pg.z.mul(s), X = pg.x.mul(w).add(select(kM.y.greaterThan(.5), d.mul(Q.y), select(kM.y.lessThan(-.5), d.mul(Q.x).negate(), float(0)))), rnd = fract(sin(I.w.mul(.7131).add(kM.z.mul(37.7))).mul(4375.85));
    const odds = select(kM.z.lessThan(.5), float(1), select(kM.z.lessThan(1.5), float(.07), select(kM.z.lessThan(2.5), float(.16), select(kM.z.lessThan(3.5), float(.42), float(.22))))), show = cell(I.w).g.lessThan(.3).and(rnd.lessThan(odds)), q0 = vec3(A.x.add(r2.x.mul(X)).add(n2.x.mul(d)), A.y.add(pg.y.mul(I.z)), A.z.add(r2.y.mul(X)).add(n2.y.mul(d)));
    m.positionNode = still(fall(select(show, q0, A.xyz), A.w)); const na = attribute('normal', 'vec4').xyz; geoN = varying(vec3(r2.x.mul(na.x).add(n2.x.mul(na.z)), na.y, r2.y.mul(na.x).add(n2.y.mul(na.z))));
    const k1 = varying(vec4(A.w, I.w, Q.z, Q.w)).setInterpolation('flat'), k2 = varying(vec4(attribute('kU', 'vec2'), d, w)), k3 = varying(vec4(kM.x, attribute('iD', 'vec4').x, r2)).setInterpolation('flat'); /* cell numbers run to six digits: blended across a triangle they round to the wrong cell */ code = floor(k3.x.add(.5)); depth = k2.z; bid = floor(k1.x.add(.5)); idx = floor(k1.y.add(.5)); row = floor(k1.z.add(.5)); cw = k2.w; R = vec3(k3.z, 0, k3.w); WN = vec3(k3.w.negate(), 0, k3.z); N = normalize(geoN); eave = k1.w; B0 = bld(bid, 0).toVar(); B1 = bld(bid, 1).toVar(); fv = k2.y; u = float(1).sub(k2.x); col = float(0); v = P.y.sub(B1.w); kind = float(0); isWall = null; beside = floor(k3.y.add(.5));
  } else {
    aA = attribute('aA', 'vec4').toVarying('vA'); aF = varying(attribute('aA', 'vec4').zw, 'vF').setInterpolation('flat'); aB = attribute('aB', 'vec4').toVarying('vB').setInterpolation('flat'); m.positionNode = still(fall(positionLocal, attribute('aB', 'vec4').x)); bid = aB.x; B0 = bld(bid, 0).toVar(); B1 = bld(bid, 1).toVar(); kind = floor(aB.y.add(.5)).toVar(); isWall = kind.lessThan(.5); isInner = kind.equal(7); isCore = kind.equal(14); N = WN = normalWorldGeometry; R = normalize(vec3(N.z, 0, N.x.negate()).add(vec3(1e-5, 0, 0))); u = aA.x; v = aA.y; cw = aB.z; eave = aB.w; depth = float(0); beside = floor(aF.y.add(.5));
    const gh = B1.x, fh = B1.y, lv = B1.z, r0 = floor(v.sub(gh).div(fh)).add(1); row = select(v.lessThan(gh), float(0), min(r0, lv.sub(1))).toVar(); fv = select(v.lessThan(gh), v.div(gh).max(0), v.sub(gh).div(fh).sub(row.sub(1))).toVar(); col = clamp(floor(u), 0, floor(aF.y.add(.5)).sub(1)).toVar(); idx = floor(aF.x.add(.5)).add(row.mul(floor(aF.y.add(.5)))).add(col);
  }
  const chh = select(row.lessThan(.5), B1.x, B1.y), parapet = kit ? null : fv.greaterThan(1).toVar(), top = B1.x.add(B1.y.mul(B1.z.sub(1))).add(.7);
  // damage field: bilinear over the neighbouring cells, roughened with noise so holes tear along the brick
  const hole = kit ? float(0) : Fn(() => {
    const f = float(0).toVar(), nb = floor(aF.y.add(.5)), lv = B1.z, base = floor(aF.x.add(.5)); If(B0.w.greaterThan(.5).and(isWall.or(isInner).or(isCore)), () => {
      const wp = vec2(u.mul(aB.z), v), nw = noise(wp.mul(.11)).level(0), pu = u.sub(.5).add(nw.r.sub(.5).mul(1.6).add(nw.b.sub(.5).mul(.45)).div(aB.z)), pr = row.add(min(fv, .999)).sub(.5).add(nw.g.sub(.5).mul(1.2).div(chh)), iu = floor(pu), ir = floor(pr), au = pu.sub(iu), ar = pr.sub(ir);
      const g = (i, j) => { const c = clamp(iu.add(i), 0, nb.sub(1)), r = clamp(ir.add(j), 0, lv.sub(1)); return cell(base.add(r.mul(nb)).add(c)).g; };
      const s = a => a.mul(a).mul(float(3).sub(a.mul(2))), b = mix(mix(g(0, 0), g(1, 0), s(au)), mix(g(0, 1), g(1, 1), s(au)), s(ar));
      const n = noise(floor(wp.mul(vec2(4, 13)).add(vec2(floor(wp.y.mul(13)).mod(2).mul(.5), 0))).div(vec2(4, 13)).mul(.37).add(select(isCore, aB.w.mul(.7), float(0)))).level(0).a.sub(.5).mul(.22); f.assign(b.add(n.mul(smoothstep(.02, .3, b))));
    }); return f;
  })().toVar();
  const gu = vec2(dFdx(u).negate(), kit ? dFdx(fv) : dFdx(v).div(chh)), gv = vec2(dFdy(u).negate(), kit ? dFdy(fv) : dFdy(v).div(chh)), wp = kit ? vec2(dot(P.xz, R.xz), v) : vec2(u.mul(cw), v), gW = [dFdx(wp), dFdy(wp)], mipF = log2(max(length(gu), length(gv)).mul(q.fac)).max(0);
  if (!kit) { // where solid pieces stand, the flat wall opens up behind them
    const open = Fn(() => {
      const o = float(0).toVar(); if (inner) return o; If(isWall.and(fv.lessThan(1)).and(v.greaterThan(0)), () => { const x = float(1).sub(u.sub(col)), ctr = P.xz.add(R.xz.mul(float(.5).sub(x).mul(cw))); If(length(ctr.sub(KC.xy)).lessThan(KC.z.sub(.05)), () => { const c = cell(idx); If(c.g.lessThan(.3), () => { const M = int(c.r.mul(255).add(.5)), a = textureLoad(U.open, ivec2(M, 0)), b = textureLoad(U.open, ivec2(M, 1)); If(b.w.greaterThan(.5), () => { const X = abs(x.sub(.5)).mul(3.3), Y = fv.mul(b.z), bx = max(max(X.sub(a.y), a.x.sub(X)), max(Y.sub(a.w), a.z.sub(Y))), cy = a.w.sub(b.y), ar = length(vec2(X.sub(b.x), Y.sub(cy))).sub(b.y); o.assign(step(select(b.x.greaterThan(-.5).and(Y.greaterThan(cy)), ar, bx), -.004)); }); }); }); });
      return o;
    })();
    const gone = Fn(() => { // broken panes are open; from inside every window is
      const o = float(0).toVar(); If(B0.w.greaterThan(.5).and(isWall.or(isInner).or(isCore)).and(fv.lessThan(1)).and(v.greaterThan(0)), () => { const c = cell(idx); If(isWall.not().or(c.g.greaterThan(.25)), () => { o.assign(step(texture(T.fa, vec2(float(1).sub(u.sub(col)), clamp(fv, 0, 1))).depth(int(floor(c.r.mul(255).add(.5)).min(29))).grad(gu, gv).a, .15)); }); }); return o;
    })(), body = hole.lessThan(.5).and(gone.lessThan(.5)); m.maskNode = inner ? body.and(isCore.not().or(hole.greaterThan(.2))) : body.and(open.lessThan(.5)); m.maskShadowNode = body;
  }
  const horiz = normalize(vec3(N.x, 0, N.z).add(vec3(1e-4, 0, 0))), flat = N.y.greaterThan(.97), ruv = select(flat, P.xz, vec2(dot(P.xz, vec2(horiz.z.negate(), horiz.x)), select(abs(N.y).lessThan(.3), P.y, dot(P.xz, horiz.xz).div(N.y.max(.2)).negate()))), gR = [dFdx(ruv), dFdy(ruv)];
  // the sun's path across the sculpted front: ledges, reveals, the balcony above and the eaves all throw a shadow
  const sunlight = (uvc, M, d0) => Fn(() => {
    const s = float(1).toVar(), Ln = dot(U.sun, WN); If(Ln.greaterThan(.015).and(dist.lessThan(lite ? 130 : 260)), () => {
      const base = float(d0).toVar(), n = max(Ln, .12), dir = vec2(dot(U.sun, R).div(cw), U.sun.y.div(chh)).div(n).toVar(), D = float(.27).sub(base).max(.02).toVar(), S = lite ? 6 : q.name === 'Medium' ? 9 : 13, oc = float(0).toVar(), lod = mipF.add(.3).toVar();
Loop({ start: int(0), end: int(S), type: 'int', condition: '<' }, ({ i }) => { const t = D.mul(float(i).add(.35).div(S)).toVar(), p = uvc.add(dir.mul(t)), h = texture(T.fn, clamp(p, .003, .997)).depth(int(M)).level(lod).a.sub(.5).mul(.8); oc.assign(max(oc, h.sub(base).sub(t).sub(.012).div(t.mul(.10).add(.018)))); });
      const Y = uvc.y.mul(chh), tb = chh.sub(.15).sub(Y).div(U.sun.y.max(.05)), xb = uvc.x.add(dir.x.mul(n).mul(tb)), above = cell(idx.add(beside)).r.mul(255); If(above.greaterThan(5.5).and(above.lessThan(6.5)).and(row.lessThan(B1.z.sub(1.5))), () => { oc.assign(max(oc, smoothstep(1.0, .9, d0.add(tb.mul(Ln))).mul(smoothstep(.02, .06, xb)).mul(smoothstep(.98, .94, xb)))); });
      const te = top.sub(.35).sub(v).div(U.sun.y.max(.05)), over = d0.add(te.mul(Ln)); oc.assign(max(oc, smoothstep(eave.mul(1.04), eave.mul(.90), over).mul(step(.1, eave)).mul(smoothstep(.0, .12, top.sub(v)))));
      s.assign(float(1).sub(clamp(oc, 0, 1)));
    }); return s;
  })();
  const wallSurf = (o) => { const { alb, rgh, met, pane, nT, ao, em, sun } = o;
      const c = cell(idx), M = (kit ? select(row.greaterThan(98), float(DROP), floor(c.r.mul(255).add(.5))) : floor(c.r.mul(255).add(.5))).toVar(), uvc = vec2(float(1).sub(u.sub(col)), clamp(fv, 0, 1)).toVar(), dam = c.g, wide = kit ? row.greaterThan(98) : parapet;
      const a = texture(T.fa, uvc).depth(int(M.min(29))).grad(gu, gv).toVar(), n = texture(T.fn, uvc).depth(int(M.min(29))).grad(gu, gv).toVar();
      a.assign(select(wide, vec4(.80, .79, .76, .72), a)); n.assign(select(wide, vec4(.5, .5, 1, .5), n));
      const tint = B0.rgb, trim = mix(tint, vec3(.60, .55, .46), .55), k = a.a, tc = mix(mix(vec3(1), trim, smoothstep(.42, .70, k)), tint, smoothstep(.74, .97, k)), glass = float(1).sub(smoothstep(.02, .30, k)).toVar(); if (kit) glass.assign(glass.mul(step(.9, dot(N, WN))));
      const pn = lite ? vec4(.5, .5, .8, 1) : mnS(wp.mul(.4), 5, gW.map(g => g.mul(.4))), grain = lite ? float(1) : mcS(wp.mul(.47), 5, gW.map(g => g.mul(.47))).g.mul(.55).add(.62), gr = noise(wp.mul(vec2(.031, .009)).add(bid.mul(.37))), gr2 = noise(P.xz.mul(.02).add(P.y.mul(.031))), run = noise(wp.mul(vec2(.23, .012)).add(bid.mul(.11))), soot = smoothstep(.42, .82, gr.b.mul(.6).add(gr2.r.mul(.4))), low = smoothstep(2.6, 0, v).mul(.42), streak = smoothstep(.52, .8, run.g).mul(.26).mul(smoothstep(1, .35, uvc.y).mul(.6).add(.4));
      alb.assign(a.rgb.mul(tc).mul(float(1).sub(soot.mul(.40).add(low).add(streak).min(.8).mul(float(1).sub(glass)))).mul(gr2.g.mul(.24).add(.86)).mul(mix(grain, float(1), glass)));
      const seed = h21(vec2(idx.mul(.0137), bid.mul(.071))), lit = step(.60, seed).mul(U.night), warm = mix(vec3(1, .62, .28), vec3(.95, .84, .66), h11(seed.mul(7.1))), shop = row.lessThan(.5).and(M.greaterThan(19.5)).and(M.lessThan(22.5).or(M.greaterThan(27.5)));
      ao.assign(n.b.mul(smoothstep(-1, 6, v).mul(.3).add(.7)));
      // rooms behind the panes: the view ray runs on to the side walls, ceiling or back wall
      const V = normalize(P.sub(cameraPosition)), vz = dot(V, WN).negate().max(.12), sh = vec2(dot(V, R), V.y).div(vz), room = vec3(0).toVar(), cloth = float(0).toVar();
      If(glass.greaterThan(.02).and(dist.lessThan(lite ? 70 : 150)), () => {
        const px = uvc.x.mul(cw), py = uvc.y.mul(chh), deep = select(shop, float(2.6), float(4.2)), tx = select(sh.x.greaterThan(0), cw.sub(px), px).div(abs(sh.x).max(.001)), ty = select(sh.y.greaterThan(0), chh.sub(.12).sub(py).max(0), py).div(abs(sh.y).max(.001)), tz = min(deep, min(tx, ty)).toVar(), hx = px.add(sh.x.mul(tz)), hy = py.add(sh.y.mul(tz)), paper = mix(vec3(.46, .38, .26), vec3(.30, .36, .34), h11(seed.mul(3.7))), isC = ty.lessThan(min(tx, deep)).and(sh.y.greaterThan(0)), isF = ty.lessThan(min(tx, deep)).and(sh.y.lessThan(0)), back = deep.lessThan(min(tx, ty));
        const pic = step(abs(hx.sub(cw.mul(.5))), .42).mul(step(abs(hy.sub(1.75)), .32)).mul(select(back, float(1), float(0))), shelf = step(.10, fract(hy.mul(2.4))).mul(noise(vec2(hx.mul(.9), floor(hy.mul(2.4)).mul(.17).add(seed))).a);
        room.assign(select(isC, vec3(.62), select(isF, vec3(.16, .10, .06), select(shop, mix(vec3(.10, .07, .05), vec3(.55, .36, .20), shelf), paper))).mul(exp(tz.mul(-.42)))); room.assign(mix(room, vec3(.10, .07, .05).add(noise(vec2(hx, hy).mul(.4)).rgb.mul(.3)), pic.mul(.8).mul(select(shop, float(0), float(1)))));
        const own_ = a.rgb.dot(vec3(.333)); cloth.assign(smoothstep(.10, .17, own_).mul(select(shop, float(.85), select(seed.lessThan(.38), float(0), float(1))))); const blind = step(.72, h11(seed.mul(19.3))).mul(step(mix(float(.35), float(.8), h11(seed.mul(5.3))), uvc.y)).mul(select(shop.or(row.lessThan(.5)), float(0), float(1))); cloth.assign(max(cloth, blind)); room.assign(mix(room.mul(.62), mix(a.rgb.mul(.8), vec3(.50, .47, .40).mul(fract(uvc.y.mul(46)).mul(.45).add(.6)), blind), cloth));
      }).Else(() => { room.assign(a.rgb.mul(.45)); });
      em.assign(room.mul(glass).mul(select(shop, vec3(1, .86, .62).mul(U.night.mul(1.9).add(.32)), select(M.equal(25), vec3(1, .95, .86).mul(U.night.mul(.3).add(.95)), warm.mul(lit.mul(seed.mul(1.6).add(.5)).mul(row.greaterThan(.5).select(1, .25)))))));
      alb.assign(mix(alb, room.mul(.75), glass)); rgh.assign(mix(clamp(pn.b.mul(.3).add(.66), 0, 1), .035, glass)); met.assign(0); pane.assign(glass);
      nT.assign(vec3(n.r.mul(2).sub(1).mul(1.25).add(pn.r.sub(.5).mul(.55).mul(float(1).sub(glass))), n.g.mul(2).sub(1).mul(1.25).add(pn.g.sub(.5).mul(.55).mul(float(1).sub(glass))), 1)); const half = floor(uvc.x.mul(2)); nT.xy.assign(mix(nT.xy, vec2(h11(idx.add(half.mul(.37))).sub(.5).mul(.016), h11(idx.mul(1.3).add(half)).sub(.5).mul(.012)), glass)); // each sash hangs a hair out of true
      If(M.equal(14).and(wide.not()), () => { // bare fire walls: plaster coming away from brick, no repeat
        const hb = h11(bid.mul(.317)), mend = h21(floor(wp.div(vec2(3.7, 2.9))).add(bid)), flue = smoothstep(.5, .1, abs(fract(wp.x.div(4.3).add(hb)).sub(.5).mul(4.3))).mul(noise(wp.mul(vec2(.13, .02))).b), e = max(smoothstep(.66, .69, noise(wp.mul(.041).add(bid.mul(.13))).b.mul(.55).add(noise(wp.mul(.23)).g.mul(.30)).add(noise(wp.mul(.71)).b.mul(.15)).add(smoothstep(3, 0, v).mul(.10))), step(.62, hb)), bc = mcS(wp.mul(.55), 6, gW.map(g => g.mul(.55))), bn = mnS(wp.mul(.55), 6, gW.map(g => g.mul(.55))), pc = mcS(wp.mul(.31), 5, gW.map(g => g.mul(.31))), rn = noise(vec2(wp.x.mul(.21), wp.y.mul(.011))).r.mul(.45).add(.72); alb.assign(mix(mix(tint, vec3(.40, .37, .32), .72).mul(pc.rgb).mul(1.1).mul(select(mend.greaterThan(.88), vec3(.82, .84, .86), vec3(1))), bc.rgb.mul(.78), e).mul(rn).mul(float(1).sub(low)).mul(float(1).sub(flue.mul(.34))).mul(noise(wp.mul(vec2(.9, .05))).g.mul(.22).add(.86))); nT.assign(mix(vec3(pn.r.mul(2).sub(1), pn.g.mul(2).sub(1), 1), vec3(bn.r.mul(2).sub(1), bn.g.mul(2).sub(1), 1), e)); rgh.assign(.93); em.assign(vec3(0)); pane.assign(0); });
      if (!kit) If(B0.w.greaterThan(.5), () => { // plaster shed around the holes, cracks in shaken bays, broken panes
        const e = smoothstep(.16, .24, hole).max(smoothstep(.435, .455, dam.mul(noise(wp.mul(.23)).level(0).b.mul(.65).add(noise(wp.mul(.71)).level(0).b.mul(.35)))).mul(.95)), bc = mcS(wp.mul(.55), 6, gW.map(g => g.mul(.55))), bn = mnS(wp.mul(.55), 6, gW.map(g => g.mul(.55)));
        alb.assign(mix(alb, bc.rgb.mul(.85), e)); nT.assign(mix(nT, vec3(bn.r.mul(2).sub(1), bn.g.mul(2).sub(1), 1), e)); rgh.assign(mix(rgh, .93, e)); em.mulAssign(float(1).sub(e)); const br = step(.25, dam).mul(glass); pane.mulAssign(float(1).sub(max(br, e))); rgh.assign(mix(rgh, .9, br)); alb.mulAssign(float(1).sub(smoothstep(.44, .5, hole).mul(.25)));
      });
      if (kit) { nT.xy.mulAssign(step(.9, dot(N, WN))); ao.assign(mix(ao, float(1), step(.03, depth).mul(.7))); ao.mulAssign(smoothstep(-1.3, 0, depth).mul(.75).add(.25)); If(code.greaterThan(1.5), () => { // ironwork, awnings, flower boxes, zinc, plastic casings, sign boards
        const s1 = h11(idx.mul(.317)), cl = select(s1.lessThan(.25), vec3(.42, .03, .025), select(s1.lessThan(.5), vec3(.02, .15, .09), select(s1.lessThan(.75), vec3(.03, .07, .20), vec3(.50, .22, .03)))), str = step(.5, fract(uvc.x.mul(9))), bl = h11(floor(P.x.mul(5)).add(floor(P.z.mul(5)).mul(1.7)));
        alb.assign(select(code.equal(2), vec3(.022, .024, .025), select(code.equal(3), mix(cl, vec3(.70, .66, .56), str.mul(step(.4, h11(s1.mul(9.1))))).mul(gr.b.mul(.3).add(.75)), select(code.equal(5), mix(vec3(.03, .08, .015), vec3(.09, .17, .03), gr2.a), select(code.equal(6), vec3(.32, .33, .34).mul(gr.b.mul(.5).add(.6)), select(code.equal(7), vec3(.62, .62, .58).mul(gr.b.mul(.5).add(.6)), select(code.equal(8), select(bl.lessThan(.5), vec3(.60, .03, .05), select(bl.lessThan(.8), vec3(.65, .10, .28), vec3(.75, .70, .62))), cl.mul(.8))))))));
        rgh.assign(select(code.equal(2), float(.42), select(code.equal(6), float(.45), select(code.equal(7), float(.4), float(.85))))); met.assign(select(code.equal(6), float(.6), float(0))); pane.assign(0); em.assign(select(code.equal(3), alb.mul(.10).mul(U.sunCol), vec3(0)).mul(float(1).sub(U.night))); nT.assign(vec3(0, 0, 1)); ao.assign(select(code.equal(3).and(N.y.lessThan(-.1)), float(.55), float(1)));
      }); }
      sun.assign(sunlight(uvc, select(wide, float(14), M), kit ? depth.add(.012) : select(wide, float(.02), n.a.sub(.5).mul(.8).add(.012)))); ao.mulAssign(canyon(P.add(WN.mul(5)), v));
  };
  const surf = Fn(() => {
    const alb = vec3(.5).toVar(), rgh = float(.85).toVar(), met = float(0).toVar(), pane = float(0).toVar(), nT = vec3(0, 0, 1).toVar(), ao = float(1).toVar(), em = vec3(0).toVar(), sun = float(1).toVar(), tB = vec3(R).toVar(), tU = up.toVar(), o = { alb, rgh, met, pane, nT, ao, em, sun };
    if (kit) wallSurf(o); else If(isWall, () => wallSurf(o)).Else(() => {
      const lay = select(kind.equal(2), float(7), select(kind.equal(3), float(8), select(kind.equal(6).or(isCore), float(6), select(kind.equal(4).or(kind.equal(8)).or(kind.equal(9)), float(9), float(5))))), s = select(kind.lessThan(3.5), float(.42), select(kind.equal(6).or(isCore), float(.55), float(.33)));
      const wallish = isInner.or(isCore), uvR = select(wallish, wp, ruv).mul(s), g = [select(wallish, gW[0], gR[0]).mul(s), select(wallish, gW[1], gR[1]).mul(s)], c = mcS(uvR, lay, g), n = mnS(uvR, lay, g), big = noise(P.xz.mul(.027).add(P.y.mul(.013)));
      alb.assign(c.rgb.mul(big.r.mul(.5).add(.75))); rgh.assign(clamp(n.b, .3, 1)); nT.assign(vec3(n.r.mul(2).sub(1), n.g.mul(2).sub(1), 1));
      alb.assign(select(kind.equal(3), alb.mul(vec3(.80, .84, .92)), alb)); alb.assign(select(kind.equal(4), alb.mul(mix(vec3(.62, .62, .63), vec3(.34, .33, .33), step(.5, h11(bid)))), alb)); alb.assign(select(kind.equal(5), mix(B0.rgb, vec3(.62, .57, .48), .5).mul(big.g.mul(.34).add(.70)).mul(noise(ruv.mul(vec2(.23, .05))).g.mul(.4).add(.72)), alb));
      const room = h21(vec2(floor(row), bid.add(floor(u.div(2))))), pap = mix(vec3(.62, .55, .42), vec3(.40, .50, .46), room); if (inner) { // rooms: papered walls with skirting, doors and pictures, boarded floors with rugs, furniture
        const yl = P.y.sub(B1.w).sub(B1.x), fr = select(yl.lessThan(0), P.y.sub(B1.w), yl.sub(floor(yl.div(B1.y)).mul(B1.y))), hx = dot(P.xz, vec2(horiz.z.negate(), horiz.x)), part = kind.equal(8).and(abs(N.y).lessThan(.5)).and(aB.w.lessThan(1.5)), stripe = mix(float(1), step(.5, fract(hx.mul(5))).mul(.16).add(.86), step(.5, h11(room.mul(5.1)))), dx = abs(hx.sub(floor(hx.div(5.3)).mul(5.3)).sub(1.3)), pi_ = floor(hx.div(2.9)), pxl = abs(hx.sub(pi_.mul(2.9)).sub(1.9)), pic = step(pxl, .34).mul(step(abs(fr.sub(1.65)), .26)).mul(step(.45, h11(pi_.add(floor(yl.div(B1.y)).mul(3.7)).mul(.31)))), door = step(dx, .45).mul(step(fr, 2.08)), frame = step(dx, .54).mul(step(fr, 2.17)).sub(door);
        const W1 = mix(pap.mul(stripe), vec3(.62, .60, .55), step(B1.y.sub(.55), fr)).mul(c.rgb).mul(noise(vec2(hx.mul(.11), fr.mul(.13))).g.mul(.3).add(.95)), W2 = mix(mix(W1, vec3(.13, .07, .035), step(fr, .12)), mix(vec3(.05, .035, .02), noise(vec2(hx, fr).mul(.23)).rgb.mul(vec3(.7, .6, .5)), step(pxl, .30).mul(step(abs(fr.sub(1.65)), .22))), pic), W3 = mix(mix(W2, vec3(.55, .53, .48), frame), vec3(.30, .19, .10).mul(step(.06, abs(dx.sub(.2))).mul(.25).add(.8)), door);
        alb.assign(select(isInner, W2, select(part, W3, alb)));
        const bx = P.x.div(.13), bi = floor(bx), pl = floor(P.z.div(1.4).add(h11(bi.mul(.71)))), board = mix(vec3(.15, .075, .03), vec3(.31, .18, .085), h21(vec2(bi, pl))).mul(smoothstep(0, .05, fract(bx)).mul(.5).add(.5)), rq2 = P.xz.div(4.6), rgi = floor(rq2), rg = abs(fract(rq2).sub(.5)).mul(4.6).sub(vec2(1.35, .95)), rug = smoothstep(.0, -.02, max(rg.x, rg.y)).mul(step(.45, h21(rgi))), rugC = mix(vec3(.30, .035, .03), vec3(.045, .07, .16), step(.5, h21(rgi.add(3)))).mul(step(.5, fract(max(rg.x, rg.y).mul(5))).mul(.7).add(.6)), dust = smoothstep(.45, .7, noise(P.xz.mul(.21)).g).mul(.6);
        alb.assign(select(kind.equal(8).and(N.y.greaterThan(.5)), mix(mix(board, rugC, rug), vec3(.36, .33, .28), dust), select(kind.equal(8).and(N.y.lessThan(-.5)), vec3(.50, .49, .45).mul(big.g.mul(.4).add(.7)), select(kind.equal(8).and(aB.w.greaterThan(1.5)), vec3(.27, .25, .22).mul(noise(ruv.mul(vec2(1.3, .6))).a.mul(.9).add(.5)), alb))));
        alb.assign(select(isCore, c.rgb.mul(float(.92).sub(aB.w.mul(.45))), alb)); const fs = aB.w; alb.assign(select(kind.equal(15), select(fs.greaterThan(.5), mix(vec3(h11(fs.mul(3.1)).mul(.26).add(.07)), mix(vec3(.24, .13, .07), vec3(.09, .14, .15), h11(fs.mul(5.3))), .62), mix(vec3(.11, .05, .02), vec3(.36, .25, .15), h11(fs.mul(9.1)))).mul(noise(ruv.mul(vec2(.9, .2))).a.mul(.5).add(.75)), alb)); rgh.assign(select(kind.equal(8).and(N.y.greaterThan(.5)), float(.6), .92));
      }
      alb.assign(select(kind.equal(10), vec3(.17, .36, .29).mul(big.g.mul(.7).add(.6)), alb)); const gold = kind.equal(11); alb.assign(select(gold, vec3(.95, .66, .26), alb)); met.assign(select(gold, float(1), select(kind.equal(12), float(.5), float(0)))); rgh.assign(select(gold, float(.28), select(kind.equal(12), float(.42), rgh))); alb.assign(select(kind.equal(12), vec3(.26, .27, .28).mul(big.g.mul(.5).add(.6)), alb)); const pn = kind.equal(13); alb.assign(select(pn, vec3(.03, .035, .04), alb)); rgh.assign(select(pn, float(.05), rgh)); pane.assign(select(pn, float(1), float(0))); nT.assign(select(pn, vec3(0, 0, 1), nT));
      ao.assign(select(isCore, float(.85).sub(aB.w.mul(.4)), select(isInner.or(kind.equal(8)).or(kind.equal(15)), float(.40), select(kind.equal(5), N.y.mul(.32).add(.72).clamp(.35, 1), float(1))))); tB.assign(select(wallish, R, vec3(horiz.z.negate(), 0, horiz.x))); tU.assign(select(wallish, up, select(flat, vec3(0, 0, 1), normalize(cross(N, vec3(horiz.z.negate(), 0, horiz.x)))))); tB.assign(select(flat, vec3(1, 0, 0), tB));
    });
    const f = smoothstep(420, 60, dist).mul(.8).add(.2), wn = normalize(N.add(tB.mul(nT.x.mul(f))).add(tU.mul(nT.y.mul(f))));
    return mat4x(alb, rgh, wn, met, em, ao, vec2(pane, sun));
  });
  const pack = surfVars(surf); m.colorNode = pack.alb; m.roughnessNode = pack.rgh; m.metalnessNode = pack.met; m.normalNode = transformNormalToView(pack.wn); m.aoNode = pack.ao; m.emissiveNode = pack.em.add(spill(pack.alb, P, pack.wn));
  if (!inner) { m.receivedShadowPositionNode = kit ? P.add(WN.mul(1.0)) : P.add(N.mul(select(isWall, float(1.0), float(.05)))); m.receivedShadowNode = Fn(([s]) => s.mul(pack.sun)); }
  m.setupSpecular = b => { THREE.MeshStandardNodeMaterial.prototype.setupSpecular.call(m, b); for (const c of [specularColor, specularColorBlended]) c.assign(mix(c, vec3(.11, .12, .13), pack.pane)); }; // coated double glazing mirrors the sky
  if (inner) m.side = THREE.DoubleSide; return m;
}
// Several outputs from one function travel in a 4x4 matrix.
import { mat4, specularColor, specularColorBlended } from 'three/tsl';
const mat4x = (alb, rgh, wn, met, em, ao, x) => mat4(vec4(alb, rgh), vec4(wn, met), vec4(em, ao), vec4(x, 0, 0));
const surfVars = fn => { const M = fn().toVar(), a = M.element(0), b = M.element(1), c = M.element(2), d = M.element(3); return { alb: a.xyz, rgh: a.w, wn: b.xyz, met: b.w, em: c.xyz, ao: c.w, pane: d.x, sun: d.y }; };

// ---------------------------------------------------------------- vehicles
//                     paint glass black  chrome head  tail  tire  rim   inter inner amber plate led  accent skin shirt pants shoe hair
const VC = [[1, 1, 1], [.02, .025, .03], [.022, .022, .024], [.78, .79, .80], [.85, .88, .92], [.42, .008, .01], [.018, .018, .019], [.40, .41, .43], [.05, .046, .043], [.045, .046, .05], [.75, .26, .02], [.70, .70, .66], [.95, .95, .95], [.80, .52, .04], [.60, .38, .28], [1, 1, 1], [.09, .10, .15], [.035, .03, .026], [.06, .038, .022]];
const VR = [.34, .04, .55, .10, .12, .16, .88, .26, .8, .75, .3, .45, .3, .35, .55, .85, .85, .6, .7], VM = [.0, 0, 0, 1, .1, 0, 0, .85, 0, 0, 0, 0, 0, .3, 0, 0, 0, 0, 0];
function table(a, i) { let e = Array.isArray(a[0]) ? vec3(...a[a.length - 1]) : float(a[a.length - 1]); for (let k = a.length - 2; k >= 0; k--) e = select(i.lessThan(k + .5), Array.isArray(a[k]) ? vec3(...a[k]) : float(a[k]), e); return e; }
// opts: deform (own geometry with damage attribute), glass (transparent pass), inst (instanced)
const AM = () => attribute('aM', 'vec4').xyz.mul(255);
const PLATES = ['TREX 026', 'KTR-407', 'AA BK-152', 'LMB-218', 'AB DM-638', 'MPV-563', 'NDK-091', 'AA CR-374', 'PRS-746', 'RGT-352', 'AC FL-471', 'SHM-680', 'LXC-134', 'AB HT-290', 'NZT-925', 'JKV-817'];
let plateT; function plateTex() { // number plates, two by eight on one sheet
  if (plateT) return plateT; const c = document.createElement('canvas'), g = c.getContext('2d'); c.width = c.height = 1024; g.textAlign = 'center'; g.textBaseline = 'middle';
  PLATES.forEach((t, i) => { const x = (i % 2) * 512, y = (i >> 1) * 128; g.fillStyle = '#e8e9e6'; g.fillRect(x, y, 512, 128); g.strokeStyle = '#15171a'; g.lineWidth = 5; g.beginPath(); g.roundRect(x + 7, y + 8, 498, 112, 14); g.stroke(); g.fillStyle = '#1b3f94'; g.beginPath(); g.roundRect(x + 10, y + 11, 48, 106, [11, 0, 0, 11]); g.fill(); g.fillStyle = '#f2c81e'; for (let k = 0; k < 12; k++) { g.beginPath(); g.arc(x + 34 + Math.cos(k * Math.PI / 6) * 14, y + 41 + Math.sin(k * Math.PI / 6) * 16, 2.6, 0, 7); g.fill(); } g.fillStyle = '#f4f4f2'; g.font = '700 34px "Saira Variable", Saira, Arial, sans-serif'; g.fillText('H', x + 34, y + 94); g.fillStyle = '#101214'; g.font = '700 98px "Saira Variable", Saira, Arial, sans-serif'; g.fillText(t, x + 281, y + 69, 424); });
  const t = plateT = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.flipY = false; t.anisotropy = 8; return t;
}
function carMat(opts) {
  const m = finish(new THREE.MeshPhysicalNodeMaterial()), ud = (k, t) => uniform(t).onObjectUpdate(({ object }) => object.userData[k]);
  const aM = AM().toVarying(), id = floor(aM.x.add(.5)), isPaint = id.lessThan(.5), D = opts.deform ? attribute('aD', 'vec2').toVarying() : vec2(0), PL = (opts.deform ? attribute('aP', 'vec3') : positionGeometry).toVarying(), dmg = D.x, occ = aM.z.div(255), lite = q.name === 'Low';
  const C4 = opts.batch ? attribute('cC', 'vec4').toVarying() : null, paint = C4 ? C4.xyz : opts.inst ? vec3(instanceColor) : ud('paint', new THREE.Color(1, 1, 1)), L = opts.inst ? vec4(U.night, U.night.mul(.35), 0, 0) : ud('lights', new THREE.Vector4()), lay = C4 ? C4.w.add(.5).floor() : null, layer = C4 ? lay.mod(8).sub(1) : ud('skin', -1), no = C4 ? lay.div(8).floor() : ud('no', 1);
  const an = abs(normalize((opts.deform ? attribute('aQ', 'vec4').xyz : attribute('normal', 'vec3')).toVarying())), top = an.y.greaterThan(max(an.x, an.z)), sideV = an.z.greaterThanEqual(an.x), pu = select(top, PL.xz, select(sideV, PL.xy, PL.zy)), dx = dFdx(PL).toVar(), dy = dFdy(PL).toVar(), px = max(length(dx), length(dy)).max(1e-5), sz = sign(PL.z);
  const NV = normalize(normalViewGeometry);
  const S = Fn(() => { // joints, lamps, trim and pressed lines, drawn from distance maps so every edge stays sharp
    const alb = vec3(paint).toVar(), rgh = float(.36).toVar(), met = float(.42).toVar(), cc = float(1).toVar(), em = vec3(0).toVar(), nr = vec3(NV).toVar();
    const face = saturate(dot(NV, positionViewDirection)); alb.assign(paint.mul(mix(float(.55), float(1.12), face)));
    If(isPaint.and(layer.greaterThan(-.5)), () => {
      const rear = step(PL.x, 0).mul(.5), to = p => select(top, vec2(p.x.add(2.8).div(5.6), abs(PL.z).div(1.05).mul(.1875).add(.375)), select(sideV, vec2(p.x.add(2.8).div(5.6), p.y.div(2.1).mul(.375)), vec2(abs(PL.z).div(1.05).mul(.5).add(rear), p.y.div(1.4).mul(.4375).add(.5625)))), dt = d => select(top, vec2(d.x.div(5.6), d.z.mul(sz).div(1.05).mul(.1875)), select(sideV, vec2(d.x.div(5.6), d.y.div(2.1).mul(.375)), vec2(d.z.mul(sz).div(1.05).mul(.5), d.y.div(1.4).mul(.4375))));
      const lo = select(top, vec2(.001, .3765), select(sideV, vec2(.001, .001), vec2(rear.add(.001), .5637))), hi = select(top, vec2(.999, .5612), select(sideV, vec2(.999, .3737), vec2(rear.add(.499), .999))), sv = clamp(to(PL), lo, hi), gx = dt(dx), gy = dt(dy), s = texture(T.skin, sv).depth(int(layer)).grad(gx, gy).toVar(), cover = d => smoothstep(px.mul(-.7), px.mul(.7), d);
      const gap = s.r.mul(.05), lampD = s.g.sub(.5).mul(.10), trim = cover(s.b.sub(.5).mul(.10)), ends = step(1.3, abs(PL.x)), lamp = cover(lampD).mul(ends), bar = cover(s.a.sub(.5).mul(.10)).mul(ends), line = smoothstep(px.mul(.8).add(.0032), .0018, gap).mul(clamp(float(.0065).div(px), 0, 1)), soft = smoothstep(.034, .002, gap).mul(clamp(float(.05).div(px), 0, 1));
      const sl = texture(T.slope, sv).depth(int(layer)).grad(gx, gy).rg.sub(.5).div(.7), g3 = select(top, vec3(sl.x, 0, sl.y.mul(sz)), select(sideV, vec3(sl.x, sl.y, 0), vec3(0, sl.y, sl.x.mul(sz)))), sx = dFdx(positionView), sy = dFdy(positionView), R1 = cross(sy, NV), R2 = cross(NV, sx), det = dot(sx, R1), sd = sign(det).toVar(), k = max(abs(det), 1e-12); nr.assign(normalize(NV.sub(R1.mul(dot(g3, dx)).add(R2.mul(dot(g3, dy))).mul(sd).div(k).mul(1.15))));
      alb.assign(mix(alb, vec3(.015, .0155, .016), trim)); rgh.assign(mix(rgh, .58, trim)); met.assign(mix(met, 0, trim)); cc.assign(mix(cc, .12, trim)); alb.mulAssign(float(1).sub(soft.mul(.5))); alb.assign(mix(alb, vec3(.004), line)); cc.assign(mix(cc, 0, line)); met.assign(mix(met, 0, line)); rgh.assign(mix(rgh, .9, line));
      If(lamp.max(bar).greaterThan(.003), () => { // lamp covers: the view ray bends at the lens and lands on the reflectors behind it
        const V = positionViewDirection, a = dot(V, R1).div(det), b = dot(V, R2).div(det), vt2 = saturate(float(1).sub(face.mul(face))).div(2.25), bend = d => PL.sub(dx.mul(a).add(dy.mul(b)).div(1.5).div(sqrt(float(1).sub(vt2))).mul(d)), p = bend(.055), front = step(0, PL.x), w = vec2(abs(p.z).sub(abs(p.x)), p.y), flute = sin(w.x.mul(820)).mul(sin(w.y.mul(640))).mul(clamp(float(.004).div(px), 0, 1)), cellP = w.div(vec2(.108, .092)), cp = fract(cellP).sub(.5).mul(vec2(.108, .092)), r = length(cp), glassR = smoothstep(.031, .029, r), ring = smoothstep(.037, .035, r).mul(float(1).sub(glassR)), depthIn = smoothstep(0, .02, lampD);
        const tubeF = smoothstep(.0052, .0008, abs(lampD.sub(.0105))), headA = mix(mix(vec3(.05, .052, .056).add(flute.mul(.03)), vec3(.62, .64, .67), ring), vec3(.14, .19, .27).mul(smoothstep(.034, 0, length(cp.sub(vec2(.008, -.008))))).add(.02), glassR), ribs = smoothstep(.2, .5, abs(fract(w.y.mul(36)).sub(.5))), tube2 = smoothstep(.004, .0015, abs(lampD.sub(.012)).sub(.002)).max(smoothstep(.004, .0015, abs(lampD.sub(.034)).sub(.002)));
        const tailA = mix(vec3(.10, .0018, .003), vec3(.36, .010, .012), ribs.mul(.5).add(flute.mul(.25)).add(tube2.mul(.5)).clamp(0, 1)); alb.assign(mix(alb, mix(tailA, headA, front).mul(depthIn.mul(.7).add(.3)), lamp)); const barD = s.a.sub(.5).mul(.10), core = smoothstep(.001, .010, barD); alb.assign(mix(alb, mix(tailA.mul(1.6), mix(vec3(.10), vec3(.52, .53, .55), core).mul(flute.mul(.12).add(.94)), front), bar.mul(float(1).sub(lamp)))); met.assign(mix(met, ring.mul(front).mul(.8).mul(lamp), lamp.max(bar))); rgh.assign(mix(rgh, .22, lamp.max(bar))); cc.assign(mix(cc, 1, lamp.max(bar))); nr.assign(mix(nr, NV, lamp));
        const blink = L.z, dayL = float(1.5).add(L.x.mul(2.2)), whiteE = vec3(1, .97, .92).mul(tubeF.mul(lamp).mul(dayL.mul(float(1).sub(blink))).add(bar.mul(core).mul(dayL).mul(.55)).add(glassR.mul(lamp).mul(smoothstep(.03, 0, r)).mul(L.x).mul(9))).add(vec3(1, .32, .015).mul(tubeF.mul(lamp).mul(blink).mul(5))), redE = vec3(1, .006, .004).mul(lamp.mul(tube2.mul(2.2).add(ribs.mul(.55)).add(.12)).mul(L.y.mul(1.8).add(.035)).add(bar.mul(L.y).mul(1.5))).add(vec3(1, .32, .015).mul(lamp).mul(step(PL.y, .84)).mul(blink).mul(3)); em.assign(mix(redE, whiteE, front).mul(opts.deform ? smoothstep(.55, .3, dmg) : float(1)));
      });
    }).ElseIf(isPaint.not(), () => { alb.assign(table(VC, id)); If(id.equal(11).and(an.x.greaterThan(.7)), () => { const big = layer.lessThan(.5), e = step(0, PL.x), sx = e.mul(2).sub(1), w = select(big, float(.524), float(.5)), h = select(big, float(.116), float(.11)), cy = select(big, mix(float(.56), float(.54), e), select(layer.greaterThan(3.5), float(.60), float(.48))), q = clamp(vec2(PL.z.mul(sx).div(w).negate(), cy.sub(PL.y).div(h)).add(.5), .01, .99), g2 = d => vec2(d.z.mul(sx).div(w).mul(-.5), d.y.div(h).mul(-.125)); alb.assign(texture(plateTex(), q.add(vec2(no.mod(2), no.mul(.5).floor())).mul(vec2(.5, .125))).grad(g2(dx), g2(dy)).rgb); }); rgh.assign(table(VR, id)); met.assign(table(VM, id)); cc.assign(0); });
    return mat4x(alb, rgh, nr, met, em, cc, vec2(0));
  }), K = surfVars(S);
  let alb = K.alb, rgh = K.rgh, met = K.met, cc = K.ao;
  const dirt = noise(pu.mul(.31)), low = smoothstep(.75, .25, PL.y); alb = mix(alb, vec3(.075, .064, .050), select(isPaint, low.mul(smoothstep(.45, .8, dirt.b)).mul(.35), float(0))); rgh = rgh.add(select(isPaint, low.mul(.1), float(0)));
  if (opts.deform) {
    const C = texture(T.chips, pu.mul(.62)), C2 = texture(T.chips, pu.mul(1.7).add(.31)), d = dmg.mul(1.25), chip = smoothstep(.02, .07, d.sub(C.r.mul(.62).add(C2.r.mul(.38)))).mul(isPaint.select(1, 0)), prim = smoothstep(.10, .16, d.sub(C.r.mul(.62).add(C2.r.mul(.38)))), scr = C.g.mul(smoothstep(.06, .4, d)).mul(isPaint.select(1, 0)).mul(.85);
    alb = mix(alb, vec3(.34, .35, .34), scr); const metal = mix(vec3(.46, .47, .48), vec3(.22, .10, .05), C.b.mul(.5)); alb = mix(alb, mix(vec3(.28, .28, .27), metal, prim), chip); rgh = mix(rgh, mix(.78, .42, prim), chip); met = mix(met, prim.mul(.75), chip); cc = cc.mul(float(1).sub(chip.max(scr.mul(.7)))); alb = alb.mul(float(1).sub(smoothstep(.5, 1.3, dmg).mul(.45)));
    alb = mix(alb, vec3(.012), D.y); cc = cc.mul(float(1).sub(D.y)); rgh = mix(rgh, .95, D.y); // burnt
  }
  alb = alb.mul(occ.mul(.55).add(.45)); // dirt and lost bounce light in the recesses
  const hd = id.equal(4), tl = id.equal(5), am = id.equal(10), led = id.equal(12); m.emissiveNode = K.em.add(vec3(1, .96, .88).mul(select(hd, L.x.mul(4).add(.12), select(led, L.x.mul(3).add(.25), float(0))))).add(vec3(1, .004, .002).mul(select(tl, L.y.mul(1.7).add(.05).mul(smoothstep(.12, .3, abs(fract(PL.y.mul(19)).sub(.5))).mul(.8).add(.2)), float(0)))).add(vec3(1, .42, .03).mul(select(am, L.z.mul(3).add(.03), float(0)))).mul(opts.deform ? smoothstep(.75, .5, dmg) : float(1)).add(spill(alb, positionWorld, normalWorldGeometry));
  if (C4) m.positionNode = Fn((_, b) => { const p = vec4(positionGeometry, 1), at = k => [0, 1, 2].map(i => attribute(k + i, 'vec4')), M = at('c'); if (b.needsPreviousData()) positionPrevious.assign(vec3(...at('p').map(q => dot(q, p)))); normalLocal.assign(vec3(...M.map(q => dot(q.xyz, normalGeometry)))); return vec3(...M.map(q => dot(q, p))); })();
  m.colorNode = opts.inst && !C4 ? own(alb) : alb; m.metalnessNode = met; m.clearcoatNode = cc; m.clearcoatRoughnessNode = float(.028); m.normalNode = K.wn; m.clearcoatNormalNode = K.wn;
  const fl = noise(pu.mul(9)).a.sub(.5); m.roughnessNode = rgh.add(select(isPaint, fl.mul(.08), float(0))).clamp(.03, 1); // flakes in the base coat
  m.aoNode = occ; return m;
}
function glassMat() { // cracked safety glass; aG per pane: x crack amount, y shattered, zw impact point in the pane plane
  const m = clear(new THREE.MeshPhysicalNodeMaterial({ transparent: true, depthWrite: false })), S = attribute('aG', 'vec4').toVarying(), PL = positionGeometry.toVarying(), an = abs(normalize(attribute('normal', 'vec3').toVarying()));
  const p = select(an.z.greaterThan(.62), PL.xy, PL.zy), d = p.sub(S.zw), r = length(d), C = texture(T.cracks, d.mul(.85).add(.5)).level(0), C2 = texture(T.cracks, d.mul(1.9).add(.5)).level(0), fine = texture(T.chips, p.mul(1.4)).level(0), on = smoothstep(0, .12, S.x), web = max(C.r, C2.r.mul(.7)).mul(on).mul(smoothstep(S.x.mul(1.7).add(.12), S.x.mul(.7), r)), haze = smoothstep(.25, 0, r).mul(S.x).mul(.6).add(web.mul(.95)).add(smoothstep(.6, 1, S.x).mul(fine.g).mul(.5)).clamp(0, 1);
  const edge = S.y.mul(smoothstep(0, .02, S.y)); m.maskNode = edge.lessThan(noise(p.mul(.9)).level(0).b.mul(.55).add(fine.r.mul(.35)).add(r.mul(.22)).add(.02));
  const fres = pow(float(1).sub(abs(dot(normalView, positionViewDirection))), 4); m.colorNode = mix(vec3(.018, .026, .028), vec3(.80, .87, .86), haze); m.opacityNode = mix(fres.mul(.32).add(.66), float(.93), haze); m.roughnessNode = mix(float(.03), float(.4), haze); m.metalnessNode = float(0);
  const wob = noise(p.mul(.8)).rg.sub(.5).mul(.06).add(C.gb.sub(.5).mul(web).mul(.9)); m.normalNode = normalize(normalView.mul(faceDirection).add(vec3(wob, 0))); m.emissiveNode = spill(vec3(.2).mul(haze), positionWorld, normalWorldGeometry); return m;
}

// ---------------------------------------------------------------- props, foliage, people, debris
function blobMat() { // the darkness a body leaves on the ground right beneath it, where no sky light gets in
  const m = clear(new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false })), p = positionGeometry.xz.toVarying(), h = attribute('iB', 'vec4').toVarying(), d = abs(p).mul(h.xy).sub(h.xy.sub(h.z.mul(1.25)).max(0)), r = length(max(d, 0)).div(h.z.mul(1.25)); m.positionNode = Fn(() => { const a = attribute('iA', 'vec4'), g = positionGeometry, x = g.x.mul(h.x), z = g.z.mul(h.y), c = cos(a.w), s = sin(a.w); return still(vec3(a.x.add(x.mul(c)).sub(z.mul(s)), a.y, a.z.add(x.mul(s)).add(z.mul(c)))); })();
  m.colorNode = vec3(0); m.opacityNode = smoothstep(1, .05, r).mul(h.w); return m;
}
function propMat() { // vertex attributes: colour, (roughness, metal, emissive kind)
  const m = std(), c = attribute('color', 'vec3').toVarying(), s = attribute('aS', 'vec3').toVarying(), g = noise(positionGeometry.toVarying().xy.mul(.9).add(positionGeometry.toVarying().z)); const e = s.z, ashlar = e.greaterThan(5.5);
  const alb = Fn(() => { // cut stone: courses with staggered joints over a worn face
    const a = c.mul(g.b.mul(.35).add(.82)).toVar(); If(ashlar, () => { const P = positionWorld, N = normalWorldGeometry, flat = abs(N.y).greaterThan(.7), tx = normalize(vec2(N.z, N.x.negate()).add(vec2(1e-4, 0))), w = select(flat, P.xz, vec2(dot(P.xz, tx), P.y)), px = length(vec2(fwidth(w.x), fwidth(w.y))).max(.0008), row = floor(w.y.div(.62)), u = w.x.div(1.25).add(row.mod(2).mul(.5)), f = vec2(fract(u).mul(1.25), fract(w.y.div(.62)).mul(.62)), d = min(min(f.x, float(1.25).sub(f.x)), min(f.y, float(.62).sub(f.y))), line = smoothstep(px.add(.013), px.mul(.4).add(.004), d).mul(clamp(float(.022).div(px), 0, 1)), run = noise(vec2(w.x.mul(.19), w.y.mul(.014))).g; a.mulAssign(h21(vec2(row, floor(u))).mul(.20).add(.90).mul(float(1).sub(line.mul(.55))).mul(mcS(w.mul(.37), 9, [dFdx(w).mul(.37), dFdy(w).mul(.37)]).g.mul(1.6).add(.42)).mul(run.mul(.36).add(.80))); }); return a;
  })().toVar();
  m.colorNode = alb; m.roughnessNode = s.x; m.metalnessNode = s.y; const lamp = e.greaterThan(.5).and(e.lessThan(1.5)); // 1 lamp, 2 red, 3 amber, 4 green, 5 lit poster
  const ax = normalWorldGeometry, cyc = fract(U.t.div(26).add(select(abs(ax.x).greaterThan(abs(ax.z)), float(0), float(.5)))), ns = positionWorld; const red = cyc.lessThan(.47), gre = cyc.greaterThan(.5).and(cyc.lessThan(.94)), amb = red.or(gre).not();
  m.emissiveNode = select(lamp, U.lampTint.mul(U.night.mul(9)), select(e.equal(2), vec3(1, .03, .02).mul(select(red, float(4), float(.03))), select(e.equal(3), vec3(1, .45, .02).mul(select(amb, float(4), float(.03))), select(e.equal(4), vec3(.05, 1, .35).mul(select(gre, float(3.5), float(.02))), select(e.equal(5), c.mul(U.night.mul(1.1).add(.05)), vec3(0)))))).add(spill(alb, ns, normalWorldGeometry)); m.aoNode = canyon(positionWorld, 1).mul(smoothstep(-.1, .5, positionGeometry.y.toVarying()).mul(.35).add(.65)); return m;
}
export const signalPhase = (t, k = 0) => { const c = (t / 26 + k) % 1; return c < .47 ? 0 : c < .5 ? 1 : c < .94 ? 2 : 1; };
function leafMat(shadowOnly) { // leaf clusters on cards, lit through
  const m = std({ side: THREE.DoubleSide }), uvn = attribute('uv', 'vec2'), pl = positionLocal, a = texture(T.leafa, uvn), c = texture(T.leafc, uvn), sway = sin(U.t.mul(1.7).add(pl.x.mul(.4)).add(pl.z.mul(.5))).mul(.05).add(sin(U.t.mul(4.1).add(pl.y.mul(2))).mul(.016)).mul(U.wind);
  m.positionNode = still(vec3(pl.x.add(sway.mul(attribute('aK', 'float'))), pl.y, pl.z.add(sway.mul(.7).mul(attribute('aK', 'float'))))); m.maskNode = a.r.greaterThan(.38); m.maskShadowNode = a.r.greaterThan(.38);
  const hue = noise(pl.xz.toVarying().mul(.013)), N = normalize(normalLocal.toVarying()), alb = c.rgb.mul(mix(vec3(.50, .54, .42), vec3(.76, .69, .50), hue.r)).mul(attribute('aO', 'float').toVarying().mul(.55).add(.45)), n2 = normalize(N.add(vec3(a.g.sub(.5), a.b.sub(.5), 0).mul(.9)));
  m.colorNode = alb; m.roughnessNode = float(.86); m.normalNode = transformNormalToView(n2); const V = normalize(cameraPosition.sub(positionWorld)), tr = pow(max(dot(V.negate(), U.sun), 0), 3).mul(.50).add(.15); m.emissiveNode = alb.mul(U.sunCol).mul(tr).mul(attribute('aO', 'float').toVarying().sub(.12).max(.06)).mul(.6).add(spill(alb, positionWorld, n2)); m.aoNode = attribute('aO', 'float').toVarying().mul(.75).add(.15).mul(canyon(positionWorld, 2)); return m;
}
function barkMat() { const m = std(), p = positionGeometry.toVarying(), uvb = vec2(attribute('uv', 'vec2')).toVarying(), c = mcS(uvb, 10), n = mnS(uvb, 10); m.colorNode = c.rgb.mul(1.05); m.roughnessNode = n.b; const t = n.rg.mul(2).sub(1); m.normalNode = normalize(normalView.add(vec3(t.mul(.6), 0))); m.emissiveNode = spill(c.rgb, positionWorld, normalWorldGeometry); return m; }
function chunkMat() { const m = std({ flatShading: false }), p = positionGeometry.toVarying(), c = mcS(p.xy.add(p.z).mul(.7), 6), g = noise(p.xz.add(p.y).mul(.7)), alb = mix(c.rgb, vec3(instanceColor), smoothstep(.35, .55, g.b)).mul(g.r.mul(.5).add(.7)); m.colorNode = own(alb); m.roughnessNode = float(.95); m.emissiveNode = spill(alb, positionWorld, normalWorldGeometry); return m; }
function rubbleMat() { const m = std(), P = positionWorld, n1 = noise(P.xz.mul(.043)), n2 = noise(P.xz.mul(.31).add(P.y.mul(.2))), n3 = noise(P.xz.mul(1.1)), br = mcS(P.xz.mul(.62).add(P.y.mul(.3)), 6), pl = mcS(P.xz.mul(.4), 5), k = smoothstep(.42, .56, n2.b.mul(.6).add(n1.g.mul(.4))), alb = mix(pl.rgb.mul(vec3(.60, .55, .48)), br.rgb.mul(vec3(.72, .66, .62)), k).mul(n3.r.mul(.9).add(.42)).mul(n2.a.mul(.4).add(.75)); m.colorNode = alb; m.roughnessNode = float(.97); const N = normalWorldGeometry, d = vec3(n3.g.sub(.5).add(n2.r.sub(.5)), 0, n3.b.sub(.5).add(n2.g.sub(.5))).mul(1.5), wn = normalize(N.add(d)); m.normalNode = transformNormalToView(wn); m.aoNode = n3.a.mul(.5).add(.5); m.emissiveNode = spill(alb, P, wn); return m; }
function shardMat(rough, metal) { const m = std({ side: THREE.DoubleSide }); m.colorNode = vec3(1); m.roughnessNode = float(rough); m.metalnessNode = float(metal); m.emissiveNode = spill(vec3(instanceColor), positionWorld, normalWorldGeometry); return m; }
function pedMat() { // skinned people: bone matrices from a texture, one row a person; aP = row, picture, phone, seed; aV = way moved since the last frame
  const m = std({ side: THREE.DoubleSide }), I = attribute('aP', 'vec4'), BT = G.city.boneTex, bi = attribute('aB', 'vec4').mul(255).add(.5), w3 = attribute('aW', 'vec4'), kd = floor(w3.w.mul(255 / 32).add(.5)), w = [w3.x, w3.y, w3.z, float(1).sub(w3.x).sub(w3.y).sub(w3.z)], p = positionGeometry.mul(32767 / 12000), n = attribute('aN', 'vec4'), row = int(I.x.add(.5));
  const bones = () => { const r = [vec4(0).toVar(), vec4(0).toVar(), vec4(0).toVar()]; ['x', 'y', 'z', 'w'].forEach((c, i) => { const b = int(bi[c]).mul(3).toVar(); for (let k = 0; k < 3; k++) r[k].addAssign(textureLoad(BT, ivec2(b.add(k), row)).mul(w[i])); }); return r; };
  m.positionNode = Fn((_, b) => { const r = bones(), at4 = vec4(select(kd.equal(6).and(I.z.lessThan(.5)), vec3(0, .9, 0), p), 1), v = vec3(dot(r[0], at4), dot(r[1], at4), dot(r[2], at4)).toVar(); if (b.needsPreviousData()) positionPrevious.assign(v.sub(attribute('aV', 'vec3'))); return v; })();
  const N0 = normalize(Fn(() => { const r = bones(); return vec3(dot(r[0].xyz, n.xyz), dot(r[1].xyz, n.xyz), dot(r[2].xyz, n.xyz)); })().toVarying());
  const c = texture(T.people, uv()).depth(int(I.y.toVarying().add(.5))), k = floor(kd.toVarying().add(.5)), is = i => k.equal(i), hair = is(3), sd = I.w.toVarying(), ao = n.w.toVarying(); m.maskNode = hair.not().or(c.a.greaterThan(.42)); m.maskShadowNode = m.maskNode;
  const V = normalize(cameraPosition.sub(positionWorld)), N = N0.mul(select(hair.not().and(dot(N0, V).lessThan(-.2)), float(-1), float(1)));
  const dye = vec3(h11(sd.add(.13)), h11(sd.add(.37)), h11(sd.add(.71))).sub(.5).mul(.30).add(1).mul(h11(sd.add(.91)).mul(.55).add(1.05)), fw = fwidth(uv().x), weave = noise(uv().mul(46)).a.sub(.5).mul(smoothstep(.0012, .0002, fw)).mul(.34).add(1);
  const alb = c.rgb.mul(select(is(1), dye.mul(weave), select(hair, vec3(h11(sd.add(.53)).mul(.5).add(.75)), vec3(1)))), rim = pow(float(1).sub(saturate(dot(N, V))), 3);
  m.normalNode = transformNormalToView(N); m.colorNode = alb.add(alb.mul(rim).mul(select(is(1), float(.22), float(.06)))); m.roughnessNode = select(is(0), float(.52), select(is(1), float(.90), select(is(3), float(.76), select(is(4), float(.12), select(is(6), float(.18), float(.55)))))); m.emissiveNode = spill(alb, positionWorld, N).add(select(is(6), alb.mul(.7), vec3(0))).add(alb.mul(U.sunCol).mul(vec3(1, .96, .90)).mul(N.y.mul(-.45).add(.75)).mul(ao).mul(canyon(positionWorld, 0)).mul(.22)); m.aoNode = ao.mul(canyon(positionWorld, 1)); return m;
}

function farMat() { // suburbs on the horizon: window rows only, no detail
  const m = std(), p = positionWorld, n = normalWorldGeometry, u = select(abs(n.x).greaterThan(abs(n.z)), p.z, p.x), w = step(.45, fract(u.mul(.3))).mul(step(.4, fract(p.y.mul(.27)))).mul(step(n.y, .5)); m.colorNode = mix(vec3(instanceColor).mul(select(n.y.greaterThan(.5), vec3(.75, .42, .32), vec3(1))), vec3(.10, .11, .13), w.mul(.6)); m.roughnessNode = float(.85); m.emissiveNode = vec3(1, .66, .32).mul(w).mul(step(.72, h21(vec2(floor(u.mul(.3)), floor(p.y.mul(.27)))))).mul(U.night).mul(.8); return m;
}
// ---------------------------------------------------------------- river, sky
function waterMat() {
  const m = std(), P = positionWorld, t = U.t, flow = vec2(.10, .32), n1 = texture(T.water, P.xz.mul(.021).add(flow.mul(t).mul(.05))), n2 = texture(T.water, P.xz.mul(vec2(.083, .077)).sub(flow.mul(t).mul(.09))), n3 = texture(T.water, P.zx.mul(.31).add(t.mul(.05))), d = length(P.sub(cameraPosition)), f = smoothstep(900, 40, d).mul(.7).add(.3);
  const n = n1.rg.mul(2).sub(1).mul(.16).add(n2.rg.mul(2).sub(1).mul(.18).mul(f)).add(n3.rg.mul(2).sub(1).mul(.12).mul(smoothstep(160, 10, d))), wn = normalize(vec3(n.x, 1, n.y)); m.normalNode = transformNormalToView(wn); const br = n1.b.mul(.5).add(n2.b.mul(.5));
  m.colorNode = mix(vec3(.035, .055, .046), vec3(.075, .095, .07), br); m.roughnessNode = mix(float(.07), float(.24), smoothstep(100, 1500, d)); m.metalnessNode = float(0); m.emissiveNode = U.lampTint.mul(lampAt(P.add(vec3(wn.x.mul(60), 0, wn.z.mul(60)))).mul(U.night).mul(.25)); return m;
}
export const decodeSky = c => exp(c.rgb.mul(Math.log(193))).sub(1).div(8); // log2(1+8L)/log2(193)
export function skyMat(tex, k = 1) {
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false }), d = normalize(positionGeometry.toVarying()), sky = uniform(k), t = texture(tex, vec2(d.z.atan(d.x).div(Math.PI * 2).add(.5), clamp(d.y.asin().div(Math.PI / 2), .004, .996))).level(0), s = max(dot(d, U.sun), 0), below = smoothstep(.0, -.06, d.y);
  const raw = decodeSky(t), col = raw.div(raw.dot(vec3(.3, .6, .1)).mul(U.night.mul(U.night)).mul(.16).add(1)), disc = smoothstep(.99985, .99995, s).mul(24).add(pow(s, 900).mul(1.4)).mul(U.sunCol).mul(step(0, d.y)); m.colorNode = mix(mix(col, U.haze, smoothstep(.10, 0, d.y).mul(.55)).add(disc.mul(float(1).sub(U.night.mul(.96)))), U.haze, below).mul(sky); m.userData = { tex: t, k: sky }; return m;
}

export function makeMaterials(tex, quality, city) {
  T = tex; q = quality; lampGrid(city); skyMap(city); U.open = openingTex();
  const M = { blob: blobMat(), ground: fixed(groundMat()), building: fixed(buildingMat(city, false)), inner: fixed(buildingMat(city, true)), kit: fixed(buildingMat(city, false, true)), car: carMat({ deform: true }), carInst: carMat({ inst: true }), carBatch: carMat({ inst: true, batch: true }), glass: glassMat(), prop: propMat(), leaf: leafMat(), bark: barkMat(), chunk: chunkMat(), rubble: rubbleMat(), glassShard: shardMat(.08, 0), metalShard: shardMat(.4, .5), people: pedMat, water: fixed(waterMat()), far: fixed(farMat()) };
  M.setStreet = t => { for (const m of [M.car, M.carInst, M.carBatch, M.glass]) m.envMap = t; }; return M;
}
export { noise as noiseNode, spill, h21, h11, mcS, mnS };
