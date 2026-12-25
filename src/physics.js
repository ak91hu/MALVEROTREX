// Rapier world: terrain, bridge decks, walls near the action, and contact events.
import RAPIER from '@dimforge/rapier3d-compat';
import { G } from './core.js';

export const GRP = { WORLD: 1, CAR: 2, DEBRIS: 4 }; const grp = (m, f) => (m << 16) | f; export const DT = 1 / 60;
export class Physics {
  static async create(city) { await RAPIER.init({}); return new Physics(city); }
  constructor(city) {
    this.R = RAPIER; this.city = city; const w = this.world = new RAPIER.World({ x: 0, y: -9.81, z: 0 }); w.timestep = DT; this.ev = new RAPIER.EventQueue(true); this.owner = new Map(); this.walls = new Map(); this.wx = 1e9; this.wz = 1e9;
    const n = city.D.gn, H = new Float32Array(n * n), sz = (n - 1) * 16; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) H[i * n + j] = city.H[j * n + i] + .03;
    w.createCollider(RAPIER.ColliderDesc.heightfield(n - 1, n - 1, H, { x: sz, y: 1, z: sz }).setTranslation(city.x0 + sz / 2, 0, city.z0 + sz / 2).setFriction(.8).setCollisionGroups(grp(GRP.WORLD, GRP.CAR | GRP.DEBRIS)));
    for (const b of city.bridges) { const V = [], I = []; const st = Math.ceil(b.len / 8); for (let k = 0; k <= st; k++) { const s = b.len * k / st, p = this.onLine(b, s), y = city.deckY(b, s); for (const o of [-b.half, b.half]) V.push(p.x - p.dz * o, y, p.z + p.dx * o); if (k) { const v = k * 2; I.push(v - 2, v - 1, v, v - 1, v + 1, v); } } w.createCollider(RAPIER.ColliderDesc.trimesh(new Float32Array(V), new Uint32Array(I)).setCollisionGroups(grp(GRP.WORLD, GRP.CAR | GRP.DEBRIS))); for (const o of [-b.half, b.half]) { const V2 = [], I2 = []; for (let k = 0; k <= st; k++) { const s = b.len * k / st, p = this.onLine(b, s), y = city.deckY(b, s); V2.push(p.x - p.dz * o, y - .3, p.z + p.dx * o, p.x - p.dz * o, y + 1.15, p.z + p.dx * o); if (k) { const v = k * 2; I2.push(v - 2, v - 1, v, v - 1, v + 1, v, v, v - 1, v - 2, v, v + 1, v - 1); } } w.createCollider(RAPIER.ColliderDesc.trimesh(new Float32Array(V2), new Uint32Array(I2)).setFriction(.2).setCollisionGroups(grp(GRP.WORLD, GRP.CAR))); } }
  }
  onLine(b, s) { let k = 1; while (k < b.L.length - 1 && b.L[k] < s) k++; const l = b.L[k] - b.L[k - 1], t = (s - b.L[k - 1]) / l, dx = (b.line[k][0] - b.line[k - 1][0]) / l, dz = (b.line[k][1] - b.line[k - 1][1]) / l; return { x: b.line[k - 1][0] + dx * l * t, z: b.line[k - 1][1] + dz * l * t, dx, dz }; }
  wallCollider(w) { // solid stretches of a wall; broken ground bays leave gaps
    const c = this.city, b = c.B[w.b], out = []; if (b.c > .02 || b.m > 2.4) return out; const tx = (w.bx - w.ax) / w.L, tz = (w.bz - w.az) / w.L, cw = w.L / w.nb; let s = 0;
    for (let i = 0; i <= w.nb; i++) if (i === w.nb || c.cells[(w.base + i) * 4 + 1] > 200) { if (i > s) { const m = (s + i) / 2 * cw, hl = (i - s) * cw / 2, d = RAPIER.ColliderDesc.cuboid(hl, b.h / 2 + 2, .15).setTranslation(w.ax + tx * m - w.nx * .15, b.y + b.h / 2 - 2, w.az + tz * m - w.nz * .15).setRotation(yaw(-Math.atan2(tz, tx))).setFriction(.45).setRestitution(.05).setCollisionGroups(grp(GRP.WORLD, GRP.CAR | GRP.DEBRIS)); const col = this.world.createCollider(d); this.owner.set(col.handle, w); out.push(col); } s = i + 1; }
    return out;
  }
  dropWall(id) { const a = this.walls.get(id); if (!a) return; for (const c of a) { this.owner.delete(c.handle); this.world.removeCollider(c, true); } this.walls.delete(id); }
  rebuildWall(w) { if (this.walls.has(w.id)) { this.dropWall(w.id); this.walls.set(w.id, this.wallCollider(w)); } }
  near(x, z) { // keep colliders only for the walls around the player
    if (Math.hypot(x - this.wx, z - this.wz) < 9) return; this.wx = x; this.wz = z; const R = 62, seen = new Set();
    this.city.wallsNear(x, z, R, w => { const dx = Math.max(Math.min(w.ax, w.bx) - x, 0, x - Math.max(w.ax, w.bx)), dz = Math.max(Math.min(w.az, w.bz) - z, 0, z - Math.max(w.az, w.bz)); if (dx * dx + dz * dz > R * R) return; seen.add(w.id); if (!this.walls.has(w.id)) this.walls.set(w.id, this.wallCollider(w)); });
    for (const id of [...this.walls.keys()]) if (!seen.has(id)) this.dropWall(id);
  }
  step(onHit) {
    this.world.step(this.ev); this.ev.drainContactForceEvents(e => { const a = this.world.getCollider(e.collider1()), b = this.world.getCollider(e.collider2()); if (!a || !b) return; const pt = { x: 0, y: 0, z: 0, n: 0 }; this.world.contactPair(a, b, m => { for (let i = 0; i < m.numSolverContacts(); i++) { const p = m.solverContactPoint(i); pt.x += p.x; pt.y += p.y; pt.z += p.z; pt.n++; } }); if (!pt.n) return; pt.x /= pt.n; pt.y /= pt.n; pt.z /= pt.n; const d = e.maxForceDirection(); onHit(this.owner.get(a.handle), this.owner.get(b.handle), pt, d, e.totalForceMagnitude() * DT); });
  }
  carBody(o, P) { // P: model spec
    const R = this.R, d = R.RigidBodyDesc.dynamic().setTranslation(o.x, o.y, o.z).setRotation(yaw(-o.a)).setLinvel(o.vx || 0, 0, o.vz || 0).setAngularDamping(.25).setLinearDamping(.01).setCcdEnabled(true).setAdditionalMassProperties(P.mass, { x: P.comx || 0, y: P.com, z: 0 }, { x: P.mass * (P.W * P.W + P.H * P.H) / 10, y: P.mass * (P.L * P.L + P.W * P.W) / 11, z: P.mass * (P.L * P.L + P.H * P.H) / 11 }, { x: 0, y: 0, z: 0, w: 1 }), b = this.world.createRigidBody(d);
    const lo = P.lo, hi = P.belt, c1 = R.ColliderDesc.roundCuboid(P.L / 2 - .12, (hi - lo) / 2 - .06, P.W / 2 - .12, .06).setTranslation(0, (hi + lo) / 2, 0), c2 = R.ColliderDesc.cuboid(P.cabL / 2, (P.H - hi) / 2, P.W / 2 - .22).setTranslation(P.cabX, (P.H + hi) / 2 - .03, 0);
    for (const c of [c1, c2]) { c.setDensity(0).setFriction(.32).setRestitution(.03).setActiveEvents(R.ActiveEvents.CONTACT_FORCE_EVENTS).setContactForceEventThreshold(P.mass * 9).setCollisionGroups(grp(GRP.CAR, GRP.WORLD | GRP.CAR | GRP.DEBRIS)); const k = this.world.createCollider(c, b); this.owner.set(k.handle, o.owner); }
    return b;
  }
  debris(p, q, half, mass, v, w) { const R = this.R, b = this.world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(p.x, p.y, p.z).setRotation(q).setLinvel(v.x, v.y, v.z).setAngvel(w).setAngularDamping(.5).setLinearDamping(.08)); this.world.createCollider(R.ColliderDesc.cuboid(half.x, half.y, half.z).setTranslation(half.ox || 0, half.oy || 0, half.oz || 0).setMass(mass).setFriction(.65).setRestitution(.22).setCollisionGroups(grp(GRP.DEBRIS, GRP.WORLD | GRP.CAR)), b); return b; }
  remove(b) { for (let i = 0; i < b.numColliders(); i++) this.owner.delete(b.collider(i).handle); this.world.removeRigidBody(b); }
}
export const yaw = a => ({ x: 0, y: Math.sin(a / 2), z: 0, w: Math.cos(a / 2) });
