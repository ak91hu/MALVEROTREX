"""Turns artists' vehicle models (CC BY 4.0, see CREDITS in this file) into the game's format: breakable parts, material ids, baked shade, three levels of detail.
python tools/import_vehicles.py <out dir> [kind ...]   needs numpy scipy pillow embreex and node (JOBS=4 works on four at once); badges and lettering of real makers are left out."""
import gzip, json, os, struct, subprocess, sys, tempfile, types, urllib.request
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from embreex import rtcore_scene as rs
from embreex.mesh_construction import TriangleMesh
HERE = os.path.dirname(os.path.abspath(__file__)); URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/"
PAINT, GLASS, BLACK, CHROME, HEAD, TAIL, TIRE, RIM, INTER, INNER, AMBER, PLATE, LED, ACCENT = range(14); LENS, GLOSS, SEAT, CREAM, STEEL = range(19, 24)
CREDITS = dict(trex=("Ford ranger raptor", "haraldina", "fffd6f07668a467095718c5e062348e2"), sedan=("Mercedes E Class W212", "better_peter", "119c5e10733142b197aa53b86f6aeb04"), hatch=("2017 Mini Countryman", "razor24", "8d5fd459a54d4a529c2be4c7ac444b01"), suv=("2011 Dacia (Renault) Duster", "razor24", "30bc2e09de66426bb67be72c95fa2476"), van=("2014 Fiat Ducato", "razor24", "8a651ad182414bb0a8b6c6d8d5bd7c01"), tram=("Tatra T3", "SimonStrikesBack", "2c08e2e39ace45569c45a2fdbb4052c0"))
SHARD = dict(trex="000-139", sedan="000-132", hatch="000-045", suv="000-020", van="000-131", tram="000-114")
# ---------------------------------------------------------------- reading
CT = {5120: ("i1", 1), 5121: ("u1", 1), 5122: ("<i2", 2), 5123: ("<u2", 2), 5125: ("<u4", 4), 5126: ("<f4", 4)}; NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
def glb(d):
    n = struct.unpack_from("<I", d, 12)[0]; J = json.loads(d[20:20+n]); B = d[28+n:]
    def acc(i):
        a = J["accessors"][i]; v = J["bufferViews"][a["bufferView"]]; t, s = CT[a["componentType"]]; c = NC[a["type"]]; o = v.get("byteOffset", 0)+a.get("byteOffset", 0); st = v.get("byteStride", 0) or s*c
        if st == s*c: return np.frombuffer(B, t, offset=o, count=a["count"]*c).reshape(-1, c)
        return np.lib.stride_tricks.as_strided(np.frombuffer(B, t, offset=o, count=((a["count"]-1)*st+s*c)//s), (a["count"], c), (st, s)).copy()
    out = []
    def walk(i, M):
        N = J["nodes"][i]; m = np.eye(4)
        if "matrix" in N: m = np.array(N["matrix"]).reshape(4, 4).T
        else:
            if "rotation" in N: x, y, z, w = N["rotation"]; m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
            if "scale" in N: m[:3, :3] = m[:3, :3]*np.array(N["scale"])
            if "translation" in N: m[:3, 3] = N["translation"]
        M = M@m
        if "mesh" in N:
            for p in J["meshes"][N["mesh"]]["primitives"]:
                P = acc(p["attributes"]["POSITION"]).astype(float)@M[:3, :3].T+M[:3, 3]; Q = acc(p["attributes"]["NORMAL"]).astype(float)@np.linalg.inv(M[:3, :3]); Q /= np.linalg.norm(Q, axis=1, keepdims=True)+1e-12; F = acc(p["indices"]).reshape(-1, 3).astype(int)
                out.append([N.get("name", ""), J["materials"][p["material"]].get("name", "?"), P, Q, F[:, ::-1] if np.linalg.det(M[:3, :3]) < 0 else F])
        for c in N.get("children", ()): walk(c, M)
    for r in J["scenes"][J.get("scene", 0)]["nodes"]: walk(r, np.eye(4))
    return out
def load(kind, cache):
    f = f"{cache}/{kind}.glb"
    if not os.path.exists(f): d = urllib.request.urlopen(urllib.request.Request(URL+SHARD[kind]+"/"+CREDITS[kind][2]+".glb", headers={"User-Agent": "asset-import/1.0"}), timeout=120).read(); open(f, "wb").write(d)
    s, ax, sg = AXES[kind]; o = glb(open(f, "rb").read()); A = np.concatenate([p[2] for p in o])*s; c = (A.min(0)+A.max(0))/2; c[1] = A[:, 1].min()
    for p in o:
        P, Q = p[2]*s-c, p[3]
        if ax == "z": P, Q = (np.stack([a[:, 2]*sg, a[:, 1], -a[:, 0]*sg], 1) for a in (P, Q))
        elif sg < 0: P, Q = (a*[-1, 1, -1] for a in (P, Q))
        p[2], p[3] = P, Q
    return o
AXES = dict(trex=(1.03, "x", 1), sedan=(1, "z", -1), hatch=(.01, "z", 1), suv=(.01, "z", 1), van=(.01, "z", 1), tram=(1, "x", 1))
# ---------------------------------------------------------------- splitting
def weld(P, q=1e4): u, inv = np.unique(np.round(P*q).astype(np.int64), axis=0, return_inverse=True); return inv.ravel(), len(u)
def comps(P, F): inv, n = weld(P); G = inv[F]; e = np.concatenate([G[:, :2], G[:, 1:]]); return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1][G[:, 0]]
def fnorm(P, F): n = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]]); a = np.linalg.norm(n, axis=1); return n/(a[:, None]+1e-15), a/2
def panels(P, F, deg=38):
    """faces joined across every edge flatter than deg: the joints between body panels fall apart by themselves"""
    G = weld(P)[0][F]; n, a = fnorm(P, F); m = len(F); E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); fi = np.tile(np.arange(m), 3); o = np.lexsort((E[:, 1], E[:, 0])); E, fi = E[o], fi[o]; s = (E[1:] == E[:-1]).all(1); x, y = fi[:-1][s], fi[1:][s]; ok = (n[x]*n[y]).sum(1) > np.cos(np.radians(deg))
    return connected_components(coo_matrix((np.ones(ok.sum()), (x[ok], y[ok])), (m, m)), False)[1], a
def cut(P, N, F, n, d):
    """split triangles along the plane n.p = d"""
    s = P@np.array(n, float)-d; S = s[F]; k = (S.min(1) < -1e-5) & (S.max(1) > 1e-5); keep = F[~k]; V, M, T = [P], [N], [keep]; b = len(P)
    for f in F[k]:
        poly = []; q = s[f]
        for i in range(3):
            j = (i+1) % 3; poly.append((P[f[i]], N[f[i]], np.sign(q[i])))
            if q[i]*q[j] < 0: t = q[i]/(q[i]-q[j]); poly.append((P[f[i]]*(1-t)+P[f[j]]*t, N[f[i]]*(1-t)+N[f[j]]*t, 0))
        for side in (1, -1):
            v = [p for p in poly if p[2] == side or p[2] == 0]; V.append(np.array([p[0] for p in v])); M.append(np.array([p[1] for p in v])); T += [np.array([[b, b+i, b+i+1]]) for i in range(1, len(v)-1)]; b += len(v)
    return np.concatenate(V), np.concatenate(M), np.concatenate(T)
def box(c, h): # a closed box with flat sides
    c, h = np.array(c, float), np.array(h, float); P, N, F = [], [], []
    for a in range(3):
        for s in (-1, 1):
            u, v = (a+1) % 3, (a+2) % 3; n = np.zeros(3); n[a] = s; q = []
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)): p = c.copy(); p[a] += s*h[a]; p[u] += i*h[u]; p[v] += j*h[v]; q.append(p)
            b = len(P); P += q; N += [n]*4; F += [[b, b+1, b+2], [b, b+2, b+3]] if s > 0 else [[b, b+2, b+1], [b, b+3, b+2]]
    return np.array(P), np.array(N), np.array(F)
def tube(pts, r, n=14):
    """bent pipe through the points"""
    p = np.array(pts, float); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); u = np.cross(d, [0, 0, 1.]); w = np.linalg.norm(u, axis=1, keepdims=True); u = np.where(w > .2, u, np.cross(d, [1., 0, 0])); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(d, u); a = np.arange(n)*2*np.pi/n
    N = (u[:, None]*np.cos(a)[None, :, None]+v[:, None]*np.sin(a)[None, :, None]).reshape(-1, 3); P = np.repeat(p, n, 0)+N*r; F = []
    for i in range(len(p)-1):
        for k in range(n): A, B = i*n+k, i*n+(k+1) % n; F += [[A, B, A+n], [B, B+n, A+n]]
    F = np.array(F); g = fnorm(P, F)[0]; F = np.where(((g*N[F[:, 0]]).sum(1) < 0)[:, None], F[:, ::-1], F); return P, N, F
def bend(pts, r=.09, n=6): # round the corners of a path
    p = [np.array(q, float) for q in pts]; o = [p[0]]
    for i in range(1, len(p)-1):
        a, b = p[i-1]-p[i], p[i+1]-p[i]; ra, rb = min(r, np.linalg.norm(a)*.45), min(r, np.linalg.norm(b)*.45); A, B = p[i]+a/np.linalg.norm(a)*ra, p[i]+b/np.linalg.norm(b)*rb
        for k in range(n+1): t = k/n; o.append(A*(1-t)**2+2*p[i]*t*(1-t)+B*t*t)
    return o+[p[-1]]
def letters(word, size, x, y, depth, sign):
    """raised lettering across the car, front (sign 1) or rear (-1)"""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(HERE+"/../node_modules/@fontsource-variable/saira/files/saira-latin-wght-normal.woff2", 120); f.set_variation_by_axes([800]); w = int(f.getlength(word)); im = Image.new("L", (w+8, 150)); ImageDraw.Draw(im).text((4, 8), word, font=f, fill=255); a = np.asarray(im) > 127; r0, r1 = np.nonzero(a.any(1))[0][[0, -1]]; a = a[r0:r1+1:4, ::2]; k = size/a.shape[0]; j = k/2; P, N, F = [], [], []
    for r in range(a.shape[0]): # runs of ink become small boxes
        c = np.flatnonzero(np.diff(np.concatenate([[0], a[r], [0]])))
        for s, e in zip(c[::2], c[1::2]): p, n, t = box((x, y+size/2-(r+.5)*k, -sign*((s+e)/2-a.shape[1]/2)*j), (depth, k*.52, (e-s)/2*j)); F.append(t+sum(map(len, P))); P.append(p); N.append(n)
    return np.concatenate(P), np.concatenate(N), np.concatenate(F)
class Soup:
    def __init__(s): s.P, s.N, s.F, s.M, s.K = [], [], [], [], []; s.b = 0
    def add(s, P, N, F, mat, part): # mat and part: one value or one per face
        if len(F): u, i = np.unique(F, return_inverse=True); s.P.append(P[u]); s.N.append(N[u]); s.F.append(i.reshape(-1, 3)+s.b); s.b += len(u); s.M.append(np.broadcast_to(mat, len(F)).copy()); s.K.append(np.broadcast_to(np.asarray(part, dtype=object), len(F)).copy())
    def get(s): return [np.concatenate(a) for a in (s.P, s.N, s.F, s.M, s.K)]
# ---------------------------------------------------------------- shade
class RT:
    def __init__(s, V, F): s.sc = rs.EmbreeScene(); TriangleMesh(s.sc, np.asarray(V, np.float32), np.asarray(F, np.int32))
    def hit(s, o, d, far): r = s.sc.run(np.ascontiguousarray(o, np.float32), np.ascontiguousarray(d, np.float32), query="DISTANCE"); return np.asarray(r) < far
def shade(P, N, rt, rays=72, far=.75):
    g = (np.arange(rays)+.5)/rays; ph = np.arange(rays)*2.399963; r = np.sqrt(g); L = np.stack([r*np.cos(ph), r*np.sin(ph), np.sqrt(1-g)], 1); up = np.where(np.abs(N[:, 1:2]) < .9, [[0, 1., 0]], [[1., 0, 0]]); T = np.cross(up, N); T /= np.linalg.norm(T, axis=1, keepdims=True)+1e-12; B = np.cross(N, T); o = np.zeros(len(P))
    for l in L: o += rt.hit(P+N*.0035, T*l[0]+B*l[1]+N*l[2], far)
    return 1-o/rays
def seen(P, F, rt, low=-1, rays=80):
    """which faces anyone could see from outside, past everything in rt"""
    i = (np.arange(rays)+.5)/rays; y = 1-2*i; ph = np.arange(rays)*2.399963; r = np.sqrt(1-y*y); D = np.stack([r*np.cos(ph), y, r*np.sin(ph)], 1); D = D[D[:, 1] > low]; n, a = fnorm(P, F); C = P[F]; m = C.mean(1); ok = np.zeros(len(F), bool)
    for w in (None, 0, 1, 2):
        q = m if w is None else m*.2+C[:, w]*.8
        for d in D: j = np.flatnonzero(~ok & (n@d > .03)); ok[j] = ~rt.hit(q[j]+n[j]*.002, np.broadcast_to(d, (len(j), 3)), 30) if len(j) else ok[j]
    return ok
def tidy(P, N, F, M, K):
    """one vertex per place, direction, material and part"""
    k = np.concatenate([np.round(P[F.ravel()]*2e4), np.round(N[F.ravel()]*60), np.repeat(M, 3)[:, None], np.repeat(K, 3)[:, None]], 1).astype(np.int64); u, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); G = inv.reshape(-1, 3); g = F.ravel()[first]; ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0]); return P[g], N[g], G[ok], np.repeat(M, 3)[first], np.repeat(K, 3)[first]
def outward(P, F, c=(0, .8, 0)): # lamp and window skins must face away from the car
    n, a = fnorm(P, F); return F if (a[:, None]*n*(P[F].mean(1)-c)).sum() > 0 else F[:, ::-1]
def thin(P, F, N, target, err, w=.05, sloppy=False, occ=None):
    if len(F) <= target: return F
    with tempfile.TemporaryDirectory() as t:
        open(t+"/a", "wb").write(struct.pack("<II", len(P), F.size)+P.astype("<f4").tobytes()+np.concatenate([N, (np.ones(len(P)) if occ is None else occ)[:, None]], 1).astype("<f4").tobytes()+F.astype("<u4").tobytes()+struct.pack("<f", w)); subprocess.run(["node", HERE+"/simplify.mjs", t+"/a", t+"/b", str(target), str(err)]+(["sloppy"] if sloppy else []), check=True, cwd=HERE); return np.fromfile(t+"/b", "<u4").reshape(-1, 3).astype(int)
def crease(P, F, deg=38):
    """normals from the faces themselves, soft up to an angle"""
    g, a = fnorm(P, F); G = weld(P)[0][F].ravel(); fi = np.repeat(np.arange(len(F)), 3); o = np.argsort(G, kind="stable"); n = np.zeros((F.size, 3)); st = np.flatnonzero(np.diff(np.concatenate([[-1], G[o]]))); en = np.append(st[1:], len(o)); c = np.cos(np.radians(deg))
    for s, e in zip(st, en): k = o[s:e]; q = g[fi[k]]; n[k] = ((q@q.T > c)*a[fi[k]][None]) @ q
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-15; return P[F.ravel()], n, np.arange(F.size).reshape(-1, 3)
def rough(P, F, target, err, deg=38): # for lumpy plastic and rubber: join everything, thin by shape alone, find the edges again
    i, n = weld(P); Q = np.zeros((n, 3)); Q[i] = P; G = i[F]; G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]; G = np.unique(G, axis=0); return crease(Q, thin(Q, G, np.zeros_like(Q), target, err, .0001), deg)
def refine(P, N, F, M, K, L, mats, curve=True):
    """shorter edges on the big smooth panels, so that they can dent; new points bulge out to the curve the normals describe"""
    for _ in range(7):
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.ravel(); ln = np.linalg.norm(P[U[:, 0]]-P[U[:, 1]], axis=1); m = len(F); fe = np.stack([inv[:m], inv[m:2*m], inv[2*m:]], 1); lf = ln[fe]; cand = np.where((lf.max(1) > L) & np.isin(M[F[:, 0]], mats))[0]
        if not len(cand): break
        pick = np.zeros(len(U), bool); pick[fe[cand, lf[cand].argmax(1)]] = True
        q = np.round(P*2e4).astype(np.int64); pid = np.unique(q, axis=0, return_inverse=True)[1].ravel(); ek = np.sort(pid[U], 1); _, ei, ec = np.unique(ek, axis=0, return_inverse=True, return_counts=True); ei = ei.ravel(); twin = np.zeros(len(ec), bool); np.logical_or.at(twin, ei, pick); pick = twin[ei]; seam = ec[ei] > 1  # both sides of a hard edge are split alike
        k = np.where(pick)[0]; a, b = U[k, 0], U[k, 1]; mid = (P[a]+P[b])/2; nn = N[a]+N[b]; nn /= np.linalg.norm(nn, axis=1, keepdims=True)+1e-9; da, db = ((P[a]-mid)*N[a]).sum(1), ((P[b]-mid)*N[b]).sum(1); bul = (da[:, None]*N[a]+db[:, None]*N[b])*.5*.6; bul[~curve | (np.minimum(da, db) < .4*np.maximum(da, db)) | (np.minimum(da, db) < 0)] = 0; bul[seam[k] | ((N[a]*N[b]).sum(1) < .8) | (np.linalg.norm(bul, axis=1) > ln[k]*.08)] = 0
        new = np.full(len(U), -1); new[k] = len(P)+np.arange(len(k)); P = np.concatenate([P, mid+bul]); N = np.concatenate([N, nn]); M = np.concatenate([M, M[a]]); K = np.concatenate([K, K[a]]); sp = pick[fe]; c = sp.sum(1); out = [F[c == 0]]; am = np.where(sp, lf, -1).argmax(1)
        for r in range(3): i = np.where((c > 0) & (am == r))[0]; f = np.roll(F[i], -r, 1); x = new[fe[i, r]]; out += [np.stack([f[:, 0], x, f[:, 2]], 1), np.stack([x, f[:, 1], f[:, 2]], 1)]
        F = np.concatenate(out)
    return P, N, F, M, K
# ---------------------------------------------------------------- recipes
def side(z): return "L" if z < 0 else "R"
def panel_part(kind, lo, hi, area):
    d = hi-lo; c = (lo+hi)/2; s = side(c[2])
    if lo[2] > .3 or hi[2] < -.3:
        if min(abs(lo[2]), abs(hi[2])) > .72 and lo[1] > .85 and max(d) < .42: return "mirror"+s
        if d[1] > (1.3 if kind == "van" else .6) and .7 < d[0] < 1.35:
            if kind == "van": return "doorF"+s if lo[0] > .3 and hi[0] < 1.5 else "body"
            if lo[0] > -.36 and hi[0] < 1.2: return "doorF"+s
            if lo[0] > -1.35 and hi[0] < .1: return "doorR"+s
        return "body"
    if hi[0] < -2.2 and d[1] > 1.2: return "tailgate"
    if lo[2] < -.3 and hi[2] > .3:
        if lo[0] > .75 and lo[1] > .6 and area > .5: return "hood"
        if hi[0] < -1.5 and lo[1] > .55 and d[1] > .15 and hi[1] < 1.45 and d[2] < 1.7: return "tailgate"
        if lo[0] > 1.4 and hi[1] < .85: return "bumperF"
        if hi[0] < -1.45 and hi[1] < .98: return "bumperR"
    return "body"
def scatter(P, F, n, rng): # points spread evenly over a surface
    a = fnorm(P, F)[1]; k = rng.choice(len(F), n, p=a/a.sum()); u, v = rng.random((2, n, 1)); f = u+v > 1; u, v = np.where(f, 1-u, u), np.where(f, 1-v, v); t = F[k]; return P[t[:, 0]]*(1-u-v)+P[t[:, 1]]*u+P[t[:, 2]]*v
class Car:
    """collects painted panels first, then hangs every other piece on the panel it touches"""
    def __init__(s, kind, xF, xR, yB=.8): s.kind, s.xF, s.xR, s.yB, s.zM = kind, xF, xR, yB, dict(suv=.77, hatch=.78, van=.97).get(kind, 9); s.S, s.Wh, s.pts, s.nm = Soup(), Soup(), [], []; s.rng = np.random.default_rng(5); s.log = {}
    def paint(s, P, N, F, mat=PAINT, deg=38, part=None):
        l, a = panels(P, F, deg); ar = np.bincount(l, a); out = np.empty(len(F), object); out[:] = "body"
        for i in np.flatnonzero(ar > .004):
            f = l == i; v = P[F[f]].reshape(-1, 3); q = part or panel_part(s.kind, v.min(0), v.max(0), ar[i]); out[f] = q; s.log[q] = s.log.get(q, 0)+ar[i]
            if q != "body": n = max(60, int(ar[i]*5000)); s.pts.append(scatter(P, F[f], n, s.rng)); s.nm += [q]*n
        s.S.add(P, N, F, mat, out)
    def seal(s): s.tree = cKDTree(np.concatenate(s.pts)); s.nm = np.array(s.nm, object)
    def piece(s, P, N, F, mat, part=None, reach=.035):
        v = P[np.unique(F)]; lo, hi = v.min(0), v.max(0)
        if part is None:
            if min(abs(lo[2]), abs(hi[2])) > s.zM and lo[1] > .85 and hi[0] > .3: part = "mirror"+side(lo[2])
            elif (hi-lo).max() > 1.25: c = P[F].mean(1); part = np.where((c[:, 0] > s.xF) & (c[:, 1] < s.yB), "bumperF", np.where((c[:, 0] < s.xR) & (c[:, 1] < s.yB), "bumperR", "body")).astype(object)
            else:
                d, i = s.tree.query(v); part = "body"
                if np.median(d) < reach: q, n = np.unique(s.nm[i].astype(str), return_counts=True); part = q[n.argmax()]
                elif lo[0] > s.xF and hi[1] < s.yB: part = "bumperF"
                elif hi[0] < s.xR and hi[1] < s.yB: part = "bumperR"
        s.S.add(P, N, F, mat, part)
def pieces(P, F):
    l = comps(P, F)
    for i in np.unique(l): f = F[l == i]; v = P[f].reshape(-1, 3); yield f, v.min(0), v.max(0)
def wheel_of(o, test, mats, W, R=None): # the right front wheel, moved to its own hub
    p = [q for q in o if test(q)]; v = np.concatenate([q[2] for q in p if mats.get(q[1]) == TIRE]); c = (v.min(0)+v.max(0))/2
    for nm, m, P, N, F in p:
        if mats.get(m) is not None: W.add(P-c, N, F, mats[m], "wheel")
    return c, (v[:, 1].max()-v[:, 1].min())/2
def plates(S, car, spots, rt): # number plates stand a finger's width off the body behind them
    for sg, y, part, *z0 in spots:
        z0 = z0[0] if z0 else 0; x = max(first(rt, (sg*4, y+dy, z+z0), (-sg, 0, 0)) for z in (-.22, -.1, 0, .1, .22) for dy in (-.045, 0, .045)); x = sg*(x+.012); w, h = .26, .055; P = np.array([(x, y-h, -w), (x, y-h, w), (x, y+h, w), (x, y+h, -w)])+[0, 0, z0]; F = np.array([[0, 2, 1], [0, 3, 2]] if sg > 0 else [[0, 1, 2], [0, 2, 3]]); S.add(P, np.tile([sg, 0, 0.], (4, 1)), F, PLATE, part)
        b = box((x-sg*.009, y, z0), (.007, h+.008, w+.008)); S.add(*b, BLACK, part)
def first(rt, o, d): t = float(np.asarray(rt.sc.run(np.float32([o]), np.float32([d]), query="DISTANCE"))[0]); return 4-t if t < 9 else -9
def badge(lo, hi, w=.24): c = (lo+hi)/2; d = hi-lo; return abs(c[2]) < .035 and d[2] < w and d[1] < .2 and .02 < max(d) and abs(c[0]) > 1.6
RAZOR = dict(chrome=CHROME, black_plastic=BLACK, metal=RIM, metal_dark=STEEL, sits_leather=SEAT, interior=INTER, panel=INNER, brakelights_red=TAIL, front_lamps=HEAD, blinker_lamps=AMBER, back_blinkers=AMBER, rearlights_white=CHROME, mirror_left=CHROME, mirror_right=CHROME, varnish=PAINT)
def razor(kind, o, spots, roof=None, shut=()):
    base = lambda m: m.split(".")[0]; W = Soup(); c, R = wheel_of(o, lambda q: "FR_wheel" in q[0], {**{m: i for m, i in ((q[1], RAZOR.get(base(q[1]))) for q in o)}, **{q[1]: TIRE for q in o if "rubber" in q[1]}, **{q[1]: None for q in o if base(q[1]) == "brakes"}}, W)
    r = np.concatenate([q[2] for q in o if "BR_wheel" in q[0]]); bx = (r[:, 0].min()+r[:, 0].max())/2; car = Car(kind, c[0]+R+.03, bx-R-.03, .95 if kind == "van" else .8); car.Wh = W; rest = []
    for nm, m, P, N, F in o:
        if "_wheel_" in nm and "driving" not in nm: continue
        if base(m) == "varnish" and "exterior" in nm: car.paint(P, N, F)
        else: rest.append((nm, base(m), P, N, F))
    car.seal()
    for nm, m, P, N, F in rest:
        for f, lo, hi in pieces(P, F):
            cx, cy, cz = (lo+hi)/2; d = hi-lo; s = side(cz); inside = "interior" in nm or "driving" in nm
            if m == "glass":
                if "backlights" in nm or "blinker" in nm: continue
                if "frontlights" in nm: car.piece(P, N, f, LENS, "lampF"+s)
                elif lo[1] > .8 and max(d) > .3: car.piece(P, N, f, GLASS, ("wshield" if cx > 0 else "rglass") if d[2] > .7 else ("winF" if cx > -.2 or kind == "van" else "winR")+s)
                elif abs(cx) > 1.5 and abs(cz) > .3: car.piece(P, N, f, LENS, "lampF"+s if cx > 0 else "lampR"+s)
                continue
            if not inside and kind == "van" and cx < -2.2 and max(d) < .16 and 1.05 < cy < 1.35 and abs(cz) > .2: continue
            if kind == "suv" and m == "metal" and lo[0] > 1.9 and hi[1] < .95: car.S.add(*box((2.05, .84, 0), (.006, .05, .058)), BLACK, "body")
            if kind == "suv" and not inside and lo[0] > 1.9 and .75 < lo[1] and hi[1] < .9 and -.08 < lo[2] and hi[2] < .08 and m == "black_plastic": continue # maker's shield and letters
            if not inside and badge(lo, hi) and not any(a < cy < b for a, b in shut): continue
            i = RAZOR.get(m, BLACK)
            if inside: i = {BLACK: INNER, PAINT: PAINT, RIM: STEEL}.get(i, i)
            if roof and i == BLACK and not inside and lo[1] > roof: i = GLOSS
            car.piece(P, N, f, i, "body" if inside or "lights" in nm or "lamps" in nm else None)
    return car, dict(axles=[round(float(c[0]), 3), round(float(bx), 3)], R=round(float(R), 3), tz=round(float(abs(c[2])), 3)), spots
def sedan(o):
    M = dict(mat_body=PAINT, mat_plastic=BLACK, mat_chrome=CHROME, mat_rubber=BLACK, mat_leather=SEAT, mat_salon=INTER, mat_inside_panel=INNER, mat_inside_gauges=LED, mat_bottom=INNER, mat_wheels=RIM, mat_tires=TIRE, mat_brakes=STEEL); W = Soup(); mid = lambda q: (q[2].min(0)+q[2].max(0))/2
    c, R = wheel_of(o, lambda q: ("Wheel" in q[0] and "Steering" not in q[0] or "BrakeDisk" in q[0]) and mid(q)[0] > 0 and mid(q)[2] > 0, M, W); r = mid(next(q for q in o if q[1] == "mat_tires" and mid(q)[0] < 0)); car = Car("sedan", c[0]+R+.03, r[0]-R-.03, .72); car.Wh = W; rest = []
    for nm, m, P, N, F in o:
        if "Wheel" in nm and "Steering" not in nm or "Brake" in nm: continue
        z = side((P[:, 2].min()+P[:, 2].max())/2); p = "hood" if "Hood" in nm else "tailgate" if "Trunk" in nm else "door"+nm[nm.index("Door")+4]+z if "Door" in nm else None
        if m == "mat_body": car.paint(P, N, F, part=p)
        else: q = dict(mat_bottom=(1500, .02), mat_salon=(6000, .006), mat_leather=(5000, .005), mat_inside_panel=(3000, .004), mat_inside_gauges=(600, .004), mat_rubber=(3000, .003), mat_plastic=(9000, .003), mat_chrome=(9000, .002), mat_lights=(3500, .002), mat_lights_glass=(2500, .002), mat_lights_glass2=(1500, .002)).get(m); share = len(F)/sum(len(a[4]) for a in o if a[1] == m and "Wheel" not in a[0]); rest.append((nm, m, P, N, thin(P, F, N, int(q[0]*share), q[1]) if q else F, p, z))
    car.seal()
    for nm, m, P, N, F, p, z in rest:
        for f, lo, hi in pieces(P, F):
            cx, cy, cz = (lo+hi)/2; d = hi-lo; s = side(cz); mirror = lo[1] > .85 and min(abs(lo[2]), abs(hi[2])) > .8 and cx > .3
            if m == "mat_glass":
                if cx > 1.4 and abs(cz) > .3: car.piece(P, N, f, LENS, "lampF"+s)
                elif mirror: car.piece(P, N, f, CHROME, "mirror"+s)
                else: car.piece(P, N, f, GLASS, ("wshield" if cx > 0 else "rglass") if d[2] > .7 else "win"+(p[4] if p else "F" if cx > -.1 else "R")+s)
            elif m == "mat_lights": car.piece(P, N, f, AMBER if mirror else HEAD if cx > 0 else TAIL, p or "body")
            elif m == "mat_lights_glass": car.piece(P, N, f, *((CHROME, "body") if cx > 0 else (REDLENS, "lampR"+s)))
            elif m == "mat_lights_glass2": car.piece(P, N, f, TAIL, p or "body")
            elif m == "mat_chrome" and badge(lo, hi): continue
            else: car.piece(P, N, f, M.get(m, BLACK), "mirror"+s if mirror else p or ("body" if m in ("mat_salon", "mat_leather", "mat_inside_panel", "mat_inside_gauges", "mat_bottom") else None))
    return car, dict(axles=[round(float(c[0]), 3), round(float(r[0]), 3)], R=round(float(R), 3), tz=round(float(c[2]), 3)), [(1, .47, "bumperF"), (-1, .79, "tailgate")]
REDLENS = 24
RED = 25
def truck(o, donor):
    num = lambda n: int(n.split("_")[1].split(".")[0]) if "_" in n else -1; W = Soup(); mid = lambda q: (q[2].min(0)+q[2].max(0))/2; hub = lambda q: 34 < num(q[0]) < 70
    c, R = wheel_of(o, lambda q: num(q[0]) in (60, 61, 62, 63, 40), {"Material.006": TIRE, "Material.007": RIM, "Material.010": STEEL}, W); rx = mid(next(q for q in o if num(q[0]) == 50))[0]; car = Car("trex", c[0]+R+.03, rx-R-.03, .9); car.Wh = W; rest = []
    for nm, m, P, N, F in o:
        k = num(nm)
        if hub([nm]): continue
        if k == 4:
            v = P[F].mean(1); f = (np.abs(v[:, 2]) < .69) & (v[:, 0] > 1.2) & (v[:, 1] > 1.0)  # the bonnet is one piece with the wings: cut it free
            for n, d in (((0, 0, 1), .66), ((0, 0, 1), -.66), ((1, 0, 0), 1.44), ((0, 1, 0), 1.06)): P, N, F = cut(P, N, F, n, d)
            v = P[F].mean(1); up = fnorm(P, F)[0][:, 1]; h = (np.abs(v[:, 2]) < .66) & (v[:, 0] > 1.44) & (v[:, 1] > 1.06); car.paint(P, N, F[h], part="hood"); car.paint(P, N, F[~h])
        else: rest.append((k, P, N, F))
    car.seal(); mats = {5: BLACK, 6: INNER, 7: BLACK, 9: BLACK, 10: BLACK, 11: BLACK, 13: GLOSS, 15: STEEL, 22: CHROME, 23: AMBER, 24: BLACK, 25: STEEL, 27: BLACK, 29: RED, 31: STEEL, 33: RED}
    for k, P, N, F in rest:
        if 16 <= k <= 21: F = thin(P, F, N, 1500 if k in (16, 17) else 800, .003, .0005); car.piece(P, N, F, LED if k == 16 else HEAD if k in (18, 20) else CHROME, "body"); continue
        if k in (13, 23) or k == 15 and P[F].mean((0, 1))[0] > 1: g = thin(P, F, N, 700, .003); i = AMBER if k == 23 else GLOSS; car.piece(P, N, g, i, "body"); car.piece(P, -N, g[:, ::-1], i, "body"); continue
        if k != 8: P, N, F = rough(P, F, {5: 8000, 7: 13000, 9: 5000, 24: 4500, 31: 900, 33: 1200, 29: 600, 25: 700}.get(k, 1500), .004)
        for f, lo, hi in pieces(P, F):
            cx, cy, cz = (lo+hi)/2; d = hi-lo; s = side(cz)
            if k == 8:
                if d[2] > .7: car.piece(P, N, f, GLASS, "wshield" if cx > 0 else "rglass")
                elif max(d) > .5: car.piece(P, N, f, GLASS, ("winF" if cx > .3 else "winR")+s)
                elif lo[1] > 1.2 and hi[0] > .7: car.piece(P, N, f, BLACK, "mirror"+s)
                else: car.piece(P, N, f, BLACK, None, .06)
            elif k == 14: f = outward(P, f, (0, .9, 0)); g = N if (N[f[:, 0]]*fnorm(P, f)[0]).sum() > 0 else -N; car.piece(P, g, f, *((LENS, "lampF"+s) if cx > 0 else (TAIL, "body")))
            elif k == 12: car.piece(P, N, f, HEAD, "bumperF")
            elif k == 7 and cx > 2.2 and cy < .75: car.piece(P, N, f, BLACK, "bumperF")
            elif k in (24, 25, 29, 31): car.piece(P, N, f, mats[k], "bumperF" if hi[1] < .95 and cx > 1.8 else "body")
            elif k == 9 and hi[0] < -2.4: car.piece(P, N, f, BLACK, "bumperR")
            else: car.piece(P, N, f, mats.get(k, BLACK))
    for nm, m, P, N, F in donor: # seats, dashboard and wheel
        if ("interior" in nm or "driving" in nm) and m != "varnish":
            P = P*[1, 1.03, 1.0]+[.27, .13, 0]; l = comps(P, F); far = np.full(l.max()+1, 9.); np.minimum.at(far, l, P[F[:, 0], 0]); F = F[far[l] > -.93]
            if len(F): car.piece(P, N, F, {BLACK: INNER, RIM: STEEL}.get(RAZOR.get(m, BLACK), RAZOR.get(m, BLACK)), "body")
    add = lambda g, m, p="body": car.S.add(*g, m, p)
    for s in (-1, 1): # sports bar over the bed
        add(tube(bend([(-1.12, 1.20, s*.80), (-1.16, 1.74, s*.66), (-1.16, 1.78, 0)], .12), .038), BLACK); add(tube(bend([(-1.18, 1.66, s*.68), (-1.75, 1.46, s*.755), (-2.12, 1.26, s*.80)], .3), .032), BLACK); add(box((-1.13, 1.29, s*.80), (.09, .02, .055)), BLACK); add(box((-2.12, 1.29, s*.80), (.08, .02, .05)), BLACK); add(box((.42, 1.80, s*.52), (.035, .035, .02)), BLACK)
    add(box((.44, 1.845, 0), (.045, .036, .56)), BLACK)
    for i in range(18): z = (i-8.5)*.06; add(box((.487, 1.845, z), (.004, .024, .025)), LED); add(box((.484, 1.845, z), (.004, .029, .029)), CHROME)
    return car, dict(axles=[round(float(c[0]), 3), round(float(rx), 3)], R=round(float(R), 3), tz=round(float(c[2]), 3)), [(1, .60, "bumperF"), (-1, .62, "bumperR")]
def tram(o):
    A = dict(Red_Hull=PAINT, Beige=CREAM, Beige_wbackface=CREAM, Silver=STEEL, Silver_wbackface=STEEL, Interior_Walls=INTER, White_Ceiling=CREAM, Ground=INNER, Ground__Wave=BLACK, Handles=STEEL, Control_Panel=INNER, Leather=SEAT, Red_Seat=RED, Blue_Seat=SEAT, White_Emission_Car=HEAD, Mirrors=CHROME, Yellow_Pantograph=STEEL, Inner_Plastic_Glass=CREAM, Material=CHROME); A["Material.005"] = PAINT
    S, W, X = Soup(), Soup(), []
    for nm, m, P, N, F in o:
        if m in ("material_0", "Blue_Sign"): continue # another town's numbers and signs
        if m == "Yellow_Pantograph": P = np.where(P[:, 1:2] > 3.2, P*[1, 2.28/2.43, 1]+[0, 3.2*(1-2.28/2.43), 0], P)
        if m in ("Handles", "Yellow_Pantograph", "Control_Panel"): P, N, F = rough(P, F, dict(Handles=130, Control_Panel=140).get(m, 1100), .02, 60)
        for f, lo, hi in pieces(P, F):
            c = (lo+hi)/2; d = hi-lo
            if m == "Black_Metal" and len(f) == 148: # a wheel
                if c[2] > 0: X.append((round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)))
                if c[2] > 0 and c[0] > 4: W.add(P-c, N, f, STEEL, "wheel")
            elif m == "Glass": f = outward(P, f, (c[0]*.8, 1.6, 0)); S.add(P, N if (N[f[:, 0]]*fnorm(P, f)[0]).sum() > 0 else -N, f, GLASS, "wshield" if c[0] > 6.4 else "rglass" if c[0] < -6.4 else f"win{side(c[2])}{int((c[0]+7)//1.6)}")
            else: S.add(P, N, f, A.get(m, BLACK), "body")
    X.sort(reverse=True); return types.SimpleNamespace(S=S, Wh=W, log={}), dict(axles=[x[0] for x in X], R=X[0][1], tz=X[0][2]), []
# ---------------------------------------------------------------- finish
def pack(nm, P, N, F, M, K, occ, names, extra):
    o = np.argsort(K[F[:, 0]], kind="stable"); F = F[o]; u, i = np.unique(F, return_inverse=True); rank = np.full(len(u), len(F)*3); np.minimum.at(rank, i.ravel(), np.arange(F.size)); q = np.argsort(rank); inv = np.empty(len(q), int); inv[q] = np.arange(len(q)); u = u[q]; F = inv[i.reshape(-1, 3)]; P, N, M, K, occ = P[u], N[u], M[u], K[u], occ[u]
    ranges = []; kf = K[F[:, 0]]
    for k in np.unique(kf): j = np.flatnonzero(kf == k); ranges.append([names[k], int(j[0])*3, len(j)*3])
    old = [r[0] for r in ranges]; K = np.array([old.index(names[k]) for k in range(len(names)) if names[k] in old])[np.searchsorted([k for k in range(len(names)) if names[k] in old], K)]
    s = float(np.abs(P).max())/32767; hdr = dict(name=nm, nv=len(P), ni=int(F.size), scale=s, parts=ranges, **extra); b = np.round(P/s).astype("<i2").tobytes()+np.round(N*127).astype(np.int8).tobytes()+M.astype(np.uint8).tobytes()+K.astype(np.uint8).tobytes()+np.round(np.clip(occ, 0, 1)*255).astype(np.uint8).tobytes(); b += b"\0"*(-len(b) % 4)+F.astype("<u4" if len(P) > 65535 else "<u2").tobytes(); return hdr, b+b"\0"*(-len(b) % 4)
def disc(R, z0, z1, r, n=11): # a wheel seen from far away
    a = np.arange(n)*2*np.pi/n; c = np.stack([np.cos(a), np.sin(a), a*0], 1); z = np.array([0, 0, 1.]); P = np.concatenate([c*R+z*z0, c*R+z*z1, c*R+z*z1, c*r+z*z1, c*r+z*z1, [z*(z1-.03)]]); N = np.concatenate([c, c, np.tile(z, (3*n+1, 1))]); F = []
    for i in range(n): j = (i+1) % n; F += [[i, j, n+j], [i, n+j, n+i], [2*n+i, 2*n+j, 3*n+j], [2*n+i, 3*n+j, 3*n+i], [4*n+i, 4*n+j, 5*n]]
    return P, N, np.array(F), np.repeat([TIRE, RIM], [4*n, n+1])
SEE = {GLASS, LENS, REDLENS}
def build(kind, cache):
    o = load(kind, cache); plan = PLAN[kind]
    car, extra, spots = truck(o, load("suv", cache)) if kind == "trex" else sedan(o) if kind == "sedan" else tram(o) if kind == "tram" else razor(kind, o, *plan["razor"])
    P, N, F, M, K = car.S.get(); solid = ~np.isin(M, list(SEE)); rt = RT(P, F[solid]); plates(car.S, car, spots, rt)
    if kind == "trex":
        for t, h, y, sg, part, m in (("MALVERO", .085, 1.075, 1, "body", CHROME), ("TREX", .17, 1.03, -1, "tailgate", BLACK)):
            x = first(rt, (sg*4, y, .02), (-sg, 0, 0)); car.S.add(*letters(t, h, sg*(x+.014), y, .014, sg), m, part)
    P, N, F, M, K = car.S.get(); wP, wN, wF, wM, _ = car.Wh.get(); names = sorted(set(K)); names = [n for n in names]+["wheel"]; K = np.array([names.index(k) for k in K]); W, L = float(np.abs(P[:, 2]).max()), float(P[:, 0].max()-P[:, 0].min())
    v = P[np.unique(F[~np.isin(K, [names.index(n) for n in names if n.startswith("mirror")])])]; extra = dict(extra, L=round(L, 2), W=round(2*float(np.quantile(np.abs(v[v[:, 1] < .8, 2]), .998)), 2), H=3.2 if kind == "tram" else round(float(P[:, 1].max()), 2)); print(kind, "raw", len(F), "wheel", len(wF), extra, {k: round(float(a), 2) for k, a in car.log.items()}, flush=True)
    inside = np.isin(M, [INTER, INNER, SEAT]) & (K == names.index("body")); out = []; full = tidy(P, N, F, M, K); wfull = tidy(wP, wN, wF, wM, np.full(len(wF), names.index("wheel"))); occ_rt = RT(P, F[~np.isin(M, list(SEE))]); wrt = RT(wP, wF); full += (shade(full[0], full[1], occ_rt),)
    p, n, f, m, k, oc = full; op = ~np.isin(m[f[:, 0]], list(SEE)); kf = k[f[:, 0]]; ok = ~op # drop what nobody can see, even with the doors off
    for i in np.unique(kf[op]): j = op & (kf == i); ok[j] = seen(p, f[j], RT(p, f[j]))
    full = (p, n, f[ok], m, k, oc); shut = ~np.isin(m[f[:, 0]], [INTER, SEAT, LENS, REDLENS]); f1 = f[shut & ok]; f1 = f1[seen(p, f1, RT(p, f1), -.35)]; print("  hidden", len(f), "->", ok.sum(), "shut", len(f1), flush=True)
    for lv, (nb, nw, err) in plan["lod"].items():
        p, n, f, m, k, oc = full; far = lv[-1] in "12"
        if far: # shut, with dark windows
            f = f1; l = comps(p, f); lo = np.full((l.max()+1, 3), 99.); hi = -lo; [(np.minimum.at(lo, l, p[f[:, i]]), np.maximum.at(hi, l, p[f[:, i]])) for i in range(3)]; big = (hi-lo).max(1) > (.05 if lv[-1] == "1" else .2); f = f[big[l]]
        keep = m[f[:, 0]] == PLATE; fm = m[f[:, 0]]
        if lv[-1] == "2": # far away: one closed skin per material
            to = np.arange(32); to[[STEEL, INNER, TIRE]] = BLACK; to[RIM] = CHROME; to[[HEAD, LED]] = LENS; to[[AMBER, RED]] = TAIL; fm = to[fm]; ar = np.bincount(fm, fnorm(p, f)[1], minlength=32); q = [(*rough(p, f[fm == i], max(30, int(nb*ar[i]/ar.sum())), err, 60), i) for i in (PAINT, GLASS, BLACK, GLOSS, TAIL, CHROME, LENS) if ar[i] > .004]; n0 = np.cumsum([0]+[len(a[0]) for a in q])
            p, n, m = np.concatenate([a[0] for a in q]), np.concatenate([a[1] for a in q]), np.concatenate([np.full(len(a[0]), a[3]) for a in q]); g = np.concatenate([a[2]+b for a, b in zip(q, n0)]); p, n, g, m, k = tidy(p, n, g, m[g[:, 0]], np.full(len(g), names.index("body")))
        else: g = np.concatenate([thin(p, f[fm == PAINT], n, nb[0], err, .5, occ=oc), thin(p, f[~keep & (fm != PAINT)], n, nb[1], err, .3, occ=oc), f[keep]])
        q = (p, n, g, m, k)
        if plan.get("dent") and not far: q = refine(*q, plan["dent"], [PAINT], plan.get("round", True))
        p, n, g, m, k = q; u, i = np.unique(g, return_inverse=True); p, n, g, m, k = p[u], n[u], i.reshape(-1, 3), m[u], k[u]; occ = shade(p, n, occ_rt); w, nw_ = weld(p); e = w[np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]])]
        for _ in range(2): av = np.bincount(e.ravel(), occ[np.concatenate([g[:, [1, 0]], g[:, [2, 1]], g[:, [0, 2]]])].ravel(), minlength=nw_)/np.maximum(1, np.bincount(e.ravel(), minlength=nw_)); occ = np.where(occ < av[w]-.22, av[w], occ) # a point sunk into its own surface is not in the dark
        y = np.flatnonzero(m == PLATE)
        if len(y): c = {j: p[y[k[y] == j], 1].mean() for j in set(k[y])}; occ[y] = [float(p[i, 1] > c[k[i]]) for i in y]
        wp, wn, wf, wm, wk = wfull; wf = thin(wp, wf, wn, nw, max(err, .002)) if kind != "trex" else wf;
        if kind == "trex": t = wm[wf[:, 0]] == TIRE; q = [(*rough(wp, wf[a], b, .010 if lv[-1] == "l" else .004), i) for a, b, i in ((t, int(nw*.62), TIRE), (wm[wf[:, 0]] == RIM, int(nw*.32), RIM), (wm[wf[:, 0]] == STEEL, int(nw*.06), STEEL))]; n0 = np.cumsum([0]+[len(a[0]) for a in q]); wf = np.concatenate([a[2]+b for a, b in zip(q, n0)]); wm = np.concatenate([np.full(len(a[0]), a[3]) for a in q]); wp, wn = (np.concatenate([a[i] for a in q]) for i in (0, 1)); wk = np.full(len(wp), names.index("wheel")); wp, wn, wf, wm, wk = tidy(wp, wn, wf, wm[wf[:, 0]], wk[wf[:, 0]])
        if lv[-1] == "2": wp, wn, wf, wm = disc(extra["R"], wp[wm == TIRE, 2].min(), wp[wm == TIRE, 2].max(), np.abs(wp[wm == RIM, 1]).max()); wk = np.full(len(wp), names.index("wheel"))
        a = wm == TIRE; wo = shade(wp, wn, wrt, far=.25)
        P2, N2, F2, M2, K2, O2 = (np.concatenate(x) for x in ((p, wp), (n, wn), (g, wf+len(p)), (m, wm), (k, wk), (occ, wo))); h, b = pack(lv, P2, N2, F2, M2, K2, O2, names, extra); out.append((h, b)); print(" ", lv, "verts", h["nv"], "body", len(g), "wheel", len(wf), len(b)//1024, "KB", {r[0]: r[2]//3 for r in h["parts"]}, flush=True)
    return out
PLAN = dict(
    trex=dict(dent=.13, round=False, lod=dict(trex=((36000, 34000), 11000, .0015), trexl=((26000, 15000), 6000, .003))),
    sedan=dict(dent=.3, round=False, lod=dict(sedan=((26000, 16000), 3000, .004), sedan1=((6500, 3500), 500, .02), sedan2=(2000, 90, .03))),
    hatch=dict(dent=.17, razor=([(1, .44, "bumperF"), (-1, .80, "tailgate")], 1.0), lod=dict(hatch=((30000, 30000), 3000, .0004), hatch1=((3800, 3600), 450, .015), hatch2=(2000, 90, .03))),
    suv=dict(dent=.17, razor=([(1, .60, "bumperF"), (-1, .90, "tailgate")],), lod=dict(suv=((30000, 30000), 3000, .0004), suv1=((3800, 3600), 450, .015), suv2=(2000, 90, .03))),
    tram=dict(dent=.4, round=False, lod=dict(tram=((6000, 17000), 296, .004), tram1=((1600, 5000), 148, .03))),
    van=dict(dent=.2, razor=([(1, .52, "bumperF"), (-1, .87, "tailgate", -.415)],), lod=dict(van=((30000, 30000), 3000, .0004), van1=((3800, 3600), 450, .015), van2=(2000, 90, .03))))
if __name__ == "__main__":
    out = sys.argv[1]; kinds = sys.argv[2:] or list(PLAN); os.makedirs(out, exist_ok=True); H, B = [], []
    with ThreadPoolExecutor(3) as ex: list(ex.map(lambda k: load(k, out), set(kinds+["suv"])))
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        for q in ex.map(build, kinds, [out]*len(kinds)): H += [h for h, _ in q]; B += [b for _, b in q]
    old = gzip.decompress(open(HERE+"/../assets/models.bin.gz", "rb").read()); n = struct.unpack_from("<I", old)[0]; J = json.loads(old[4:4+n]); mine = {h["name"] for h in H}
    for i, h in enumerate(J): # everything this script does not make stays as it is
        if h["name"] not in mine: e = J[i+1]["off"] if i+1 < len(J) else len(old)-4-n; H.append(h); B.append(old[4+n+h["off"]:4+n+e])
    off = 0
    for h, b in zip(H, B): h["off"] = off; off += len(b)
    j = json.dumps(H, separators=(",", ":")).encode(); j += b" "*(-len(j) % 4); z = gzip.compress(struct.pack("<I", len(j))+j+b"".join(B), 9); open(out+"/models.bin.gz", "wb").write(z); print("models gz", len(z)//1024, "KB")
