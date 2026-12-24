"""Sculpt vehicles and people as signed distance fields and mesh them. All shapes are original designs. Runs on a CI runner."""
import gzip, json, math, os, struct, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage
from skimage.measure import marching_cubes
import meshoptimizer
from PIL import Image, ImageDraw, ImageFont
OUT = sys.argv[1]; ERR = [.0009]   # how far a simplified surface may stray, in metres
PAINT, GLASS, BLACK, CHROME, HEAD, TAIL, TIRE, RIM, INTER, INNER, AMBER, PLATE, LED, ACCENT, SKIN, SHIRT, PANTS, SHOE, HAIR = range(19)
def smax(a, b, k): h = np.maximum(k-np.abs(a-b), 0)/k; return np.maximum(a, b)+h*h*k*.25
def smin(a, b, k): return -smax(-a, -b, k)
def fillet(v, n=6):
    """polygon with a corner radius per vertex: [(x, y, r)] -> dense polygon"""
    o = []; m = len(v)
    for i in range(m):
        p, c, q = np.array(v[i-1][:2], float), np.array(v[i][:2], float), np.array(v[(i+1) % m][:2], float); r = v[i][2] if len(v[i]) > 2 else 0
        a, b = p-c, q-c; la, lb = np.hypot(*a), np.hypot(*b); t = min(r, la*.48, lb*.48)
        if t < 1e-3: o.append(c); continue
        A, B = c+a/la*t, c+b/lb*t
        for k in range(n+1): s = k/n; o.append(A*(1-s)**2+2*c*s*(1-s)+B*s*s)
    return np.array(o)
def poly(px, py, v):
    """signed distance to a 2D polygon, evaluated on broadcastable grids"""
    px, py = np.broadcast_arrays(px, py); d = np.full(px.shape, 1e9, np.float32); s = np.ones(px.shape, np.float32); n = len(v)
    for i in range(n):
        a, b = v[i], v[i-1]; ex, ey = b[0]-a[0], b[1]-a[1]; wx, wy = px-a[0], py-a[1]; t = np.clip((wx*ex+wy*ey)/(ex*ex+ey*ey+1e-12), 0, 1); d = np.minimum(d, (wx-ex*t)**2+(wy-ey*t)**2)
        c1, c2, c3 = py >= a[1], py < b[1], ex*wy > ey*wx; s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s*np.sqrt(d)
class Grid:
    def __init__(s, lo, hi, h):
        s.lo = np.array(lo, float); s.h = h; s.n = np.ceil((np.array(hi)-s.lo)/h).astype(int)+1
        ax = [np.float32(s.lo[i]+np.arange(s.n[i])*h) for i in range(3)]; s.x, s.y, s.z = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :]; s.az = np.abs(s.z)
    def box(s, c, b, r=.0):
        q = [np.abs(a-c[i])-b[i]+r for i, a in enumerate((s.x, s.y, s.z))]; return np.sqrt(np.maximum(q[0], 0)**2+np.maximum(q[1], 0)**2+np.maximum(q[2], 0)**2)+np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0)-r
    def sbox(s, c, b, r=.0):  # mirrored in z
        q = [np.abs(s.x-c[0])-b[0]+r, np.abs(s.y-c[1])-b[1]+r, np.abs(s.az-c[2])-b[2]+r]; return np.sqrt(np.maximum(q[0], 0)**2+np.maximum(q[1], 0)**2+np.maximum(q[2], 0)**2)+np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0)-r
    def cap(s, a, b, r, r2=None):
        a, b = np.array(a, float), np.array(b, float); d = b-a; px, py, pz = s.x-a[0], s.y-a[1], s.z-a[2]; t = np.clip((px*d[0]+py*d[1]+pz*d[2])/(d@d+1e-12), 0, 1); return np.sqrt((px-d[0]*t)**2+(py-d[1]*t)**2+(pz-d[2]*t)**2)-(r if r2 is None else r+(r2-r)*t)
    def ell(s, c, r): k = [(a-c[i])/r[i] for i, a in enumerate((s.x, s.y, s.z))]; q = np.sqrt(k[0]**2+k[1]**2+k[2]**2); return (q-1)*min(r)
def text2d(word, height, bold="Bold"):
    f = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans-{bold}.ttf", 96); im = Image.new("L", (int(f.getlength(word))+40, 140)); ImageDraw.Draw(im).text((20, 10), word, font=f, fill=255); a = np.asarray(im) > 127; k = height/70
    d = (ndimage.distance_transform_edt(~a)-ndimage.distance_transform_edt(a))*k; w = a.shape[1]*k; ys = np.nonzero(a.any(1))[0]; cy = (ys[0]+ys[-1])/2
    return lambda u, v: ndimage.map_coordinates(d, [np.clip(cy-v/k, 0, a.shape[0]-1), np.clip((u+w/2)/k, 0, a.shape[1]-1)], order=1, mode="nearest").astype(np.float32)
def split_long(V, F, L):
    for _ in range(9):
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(-1); ln = np.linalg.norm(V[U[:, 0]]-V[U[:, 1]], axis=1); m = len(F); fe = np.stack([inv[:m], inv[m:2*m], inv[2*m:]], 1)
        lf = ln[fe]; big = lf.argmax(1); pick = np.zeros(len(U), bool); cand = np.where(lf.max(1) > L)[0]
        if not len(cand): break
        pick[fe[cand, big[cand]]] = True; new = np.full(len(U), -1); k = np.where(pick)[0]; new[k] = len(V)+np.arange(len(k)); V = np.concatenate([V, (V[U[k, 0]]+V[U[k, 1]])/2])
        out = []; sp = pick[fe]; c = sp.sum(1); out.append(F[c == 0])
        for r in range(3):
            i = np.where((c >= 1) & np.where(sp, lf, -1).argmax(1).__eq__(r))[0]; f = np.roll(F[i], -r, 1); mid = new[fe[i, r]]; out += [np.stack([f[:, 0], mid, f[:, 2]], 1), np.stack([mid, f[:, 1], f[:, 2]], 1)]
        F = np.concatenate(out)
    return V, F
def mesh(g, d, mat, tris=None, inner=None, ext=None, maxedge=None, crease=.80, sharp=(), reach=1.5):
    """field -> (positions, normals, material, faces); vertices are pulled back onto the surface, normals come from the field"""
    d = np.broadcast_to(d, g.n).astype(np.float32); ins = d < 0
    if not ins.any(): return None
    lo = [max(0, np.nonzero(ins.any(tuple(j for j in range(3) if j != i)))[0][0]-3) for i in range(3)]; hi = [np.nonzero(ins.any(tuple(j for j in range(3) if j != i)))[0][-1]+4 for i in range(3)]
    c = np.pad(d[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1, constant_values=g.h*2); V, F, _, _ = marching_cubes(c, 0.0); F = F[:, ::-1]; sm = lambda a, p: ndimage.map_coordinates(a, p.T, order=1, mode="nearest"); org = np.array(lo)-1.
    def at(q, p): return ndimage.map_coordinates(q, np.where(np.array(q.shape) == 1, 0, p+org).T, order=1, mode="nearest")
    def snap(V, r=.75):  # marching cubes chamfers edges: slide those vertices onto the line where both surfaces meet
        V = V.astype(float)
        for pair in sharp:
            k = np.where((np.abs(at(pair[0], V)) < r*g.h) & (np.abs(at(pair[1], V)) < r*g.h))[0]
            if not len(k): continue
            P0 = V[k]; Q = P0.copy()
            for _ in range(5):
                for q in pair: m_ = np.stack([at(q, Q+e)-at(q, Q-e) for e in np.eye(3)*.5], 1)/g.h; Q -= m_*(at(q, Q)/((m_**2).sum(1)+1e-6)/g.h)[:, None]
            far = np.linalg.norm(Q-P0, axis=1) > 1.8*r; Q[far] = P0[far]; V[k] = Q
        return V
    V = snap(V)
    if tris and len(F) > tris:
        V = np.ascontiguousarray(V, np.float32); o = np.zeros(F.size, np.uint32); k = meshoptimizer.simplify(o, np.ascontiguousarray(F, np.uint32).ravel(), V, target_index_count=int(tris*.35)*3, target_error=ERR[0]/g.h, options=meshoptimizer.SIMPLIFY_ERROR_ABSOLUTE); u, F = np.unique(o[:k], return_inverse=True); V, F = V[u].astype(float), F.reshape(-1, 3)
    if maxedge: V, F = split_long(V.astype(float), F, maxedge/g.h)
    cs = c; G = [ndimage.gaussian_filter(q, .7) for q in np.gradient(c, g.h)]
    for _ in range(3): n = np.stack([sm(q, V) for q in G], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-9; V = V-n*(np.clip(sm(cs, V), -g.h, g.h)/g.h)[:, None]*.8
    V = snap(V, reach)
    unit = lambda gr, p: (lambda s: s/(np.linalg.norm(s, axis=1, keepdims=True)+1e-9))(np.stack([sm(q, p) for q in gr], 1)); n = unit(G, V)
    fn = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); ar = np.linalg.norm(fn, axis=1); ok = ar > 1e-7; F, fn = F[ok], fn[ok]/ar[ok][:, None]
    if (fn*n[F].mean(1)).sum(1).mean() < 0: F = F[:, ::-1]; fn = -fn
    cn = n[F]; bad = (cn*fn[:, None]).sum(-1) < crease
    if bad.any():  # at an edge take the field's normal from this face's own side; the flat normal only where even that disagrees
        P = V[F]; e = np.linalg.norm(P-np.roll(P, 1, 1), axis=2).max(1); thin = ar[ok]/(e*e+1e-9) < .12; i, j = np.nonzero(bad); own = P[i, j]*.6+P[i].mean(1)*.4
        s = unit(G, own); off = ((s*fn[i]).sum(1) < .55) & ~thin[i]; s[off] = fn[i][off]; cn[i, j] = s
    if ext is not None:  # panels shade like the uncut body, so the light runs across the joints
        X = np.pad(np.broadcast_to(ext, g.n)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1, mode="edge").astype(np.float32); X = [ndimage.gaussian_filter(q, .8) for q in np.gradient(X, g.h)]
        P = V[F]; own = (P*.75+P.mean(1)[:, None]*.25).reshape(-1, 3); s = unit(X, own).reshape(-1, 3, 3); a = (s*fn[:, None]).sum(-1); e = np.linalg.norm(P-np.roll(P, 1, 1), axis=2).max(1); thin = (ar[ok]/(e*e+1e-9) < .12)[:, None]; b = (cn*s).sum(-1)
        k = (a > .80) | (thin & (b > .3)); cn[k] = s[k]; k = (a < -.80) | (thin & (b < -.3)); cn[k] = -s[k]
    W = (V-1+np.array(lo))*g.h+g.lo
    m = np.full(len(V), mat)
    if inner is not None: e = np.broadcast_to(ext, g.n)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]; m = np.where(sm(np.pad(e, 1, mode="edge"), V) < -.022, inner, mat)
    fm = np.sort(m[F], 1)[:, 1]; key = np.concatenate([F.reshape(-1, 1), np.round(cn.reshape(-1, 3)*40).astype(int), np.repeat(fm, 3)[:, None]], 1); U, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return W[U[:, 0]].astype(np.float32), cn.reshape(-1, 3)[ix].astype(np.float32), U[:, 4].astype(np.uint8), inv.reshape(-1, 3)
def shade(g, occ, r, ks=(.025, .06, .14, .30)):
    """append baked sky occlusion: how much of the space in front of each vertex is filled by other parts"""
    if r is None: return None
    P, N, M, F = r[:4]; o = np.zeros(len(P)); at = lambda q: ndimage.map_coordinates(occ, ((q-g.lo)/g.h).T, order=1, mode="constant", cval=1.)
    for k, w in zip(ks, (.15, .25, .32, .28)): o += w*np.clip((k-at(P+N*k))/k, 0, 1)
    return P, N, M, F, np.clip(1-1.12*o, .06, 1)
SK = dict(x=2.8, y=2.1, z=1.05, yf=1.4)
def skin(g, S, hull, regs, wins):
    """distance fields of joints, lamps and trim plus pressed-line slopes, seen from the side, above, the front and the back"""
    H_ = np.broadcast_to(hull, g.n).astype(np.float32); half = np.argmin(np.abs(g.z.ravel())); hz = H_[:, :, half:]; zs = g.z.ravel()[half:]; xs, ys = g.x.ravel(), g.y.ravel()
    def last(a, c, miss):  # outermost crossing along the last axis
        ins = a < 0; k = a.shape[-1]-1-np.argmax(ins[..., ::-1], -1); k1 = np.minimum(k+1, a.shape[-1]-1); v0, v1 = np.take_along_axis(a, k[..., None], -1)[..., 0], np.take_along_axis(a, k1[..., None], -1)[..., 0]; t = np.clip(v0/(v0-v1-1e-9), 0, 1); return np.where(ins.any(-1), c[k]*(1-t)+c[k1]*t, miss).astype(np.float32)
    def tap(m, a, b, ca, cb): return ndimage.map_coordinates(m, [np.clip((a-ca[0])/g.h, 0, len(ca)-1), np.clip((b-cb[0])/g.h, 0, len(cb)-1)], order=1, mode="nearest")
    W = S["W"]/2; dz = last(hz, zs, W*.9); dy = last(np.swapaxes(hz, 1, 2), ys, .5); fx = last(np.transpose(hz, (1, 2, 0)), xs, S["L"]/2); rx = last(np.transpose(hz, (1, 2, 0))[..., ::-1], xs[::-1], -S["L"]/2)
    grid = lambda w, h, U, V: np.meshgrid((np.arange(w)+.5)/w*U, (np.arange(h)+.5)/h*V)
    X, Y = grid(1024, 384, 2*SK["x"], SK["y"]); X = X-SK["x"]; views = [(X, Y, tap(dz, X, Y, xs, ys), 2*SK["x"]/1024, SK["y"]/384)]
    X, Z = grid(1024, 192, 2*SK["x"], SK["z"]); X = X-SK["x"]; views.append((X, tap(dy, X, Z, xs, zs), Z, 2*SK["x"]/1024, SK["z"]/192))
    Z, Y = grid(512, 448, SK["z"], SK["yf"]); views += [(tap(q, Y, Z, ys, zs), Y, Z, SK["z"]/512, SK["yf"]/448) for q in (fx, rx)]
    fld = lambda q: (lambda x, y, z: ndimage.map_coordinates(np.broadcast_to(q, g.n).astype(np.float32), [np.clip((a-o)/g.h, 0, n-1) for a, o, n in zip((x, y, z), g.lo, g.n)], order=1, mode="nearest"))
    L = {HEAD: [], TAIL: [], LED: [], BLACK: []}
    for nm, reg, m, off, t in S.get("lights", []):
        if m in L: L[m].append(reg if m != BLACK else (lambda x, y, z, r=reg: r(x, y, z)-.022))
    L[BLACK] += S.get("trim", [])
    if wins is not None: w_ = fld(wins); gate = S["belt"]-.012; L[BLACK].append(lambda x, y, z: np.maximum(w_(x, y, z)-S.get("frame", .022)-.012, gate-y))
    mn = lambda fs, p: np.minimum.reduce([np.broadcast_to(f(*p), p[0].shape) for f in fs]) if fs else np.full(p[0].shape, 1.); out = []
    qs = [fld(q) for q, _ in regs.values()]+S.get("seams", []); rel = S.get("relief", lambda x, y, z: 0*x)
    for i, (x, y, z, du, dv) in enumerate(views):
        p = (x, y, z); gap = np.minimum.reduce([np.abs(np.broadcast_to(f(*p), x.shape)) for f in qs]); h = rel(*p)-.0032*np.clip(1-gap/.011, 0, 1)**1.5; gu, gv = np.gradient(ndimage.gaussian_filter(h, .8), axis=1)/du, np.gradient(ndimage.gaussian_filter(h, .8), axis=0)/dv
        sd = lambda q: np.clip(.5-q/.10, 0, 1); lamp = mn(L[HEAD]+L[TAIL], p); out.append(np.stack([np.clip(gap/.05, 0, 1), sd(lamp), sd(mn(L[BLACK], p)), sd(mn(L[LED], p)), np.clip(gu*.7+.5, 0, 1), np.clip(gv*.7+.5, 0, 1)], -1))
    A = np.concatenate([out[0], out[1], np.concatenate(out[2:], 1)], 0); return (np.concatenate([A[..., :3], A[..., 3:]], 1)*255+.5).astype(np.uint8)
def wheel(R, w, rim, spokes, tread=True, tris=5200, style=0):
    g = Grid((-R-.03, -R-.03, -w/2-.03), (R+.03, R+.03, w/2+.03), .0085); r = np.hypot(g.x, g.y); a = np.arctan2(g.y, g.x); z = g.z
    prof = np.sqrt(np.maximum(np.abs(z)-w/2+.05, 0)**2+np.maximum(r-R+.05, 0)**2)-.05; t = np.maximum(prof, rim+.012-r)
    if tread:
        q = (a*R/.085+np.sign(z)*np.abs(z)*4) % 1; cut = np.maximum(np.minimum(np.abs(q-.5)-.13, 1)*.085, (R-.016)-r); cut = np.maximum(cut, .025-np.abs(np.abs(z)-w*.18)*0-np.abs(z)+0*r); t = np.maximum(t, -np.minimum(cut, np.maximum(np.abs(np.abs(z)-w*.19)-.007, R-.014-r)))
    k = 2*math.pi/spokes; b = (a+k/2) % k-k/2; face = w/2-.035-.05*np.clip(1-r/rim, 0, 1); lip = np.maximum(np.maximum(r-rim-.012, rim-.022-r), np.abs(z)-w/2+.012)
    if style == 0:  # split spokes, machined flat face
        fork = np.clip((r-rim*.42)/(rim*.58), 0, 1); arm = np.abs(np.abs(b)*r-.034*fork-.006)-(.017-.005*fork); sp = np.maximum(arm, np.abs(z-face+.026)-.026); sp = smax(sp, z-face+.004*np.clip(arm/.01+1, 0, 1), .004)
    else: fork = np.clip((r-rim*.5)/(rim*.5), 0, 1); sp = np.maximum(np.abs(np.abs(b)*r-.018*fork)-(.021-.006*fork+.012*(1-r/rim)), np.abs(z-face+.022)-.022)
    sp = np.maximum(sp, r-rim); hub = np.maximum(r-.058, np.abs(z-face+.018)-.026); ln = np.hypot(g.x-0, g.y-0); nut = np.maximum(np.hypot((((a+math.pi/5) % (2*math.pi/5))-math.pi/5)*.042, r-.042)-.0085, np.abs(z-face-.008)-.010); hub = np.maximum(hub, -np.maximum(np.hypot((((a+math.pi/5) % (2*math.pi/5))-math.pi/5)*.042, r-.042)-.012, face-.004-z))
    disc = np.maximum(np.maximum(r-rim*.80, .06-r), np.abs(z-.005)-.012); disc = np.maximum(disc, .0045-np.hypot((((a+math.pi/18) % (math.pi/9))-math.pi/18)*r, r-rim*.62)); barrel = np.maximum(np.maximum(r-rim-.004, rim-.012-r), np.abs(z)-w/2+.03); cal = np.maximum.reduce(np.broadcast_arrays(r-rim*.86, rim*.46-r, np.abs(a-2.6)-.42, np.abs(z-.012)-.034))
    back = np.maximum(r-rim*.98, np.abs(z+w/2-.05)-.01); occ = np.broadcast_to(np.minimum.reduce(np.broadcast_arrays(t, sp, lip, hub, disc, barrel, back)), g.n).astype(np.float32); ks = (.012, .03, .06, .10)
    q = [("wheel", mesh(g, t, TIRE, tris)), ("wheel", mesh(g, smin(np.minimum(sp, lip), hub, .010), RIM, tris*.95)), ("wheel", mesh(g, disc, CHROME, tris*.16)), ("wheel", mesh(g, np.minimum(barrel, back), BLACK, tris*.10))]
    if tread: q += [("wheel", mesh(g, nut, CHROME, 320)), ("wheel", mesh(g, cal, ACCENT, 260))]
    return [(n, shade(g, occ, m, ks)) for n, m in q]
def vehicle(S):
    ERR[0] = S.get("err", .0009); h = S["h"]; L, W, H = S["L"], S["W"]/2, S["H"]; g = Grid((-L/2-.12, .05, -W-.24), (L/2+.12, H+.14, W+.24), h); x, y, z, az = g.x, g.y, g.z, g.az; D = S.get("detail", 1); T = S["tris"]
    bow = S.get("bow", .10); side = poly(x+bow*(az/W)**2*np.sign(x)*(np.abs(x) > L*.33), y, fillet(S["side"])) if False else poly(x, y, fillet(S["side"]))
    top = poly(x, az, fillet(S["top"]+[(p[0], -.6) for p in (S["top"][-1], S["top"][0])])); sec = poly(az, y, fillet(S["sec"]+[(-.6, S["sec"][-1][1]), (-.6, S["sec"][0][1])]))
    body = smax(smax(side, top, S.get("k1", .07)), sec, S.get("k2", .05)); ax_ = S["axles"]; R = S["R"]
    if S.get("crease"): cy, cd = S["crease"]; body = body+cd*np.exp(-((y-cy)/.05)**2)*(az > W*.6)*np.clip((L/2-.35-np.abs(x))*4, 0, 1)
    if S.get("mod"): body = S["mod"](body, x, y, az)
    wh = [np.hypot(x-a, y-R) for a in ax_]; fl = S.get("flare", .02)
    if fl:
        for q in wh: body = smin(body, smax(smax(q-R-.13, az-W-fl, .05), np.maximum(.3-az, S.get('flow', .30)-y), .03), .09)
    arch = np.minimum.reduce([np.maximum(q-R-.065, (W-.36)-az) for q in wh]); body = np.maximum(body, -arch); gh = None
    out = []; solid = [np.broadcast_to(np.minimum.reduce(np.broadcast_arrays(y-.02, *[np.maximum(q-R, np.abs(az-S['tz'])-S['ww']/2) for q in wh])), g.n).astype(np.float32)]
    def add(n, d, m, t, **k):
        if m != GLASS: solid[0] = np.minimum(solid[0], np.broadcast_to(d, g.n)).astype(np.float32)
        out.append((n, mesh(g, d, m, t, **k)))
    cavity = None; glass = []
    if S.get("cab"):
        cs = poly(x+S.get("wrap", .13)*(az/W)**2*np.where(x > S["cabmid"], 1, -.45), y, fillet(S["cab"])); ct = az-(S["cabz"][0]+(S["cabz"][1]-S["cabz"][0])*np.clip((y-S["cabz"][2])/(S["cabz"][3]-S["cabz"][2]), 0, 1.3)); gh = smax(cs, ct*.97, S.get("k3", .09))
        S["gh"] = gh; cavity = np.minimum(np.maximum(gh+.05, S["belt"]-.02-y), g.box(S["cabin"][0], S["cabin"][1], .06))
        win = []; belt = S["belt"]+.035
        for nm, v in S["win"].items(): win.append((nm, np.maximum(poly(x, y, fillet(v)), W*.5-az)))
        fs = S["cabmid"]; pz = S["cabz"]; zlim = az-(pz[0]-.075+(pz[1]-pz[0])*np.clip((y-pz[2])/(pz[3]-pz[2]), 0, 1)); front = np.maximum.reduce(np.broadcast_arrays(zlim, belt-y, y-(H-.115), fs+.12-x)); rear = np.maximum.reduce(np.broadcast_arrays(zlim, S.get("rbelt", belt)-y, y-(H-.13), x-(S["rearmid"])))
        win += [("wshield", front)]+([("rglass", rear)] if S.get("rear", True) else []); wins = np.minimum.reduce([np.broadcast_to(q, g.n) for _, q in win]); shell = np.maximum(np.maximum(gh, -(gh+.045)), y*0+S["belt"]-.05-y); full = smin(body, np.maximum(gh, S["belt"]-.05-y), .02)
        ext = np.minimum(body, gh)
        if S.get("solid"):  # far version: one closed hull, materials painted per face
            hull = smin(body, np.maximum(gh, S["belt"]-.05-y), .02); P_, N_, _, F_ = mesh(g, hull, PAINT, T); c = P_[F_].mean(1); at = lambda q: ndimage.map_coordinates(np.broadcast_to(q, g.n).astype(np.float32), ((c-g.lo)/g.h).T, order=1, mode="nearest"); fm = np.full(len(F_), PAINT); up = at(gh) < at(body)+.004; fm[(at(wins)-.03 < 0) & up & (c[:, 1] > S["belt"]-.02)] = BLACK; fm[(at(wins) < 0) & up & (c[:, 1] > S["belt"]+.01)] = GLASS
            fm[c[:, 1] < S["sill"]-.10 if "sill" in S else c[:, 1] < .27] = BLACK; U, ix, inv = np.unique(np.stack([F_.ravel(), np.repeat(fm, 3)], 1), axis=0, return_index=True, return_inverse=True); hullm = (P_[U[:, 0]], N_[U[:, 0]], U[:, 1].astype(np.uint8), inv.reshape(-1, 3))
            occ = np.broadcast_to(np.minimum.reduce(np.broadcast_arrays(hull, y-.02, *[np.maximum(q-R, np.abs(az-S['tz'])-S['ww']/2) for q in wh])), g.n).astype(np.float32); hullm = shade(g, occ, hullm)
            return dict(parts=[("body", hullm)]+wheel(R, S["ww"], S["rim"], S["spokes"], False, S["wtris"], S.get("wstyle", 0)), axles=ax_, R=R, tz=S["tz"], L=L, W=S["W"], H=H)
        for nm, q in win:
            pane = np.maximum(np.maximum(gh+.006, -(gh+.006+1.9*g.h)), q)
            for sd, zz in ((("L", z), ("R", -z)) if nm not in ("wshield", "rglass") else (("", None),)): add(nm+sd, pane if zz is None else np.maximum(pane, zz), GLASS, T*(.05 if zz is not None else .09), maxedge=S.get("edge", .13)*2.6 if D else None, sharp=((gh+.006, q),), reach=.9)
        bw = S.get("frame", .022); trim = np.maximum(np.maximum(gh+.001, -(gh+.03)), np.maximum(wins-bw-.006, -(wins-.001))); shell = np.maximum(shell, -(wins-bw)); body = np.maximum(np.minimum(body, shell), -cavity); add("body", np.maximum(trim, S["belt"]-.0-y), BLACK, S.get("fine", T)*.09, sharp=((gh+.001, wins-bw-.006), (gh+.001, .001-wins)), reach=.6); frame = ((gh, wins-bw),)
    else: ext = body; frame = ()
    for b in S.get("cut", []): body = smax(body, -g.box(*b), .03)
    ext0 = body.copy(); regs = {}
    for nm, (kind, v, lim) in S.get("panels", {}).items():
        q = poly(x, y, fillet(v)) if kind == "side" else poly(x, az, fillet(v+[(p[0], -.6) for p in (v[-1], v[0])])); q = np.maximum(q, lim(x, y, az)) if lim else q; regs[nm] = (q, kind)
    rest = body; lit = [(nm, np.broadcast_to(reg(x, y, az), g.n), m, off, t) for nm, reg, m, off, t in S.get("lights", []) if m == BLACK]; seams = list(frame)
    for nm, (q, kind) in regs.items():
        p = np.maximum(body, q+.003); edge = [(body, q+.003)]; seams.append((body, q-.0025))
        for ln, lq, *_ in lit:
            if ln == nm: p = np.maximum(p, -np.maximum(lq-.0015, -(ext+.06))); edge.append((body, lq-.0015))
        rest = np.maximum(rest, -(q-.0025))
        for sd, zz in ((("L", z), ("R", -z)) if kind == "side" and nm.startswith("door") else (("", None),)): add(nm+sd, p if zz is None else np.maximum(p, zz), PAINT, T*S["ptris"].get(nm, .06), inner=INNER, ext=ext, maxedge=S.get("edge", .13) if D else None, sharp=edge)
    for nm, q, m, off, t in lit:  # (part, region, material, offset, share)
        d = np.maximum(ext-off, q); seams.append((body, q-.003)); rest = np.maximum(rest, -np.maximum(q-.003, -(ext+.06))); add(nm, d, m, T*t, ext=ext, sharp=((ext-off, q),))
    add("body", rest, PAINT, T*.42, inner=INNER, ext=ext, maxedge=S.get("edge", .13) if D else None, sharp=seams)
    for f in S.get("extra", []): 
        for nm, d, m, t, *sh in f(g, ext, S): add(nm, d, m, S.get("fine", T)*t, sharp=sh)
    if D and S.get("cab"):
        b = S["cabin"]; seats = 1e3; x0 = S["cabmid"]
        for sx in S["seats"]: seats = np.minimum(seats, smin(g.sbox((sx, .62, .38), (.25, .09, .24), .06), g.sbox((sx-.27+0*y, .95, .38), (.07, .34, .22), .06), .06)); seats = np.minimum(seats, g.sbox((sx-.30, 1.36, .38), (.05, .09, .13), .04))
        dash = smax(g.box((b[0][0]+b[1][0]-.15, 1.02, 0), (.22, .13, .72), .05), gh+.05 if gh is not None else -1, .02); q = np.hypot(np.hypot(y-1.12+(x-b[0][0]-b[1][0]+.47)*.5, z+.38)-.17, x-(b[0][0]+b[1][0]-.47)-(y-1.12)*.45)-.016; add("body", np.minimum(np.minimum(seats, dash), q), INTER, T*.09)
    ws = wheel(R, S["ww"], S["rim"], S["spokes"], D, S["wtris"], S.get("wstyle", 0)); out = [(n, shade(g, solid[0], r)) for n, r in out]
    return dict(parts=out+ws, **(dict(skin=skin(g, S, np.minimum(ext0, gh) if gh is not None else ext0, regs, wins if gh is not None else None)) if S.get("skin") else {}), axles=ax_, R=R, tz=S["tz"], L=L, W=S["W"], H=H)
BX = lambda x0, x1, y0, y1, z0, z1: (lambda x, y, az: np.maximum(np.maximum(np.maximum(x0-x, x-x1), np.maximum(y0-y, y-y1)), np.maximum(z0-az, az-z1)))
def FP(v, x0): return lambda x, y, az: np.maximum(poly(az, y, fillet(v)), x0-x if x0 > 0 else x-x0)
def trex_extra(g, ext, S):
    x, y, z, az = g.x, g.y, g.z, g.az; W = S["W"]/2; o = []; R = S["R"]; clad = 1e3
    for a in S["axles"]: q = np.hypot(x-a, y-R); clad = np.minimum(clad, np.maximum.reduce(np.broadcast_arrays(smax(smax(np.abs(x-a)-.525, y-R-.525, .10), (np.abs(x-a)+(y-R)-.80)*.707, .16), R+.058-q, az-W-.045, W-.06-az, .34-y)))
    o.append(("body", clad, BLACK, .10)); sill = np.maximum(g.sbox((0.03, .33, W-.05), (1.12, .055, .075), .02), -np.minimum(*[np.hypot(x-a, y-R)-R-.07 for a in S["axles"]])); step = np.minimum(sill, 1e3); o.append(("body", step, BLACK, .03))
    m = smin(g.sbox((.86, 1.30, W+.10), (.075, .095, .10), .045), g.sbox((.90, 1.20, W-.01), (.045, .03, .08), .02), .03)
    for s, q in (("L", z), ("R", -z)): o += [("mirror"+s, np.maximum(np.maximum(m, q), x-.868), BLACK, .014), ("mirror"+s, np.maximum(np.maximum(m, q), .872-x), PAINT, .014), ("mirror"+s, np.maximum(g.sbox((.782, 1.30, W+.10), (.008, .072, .078), .02), q), CHROME, .006)]
    fl_ = np.minimum.reduce([g.sbox((a-.50, .37, .83), (.010, .15, .125), .008) for a in S["axles"]]); o.append(("body", fl_, BLACK, .008))
    ch = np.minimum.reduce([g.sbox((-.1, .43, .42), (2.35, .055, .045), .01)]+[g.cap((a, R, -.72), (a, R, .72), .045) for a in S["axles"]]+[g.ell((S["axles"][1], R, 0), (.16, .15, .17)), g.cap((1.5, .42, .05), (-1.6, .42, .05), .035), g.box((.35, .42, 0), (.75, .04, .55), .03), g.box((-.95, .46, -.30), (.42, .10, .22), .04)]); o.append(("body", ch, BLACK, .05))
    for a in S["axles"]: o.append(("body", g.sbox((a+.09, .62, .60), (.034, .24, .034), .03), ACCENT, .006))
    hd = 1e3
    for a in (.10, -.78): hd = np.minimum(hd, g.sbox((a, 1.085, W+.006), (.085, .013, .018), .010))
    o.append(("body", hd, BLACK, .012)); rl = g.sbox((-.22, 1.915, .60), (.58, .013, .018), .010); rl = np.minimum(rl, np.minimum(g.sbox((.32, 1.89, .60), (.05, .03, .016), .01), g.sbox((-.76, 1.89, .60), (.05, .03, .016), .01))); o.append(("body", rl, BLACK, .016))
    out = ext-.010; skin = np.maximum(out, -(ext+.020))   # pillar covers that follow the cab
    for sg in (-1, 1): q = np.maximum(g.cap((1.17, 1.21, sg*.872), (.50, 1.765, sg*.692), .064), 1.215-y); o.append(("body", np.maximum(skin, q), BLACK, .03, (out, q)))
    q = np.broadcast_to(np.maximum.reduce(np.broadcast_arrays(np.abs(x+.06)-.056, 1.25-y, y-1.812, .55-az)), g.n); o.append(("body", np.maximum(skin, q), BLACK, .03, (out, q)))
    bar = 1e3   # sport bar behind the cab
    for s in (-1, 1): bar = smin(bar, np.minimum(g.cap((-1.24, 1.25, s*.80), (-1.36, 1.80, s*.62), .042), g.cap((-1.36, 1.80, s*.62), (-2.05, 1.30, s*.80), .036)), .03)
    bar = smin(bar, g.cap((-1.36, 1.80, -.62), (-1.36, 1.80, .62), .042), .03); o.append(("body", bar, BLACK, .05)); lb = g.box((-1.31, 1.87, 0), (.03, .028, .46), .012); o.append(("body", lb, BLACK, .008)); o.append(("body", np.maximum(g.box((-1.285, 1.87, 0), (.012, .02, .44), .004), np.abs((z*11) % 1-.5)-.42+0*x), LED, .012))
    sk = np.maximum(smax(ext-.006, np.maximum(y-.47, 2.36-x), .01), az-.52); o.append(("bumperF", sk, CHROME, .02)); bed = np.maximum(np.maximum(g.box((-1.91, .755, 0), (.70, .03, .77), .01), 0*x-1), np.abs((z*7) % 1-.5)*.02-.012+y*0-.0+(y-.785)); o.append(("body", g.box((-1.91, .735, 0), (.71, .02, .775), .005), BLACK, .02)); o.append(("body", bed, INNER, .03))
    tx = text2d("MALVERO", .105); t = np.maximum(tx(np.broadcast_to(-z, g.n)[0], np.broadcast_to(y-.79, g.n)[0])[None], np.maximum(ext+.004, 2.45-x)); o.append(("bumperF", t, CHROME, .05)); tx = text2d("TREX", .15); t = np.maximum(tx(np.broadcast_to(z, g.n)[0], np.broadcast_to(y-.93, g.n)[0])[None], np.maximum(ext-.006, x+2.55)); o.append(("tailgate", t, BLACK, .045))
    for sx, py, nm, sg in ((1, .54, "bumperF", 1), (-1, .56, "bumperR", -1)):
        ex = 2.735 if sx > 0 else -2.735; o.append((nm, g.box((ex, py, 0), (.008, .058, .262), .006), PLATE, .006)); tx = text2d("TREX 026", .062); q = np.maximum(tx(np.broadcast_to(-z*sg, g.n)[0], np.broadcast_to(y-py, g.n)[0])[None], np.abs(x-ex)-.012); o.append((nm, q, BLACK, .03))
    ex = np.minimum(g.sbox((-2.62, .40, .62), (.09, .035, .055), .03), 1e3); o.append(("bumperR", ex, CHROME, .008)); hk = np.maximum(g.sbox((2.735, .435, .46), (.075, .042, .014), .012), .020-np.hypot(x-2.765, y-.435)); o.append(("bumperF", hk, ACCENT, .012)); wp = np.minimum(g.cap((1.20, 1.235, -.55), (1.02, 1.36, .02), .010), g.cap((1.22, 1.235, .10), (1.04, 1.36, .62), .010)); o.append(("body", wp, BLACK, .008)); o.append(("body", smax(g.ell((-.62, 1.90, 0), (.13, .075, .032)), 1.85-y, .01), BLACK, .006)); return o
def trex_grille(g, ext, S):
    x, y, z, az = g.x, g.y, g.z, g.az; q = S["gr"](x, y, az); s = np.abs((y*17) % 1-.5)*.028-.007; e = ext+.012+np.where(np.abs(y-.79) > .085, np.maximum(s, 0)*1.4, .004); return [("bumperF", np.maximum(np.maximum(e, q-.004), 2.2-x), BLACK, .09, (e, np.broadcast_to(q-.004, g.n)))]
sst = lambda e0, e1, v: (lambda t: t*t*(3-2*t))(np.clip((v-e0)/(e1-e0), 0, 1))
def trex_mod(b, x, y, az):  # power bulge on the bonnet, pressed tailgate, scalloped doors
    w = .50+.05*np.clip((x-1.3), 0, 1.3); b = b-.020*sst(-.012, .022, w-az)*sst(1.16, 1.30, x)*sst(2.60, 2.50, x)*(y > .95)
    d = poly(az, y, fillet([(-1, .745), (.66, .745, .05), (.70, 1.085, .05), (-1, 1.085)])); b = b+.016*sst(.004, -.016, d)*(x < -2.4)
    q = poly(x, y, fillet([(1.04, .52, .05), (1.10, .60, .05), (.90, .80, .12), (-.72, .74, .14), (-.98, .60, .06), (-.92, .52, .05)])); return b+.018*sst(.0, -.07, q)*(az > .7)
def trex_rel(x, y, z):
    side = (z > .72)*(y < 1.2)*(y > .4); r = .004*np.tanh((y-1.13)/.008)*side*(x < 1.0)
    for a in (.10, -.78): r = r-.012*sst(1.25, .85, np.hypot((x-a)/.115, (y-1.085)/.042))*side
    return r+.0035*np.cos(np.clip(np.abs(((z+.075) % .15)-.075)/.022, 0, 1)*math.pi)*(y > 1.80)*(z < .5)*(x < .25)
def TREX():
    fang = [(.50, .985, .01), (.925, .985, .02), (.915, .80, .02), (.80, .635, .015), (.755, .70, .01), (.70, .90, .02), (.55, .93, .02)]; gr = FP([(-1, .64, 0), (.70, .64, .05), (.755, .73, .03), (.69, .885, .03), (.53, .925, .03), (.48, .985, .01), (-1, .985, 0)], 2.2)
    return dict(skin=1, mod=trex_mod, relief=trex_rel, L=5.49, W=1.94, H=1.89, h=.0125, tris=66000, detail=1, frame=.026, axles=(1.66, -1.62), R=.415, ww=.29, rim=.268, spokes=6, tz=.835, wtris=10500, flare=.042, k1=.065, k2=.035, k3=.10,
        side=[(2.52, .36, .04), (2.70, .46, .06), (2.745, .60, .05), (2.745, .99, .06), (2.70, 1.10, .06), (2.42, 1.165, .24), (1.2, 1.215, .3), (-.9, 1.24, .1), (-1.16, 1.275, .1), (-2.62, 1.30, .04), (-2.70, 1.25, .04), (-2.68, .675, .02), (-2.745, .655, .03), (-2.74, .48, .04), (-2.5, .42, .08), (2.0, .32, .2)],
        top=[(2.75, 0), (2.735, .46, .25), (2.665, .80, .12), (2.44, .945, .18), (1.6, .965, .4), (-2.4, .965, .3), (-2.68, .935, .06), (-2.745, .60, .08), (-2.745, 0)], sec=[(0, .29), (.87, .30, .04), (.93, .42, .07), (.952, .70, .3), (.968, .965, .035), (.938, 1.015, .035), (.915, 1.20, .08), (.865, 1.29, .03), (0, 1.31)],
        cab=[(1.40, 1.13), (.52, 1.80, .16), (.05, 1.885, .4), (-.70, 1.875, .3), (-1.02, 1.80, .08), (-1.13, 1.15)], cabmid=.1, rearmid=-.88, belt=1.20, cabz=(.885, .665, 1.2, 1.86), cabin=((0.02, .82, 0), (1.04, .42, .80)), seats=(.42, -.50), wrap=.15,
        win=dict(winF=[(1.06, 1.262, .03), (.42, 1.765, .06), (-.02, 1.80, .02), (-.02, 1.262, .02)], winR=[(-.10, 1.262, .02), (-.10, 1.80, .02), (-.60, 1.795, .05), (-.86, 1.72, .06), (-.90, 1.262, .04)]), cut=[((-1.90, 1.12, 0), (.70, .39, .765), .03)],
        panels=dict(hood=("top", [(2.60, 0), (2.56, .60, .1), (2.42, .80, .1), (1.40, .84, .05), (1.22, .70, .1), (1.30, 0)], lambda x, y, az: 1.045-y), doorF=("side", [(1.02, .43, .12), (1.06, 1.25, .02), (-.055, 1.25), (-.055, .43, .03)], lambda x, y, az: .80-az), doorR=("side", [(-.065, .43, .03), (-.065, 1.25), (-.96, 1.25, .02), (-.95, .98, .1), (-1.06, .62, .2), (-.80, .43, .1)], lambda x, y, az: .80-az),
            tailgate=("top", [(-3, 0), (-3, .80, .01), (-2.60, .80, .01), (-2.60, 0)], lambda x, y, az: .70-y), bumperF=("top", [(3, 0), (3, 1.3), (2.30, 1.3), (2.30, 0)], lambda x, y, az: y-1.03), bumperR=("top", [(-3, 0), (-3, 1.3), (-2.42, 1.3), (-2.42, 0)], lambda x, y, az: y-.655)), ptris=dict(hood=.07, doorF=.06, doorR=.06, tailgate=.05, bumperF=.12, bumperR=.05),
        seams=[lambda x, y, z: np.maximum(np.hypot(x+1.30, y-1.10)-.078, .7-z), lambda x, y, z: np.where(z > .60, x+1.145, 1.), lambda x, y, z: np.where((y > 1.72) & (x < .5), z-.612, 1.)],
        trim=[lambda x, y, z: np.maximum(y-.60, 2.18-x), lambda x, y, z: np.maximum(y-.645, x+2.28), lambda x, y, z: np.maximum(y-.482, np.abs(x)-1.3), lambda x, y, z: np.maximum(np.maximum(1.262-y, x+1.16), .74-z), lambda x, y, z: np.maximum(FP([(-1, .985), (.96, .985), (.96, 1.045), (-1, 1.045)], 2.2)(x, y, z), 2.2-x), lambda x, y, z: np.maximum(FP([(-1, 1.108), (.83, 1.108), (.83, 1.195), (-1, 1.195)], -2.45)(x, y, z), x+2.45)],
        gr=gr, lights=[("bumperF", FP([(-1, 1.002, 0), (.945, 1.002, .01), (.945, 1.026, .01), (-1, 1.026, 0)], 2.2), LED, .004, .03), ("bumperF", BX(2.3, 3, .515, .575, .74, .90), LED, .004, .01), ("bumperF", FP(fang, 2.2), HEAD, .003, .03), ("body", FP([(.80, 1.20, .02), (1.2, 1.20), (1.2, .72), (.86, .72, .02)], -2.45), TAIL, .004, .02), ("tailgate", FP([(-1, 1.135), (.795, 1.135), (.795, 1.165), (-1, 1.165)], -2.45), TAIL, .005, .015), ("bumperF", gr, BLACK, -.035, .01), ("bumperF", FP([(-1, .475), (.60, .475, .03), (.64, .565, .03), (-1, .565)], 2.3), BLACK, -.05, .01)], extra=[trex_grille, trex_extra])
def small_mod(cy, d=.012):  # a crisp shoulder line and a hollow above the sill
    return lambda b, x, y, az: b-d*sst(cy-.10, cy, y)*sst(cy+.03, cy+.004, y)*(az > .6)*np.clip((1.95-np.abs(x))*3, 0, 1)+.016*np.exp(-((y-(cy-.30))/.075)**2)*(az > .6)*np.clip((.95-np.abs(x))*4, 0, 1)
def small_extra(g, ext, S):
    x, y, z, az = g.x, g.y, g.z, g.az; W = S["W"]/2; L = S["L"]/2; o = []; mx = S.get("mx", .78); b = S["belt"]; m = smin(g.sbox((mx, b+.09, W+.075), (.06, .065, .085), .04), g.sbox((mx+.03, b+.03, W-.02), (.03, .02, .07), .015), .03)
    for s, q in (("L", z), ("R", -z)): o.append(("mirror"+s, np.maximum(m, q), S.get("mmat", PAINT), .014))
    for sx, nm in ((1, "bumperF"), (-1, "bumperR")): e = sx*(L-.005); o.append((nm, np.maximum(ext-.010, g.box((e, S.get("py", .48), 0), (.16, .055, .25), .005)), PLATE, .012))
    hd = 1e3
    for a in S.get("handles", ()): hd = np.minimum(hd, g.sbox((a, b-.13, W-.005), (.08, .012, .022), .01))
    if S.get("handles"): o.append(("body", hd, CHROME, .01))
    sill = np.maximum(ext-.004, np.maximum(y-S.get("sill", .30), W-.25-az)); o.append(("body", sill, BLACK, .03))
    for nm, reg, m, off, t in S["lights"]:   # louvres in the dark openings, a badge above them
        if m == BLACK: q = reg(x, y, az); s = np.abs((y*24) % 1-.5)*.030-.006; o.append((nm, np.maximum(np.maximum(ext+.001+np.maximum(s, 0)*1.5, -(ext+.035)), q+.004), BLACK, .05))
    bd = S.get("badge", (.60, .84)); o.append(("bumperF", np.maximum(np.maximum(ext-.007, -(ext+.02)), np.abs(np.hypot(z, y-bd[0])-.040)-.008)+np.where(x > 0, 0., 1.), CHROME, .008)); o.append(("tailgate", np.maximum(np.maximum(ext-.007, -(ext+.02)), np.abs(np.hypot(z, y-bd[1])-.036)-.007)+np.where(x < 0, 0., 1.), CHROME, .008))
    if S.get("detail", 1):
        for sx, nm, w in ((1, "bumperF", "AB KT-407"), (-1, "bumperR", "AB KT-407")): q = np.maximum(text2d(w, .062)(np.broadcast_to(-z*sx, g.n)[0], np.broadcast_to(y-S.get("py", .48), g.n)[0])[None], np.abs(x-sx*(L-.005))-.6); o.append((nm, np.maximum(np.maximum(ext-.0125, -(ext+.01)), q)+np.where(x*sx > 0, 0., 1.), BLACK, .03))
        gh = S["gh"]; wy = np.minimum.reduce([(lambda t: np.hypot(z-(a+(c-a)*t), y-(p+(q_-p)*t)))(np.clip(((z-a)*(c-a)+(y-p)*(q_-p))/((c-a)**2+(q_-p)**2), 0, 1)) for a, p, c, q_ in ((-.62, b+.055, -.02, b+.105), (.06, b+.055, .60, b+.13))]); o.append(("body", np.maximum(np.maximum(gh-.014, -(gh-.002)), np.maximum(wy-.009, S["cabmid"]+.35-x)), BLACK, .012))
        o.append(("body", smax(g.ell((max(S["rearmid"], -L+.5)+.30, S["H"]-.02, 0), (.11, .075, .026)), S["H"]-.05-y, .01), BLACK, .006)); ex = np.maximum(np.abs(np.hypot(y-.27, az-.52)-.034)-.004, np.abs(x+L-.10)-.09); o.append(("bumperR", ex, CHROME, .012))
    if S.get("taxi"): o.append(("body", g.box((-.1, S["H"]+.05, 0), (.07, .06, .19), .03), LED, .006))
    if S.get("rails"): o.append(("body", g.sbox((-.4, S["H"]+.015, .52), (.85, .013, .016), .01), CHROME, .012))
    return o
def sedan(**k):
    S = dict(skin=1, mod=small_mod(.80), L=4.62, W=1.80, H=1.44, h=.0125, tris=24000, detail=1, axles=(1.36, -1.36), R=.325, ww=.215, rim=.215, spokes=5, tz=.77, wtris=2200, flare=.012, k1=.12, k2=.09, crease=(.72, .008), k3=.10, wstyle=1, edge=.17,
        side=[(2.14, .20, .1), (2.29, .34, .1), (2.30, .56, .15), (2.20, .73, .14), (1.10, .93, .5), (-1.55, .985, .3), (-2.20, .96, .12), (-2.30, .74, .15), (-2.29, .36, .1), (-2.1, .24, .1), (0, .17, .3)], top=[(2.31, 0), (2.28, .42, .3), (2.05, .80, .4), (1.2, .895, .4), (-1.5, .895, .5), (-2.18, .78, .3), (-2.31, .36, .3), (-2.31, 0)], sec=[(0, .165), (.80, .18, .08), (.875, .34, .15), (.90, .62, .2), (.875, .82, .1), (.80, .97, .15), (0, 1.0)],
        cab=[(1.16, .88), (.36, 1.34, .30), (-.30, 1.445, .8), (-1.0, 1.36, .5), (-1.92, .93)], cabmid=0., rearmid=-1.02, belt=.93, rbelt=1.0, cabz=(.80, .56, .95, 1.42), cabin=((-.12, .60, 0), (1.10, .32, .73)), seats=(.22, -.72), wrap=.17, mx=.72, handles=(-.02, -.92), seatk=1,
        win=dict(winF=[(.86, .985, .03), (.24, 1.33, .1), (-.20, 1.365, .03), (-.20, .985, .02)], winR=[(-.27, .985, .02), (-.27, 1.365, .03), (-.86, 1.30, .1), (-1.42, 1.04, .1), (-1.40, .985, .05)]),
        panels=dict(hood=("top", [(2.16, 0), (2.08, .52, .2), (1.90, .70, .1), (1.02, .74, .05), (.98, 0)], lambda x, y, az: .66-y), doorF=("side", [(.84, .28, .1), (.90, .975, .02), (-.235, .975), (-.235, .28, .03)], lambda x, y, az: .74-az), doorR=("side", [(-.245, .28, .03), (-.245, .975), (-1.40, .975, .1), (-1.0, .62, .2), (-.95, .28, .1)], lambda x, y, az: .74-az), tailgate=("top", [(-3, 0), (-3, .62, .02), (-1.62, .66, .02), (-1.62, 0)], lambda x, y, az: .70-y), bumperF=("top", [(3, 0), (3, 1.3), (1.86, 1.3), (1.86, 0)], lambda x, y, az: y-.57), bumperR=("top", [(-3, 0), (-3, 1.3), (-1.92, 1.3), (-1.92, 0)], lambda x, y, az: y-.58)), ptris=dict(hood=.06, doorF=.05, doorR=.05, tailgate=.05, bumperF=.08, bumperR=.06),
        lights=[("body", FP([(.50, .66, .03), (.98, .74, .02), (.98, .60, .02), (.56, .585, .02)], 1.70), HEAD, .004, .03), ("body", FP([(.62, .86, .02), (1, .84), (1, .66), (.60, .70, .02)], -1.95), TAIL, .004, .03), ("bumperF", FP([(-1, .30), (.56, .30, .03), (.62, .54, .03), (-1, .54)], 2.0), BLACK, -.012, .02)], extra=[small_extra]); S.update(k); return S
def hatch(): return sedan(mod=small_mod(.84), badge=(.655, .86), L=4.02, W=1.76, H=1.49, axles=(1.24, -1.24), side=[(1.84, .20, .1), (1.99, .34, .1), (2.0, .60, .15), (1.90, .78, .14), (.98, .97, .4), (-1.55, 1.02, .2), (-1.96, .98, .1), (-2.0, .62, .1), (-1.98, .36, .1), (-1.8, .24, .1), (0, .17, .3)], top=[(2.01, 0), (1.98, .42, .3), (1.78, .79, .4), (1.1, .875, .4), (-1.4, .875, .5), (-1.90, .78, .2), (-2.01, .36, .2), (-2.01, 0)], cab=[(1.14, .92), (.40, 1.38, .3), (-.20, 1.495, .7), (-1.40, 1.44, .25), (-1.92, 1.0)], rearmid=-1.38, rbelt=1.06, cabz=(.79, .58, .98, 1.47), belt=.965, cabin=((-.25, .62, 0), (1.10, .34, .71)), seats=(.18, -.72), mx=.70, handles=(-.05, -.90),
    win=dict(winF=[(.86, 1.02, .03), (.28, 1.375, .1), (-.20, 1.41, .03), (-.20, 1.02, .02)], winR=[(-.27, 1.02, .02), (-.27, 1.41, .03), (-1.05, 1.385, .1), (-1.32, 1.10, .1), (-1.25, 1.02, .05)]), panels=dict(hood=("top", [(1.88, 0), (1.80, .52, .2), (1.66, .68, .1), (.98, .72, .05), (.96, 0)], lambda x, y, az: .70-y), doorF=("side", [(.80, .28, .1), (.86, 1.01, .02), (-.235, 1.01), (-.235, .28, .03)], lambda x, y, az: .72-az), doorR=("side", [(-.245, .28, .03), (-.245, 1.01), (-1.25, 1.01, .1), (-.92, .62, .2), (-.86, .28, .1)], lambda x, y, az: .72-az), tailgate=("top", [(-3, 0), (-3, .60, .02), (-1.86, .60, .02), (-1.86, 0)], lambda x, y, az: .60-y), bumperF=("top", [(3, 0), (3, 1.3), (1.60, 1.3), (1.60, 0)], lambda x, y, az: y-.60), bumperR=("top", [(-3, 0), (-3, 1.3), (-1.66, 1.3), (-1.66, 0)], lambda x, y, az: y-.56)),
    lights=[("body", FP([(.48, .70, .03), (.98, .82, .02), (.98, .64, .02), (.54, .62, .02)], 1.45), HEAD, .004, .03), ("body", FP([(.64, 1.0, .02), (1, 1.0), (1, .68), (.68, .70, .02)], -1.7), TAIL, .004, .03), ("bumperF", FP([(-1, .30), (.52, .30, .03), (.58, .57, .03), (-1, .57)], 1.75), BLACK, -.012, .02)])
def suv(): return sedan(mod=small_mod(.97), badge=(.82, .97), L=4.55, W=1.86, H=1.68, axles=(1.36, -1.33), R=.37, rim=.245, ww=.235, tz=.795, flare=.03, mmat=BLACK, sill=.42, rails=1, py=.60, crease=(.86, .01), side=[(2.08, .30, .1), (2.25, .44, .1), (2.27, .82, .12), (2.16, .97, .1), (1.10, 1.10, .3), (-1.7, 1.15, .2), (-2.20, 1.10, .1), (-2.27, .74, .1), (-2.25, .46, .1), (-2.05, .32, .1), (0, .26, .3)], top=[(2.28, 0), (2.25, .52, .3), (2.06, .85, .3), (1.2, .925, .4), (-1.6, .925, .5), (-2.16, .84, .2), (-2.28, .42, .2), (-2.28, 0)], sec=[(0, .255), (.83, .27, .08), (.90, .42, .15), (.93, .78, .2), (.905, .98, .1), (.84, 1.12, .12), (0, 1.17)],
    cab=[(1.26, 1.05), (.52, 1.56, .25), (-.10, 1.685, .6), (-1.60, 1.63, .25), (-2.10, 1.12)], rearmid=-1.60, rbelt=1.20, cabz=(.835, .63, 1.1, 1.66), belt=1.09, cabin=((-.25, .74, 0), (1.18, .38, .76)), seats=(.28, -.66), mx=.82, handles=(.02, -.88), win=dict(winF=[(.98, 1.145, .03), (.40, 1.55, .1), (-.14, 1.59, .03), (-.14, 1.145, .02)], winR=[(-.21, 1.145, .02), (-.21, 1.59, .03), (-1.40, 1.55, .1), (-1.62, 1.22, .1), (-1.55, 1.145, .05)]),
    panels=dict(hood=("top", [(2.12, 0), (2.06, .58, .2), (1.90, .74, .1), (1.10, .77, .05), (1.08, 0)], lambda x, y, az: .90-y), doorF=("side", [(.90, .40, .1), (.96, 1.135, .02), (-.175, 1.135), (-.175, .40, .03)], lambda x, y, az: .77-az), doorR=("side", [(-.185, .40, .03), (-.185, 1.135), (-1.30, 1.135, .1), (-.98, .74, .2), (-.90, .40, .1)], lambda x, y, az: .77-az), tailgate=("top", [(-3, 0), (-3, .64, .02), (-2.12, .64, .02), (-2.12, 0)], lambda x, y, az: .74-y), bumperF=("top", [(3, 0), (3, 1.3), (1.80, 1.3), (1.80, 0)], lambda x, y, az: y-.70), bumperR=("top", [(-3, 0), (-3, 1.3), (-1.86, 1.3), (-1.86, 0)], lambda x, y, az: y-.70)),
    lights=[("body", FP([(.52, .88, .02), (.98, .92, .02), (.98, .80, .02), (.56, .80, .02)], 1.65), HEAD, .004, .03), ("body", FP([(.62, 1.06, .02), (1, 1.06), (1, .86), (.66, .86, .02)], -1.9), TAIL, .004, .03), ("body", FP([(-1, .74), (.48, .74, .03), (.50, .90, .03), (-1, .90)], 2.0), BLACK, -.012, .02), ("bumperF", FP([(-1, .42), (.66, .42, .03), (.60, .54, .03), (-1, .54)], 2.0), BLACK, -.01, .02)])
def van(): return sedan(mod=small_mod(1.02), badge=(.93, 1.24), L=5.35, W=1.98, H=2.36, axles=(1.72, -1.62), R=.345, rim=.215, ww=.225, tz=.85, flare=.015, mmat=BLACK, sill=.44, rear=False, h=.0145, crease=(.95, .008), k1=.10, side=[(2.48, .28, .1), (2.66, .42, .1), (2.67, .84, .15), (2.52, 1.10, .15), (1.98, 1.28, .2), (-2.62, 1.32, .05), (-2.67, 1.2, .05), (-2.66, .42, .1), (-2.5, .30, .1), (0, .26, .3)], top=[(2.68, 0), (2.64, .52, .3), (2.44, .88, .3), (1.8, .985, .4), (-2.5, .985, .1), (-2.68, .94, .06), (-2.68, 0)], sec=[(0, .255), (.88, .27, .08), (.95, .42, .15), (.985, .9, .2), (.97, 1.33, .1), (0, 1.36)],
    cab=[(2.06, 1.20), (1.22, 2.10, .25), (.62, 2.35, .4), (-2.50, 2.37, .1), (-2.66, 2.30, .08), (-2.67, 1.18)], cabmid=1.0, rearmid=-4, belt=1.24, cabz=(.955, .84, 1.3, 2.34), k3=.12, cabin=((.95, .90, 0), (.85, .42, .85)), seats=(.95,), mx=1.62, handles=(.62,), win=dict(winF=[(1.72, 1.32, .03), (1.18, 1.92, .08), (.62, 1.95, .03), (.62, 1.32, .02)]),
    panels=dict(hood=("top", [(2.50, 0), (2.44, .55, .2), (2.30, .78, .1), (1.90, .84, .05), (1.88, 0)], lambda x, y, az: 1.03-y), doorF=("side", [(1.62, .42, .1), (1.72, 1.30, .02), (.55, 1.30), (.55, .42, .03)], lambda x, y, az: .82-az), tailgate=("top", [(-3, 0), (-3, .86, .02), (-2.60, .86, .02), (-2.60, 0)], lambda x, y, az: np.maximum(.60-y, y-2.18)), bumperF=("top", [(3, 0), (3, 1.4), (2.15, 1.4), (2.15, 0)], lambda x, y, az: y-.74), bumperR=("top", [(-3, 0), (-3, 1.4), (-2.40, 1.4), (-2.40, 0)], lambda x, y, az: y-.56)),
    lights=[("body", FP([(.60, .84, .03), (1.05, .90, .02), (1.05, 1.08, .02), (.72, 1.06, .02)], 2.0), HEAD, .004, .03), ("body", FP([(.86, 1.32, .02), (1.1, 1.32), (1.1, .84), (.86, .84, .02)], -2.4), TAIL, .004, .03), ("bumperF", FP([(-1, .44), (.62, .44, .03), (.62, .70, .03), (-1, .70)], 2.35), BLACK, -.012, .02)])
def bus(kind="bus"):
    tram = kind == "tram"; L, W, H, h = (13.2, 1.25, 3.35, .045) if tram else (11.9, 1.25, 3.05, .042); g = Grid((-L/2-.2, .02, -W-.35), (L/2+.2, H+.75 if tram else H+.4, W+.35), h); x, y, z, az = g.x, g.y, g.z, g.az; o = []
    nose = .55 if tram else .16; side = poly(np.abs(x) if tram else x, y, fillet([(L/2, .32, .1), (L/2, 1.3, .3), (L/2-nose, H-.25, .3), (L/2-nose-.4, H, .3), (-L/2 if not tram else -1, H, .15), (-L/2 if not tram else -1, .32, .1)])); top = poly(np.abs(x) if tram else x, az, fillet([(L/2, -1), (L/2, .75, .3), (L/2-.35, W, .4), (-L/2 if not tram else -1, W, .12), (-L/2 if not tram else -1, -1)])); body = smax(smax(side, top, .15), y-H, .12)
    ax_ = (4.3, 2.5, -2.5, -4.3) if tram else (3.25, -2.75); R = .33 if tram else .48
    if not tram: body = np.maximum(body, -np.minimum.reduce([np.maximum(np.hypot(x-a, y-R)-R-.09, .85-az) for a in ax_]))
    lo, hi = (1.28, 2.62) if tram else (1.12, 2.45); m = 1.62 if tram else 1.48; cell = ((x+100*m) % m)-m/2; sw = np.maximum.reduce(np.broadcast_arrays(np.abs(cell)-m/2+.055, lo-y, y-hi, np.abs(x)-(L/2-1.0), .9-az)); fw = np.maximum.reduce(np.broadcast_arrays(az-W+.14, (1.35 if tram else 1.0)-y, y-(H-.42), L/2-.95-(np.abs(x) if tram else x))); rw = np.maximum.reduce(np.broadcast_arrays(az-W+.22, 1.45-y, y-2.4, x+L/2-.5)) if not tram else fw+9
    wins = np.minimum(np.minimum(sw, fw), rw); inn = body+.10; body2 = np.maximum(np.maximum(body, -inn), -wins+0*x); band = np.maximum(np.maximum(body-.004, -(body+.05)), np.maximum(np.minimum(y-.62, y-9), -9*0*x)); add = lambda n, d, mt, t, **k: o.append((n, mesh(g, d, mt, t, **k)))
    skirt = np.maximum(body2, y-.62); up = np.maximum(body2, .625-y); add("body", up, PAINT, 9000, inner=INTER, ext=body, maxedge=.5); add("body", skirt, BLACK if not tram else ACCENT, 1500, maxedge=.6); add("wshield", np.maximum(np.maximum(body+.02, -(body+.02+1.9*g.h)), fw), GLASS, 700, maxedge=.4); add("winFL", np.maximum(np.maximum(np.maximum(body+.02, -(body+.02+1.9*g.h)), sw), z), GLASS, 1400, maxedge=.6); add("winFR", np.maximum(np.maximum(np.maximum(body+.02, -(body+.02+1.9*g.h)), sw), -z), GLASS, 1400, maxedge=.6)
    if not tram: add("rglass", np.maximum(np.maximum(body+.02, -(body+.02+1.9*g.h)), rw), GLASS, 300)
    seats = np.maximum.reduce(np.broadcast_arrays(np.abs(((x+50) % .8)-.4)-.05, y-1.45, .6-y, np.abs(az-.72)-.38, np.abs(x)-L/2+1.8)); floor = np.maximum.reduce(np.broadcast_arrays(np.abs(y-.5)-.05, az-W+.1, np.abs(x)-L/2+.35)); add("body", np.minimum(seats, floor), INTER, 1500)
    fr = np.abs(x) if tram else x; add("body", np.maximum(body-.012, np.maximum(np.hypot((az-.88)*.8, y-(.98 if tram else .78))-.12, L/2-.6-fr)), HEAD, 300); add("body", np.maximum(body-.012, np.maximum.reduce(np.broadcast_arrays(np.abs(az-1.0)-.09, np.abs(y-1.0)-.22, x+L/2-.4))), TAIL, 200) if not tram else None; add("body", np.maximum(body+.0, np.maximum.reduce(np.broadcast_arrays(az-.75, np.abs(y-(H-.24))-.13, L/2-1.2-fr)))-.012, BLACK, 300); add("body", np.maximum(body-.016, np.maximum.reduce(np.broadcast_arrays(az-.5, np.abs(y-(H-.24))-.07, L/2-1.2-fr, np.abs((z*6) % 1-.5)-.36))), AMBER, 300)
    roof = g.box((1.2 if not tram else 2.2, H+.12, 0), (1.5, .16, .8), .08); add("body", roof, PAINT if not tram else INNER, 300)
    if tram: p = np.minimum.reduce([g.cap((-1.5, H+.02, 0), (-2.3, H+.38, 0), .035), g.cap((-2.3, H+.38, 0), (-1.6, H+.68, 0), .03), g.box((-1.6, H+.69, 0), (.05, .02, .7), .015), g.box((-1.6, H+.06, 0), (.7, .05, .55), .03)]); add("body", p, INNER, 500); bog = np.minimum.reduce([g.box((3.4*s, .36, 0), (1.5, .16, .98), .06) for s in (-1, 1)]); add("body", bog, BLACK, 500)
    else: m = g.sbox((L/2+.12, 2.2, W+.12), (.08, .2, .07), .04); add("body", np.minimum(m, g.sbox((L/2+.0, 2.45, W+.03), (.14, .03, .1), .02)), BLACK, 200)
    return dict(parts=o+wheel(R, .12 if tram else .28, R*.62, 6, False, 700, 1), axles=ax_, R=R, tz=.72 if tram else 1.05, L=L, W=W*2, H=H)
BONES = dict(torso=0, head=1, uaL=2, uaR=3, faL=4, faR=5, thL=6, thR=7, shL=8, shR=9)
def human(kind):
    """standing figure, x forward, y up; limbs separated so each vertex belongs to a bone"""
    f = kind == 1; g = Grid((-.24, -.01, -.42), (.24, 1.86, .42), .0115); o = []; bone = []
    def add(d, m, t, b): r = mesh(g, d, m, t, crease=.3); o.append(("body", r)); bone.append(np.full(len(r[0]), BONES[b]))
    hip, sh, w = .92, 1.43 if not f else 1.39, .185 if not f else .155; hw = .092
    tor = smin(smin(smin(g.ell((0, 1.24, 0), (.115, .23, w)), g.ell((0, 1.38, 0), (.095, .10, w+.015)), .08), g.ell((.0, 1.0, 0), (.115, .14, .15 if not f else .165)), .09), g.cap((0, 1.40, 0), (.012, 1.52, 0), .052), .05); top = np.maximum(tor-.012-.0018*np.sin(g.y*42+g.z*9), np.maximum(.96-g.y, g.y-1.475)); add(top, SHIRT, 620, "torso"); add(np.maximum(tor, 1.46-g.y), SKIN, 90, "torso"); add(np.maximum(tor-.01, np.maximum(g.y-.985, .86-g.y)), PANTS, 220, "torso")
    if kind == 2: add(g.box((-.17, 1.24, 0), (.075, .19, .135), .05), ACCENT, 160, "torso")
    if f: sk = np.maximum(np.sqrt(g.x**2+(g.z*.8)**2)-(.115+(.98-g.y)*.17), np.maximum(g.y-1.0, .60-g.y)); add(sk, PANTS, 200, "torso")
    hd = smin(g.ell((.012, 1.655, 0), (.092, .118, .075)), g.ell((.035, 1.60, 0), (.062, .072, .056)), .04); hd = smin(hd, g.ell((.105, 1.642, 0), (.018, .024, .013)), .018); hd = smin(hd, g.sbox((.0, 1.645, .076), (.018, .028, .008), .008), .01); add(np.maximum(hd, 1.505-g.y), SKIN, 420, "head")
    ha = np.maximum(g.ell((-.012, 1.68, 0), (.102, .115, .088)), -(g.x-.045+(1.72-g.y)*.55)*-1) if not f else smin(np.maximum(g.ell((-.012, 1.68, 0), (.104, .117, .090)), (g.x-.045+(1.72-g.y)*.55)), g.ell((-.075, 1.52, 0), (.055, .19, .085)), .05); add(ha, HAIR, 260, "head")
    if kind == 2: add(np.minimum(np.maximum(g.ell((-.005, 1.70, 0), (.108, .10, .094)), 1.695-g.y), g.box((.12, 1.70, 0), (.06, .008, .07), .008)), ACCENT, 160, "head")
    for s, L_ in ((-1, "L"), (1, "R")):
        a = (0, sh, s*(w+.02)); e = (-.005, 1.16, s*(w+.055)); wr = (.02, .93, s*(w+.065)); add(g.cap(a, e, .053, .042), SHIRT, 170, "ua"+L_); add(g.cap(e, wr, .040, .030), SHIRT if kind != 1 else SKIN, 130, "fa"+L_); add(smin(g.ell((.025, .875, s*(w+.068)), (.030, .055, .016)), g.cap((.04, .90, s*(w+.06)), (.06, .86, s*(w+.055)), .010), .015), SKIN, 110, "fa"+L_)
        h_ = (0, hip, s*hw); k = (.012, .50, s*(hw+.004)); an = (-.012, .085, s*(hw+.006)); add(g.cap(h_, k, .082 if not f else .075, .055), PANTS if not f else SKIN, 200, "th"+L_); add(g.cap(k, an, .054, .040), PANTS if not f else SKIN, 170, "sh"+L_); add(np.maximum(smin(g.ell((.05, .035, s*(hw+.008)), (.135, .048, .048)), g.ell((-.03, .06, s*(hw+.006)), (.05, .06, .043)), .03), -g.y+.001), SHOE, 130, "sh"+L_)
    return dict(parts=o, bone=np.concatenate(bone), H=1.8)
JOBS = {"trex": lambda: vehicle(TREX()), "trexl": lambda: vehicle({**TREX(), "skin": 0, "tris": 36000, "fine": 46000, "wtris": 2800, "edge": .25, "err": .002}), "sedan": lambda: vehicle(sedan()), "hatch": lambda: vehicle(hatch()), "suv": lambda: vehicle(suv()), "van": lambda: vehicle(van()), "bus": lambda: bus("bus"), "tram": lambda: bus("tram"), "man": lambda: human(0), "woman": lambda: human(1), "youth": lambda: human(2)}
for _k, _f in (("sedan", sedan), ("hatch", hatch), ("suv", suv), ("van", van)):  # distance versions without interiors
    JOBS[_k+"1"] = lambda f=_f: vehicle({**f(), "skin": 0, "detail": 0, "tris": 10500, "wtris": 620, "err": .003}); JOBS[_k+"2"] = lambda f=_f: vehicle({**f(), "skin": 0, "detail": 0, "solid": 1, "tris": 1500, "wtris": 90, "h": .028, "err": .010})
def pack(nm, r):
    names = []; O = []; P, N, M, K, F = [], [], [], [], []; base = 0; ranges = []
    order = sorted([(n, q) for n, q in r["parts"] if q is not None], key=lambda a: (a[0] == "wheel", a[0])) if "bone" not in r else [(n, q) for n, q in r["parts"]]
    for n, r_ in order:
        v, nn, m, f = r_[:4]; O.append(r_[4] if len(r_) > 4 else np.ones(len(v)))
        if n not in names: names.append(n); ranges.append([n, len(np.concatenate(F)) * 3 if F else 0, 0])
        P.append(v); N.append(nn); M.append(m); K.append(np.full(len(v), names.index(n), np.uint8)); F.append(f+base); base += len(v); ranges[-1][2] += len(f)*3
    P, N, M, K, F = map(np.concatenate, (P, N, M, K, F)); s = float(np.abs(P).max())/32767; hdr = dict(name=nm, nv=len(P), ni=int(F.size), scale=s, parts=ranges, **{k: v for k, v in r.items() if k not in ("parts", "bone", "skin")})
    if "bone" in r: K = r["bone"].astype(np.uint8)
    blob = np.round(P/s).astype("<i2").tobytes()+np.round(N*127).astype(np.int8).tobytes()+M.tobytes()+K.tobytes()+(np.concatenate(O)*255+.5).astype(np.uint8).tobytes(); blob += b"\0"*(-len(blob) % 4)+F.astype("<u4" if len(P) > 65535 else "<u2").tobytes(); blob += b"\0"*(-len(blob) % 4); return hdr, blob, (P, N, M, F), r.get("skin")
COL = np.array([(.55, .07, .05), (.05, .06, .07), (.04, .04, .045), (.75, .75, .77), (.95, .97, 1), (.75, .02, .02), (.03, .03, .03), (.42, .43, .45), (.12, .11, .10), (.10, .10, .11), (.95, .5, .05), (.93, .93, .9), (1, 1, 1), (.9, .7, .1), (.80, .58, .46), (.25, .35, .55), (.16, .17, .22), (.08, .07, .06), (.14, .09, .05)])
def shot(m, axles, R, tz, cam, tgt, fov, W=960, H=560, n=3000000):
    P, N, M, F, wh = m; rr = np.random.default_rng(1); inst = [(0, len(F), None)]
    if axles is not None: inst = [(0, wh, None)]+[(wh, len(F), (a, R, s*tz, s)) for a in axles for s in (-1, 1)]
    Q, NN, C = [], [], []
    for a, b, t in inst:
        f = F[a:b]; A, B, D = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]; ar = np.linalg.norm(np.cross(B-A, D-A), axis=1); k = rr.choice(len(f), int(n/len(inst)*(2 if t is None else .7)), p=ar/ar.sum()); u, v = rr.random((2, len(k), 1)); fl = u+v > 1; u, v = np.where(fl, 1-u, u), np.where(fl, 1-v, v); q = A[k]*(1-u-v)+B[k]*u+D[k]*v; nn = N[f[k, 0]]*(1-u-v)+N[f[k, 1]]*u+N[f[k, 2]]*v
        if t: q = q*[1, 1, t[3]]+[t[0], t[1], t[2]]; nn = nn*[1, 1, t[3]]
        Q.append(q); NN.append(nn); C.append(M[f[k, 0]])
    Q, NN, C = map(np.concatenate, (Q, NN, C)); NN /= np.linalg.norm(NN, axis=1, keepdims=True)+1e-9; cam, tgt = np.array(cam, float), np.array(tgt, float); fw = tgt-cam; fw /= np.linalg.norm(fw); rt = np.cross(fw, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, fw); d = Q-cam; zc = d@fw; f_ = H/2/math.tan(math.radians(fov/2)); X, Y = (W/2+d@rt/zc*f_).astype(int), (H/2-d@up/zc*f_).astype(int)
    vd = -d/np.linalg.norm(d, axis=1, keepdims=True); ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H) & (zc > .1) & ((NN*vd).sum(1) > -.15); idx = np.argsort(-zc[ok]); X, Y = X[ok][idx], Y[ok][idx]; nn, c, v = NN[ok][idx], C[ok][idx], vd[ok][idx]; Ld = np.array([.5, .75, .45]); Ld /= np.linalg.norm(Ld); rf = 2*(nn*v).sum(1, keepdims=True)*nn-v; sky = np.clip(rf[:, 1:2]*.7+.35, .05, 1); fr = .04+.5*(1-np.clip((nn*v).sum(1, keepdims=True), 0, 1))**4
    g = np.isin(c, [PAINT, GLASS, CHROME, RIM, HEAD])[:, None]; col = COL[c]*(np.clip(nn@Ld, 0, 1)[:, None]*.9+.28+.15*nn[:, 1:2])+g*sky*(fr+np.where(np.isin(c, [CHROME, RIM])[:, None], .35, .06))+g*np.clip(rf@Ld, 0, 1)[:, None]**80*.9; im = np.full((H, W, 3), .62); im[Y, X] = col; return (np.clip(im, 0, 1)**(1/2.2)*255).astype(np.uint8)
def run(k): return (k,)+pack(k, JOBS[k]())
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); H, B = [], []; view = {}; skins = {}
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as ex:
        for k, h, b, m, sk in ex.map(run, JOBS):
            if sk is not None: skins[k] = sk
            H.append(h); B.append(b); view[k] = (h, m); print(k, "verts", h["nv"], "tris", h["ni"]//3, len(b)//1024, "KB", {p[0]: p[2]//3 for p in h["parts"]}, flush=True)
    sk = np.concatenate([skins[k] for k in ("trex", "sedan", "hatch", "suv", "van")], 0); Image.fromarray(sk).save(f"{OUT}/skin.webp", lossless=True, method=6); print("skin", sk.shape, os.path.getsize(f"{OUT}/skin.webp")//1024, "KB"); Image.fromarray(np.concatenate([skins["trex"], skins["sedan"]], 0)).save(f"{OUT}/skin_view.jpg", quality=88)
    off = 0
    for h, b in zip(H, B): h["off"] = off; off += len(b)
    j = json.dumps(H, separators=(",", ":")).encode(); j += b" "*(-len(j) % 4); raw = struct.pack("<I", len(j))+j+b"".join(B); z = gzip.compress(raw, 9); open(f"{OUT}/models.bin.gz", "wb").write(z); print("models gz", len(z)//1024, "KB")
    def S(k, cam, tgt, fov, **q): h, m = view[k]; w = next((p[1]//3 for p in h["parts"] if p[0] == "wheel"), None); return shot((*m, w), h.get("axles"), h.get("R"), h.get("tz"), cam, tgt, fov, **q)
    im = [S("trex", (6.2, 2.0, 4.2), (0, .85, 0), 34), S("trex", (-6.2, 2.4, 4.2), (0, .85, 0), 34), S("trex", (0, 1.2, 8.5), (0, .9, 0), 36), S("trex", (8.5, 1.1, 0), (0, .9, 0), 20)]; Image.fromarray(np.concatenate([np.concatenate(im[:2], 1), np.concatenate(im[2:], 1)], 0)).save(f"{OUT}/trex.jpg", quality=90)
    c = [S(k, (sx*4.6, 1.6, 3.4), (0, .72, 0), 36, W=960, H=560, n=2600000) for k in ("sedan", "hatch", "suv", "van", "sedan1") for sx in (1, -1)]+[S("bus", (13, 3, 8), (0, 1.4, 0), 36), S("tram", (14, 3, 8), (0, 1.5, 0), 36)]; Image.fromarray(np.concatenate([np.concatenate(c[i:i+2], 1) for i in range(0, 12, 2)], 0)).save(f"{OUT}/cars.jpg", quality=90)
    c = [S(k, (3.2, 1.4, 1.8), (0, .92, 0), 30, W=400, H=620, n=700000) for k in ("man", "woman", "youth")]; Image.fromarray(np.concatenate(c, 1)).save(f"{OUT}/people.jpg", quality=90)
