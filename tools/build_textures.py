"""Fetch CC0 photo materials and skies, bake crack/chip/leaf maps, pack everything as small WebP files. Runs on a CI runner."""
import io, json, math, os, sys, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); CACHE = "build/texcache"; os.makedirs(CACHE, exist_ok=True)
def get(u, name):
    p = f"{CACHE}/{name}"
    if not os.path.exists(p):
        b = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "malverotrex-city-build/1.0"}), timeout=180).read(); open(p, "wb").write(b)
    return open(p, "rb").read()
def amb(i, res="1K-JPG"):
    z = zipfile.ZipFile(io.BytesIO(get(f"https://ambientcg.com/get?file={i}_{res}.zip", f"{i}_{res}.zip"))); o = {}
    for n in z.namelist():
        for k in ("Color", "NormalGL", "Roughness", "AmbientOcclusion", "Opacity"):
            if n.endswith(f"_{k}.jpg") or n.endswith(f"_{k}.png"): o[k] = Image.open(io.BytesIO(z.read(n)))
    return o
def webp(a, n, q=84): Image.fromarray(a).save(f"{OUT}/{n}.webp", quality=q, method=5); print(n, a.shape, os.path.getsize(f"{OUT}/{n}.webp")//1024, "KB", flush=True)
f8 = lambda a: (np.clip(a, 0, 1)*255+.5).astype(np.uint8)
# id, target mean luminance (sRGB 0..1) or None, saturation
MATS = [("Asphalt025C", .33, .55), ("Road012C", .36, .55), ("PavingStones112", .47, .45), ("PavingStones151", .43, .6), ("Grass004", .36, .9), ("Plaster001", .86, .25), ("Bricks085", None, .9), ("RoofingTiles012B", .42, .82), ("RoofingTiles013B", .27, .8), ("Concrete034", .60, .6), ("Bark012", .36, .7), ("Ground037", .40, .7)]
def mat(a):
    k, (i, lum, sat) = a; m = amb(i); R = 1024; rs = lambda im, md="RGB": np.asarray(im.convert(md).resize((R, R), 3)).astype(np.float32)/255
    c = rs(m["Color"]); n = rs(m["NormalGL"]); r = rs(m["Roughness"], "L"); ao = rs(m["AmbientOcclusion"], "L") if "AmbientOcclusion" in m else 1
    g = c.mean(-1, keepdims=True); c = g+(c-g)*sat; lo = ndimage.gaussian_filter(c, (90, 90, 0), mode="wrap"); c = c-(lo-c.mean((0, 1)))*.7
    if lum: c = c*(lum/c.mean())
    c = c*(ao[..., None]*.5+.5) if not np.isscalar(ao) else c
    webp(f8(c), f"mc{k}", 82); webp(f8(np.stack([n[..., 0], n[..., 1], r], -1)), f"mn{k}", 82); print(k, i, "mean", c.mean((0, 1)).round(3), "rough", r.mean().round(2))
def sky(name, i, W=4096):
    b = get(f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/{i}_4k.hdr", f"{i}.hdr"); h = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    H = h.shape[0]; lum = h.mean(-1); up = lum[:H//2].copy(); bl = ndimage.gaussian_filter(up, 3); y, x = np.unravel_index(np.argmax(bl), bl.shape); w_ = lum[:H//2] > lum[y, x]*.5
    ys, xs = np.nonzero(w_); ys, xs = ys[np.hypot(ys-y, xs-x) < 60], xs[np.hypot(ys-y, xs-x) < 60]
    if len(ys): y, x = ys.mean(), xs.mean()
    th, ph = (y+.5)/H*math.pi, (x+.5)/(2*H)*2*math.pi
    d = [-math.sin(th)*math.cos(ph), math.cos(th), -math.sin(th)*math.sin(ph)]   # matches the equirect lookup in the game: u = atan2(z, x)/2pi + .5
    med = float(np.median(up)); hz = h[int(H*.485):int(H*.5)].mean((0, 1)); amb_ = (h[:H//2]*np.sin((np.arange(H//2)+.5)/H*math.pi)[:, None, None]).clip(0, med*12).sum((0, 1))/(np.sin((np.arange(H//2)+.5)/H*math.pi).sum()*2*H)
    top = int(H*.5); s = h[:top]/med*.5; MX = 24.0; e = np.log2(1+np.clip(s, 0, MX)*8)/math.log2(1+MX*8)
    webp(f8(e), f"sky_{name}", 90); sc = h[max(0, int(y)-8):int(y)+8, max(0, int(x)-8):int(x)+8].mean((0, 1))
    META[name] = dict(sun=[round(v, 4) for v in d], elev=round(90-math.degrees(th), 1), max=MX, horizon=[round(float(v)/med*.5, 3) for v in hz], ambient=[round(float(v)/med*.5, 3) for v in amb_], suncol=[round(float(v), 3) for v in sc/sc.max()]); print(name, META[name], flush=True)
META = {}
def tilevor(n, R, seed):
    r = np.random.default_rng(seed); p = r.random((n, 2)); q = np.concatenate([p+[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); y, x = np.mgrid[0:R, 0:R]/R
    d, ix = cKDTree(q).query(np.stack([x.ravel(), y.ravel()], -1), k=2); return d[:, 0].reshape(R, R), d[:, 1].reshape(R, R), (ix[:, 0] % n).reshape(R, R), r
def fbm(R, seed, base=4, oct=5):
    r = np.random.default_rng(seed); o = np.zeros((R, R)); a = 1; t = 0
    for k in range(oct):
        n = base*2**k; g = r.random((n, n)); yy, xx = np.mgrid[0:R, 0:R]/R*n; o += a*ndimage.map_coordinates(np.pad(g, ((0, 1), (0, 1)), mode="wrap"), [yy, xx], order=1); t += a; a *= .55
    return o/t
def chips():
    """R: paint chip threshold (flakes let go in order), G: scratches, B: rust and dirt breakup"""
    R = 1024; a1, b1, i1, r = tilevor(420, R, 1); a2, b2, i2, r2 = tilevor(3800, R, 2); w = fbm(R, 3, 5); v = .5*w+.3*r.random(420)[i1]+.2*r2.random(3800)[i2]; v = (v-v.min())/(v.max()-v.min()); v = np.argsort(np.argsort(v.ravel())).reshape(R, R)/(R*R)
    s = np.zeros((R, R), np.float32)
    for _ in range(520):
        x, y = r.random(2)*R; an = r.normal(0, .35); L = r.exponential(70)+12; k = r.uniform(.3, 1); c = r.normal(0, .0016)
        for ox in (-R, 0, R):
            p = np.array([[x+ox+math.cos(an+c*t*L)*t*L, y+math.sin(an+c*t*L)*t*L] for t in np.linspace(0, 1, 9)], np.float32); cv2.polylines(s, [np.round(p*8).astype(np.int32)], False, float(k), 1 if k < .8 else 2, cv2.LINE_AA, 3)
    webp(f8(np.stack([v, np.clip(s, 0, 1), fbm(R, 9, 8, 6)], -1)), "chips", 88)
def cracks():
    """Laminated windscreen fracture centred in the tile. R: crack lines, G: facet id, B: normalised radius"""
    R = 1024; r = np.random.default_rng(5); y, x = np.mgrid[0:R, 0:R]/R*2-1; rad = np.hypot(x, y); an = np.arctan2(y, x)
    ns = 34; spokes = np.sort((np.arange(ns)+r.uniform(-.42, .42, ns))/ns*2*math.pi-math.pi); rings = np.cumsum(.016*1.27**np.arange(20)); pts = []
    for i, q in enumerate(rings):
        m = max(7, int(ns*min(1, .3+q*1.1)))
        for k in range(m): an_ = (k+r.uniform(-.38, .38))/m*2*math.pi; rr = q*r.uniform(.86, 1.14); pts.append((rr*math.cos(an_), rr*math.sin(an_)))
    pts = np.array(pts); d, ix = cKDTree(pts).query(np.stack([x.ravel(), y.ravel()], -1), k=2); e = (d[:, 1]-d[:, 0]).reshape(R, R); ln = np.exp(-(e/(.0035+.002*rad))**2)
    wob = an+.05*np.sin(rad*17)+.03*np.sin(rad*41+2); j = np.searchsorted(spokes, wob) % ns; ds = np.minimum(np.abs(np.angle(np.exp(1j*(wob-spokes[j])))), np.abs(np.angle(np.exp(1j*(wob-spokes[j-1])))))*np.maximum(rad, .02)
    le = np.exp(-(ds/.0042)**2); reach = r.uniform(.45, 1.25, ns)[j]; le *= np.clip((reach-rad)*7, 0, 1); ln = np.clip(np.maximum(ln*np.clip(1.25-rad*1.05, .12, 1), le), 0, 1); ln = np.maximum(ln, np.clip(1-rad/.035, 0, 1))
    webp(f8(np.stack([ln, r.random(len(pts))[ix[:, 0]].reshape(R, R), np.clip(rad/1.4142, 0, 1)], -1)), "cracks", 88)
def leaves():
    m = amb("LeafSet024"); c = np.asarray(m["Color"].convert("RGB")).astype(np.float32)/255; o = np.asarray(m["Opacity"].convert("L")).astype(np.float32)/255; lb, n = ndimage.label(o > .5); L = []
    for sl in ndimage.find_objects(lb):
        h, w = sl[0].stop-sl[0].start, sl[1].stop-sl[1].start
        if h*w > 9000: L.append(np.concatenate([c[sl], o[sl][..., None]], -1))
    print("leaves", len(L)); r = np.random.default_rng(3)
    def put(im, nm, leaf, x, y, ang, size, shade, tint):
        h, w = leaf.shape[:2]; k = size/max(h, w); M = cv2.getRotationMatrix2D((w/2, h/2), math.degrees(ang), k); M[:, 2] += [x-w/2, y-h/2]; R = im.shape[0]
        t = cv2.warpAffine(leaf, M, (R, R), flags=cv2.INTER_AREA); a = t[..., 3:]; im[..., :3] = im[..., :3]*(1-a)+t[..., :3]*shade*tint*a; im[..., 3:] = np.maximum(im[..., 3:], a)
        nm[:] = nm*(1-a)+np.array([r.uniform(-.6, .6), r.uniform(-.6, .6)])*a
    def cluster(seed, N=640, R=512):  # a metre and a half of crown: twigs that fork, small leaves along them, dark where the crown is deep
        im = np.zeros((R, R, 4), np.float32); nm = np.zeros((R, R, 2), np.float32); T = []
        def twig(x, y, an, ln, wd):
            p = [(x, y)]
            for _ in range(5): an += r.uniform(-.28, .28); x += math.cos(an)*ln/5; y += math.sin(an)*ln/5; p.append((x, y)); T.append((x, y, an))
            cv2.polylines(im, [np.round(np.array(p)*8).astype(np.int32)], False, (.17, .13, .09, 1.), wd, cv2.LINE_AA, 3); return p, an
        for q in range(11):
            p, an = twig(R/2, R/2, q/11*2*math.pi+r.uniform(-.25, .25), R*r.uniform(.30, .43), 3)
            for s_ in (-1, 1): twig(*p[2+(s_ > 0)], an+s_*r.uniform(.5, .9), R*r.uniform(.12, .20), 2)
        for k in range(N):
            f = k/N; x, y, an = T[r.integers(len(T))]; x += r.normal(0, 13); y += r.normal(0, 13); d = math.hypot(x-R/2, y-R/2)/(R*.46)
            if d > 1: continue
            put(im, nm, L[r.integers(len(L))], x, y, an+r.uniform(-1.3, 1.3), r.uniform(24, 40), (.26+.62*f)*(.80+.28*d)+r.uniform(-.07, .07), np.array([1+r.uniform(-.14, .14), 1, .86+r.uniform(-.16, .10)]))
        return im, nm
    A = [cluster(i) for i in range(2)]
    # whole-crown impostor: many small clusters over a trunk
    R = 512; im = np.zeros((R, R, 4), np.float32); nm = np.zeros((R, R, 2), np.float32); cv2.rectangle(im, (247, 300), (265, 511), (.23, .19, .15, 1), -1)
    for q in range(12): an = -math.pi/2+(q-5.5)*.19; cv2.line(im, (256, 330), (int(256+math.cos(an)*150), int(330+math.sin(an)*190)), (.2, .16, .12, 1), 4, cv2.LINE_AA)
    for k in range(700):
        f = k/700; an = r.random()*6.283; q = math.sqrt(r.random()); x = 256+math.cos(an)*q*205*(1-.12*f); y = 205+math.sin(an)*q*185*(1-.12*f)-f*10; s = A[k % 2][0]; sh = (.40+.75*f)*(1.22-.72*(y/420))*r.uniform(.78, 1.18)
        put(im, nm, s, x, y, r.random()*6.283, r.uniform(44, 84), sh, np.array([1, 1, .9]))
    sheet = [(a, b) for a, b in A]+[(im, nm)]
    for i, (a, b) in enumerate(sheet):  # bleed colour under transparent texels
        m_ = a[..., 3] > .4; ix = ndimage.distance_transform_edt(~m_, return_distances=False, return_indices=True); a[..., :3] = a[..., :3][ix[0], ix[1]]
    webp(f8(np.concatenate([a[..., :3] for a, _ in sheet], 1)), "leafc", 84); webp(f8(np.concatenate([np.concatenate([a[..., 3:], b*.5+.5], -1) for a, b in sheet], 1)), "leafa", 88)
def water():
    R = 512; r = np.random.default_rng(8); y, x = np.mgrid[0:R, 0:R]/R*2*math.pi; h = np.zeros((R, R))
    for _ in range(90): kx, ky = r.integers(-14, 15, 2); k = math.hypot(kx, ky)+1e-3; h += np.sin(kx*x+ky*y+r.random()*6.28)/k**1.35
    gy, gx = np.gradient(h); s = .55/np.abs(gx).max(); webp(f8(np.stack([gx*s+.5, gy*s+.5, (h-h.min())/(h.max()-h.min())], -1)), "waterN", 88)
with ThreadPoolExecutor(4) as ex:
    fs = [ex.submit(mat, a) for a in enumerate(MATS)]+[ex.submit(sky, "day", "kloofendal_48d_partly_cloudy_puresky"), ex.submit(sky, "gold", "table_mountain_2_puresky"), ex.submit(sky, "night", "qwantani_moonrise_puresky")]+[ex.submit(f) for f in (chips, cracks, leaves, water)]
    for f in fs: f.result()
json.dump(META, open(f"{OUT}/sky.json", "w")); v = [np.asarray(Image.open(f"{OUT}/{n}.webp").convert("RGB").resize((s, 300))) for n, s in (("chips", 300), ("cracks", 300), ("leafc", 900), ("waterN", 300))]; Image.fromarray(np.concatenate(v, 1)).save(f"{OUT}/view.jpg")
v = [np.asarray(Image.open(f"{OUT}/sky_{n}.webp").resize((1500, 376))) for n in ("day", "gold", "night")]; Image.fromarray(np.concatenate(v, 0)).save(f"{OUT}/viewsky.jpg"); v = [np.asarray(Image.open(f"{OUT}/mc{i}.webp").resize((250, 250))) for i in range(len(MATS))]; Image.fromarray(np.concatenate([np.concatenate(v[:6], 1), np.concatenate(v[6:12], 1)], 0)).save(f"{OUT}/viewmat.jpg")
