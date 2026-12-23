"""Turn the raw OpenStreetMap extract into the compact city file the game loads. Runs on a CI runner."""
import gzip, json, math, os, random, sys, collections, time
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, Point, MultiPolygon, box
from shapely.ops import unary_union, polygonize, linemerge
from shapely.strtree import STRtree
from shapely.prepared import prep
from scipy import ndimage
from PIL import Image, ImageDraw

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAT0, LON0 = 47.5000, 19.0520
KX, KZ = 111320*math.cos(math.radians(LAT0)), 111190.0
X0, Z0, TILE, NT = -1860.0, -2270.0, 256, 17
X1, Z1 = X0+TILE*NT, Z0+TILE*NT
WORLD = box(X0, Z0, X1, Z1)
WATER_ABS = 97.0
rnd = random.Random(7)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
def P(lat, lon): return ((lon-LON0)*KX, -(lat-LAT0)*KZ)
def load(n): return json.load(open(f"{RAW}/{n}.json", encoding="utf8"))["elements"]
def pts(g): return [P(p["lat"], p["lon"]) for p in g if p]
def polys(g):
    if g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    if hasattr(g, "geoms"): return [q for h in g.geoms for q in polys(h)]
    return []
def num(s, d=None):
    try: return float(str(s).replace(",", ".").split(";")[0].replace("m", "").strip())
    except Exception: return d
def rings_of(el):
    """outer/inner polygons for a way or multipolygon relation"""
    if el["type"] == "way":
        p = pts(el.get("geometry", []))
        if len(p) >= 4 and p[0] == p[-1]:
            q = Polygon(p); return polys(q if q.is_valid else q.buffer(0))
        return []
    o, i = [], []
    for m in el.get("members", []):
        if m.get("type") != "way" or not m.get("geometry"): continue
        p = pts(m["geometry"])
        if len(p) >= 2: (i if m.get("role") == "inner" else o).append(LineString(p))
    out = unary_union(list(polygonize(unary_union(o)))) if o else Polygon()
    if i:
        inn = list(polygonize(unary_union(i)))
        if inn: out = out.difference(unary_union(inn))
    return polys(out)

# ---------------------------------------------------------------- terrain source
dj = json.load(open(f"{RAW}/dem.json")); im = np.asarray(Image.open(f"{RAW}/dem.png")).astype(np.float64)
dem = im[..., 0]*256 + im[..., 1] + im[..., 2]/256 - 32768
def dem_px(x, z):
    lon = x/KX+LON0; lat = -z/KZ+LAT0; n = 2**dj["z"]
    la = np.radians(lat)
    return ((lon+180)/360*n-dj["x0"])*256, ((1-np.arcsinh(np.tan(la))/math.pi)/2*n-dj["y0"])*256

# ---------------------------------------------------------------- water
land = load("land")
lines, pools = [], []
for el in land:
    t = el.get("tags", {})
    w = t.get("natural") == "water" or t.get("waterway") == "riverbank"
    if not w: continue
    if el["type"] == "relation" and ("Duna" in t.get("name", "") or t.get("water") == "river" or t.get("waterway") == "riverbank"):
        for m in el["members"]:
            g = m.get("geometry") or []
            run = []
            for p in list(g)+[None]:
                if p: run.append(P(p["lat"], p["lon"]))
                else:
                    if len(run) > 1: lines.append(LineString(run))
                    run = []
    elif el["type"] == "way" and t.get("water") == "river": lines.append(LineString(pts(el["geometry"])))
    else: pools += rings_of(el)
frame = box(X0-5, Z0-5, X1+5, Z1+5)
clip = [l.intersection(frame) for l in lines]
net = unary_union([frame.exterior]+[c for c in clip if not c.is_empty])
river_pts = [Point(P(*p)) for p in [(47.4990, 19.0437), (47.4930, 19.0470), (47.5080, 19.0430), (47.4875, 19.0535), (47.5140, 19.0405), (47.5150, 19.0455)]]
river = unary_union([p for p in polygonize(net) if any(p.contains(q) for q in river_pts)]).buffer(0)
river = max(polys(river), key=lambda p: p.area) if river.geom_type != "Polygon" else river
river = river.simplify(0.8)
log("river area", round(river.area), "holes", len(river.interiors), "pools", len(pools))
NAT = Polygon([(X0-9, Z0-9), *[(p.x, p.y) for p in sorted(river_pts, key=lambda q: q.y)], (X0-9, Z1+9)])
def buda(x, z):  # west of the river
    ys = [(q.y, q.x) for q in sorted(river_pts[:4]+[river_pts[4]], key=lambda q: q.y)]
    return x < np.interp(z, [a for a, _ in ys], [b for _, b in ys])

# ---------------------------------------------------------------- terrain grid (16 m)
G = 16; GN = TILE*NT//G+1
gx, gz = np.meshgrid(X0+np.arange(GN)*G, Z0+np.arange(GN)*G)
low = ndimage.percentile_filter(dem, 25, size=9)
sm_p = ndimage.gaussian_filter(ndimage.percentile_filter(dem, 20, size=15), 12)
sm_b = ndimage.gaussian_filter(low, 2.6)
px, py = dem_px(gx, gz)
hp = ndimage.map_coordinates(sm_p, [py, px], order=1, mode="nearest"); hb = ndimage.map_coordinates(sm_b, [py, px], order=1, mode="nearest")
bmask = ndimage.gaussian_filter(np.vectorize(lambda x, z: 1.0 if buda(x, z) else 0.0)(gx, gz), 3)
H = hp*(1-bmask)+hb*bmask-WATER_ABS
H = np.maximum(H, 6.2)

# ---------------------------------------------------------------- roads
roads_raw = load("roads")
CLS = {"motorway": 0, "trunk": 0, "primary": 1, "secondary": 2, "tertiary": 3, "unclassified": 4, "residential": 4, "living_street": 5, "service": 6, "pedestrian": 7,
       "motorway_link": 1, "trunk_link": 1, "primary_link": 2, "secondary_link": 2, "tertiary_link": 3}
QUAY = ("alsó rakpart", "Jane Haining", "Antall József", "Carl Lutz", "Friedrich Born", "Slachta", "Várkert rakpart", "Raoul Wallenberg", "Angelo Rotta", "Sztehlo", "Valdemar", "Nina ")
ways, trams, peds, paths, quay_geo = [], [], [], [], []
bridge_ways = collections.defaultdict(list)
for el in roads_raw:
    t = el.get("tags", {})
    if el["type"] != "way" or not el.get("geometry"): 
        continue
    g = pts(el["geometry"]); hw = t.get("highway")
    if len(g) < 2: continue
    ls = LineString(g)
    if t.get("railway") == "tram":
        if t.get("tunnel") != "yes": trams.append((ls, t.get("bridge") == "yes"))
        continue
    if t.get("area") == "yes" or t.get("area:highway"):
        if hw in ("pedestrian", "footway") and g[0] == g[-1] and len(g) > 3: peds.append(Polygon(g).buffer(0))
        continue
    if hw in ("footway", "path", "cycleway", "track", "bridleway", "steps") and t.get("tunnel") != "yes" and t.get("bridge") != "yes":
        paths.append((ls, hw)); continue
    if hw not in CLS or t.get("tunnel") in ("yes", "building_passage", "covered") or t.get("access") in ("private", "no") and hw == "service": continue
    c = CLS[hw]; one = t.get("oneway") in ("yes", "-1", "1") or t.get("junction") == "roundabout"
    if t.get("oneway") == "-1": g = g[::-1]
    lanes = int(num(t.get("lanes"), 0) or 0)
    if not lanes: lanes = {0: 2, 1: 2, 2: 2, 3: 2, 4: 1 if one else 2, 5: 1, 6: 1, 7: 1}[c]
    w = lanes*3.15+0.9
    if c in (3, 4): w += 3.6 if c == 4 else 1.8
    if c == 6: w = 3.8
    if c == 7: w = 5.0
    w = max(w, 5.6 if c <= 3 else 4.0)
    over = t.get("bridge") not in (None, "no") and ls.intersects(river)
    r = dict(id=el["id"], g=g, n=el["nodes"] if t.get("oneway") != "-1" else el["nodes"][::-1], c=c, one=one, lanes=lanes, w=w, name=t.get("name", ""), br=None, quay=any(q in t.get("name", "") for q in QUAY) and c < 6)
    if over or (t.get("bridge") not in (None, "no") and any(k in t.get("name", "") for k in ("Margit híd", "Erzsébet híd", "Szabadság híd", "Lánchíd"))):
        for k in ("Margit híd", "Erzsébet híd", "Szabadság híd", "Lánchíd"):
            if k in t.get("name", "") or k in t.get("bridge:name", ""): r["br"] = k
        if not r["br"]:
            for k, q in {"Margit híd": (47.5146, 19.0437), "Lánchíd": (47.4989, 19.0438), "Erzsébet híd": (47.4902, 19.0484), "Szabadság híd": (47.4857, 19.0549)}.items():
                if ls.distance(Point(P(*q))) < 160: r["br"] = k
        if r["br"]: bridge_ways[r["br"]].append(r)
    ways.append(r)
ways = [w for w in ways if LineString(w["g"]).intersects(WORLD)]
log("ways", len(ways), "trams", len(trams), "bridges", {k: len(v) for k, v in bridge_ways.items()})

# lower quay carve
q = [LineString(w["g"]).buffer(9) for w in ways if w["quay"] and w["c"] < 5]
quay = unary_union(q).intersection(river.buffer(34)) if q else Polygon()
near = river.buffer(1)
pq = prep(quay.buffer(5)) if not quay.is_empty else None
pr = prep(near)
for j in range(GN):
    for i in range(GN):
        p = Point(gx[j, i], gz[j, i])
        if pq and pq.contains(p): H[j, i] = 3.4
        elif pr.contains(p): H[j, i] = 3.4 if (pq and quay.distance(p) < 20) else min(H[j, i], 6.4)
def ground(x, z):
    fx = min(max((x-X0)/G, 0), GN-1.001); fz = min(max((z-Z0)/G, 0), GN-1.001); i, j = int(fx), int(fz); a, b = fx-i, fz-j
    return (H[j, i]*(1-a)+H[j, i+1]*a)*(1-b)+(H[j+1, i]*(1-a)+H[j+1, i+1]*a)*b
log("terrain", H.min(), H.max())

# ---------------------------------------------------------------- bridges
bridges = []
for k, ws in bridge_ways.items():
    P_ = np.array([p for w in ws if w["c"] < 7 for p in [LineString(w["g"]).interpolate(d).coords[0] for d in np.arange(0, LineString(w["g"]).length, 4)]+[w["g"][-1]]])
    c = P_.mean(0); u = np.linalg.svd(P_-c)[2][0]
    if u[0] < 0: u = -u
    v = np.array([-u[1], u[0]]); t = (P_-c)@u; s = (P_-c)@v
    rv = LineString([tuple(c-u*600), tuple(c+u*600)]).intersection(river)
    tr = [(np.array(q)-c)@u for l in (rv.geoms if hasattr(rv, "geoms") else [rv]) for q in l.coords]
    lo, hi = min(tr)-46, max(tr)+46
    n = 13; ax = []
    for tt in np.linspace(lo, hi, n):
        m = np.abs(t-tt) < max(24, (hi-lo)/n)
        ax.append(float((s[m].min()+s[m].max())/2) if m.sum() else None)
    idx = [i for i, a in enumerate(ax) if a is not None]
    sv = np.interp(range(n), idx, [ax[i] for i in idx])
    if k != "Margit híd": co = np.polyfit(range(n), sv, 1); sv = np.polyval(co, range(n))
    else:
        mid = n//2; a = np.polyfit(range(mid+1), sv[:mid+1], 1); b = np.polyfit(range(mid, n), sv[mid:], 1)
        sv = np.array([np.polyval(a, i) if i < mid else np.polyval(b, i) for i in range(n)])
    line = [tuple(c+u*tt+v*q_) for tt, q_ in zip(np.linspace(lo, hi, n), sv)]
    half = {"Margit híd": 12.5, "Lánchíd": 7.4, "Erzsébet híd": 13.8, "Szabadság híd": 10.0}[k]
    road = {"Margit híd": 8.6, "Lánchíd": 3.6, "Erzsébet híd": 10.0, "Szabadság híd": 6.2}[k]
    ha, hb_ = ground(*line[0]), ground(*line[-1])
    rise = {"Margit híd": 4.6, "Lánchíd": 4.2, "Erzsébet híd": 5.2, "Szabadság híd": 4.4}[k]
    inr = [p for l in (rv.geoms if hasattr(rv, "geoms") else [rv]) for p in l.coords]
    bridges.append(dict(name=k, line=[[round(a, 2), round(b, 2)] for a, b in line], half=half, road=road, ha=round(ha, 2), hb=round(hb_, 2), rise=rise, river=[round(min(tr)-lo, 1), round(max(tr)-lo, 1)]))
    log("bridge", k, "len", round(hi-lo), "h", round(ha, 1), round(hb_, 1))
deck = {b["name"]: LineString(b["line"]).buffer(b["half"], cap_style=2) for b in bridges}
decks = unary_union(list(deck.values())) if deck else Polygon()

# ---------------------------------------------------------------- buildings
raw_b = load("buildings"); B, parts = [], []
for el in raw_b:
    t = el.get("tags", {})
    if t.get("building") in ("no", "ruins") or t.get("location") == "underground" or num(t.get("layer"), 0) < 0: continue
    for p in rings_of(el):
        if p.area < 12 or not WORLD.contains(p.representative_point()): continue
        (parts if "building:part" in t and "building" not in t else B).append((p, t))
log("buildings", len(B), "parts", len(parts))
pt = STRtree([p for p, _ in parts]); keep = []
used = set()
for p, t in B:
    ix = [i for i in pt.query(p) if p.buffer(1).contains(parts[i][0].representative_point())]
    a = sum(parts[i][0].area for i in ix)
    if ix and a > 0.55*p.area:
        for i in ix:
            if i in used: continue
            used.add(i); tt = dict(parts[i][1]); tt.setdefault("name", ""); tt["_owner"] = t.get("name", ""); tt["_part"] = 1
            for k in ("building:levels", "building:colour", "start_date"): 
                if k in t and k not in tt and "height" not in tt: tt[k] = t[k]
            keep.append((parts[i][0], tt))
        rest = p.difference(unary_union([parts[i][0].buffer(.2) for i in ix]))
        for q_ in polys(rest):
            if q_.area > 40 and q_.buffer(-1.2).area > 15: keep.append((q_, t))
    else: keep.append((p, t))
B = keep
LM = {  # key: name fragments, known position, radius
 "parliament": (("Országház",), (47.5071, 19.0457), 220), "basilica": (("bazilika",), (47.5009, 19.0540), 120), "matthias": (("Mátyás", "Nagyboldogasszony"), (47.5019, 19.0343), 90),
 "castle": (("Budavári Palota",), (47.4962, 19.0396), 300), "bastion": (("Halászbástya",), (47.5021, 19.0349), 160), "opera": (("Opera",), (47.5028, 19.0583), 120),
 "market": (("Vásárcsarnok", "vásárcsarnok"), (47.4871, 19.0586), 150), "keleti": (("Keleti",), (47.5003, 19.0839), 200), "nyugati": (("Nyugati",), (47.5106, 19.0575), 160),
 "synagogue": (("zsinagóga", "Zsinagóga"), (47.4959, 19.0607), 90), "finearts": (("Szépművészeti",), (47.5160, 19.0765), 160), "kunsthalle": (("Műcsarnok",), (47.5139, 19.0789), 120),
 "museum": (("Nemzeti Múzeum",), (47.4911, 19.0627), 120), "citadella": (("Citadella",), (47.4868, 19.0465), 200)}
def lm_key(nm, x, z):
    for k, (fr, c, r) in LM.items():
        q = P(*c)
        if any(f in nm for f in fr) and math.hypot(x-q[0], z-q[1]) < r: return k
names = collections.Counter(); lms = []
STONE = {"parliament", "basilica", "matthias", "castle", "opera", "museum", "finearts", "kunsthalle", "synagogue"}
simp = []
for p, t in B:
    q_ = p.simplify(0.4)
    if not q_.is_valid: q_ = q_.buffer(0)
    for r in polys(q_):
        if r.area > 12: simp.append((shapely.geometry.polygon.orient(r, 1.0), t))
B = simp; geo = [p for p, _ in B]; tree = STRtree(geo)
def bh(p, t):
    x, z = p.centroid.x, p.centroid.y; a = p.area; k = t.get("building", ""); h = num(t.get("height")); lv = num(t.get("building:levels"))
    west = buda(x, z); cen = P(47.4985, 19.0370); castle = west and abs(x-(-1080+(z+120)*0.42)) < 260 and -760 < z < 620
    cell = random.Random((int(x//140)*73856093) ^ (int(z//140)*19349663)); own = random.Random(int(x*7)*31+int(z*7))
    yr = num(str(t.get("start_date", "")).replace("C", "")[:4], 0) or 0
    church = k in ("church", "cathedral", "chapel", "synagogue", "basilica") or t.get("amenity") == "place_of_worship"
    if church: st = 5
    elif k in ("garage", "garages", "shed", "roof", "hut", "kiosk", "service", "greenhouse", "container", "toilets", "bunker") or a < 45: st = 7
    elif yr > 1985 or k in ("office", "commercial", "retail", "supermarket", "parking", "sports_centre") and yr == 0 and own.random() < .45: st = 3
    elif 1948 <= yr <= 1985 or (lv or 0) >= 8: st = 4
    elif castle: st = 1
    elif west and a < 420 and not (lv or 0) > 3: st = 6
    elif own.random() < .07: st = 4
    elif own.random() < .05: st = 3
    else: st = 0
    if h is None:
        if lv is None:
            lv = {0: 4+cell.randint(0, 1)+(1 if own.random() < .25 else 0), 1: 2+(own.random() < .4), 2: 4, 3: 5+own.randint(0, 2), 4: 5+own.randint(0, 3), 5: 4, 6: 2+(own.random() < .3), 7: 1}[st]
            if st == 0 and a < 110: lv = min(lv, 3)
        lv = max(1, int(round(lv))); h = {0: 4.6+3.9*(lv-1)+.7, 1: 3.9+3.4*(lv-1)+.4, 3: 4.2+3.4*(lv-1)+.6, 4: 3.6+2.95*(lv-1)+.6, 5: 4*lv+2, 6: 3.4+3.1*(lv-1)+.3, 7: 3.2*lv}[st]
        rh = num(t.get("roof:height"))
    else:
        rh = num(t.get("roof:height")); 
        if rh is None and st in (0, 1, 6): rh = min(4.5, h*.22)
        if rh and rh < h: h -= rh
        lh = {0: 3.9, 1: 3.4, 3: 3.4, 4: 2.95, 5: 4, 6: 3.1, 7: 3.2}[st]
        lv = max(1, int(round((h-.8)/lh)))
    return h, int(lv), st, rh
info = [bh(p, t) for p, t in B]
road_lines = [LineString(w["g"]) for w in ways if w["c"] <= 7 and not w["br"]]; rtree = STRtree(road_lines)
def edge_flags(i, p):
    out = []
    for ri, ring in enumerate([p.exterior, *p.interiors]):
        c = list(ring.coords); fl = []
        for (ax, az), (bx, bz) in zip(c[:-1], c[1:]):
            L = math.hypot(bx-ax, bz-az)
            if L < 1e-6: fl.append(2); continue
            nx, nz = (bz-az)/L, -(bx-ax)/L   # outward for a counter-clockwise ring in x/z
            hid = blank = 0
            for f in (.2, .5, .8):
                q_ = Point(ax+(bx-ax)*f+nx*.9, az+(bz-az)*f+nz*.9)
                for k in tree.query(q_):
                    if k != i and geo[k].contains(q_):
                        if info[k][0]+ground_b[k] >= info[i][0]+ground_b[i]-.5: hid += 1
                        else: blank += 1
                        break
            if hid >= 2: fl.append(2); continue
            if hid+blank >= 2: fl.append(1); continue
            m = Point((ax+bx)/2+nx*2, (az+bz)/2+nz*2)
            d = rtree.nearest(m); far = road_lines[d].distance(m)
            fl.append(0 if ri == 0 and far < 26 else 3)
        out.append(fl)
    return out
ground_b = []
for p, t in B:
    ex = list(p.exterior.coords); ground_b.append(min(ground(*c) for c in ex))
PAL = {"yellow": 1, "white": 4, "beige": 0, "brown": 8, "grey": 5, "gray": 5, "red": 9, "pink": 7, "green": 6, "orange": 2}
def q10(v): return int(round(v*20))
def enc(c):  # delta encode, 5 cm units
    o = []; lx = lz = 0
    for x, z in c:
        a, b = q10(x-X0), q10(z-Z0); o += [a-lx, b-lz]; lx, lz = a, b
    return o
bout = []; cells = 0; kept_geo = []
for i, (p, t) in enumerate(B):
    h, lv, st, rh = info[i]; ow = t.get("_owner") or t.get("name", "")
    key = lm_key(ow, p.centroid.x, p.centroid.y)
    mh = num(t.get("min_height"), 0) or 0
    if not mh and t.get("building:min_level"): mh = (num(t["building:min_level"], 0) or 0)*3.6
    fl = edge_flags(i, p); own = random.Random(int(p.centroid.x*3)*17+int(p.centroid.y*3))
    col = t.get("building:colour", "").lower(); ci = PAL.get(col, -1); rgb = None
    if col.startswith("#") and len(col) == 7: rgb = int(col[1:], 16)
    if ci < 0: ci = own.choice([0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8]) if st in (0, 1, 6) else own.choice([4, 5, 0, 3])
    if key in STONE or st == 5: ci = 4
    shape = t.get("roof:shape", ""); rs = {"flat": 0, "gabled": 1, "hipped": 1, "pyramidal": 2, "dome": 3, "onion": 4, "mansard": 5, "skillion": 1, "half-hipped": 1, "gambrel": 1, "cone": 2, "conical": 2, "round": 1}.get(shape, 0 if st in (3, 4, 7) else 1)
    if st == 0 and rs == 1 and own.random() < .22: rs = 5
    inset = []; d = 0
    if rs in (1, 5) and mh < 60:
        for d in (6.5, 5, 3.8, 2.6, 1.7, 1.0):
            if rs == 5 and d > 2.6: continue
            q_ = p.buffer(-d, join_style=2, mitre_limit=2.5)
            ps = [r for r in polys(q_.simplify(.3)) if r.area > 3]
            if ps: inset = ps; break
        if not inset: rs = 0
    rec = dict(r=[enc(list(r.coords)[:-1]) for r in [p.exterior, *p.interiors]], f=["".join(map(str, f)) for f in fl], h=round(h*10), l=lv, s=st, c=ci, y=round(ground_b[i]*10), k=rs)
    if rh: rec["rh"] = round(rh*10)
    if inset: rec["i"] = [[enc(list(r.coords)[:-1]) for r in [q_.exterior, *q_.interiors]] for q_ in inset]; rec["d"] = round(d*10)
    if mh: rec["m"] = round(mh*10)
    if rgb is not None: rec["rgb"] = rgb
    if t.get("_part"): rec["pt"] = 1
    if key:
        rec["lm"] = key; names[key] += 1
    if t.get("shop") or t.get("amenity") in ("restaurant", "cafe", "bar", "pub"): rec["sh"] = 1
    bout.append(rec); kept_geo.append(p)
log("buildings out", len(bout), "landmarks", dict(names), "styles", collections.Counter(r["s"] for r in bout), "roofs", collections.Counter(r["k"] for r in bout))
for k in LM:
    g = [kept_geo[i] for i, r in enumerate(bout) if r.get("lm") == k]
    if g:
        u_ = unary_union([x.buffer(.6) for x in g]); m = u_.minimum_rotated_rectangle; c = list(m.exterior.coords)
        a, b = np.subtract(c[1], c[0]), np.subtract(c[2], c[1]); la, lb = float(np.hypot(*a)), float(np.hypot(*b))
        if lb > la: a, la, lb = b, lb, la
        lms.append(dict(k=k, x=round(m.centroid.x, 1), z=round(m.centroid.y, 1), a=round(math.atan2(a[1], a[0]), 4), w=round(la, 1), d=round(lb, 1), y=round(float(ground(m.centroid.x, m.centroid.y)), 1)))
        log("landmark", lms[-1])

# ---------------------------------------------------------------- surfaces
bu = unary_union([g.buffer(1.9, join_style=2) for g in kept_geo]); log("building union")
drv = [LineString(w["g"]).buffer(w["w"]/2) for w in ways if w["c"] <= 6 and not w["br"]]
core = unary_union([LineString(w["g"]).buffer(11) for w in ways if w["c"] <= 3])
drv += [l.buffer(1.9) for l, b in trams if not b and l.intersects(core)]   # street-running tram beds are drivable
road = unary_union(drv).buffer(4.5).buffer(-4.5).difference(bu).difference(river.buffer(1.5))
road = road.buffer(-.9).buffer(.9).simplify(.12).intersection(WORLD); log("road area", round(road.area))
green = []; forest = []
for el in land:
    t = el.get("tags", {})
    if t.get("landuse") in ("grass", "forest", "village_green", "recreation_ground", "flowerbed") or t.get("leisure") in ("park", "garden") or t.get("natural") in ("wood", "scrub", "grassland"):
        ps = rings_of(el)
        green += ps
        if t.get("landuse") == "forest" or t.get("natural") in ("wood", "scrub"): forest += ps
pav = unary_union([p.buffer(0) for p in peds]+[l.buffer(1.6 if k != "steps" else 1.4) for l, k in paths]+[LineString(w["g"]).buffer(w["w"]/2) for w in ways if w["c"] == 7])
solid = unary_union([road.buffer(2.2), pav, bu])
green_u = unary_union([g.buffer(0) for g in green]).difference(river)
# unpaved Buda hillside becomes grass too
hill = Polygon([(X0-9, Z0-9)]+[(q.x-80, q.y) for q in sorted(river_pts[:5], key=lambda q: q.y)]+[(X0-9, Z1+9)]).buffer(0)
hill = hill.difference(unary_union([road.buffer(5), bu.buffer(1)]))
castle = Polygon([P(*c) for c in [(47.5065, 19.0275), (47.5062, 19.0335), (47.4985, 19.0405), (47.4925, 19.0415), (47.4925, 19.0370), (47.5000, 19.0300)]])
green_u = unary_union([green_u, hill.difference(castle)]).difference(solid).buffer(-.6).buffer(.6).simplify(.35).intersection(WORLD)
water2 = unary_union([p.buffer(0) for p in pools]) if pools else Polygon()
water2 = water2.intersection(WORLD).difference(river)
green_u = green_u.difference(water2)
log("green", round(green_u.area), "pools", round(water2.area))
def ringset(g, tol=0): return [[enc(list(r.coords)[:-1]) for r in [p.exterior, *p.interiors]] for p in polys(g) if p.area > .8]
tiles = []
base = WORLD.difference(river)
for tz in range(NT):
    for tx in range(NT):
        b = box(X0+tx*TILE, Z0+tz*TILE, X0+(tx+1)*TILE, Z0+(tz+1)*TILE)
        r = road.intersection(b); g = green_u.intersection(b); w = water2.intersection(b); s = base.intersection(b).difference(unary_union([r, g, w]))
        tiles.append([ringset(r), ringset(s), ringset(g), ringset(w)])
log("tiles")

# ---------------------------------------------------------------- graph
cnt = collections.Counter()
for w in ways:
    if w["c"] <= 6:
        for n in w["n"]: cnt[n] += 1
        cnt[w["n"][0]] += 1; cnt[w["n"][-1]] += 1
nid, nodes, edges, sn, snl = {}, [], [], {}, []
def node(n, p):
    if n not in nid: nid[n] = len(nodes); nodes.append((q10(p[0]-X0), q10(p[1]-Z0)))
    return nid[n]
def sname(s):
    if s not in sn: sn[s] = len(snl); snl.append(s)
    return sn[s]
tram_u = unary_union([l for l, _ in trams]) if trams else LineString()
bn = [b["name"] for b in bridges]
for w in ways:
    if w["c"] > 6: continue
    st = 0; n, g = w["n"], w["g"]
    for k in range(1, len(g)):
        if cnt[n[k]] > 1 or k == len(g)-1:
            seg = g[st:k+1]
            if len(seg) > 1 and all(X0 < x < X1 and Z0 < z < Z1 for x, z in seg):
                ls = LineString(seg).simplify(.25); a, b = node(n[st], seg[0]), node(n[k], seg[-1])
                if a != b: edges.append([a, b, w["c"], w["lanes"], int(w["one"]), round(w["w"]*10), sname(w["name"]), (bn.index(w["br"])+1 if w["br"] in bn else 0), enc(list(ls.coords)[1:-1])])
            st = k
log("graph", len(nodes), len(edges), "names", len(snl))

# ---------------------------------------------------------------- street furniture
rp = prep(road); bp = prep(bu); gp = prep(green_u); wp = prep(river.buffer(3)); dp = prep(decks.buffer(1))
rin = prep(road.buffer(-.25))
xs = lambda L: [v for x, z, *r in L for v in (q10(x-X0), q10(z-Z0), *r)]
nd = load("nodes"); trees, lamps, benches, bins, bollards, signals, cross, stops, columns = ([] for _ in range(9))
el_ways = [(LineString(w["g"]), w) for w in ways if w["c"] <= 6 and not w["br"]]; wt = STRtree([l for l, _ in el_ways])
def dir_at(p):
    i = wt.nearest(p); l, w = el_ways[i]; d = l.project(p); a, b = l.interpolate(max(0, d-1)), l.interpolate(min(l.length, d+1))
    return math.atan2(b.y-a.y, b.x-a.x), w, l.distance(p)
for e in nd:
    t = e.get("tags", {}); x, z = P(e["lat"], e["lon"]); p = Point(x, z)
    if not WORLD.contains(p): continue
    free = not rp.contains(p) and not bp.contains(p) and not wp.contains(p)
    if t.get("natural") == "tree" and free and not dp.contains(p): trees.append((x, z))
    elif t.get("highway") == "street_lamp" and free: lamps.append((x, z))
    elif t.get("amenity") == "bench" and free: benches.append((x, z, int(math.degrees(dir_at(p)[0])) % 360))
    elif t.get("amenity") == "waste_basket" and free: bins.append((x, z))
    elif t.get("barrier") == "bollard" and free: bollards.append((x, z))
    elif t.get("highway") == "traffic_signals":
        a, w, d = dir_at(p)
        if d < 2: signals.append((x, z, int(math.degrees(a)) % 360, round(w["w"]*10)))
    elif t.get("highway") == "crossing" and t.get("crossing") not in ("unmarked", "no", "informal"):
        a, w, d = dir_at(p)
        if d < 1.5 and w["c"] <= 5: cross.append((x, z, int(math.degrees(a)) % 360, round(w["w"]*10)))
    elif t.get("highway") == "bus_stop" and free: stops.append((x, z, int(math.degrees(dir_at(p)[0])) % 360))
    elif t.get("advertising") == "column" and free: columns.append((x, z))
osm_trees = len(trees)
for p in polys(green_u):
    f = any(q_.intersects(p) for q_ in forest); den = 55 if f else 150
    n = min(int(p.area/den), 900); a, b, c, d = p.bounds; pp = prep(p.buffer(-1.5))
    for _ in range(n):
        q_ = Point(rnd.uniform(a, c), rnd.uniform(b, d))
        if pp.contains(q_): trees.append((q_.x, q_.y))
def spaced(L, d):
    seen, out = set(), []
    for t in L:
        k = (int(t[0]//d), int(t[1]//d))
        if any((k[0]+i, k[1]+j) in seen for i in (0,) for j in (0,)): continue
        seen.add(k); out.append(t)
    return out
trees = spaced(trees, 3.2)
lampset = {(int(x//12), int(z//12)) for x, z in lamps}; parked = []; signs = []; tables = []
xing = STRtree([Point(c[0], c[1]) for c in cross]) if cross else None
ends = STRtree([Point(X0+a/20, Z0+b/20) for a, b in nodes])
for l, w in el_ways:
    L = l.length; hw = w["w"]/2
    if w["c"] <= 5:
        step = 26 if w["c"] < 4 else 30; d = step/2; side = 1
        while d < L:
            a, b = l.interpolate(d), l.interpolate(min(L, d+.5)); th = math.atan2(b.y-a.y, b.x-a.x)
            for s in ((1, -1) if w["c"] < 3 else (side,)):
                for off in (hw+.7, hw+1.6, hw-.4):
                    x, z = a.x-math.sin(th)*off*s, a.y+math.cos(th)*off*s; p = Point(x, z); k = (int(x//12), int(z//12))
                    if not rp.contains(p) and not bp.contains(p) and not wp.contains(p) and k not in lampset:
                        lampset.add(k); lamps.append((x, z)); 
                        if rnd.random() < .3: bins.append((x+.8, z+.3))
                        break
            side = -side; d += step
    if w["c"] in (3, 4, 5) and L > 24:
        for s in ((1, -1) if not (w["one"] and w["c"] == 5) else (1,)):
            d = 9
            while d < L-9:
                d += 5.9
                if rnd.random() < .2: continue
                a, b = l.interpolate(d), l.interpolate(min(L, d+.5)); th = math.atan2(b.y-a.y, b.x-a.x); off = hw-1.05
                x, z = a.x-math.sin(th)*off*s, a.y+math.cos(th)*off*s; p = Point(x, z)
                if not all(rin.contains(Point(x+math.cos(th)*e_*2.0-math.sin(th)*o_*.75, z+math.sin(th)*e_*2.0+math.cos(th)*o_*.75)) for e_ in (-1, 1) for o_ in (-1, 1)): continue
                if xing is not None and len(xing.query(p.buffer(7))): continue
                if len([1 for k in ends.query(p.buffer(9)) if cnt and True]) and any(LineString(v["g"]).distance(p) < v["w"]/2+.6 for v in [el_ways[k][1] for k in wt.query(p.buffer(8))] if v is not w and v["id"] != w["id"]): continue
                if tram_u.length and tram_u.distance(p) < 2.6: continue
                h = th if (w["one"] or s == 1) else th+math.pi
                parked.append((x, z, int(math.degrees(h)) % 360))
parked = spaced(parked, 2.4)
pavp = prep(pav)
for i, r in enumerate(bout):
    if r["s"] not in (0, 1) or r.get("m"): continue
    c = list(kept_geo[i].exterior.coords)
    for (a, b), f in zip(zip(c[:-1], c[1:]), r["f"][0]):
        if f != "0": continue
        L = math.dist(a, b)
        if L < 12 or rnd.random() > .16: continue
        nx, nz = (b[1]-a[1])/L, -(b[0]-a[0])/L
        for k in range(int((L-4)//3.4)):
            t_ = (3+k*3.4)/L; x, z = a[0]+(b[0]-a[0])*t_+nx*3.4, a[1]+(b[1]-a[1])*t_+nz*3.4; p = Point(x, z)
            if not rp.contains(p) and not bp.contains(p) and pavp.contains(p): tables.append((x, z))
for x, z, a, w in signals[:]: pass
log(dict(trees=len(trees), osm_trees=osm_trees, lamps=len(lamps), parked=len(parked), benches=len(benches), bins=len(bins), bollards=len(bollards), signals=len(signals), crossings=len(cross), stops=len(stops), columns=len(columns), tables=len(tables)))
tl = linemerge([l for l, b in trams]) if trams else LineString()
tl = [l.simplify(.2) for l in (tl.geoms if hasattr(tl, "geoms") else [tl]) if l.length > 20 and l.intersects(WORLD)]
rails = []
for l in tl:
    for q_ in (lambda g: g.geoms if hasattr(g, "geoms") else [g])(l.intersection(WORLD)):
        if q_.geom_type == "LineString" and q_.length > 8: rails.append(enc(q_.coords))
hq = [round(float(v)*20) for v in H.reshape(-1)]; hd = [hq[0]]+[b-a for a, b in zip(hq, hq[1:])]
# outer low resolution terrain for the horizon
ON = 48; ox, oz = np.meshgrid(np.linspace(X0-1500, X1+1500, ON), np.linspace(Z0-1300, Z1+1300, ON)); a_, b_ = dem_px(ox, oz)
ohm = ndimage.map_coordinates(ndimage.gaussian_filter(dem, 4), [b_, a_], order=1, mode="nearest")-WATER_ABS
city = dict(v=1, x0=X0, z0=Z0, tile=TILE, nt=NT, g=G, gn=GN, h=hd, b=bout, t=tiles, river=ringset(river.intersection(WORLD)), bridges=bridges, nodes=[v for n in nodes for v in n], edges=edges, names=snl, lm=lms, rails=rails,
    trees=xs(sorted(trees, key=lambda t: (t[0]//64, t[1]))), lamps=xs(lamps), parked=xs(parked), benches=xs(benches), bins=xs(bins), bollards=xs(bollards), signals=xs(signals), cross=xs(cross), stops=xs(stops), columns=xs(columns), tables=xs(tables),
    outer=dict(n=ON, x0=X0-1500, z0=Z0-1300, x1=X1+1500, z1=Z1+1300, h=[round(float(v)) for v in ohm.reshape(-1)]),
    src="Map data (c) OpenStreetMap contributors, ODbL 1.0. Elevation: Mapzen Terrain Tiles (SRTM, EU-DEM, Copernicus).")
s = json.dumps(city, separators=(",", ":"), ensure_ascii=False).encode(); z_ = gzip.compress(s, 9)
open(f"{OUT}/city.json.gz", "wb").write(z_); log("city.json", len(s)//1024, "KB, gz", len(z_)//1024, "KB")
S = .42; im = Image.new("RGB", (int((X1-X0)*S), int((Z1-Z0)*S)), (150, 146, 138)); d = ImageDraw.Draw(im); T = lambda c: [((x-X0)*S, (z-Z0)*S) for x, z, *_ in c]
for g, c in ((green_u, (96, 130, 76)), (road, (62, 62, 66)), (river, (70, 110, 140)), (water2, (70, 110, 140))):
    for p in polys(g):
        d.polygon(T(p.exterior.coords), fill=c)
        for r in p.interiors: d.polygon(T(r.coords), fill=(150, 146, 138) if c != (62, 62, 66) else (172, 168, 160))
SC = [(214, 186, 140), (230, 214, 150), (0, 0, 0), (140, 170, 200), (180, 140, 170), (250, 250, 250), (200, 150, 120), (120, 120, 120)]
for p, r in zip(kept_geo, bout): d.polygon(T(p.exterior.coords), fill=(230, 60, 60) if r.get("lm") else SC[r["s"]])
for b in bridges: d.line(T(b["line"]), fill=(240, 200, 60), width=6)
for x, z, *_ in parked: d.point(((x-X0)*S, (z-Z0)*S), fill=(255, 80, 200))
im.save(f"{OUT}/preview.png"); log("done")
