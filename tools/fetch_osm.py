"""Download the central Budapest extract (OpenStreetMap, ODbL) and elevation tiles. Runs on a CI runner."""
import gzip, io, json, os, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

S, W, N, E = 47.4800, 19.0270, 47.5205, 19.0860
OUT = sys.argv[1] if len(sys.argv) > 1 else "build/raw"
os.makedirs(OUT, exist_ok=True)
BB = f"({S},{W},{N},{E})"
MIRRORS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.private.coffee/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
Q = {
 "buildings": f'(way["building"]{BB};relation["building"]{BB};way["building:part"]{BB};relation["building:part"]{BB};);out geom;',
 "roads": f'(way["highway"]{BB};way["railway"~"tram|rail|light_rail"]{BB};way["man_made"="bridge"]{BB};relation["man_made"="bridge"]{BB};way["area:highway"]{BB};);out geom;',
 "land": f'(way["natural"~"water|wood|scrub|grassland"]{BB};relation["natural"="water"]{BB};way["waterway"="riverbank"]{BB};relation["waterway"="riverbank"]{BB};way["landuse"~"grass|forest|recreation_ground|village_green|flowerbed"]{BB};relation["landuse"~"grass|forest"]{BB};way["leisure"~"park|garden|pitch|playground"]{BB};relation["leisure"~"park|garden"]{BB};way["natural"="tree_row"]{BB};way["barrier"]{BB};);out geom({S},{W},{N},{E});',
 "nodes": f'(node["natural"="tree"]{BB};node["highway"~"street_lamp|traffic_signals|crossing|bus_stop"]{BB};node["amenity"~"bench|waste_basket|fountain|telephone|post_box|bicycle_parking"]{BB};node["barrier"="bollard"]{BB};node["historic"]{BB};node["advertising"]{BB};node["railway"="tram_stop"]{BB};);out;',
}
UA = {"User-Agent": "city-game-build/1.0", "Accept-Encoding": "gzip"}

def get(url, data=None, timeout=240):
    r = urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA), timeout=timeout)
    b = r.read()
    return gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b

def overpass(name):
    body = urllib.parse.urlencode({"data": f"[out:json][timeout:200][maxsize:1073741824];{Q[name]}"}).encode()
    for i in range(10):
        m = MIRRORS[i % len(MIRRORS)]
        try:
            t = time.time(); b = get(m, body); j = json.loads(b)
            if j.get("remark") and "error" in j["remark"]: raise RuntimeError(j["remark"])
            if len(j["elements"]) < 50: raise RuntimeError("too few elements")
            open(f"{OUT}/{name}.json", "wb").write(b)
            print(name, len(j["elements"]), "elements", len(b)//1024, "KB", m, round(time.time()-t, 1), "s", flush=True)
            return
        except Exception as e:
            print(name, "retry", m, str(e)[:160], flush=True); time.sleep(4 + 3*i)
    raise SystemExit(f"could not fetch {name}")

def dem():
    import math
    from PIL import Image
    z = 14
    def t(lat, lon):
        n = 2**z; la = math.radians(lat)
        return (lon+180)/360*n, (1-math.asinh(math.tan(la))/math.pi)/2*n
    x0, y0 = t(N, W); x1, y1 = t(S, E)
    xs = range(int(x0)-1, int(x1)+2); ys = range(int(y0)-1, int(y1)+2)
    im = Image.new("RGB", (256*len(xs), 256*len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            b = get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png")
            im.paste(Image.open(io.BytesIO(b)).convert("RGB"), (256*i, 256*j))
    im.save(f"{OUT}/dem.png"); json.dump({"z": z, "x0": xs[0], "y0": ys[0]}, open(f"{OUT}/dem.json", "w"))
    print("dem", im.size, flush=True)

with ThreadPoolExecutor(3) as ex:
    fs = [ex.submit(overpass, k) for k in Q] + [ex.submit(dem)]
    for f in fs: f.result()
