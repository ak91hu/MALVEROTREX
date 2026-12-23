"""Contact sheets of CC0 materials and skies from ambientCG, to choose from. Runs on a CI runner."""
import io, json, os, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "city-game-build/1.0"}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
Q = {"asphalt": ("Material", "asphalt", 40), "paving": ("Material", "paving stones", 60), "plaster": ("Material", "plaster", 24), "bricks": ("Material", "bricks", 40), "roof": ("Material", "roofing tiles", 24),
     "ground": ("Material", "grass ground", 24), "concrete": ("Material", "concrete", 24), "facade": ("Material", "travertine marble rock wall", 24),
     "daysky": ("HDRI", "DaySkyHDRI", 60), "evesky": ("HDRI", "EveningSkyHDRI", 60), "leaf": ("Atlas", "leaf", 40)}
def run(k):
    t, q, n = Q[k]; r = []
    for tt in ([t] if t != "Atlas" else ["Atlas", "Decal", "Material"]):
        try: r += json.loads(get("https://ambientcg.com/api/v2/full_json?" + urllib.parse.urlencode({"type": tt, "q": q, "limit": n, "include": "imageData,downloadData", "sort": "Popular"})))["foundAssets"]
        except Exception as e: print(k, tt, e)
    cell = 190; cols = 8; r = r[:64]
    im = Image.new("RGB", (cols*cell, ((len(r)+cols-1)//cols or 1)*(cell+16)), "white"); d = ImageDraw.Draw(im)
    def one(a):
        i, x = a
        try:
            pv = x.get("previewImage", {}); u = pv.get("256-JPG-FFFFFF") or pv.get("256-PNG") or list(pv.values())[0]
            p = Image.open(io.BytesIO(get(u))).convert("RGB").resize((cell-4, cell-4)); return i, x["assetId"], p
        except Exception as e: return i, x["assetId"], None
    for i, a, p in ThreadPoolExecutor(8).map(one, enumerate(r)):
        x, y = i % cols*cell, i//cols*(cell+16)
        if p: im.paste(p, (x, y))
        d.text((x+2, y+cell-2), a, fill="black")
    im.save(f"{OUT}/{k}.jpg", quality=85); print(k, len(r), [x["assetId"] for x in r])
    if r: print(k, "downloads", list(r[0].get("downloadFolders", {}).get("default", {}).get("downloadFiletypeCategories", {}).items())[:1].__repr__()[:900])
with ThreadPoolExecutor(4) as ex: list(ex.map(run, Q))
