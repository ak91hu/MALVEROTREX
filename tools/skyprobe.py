import io, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "malverotrex-city-build/1.0"}), timeout=60).read()
A = json.loads(get("https://api.polyhaven.com/assets?t=hdris")); K = sorted(k for k in A if "puresky" in k); print(len(K), K)
im = Image.new("RGB", (5*300, ((len(K)+4)//5)*172), "white"); d = ImageDraw.Draw(im)
def one(k):
    try: return k, Image.open(io.BytesIO(get(f"https://cdn.polyhaven.com/asset_img/thumbs/{k}.png?width=300&height=150"))).convert("RGB")
    except Exception as e: print(k, e); return k, None
for i, (k, p) in enumerate(ThreadPoolExecutor(8).map(one, K)):
    x, y = i % 5*300, i//5*172
    if p: im.paste(p.resize((296, 148)), (x, y))
    d.text((x+2, y+150), k.replace("_puresky", ""), fill="black")
im.save(f"{OUT}/sky.jpg", quality=85); print(json.dumps(json.loads(get(f"https://api.polyhaven.com/files/{K[0]}"))["hdri"])[:500])
