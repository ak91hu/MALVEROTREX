"""Cuts, cleans and levels real recordings (FSD50K / Freesound, every clip CC0) into one bank for the game, and the radio's songs.
python tools/build_audio.py <out dir> [clip cache dir]   needs numpy scipy and ffmpeg with libopus; writes sounds.bin, radio*.ogg and sounds.txt (measurements)."""
import json, os, struct, subprocess, sys, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt
SR = 48000; URL = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/"
# family: (level in LUFS over the loudest 400 ms, rate it is stored at, takes). A take is (clip, start s, length s, options); "split" cuts one clip at every hit.
SHOT = dict(
    crash=(-14, 48000, [("346299d", 3.55, 3.2), ("346300d", 3.55, 3.2), ("426021d", 1.35, 2.6), ("209965e", 8.9, 2.6), ("83507e", 5.1, 2.0), ("235615e", 1.2, 2.2), ("406197d", .2, 2.0), ("334683d", .7, 2.2)]),
    bump=(-18, 48000, [("157256d", 0, .7), ("157257d", 0, .5), ("424031e", 0, .3), ("433591e", 4.2, 1.0), ("387981d", 2.3, .6), ("387983d", 2.8, .6), ("369924d", 0, .7, dict(split=4)), ("400866d", 0, .8, dict(split=4))]),
    metal=(-19, 48000, [("13853d", 0, 1.2), ("13889d", 0, 1.2), ("13891d", 0, 1.2), ("13900d", 0, 1.2), ("78484e", 0, 2.4), ("48980d", 0, 1.6)]),
    glass=(-18, 48000, [(i+"d", 0, 1.6) for i in "173560 173580 173581 173585 173592 173593 173595 173600 173604 173606 173609 173613".split()]+[("203373d", 0, 1.2), ("203375d", 0, 1.2)]),
    shop=(-15, 48000, [("347648e", 0, 3.0), ("328611d", 0, 3.0), ("112213e", 0, 1.8, dict(split=4)), ("321143d", 0, 2.6)]),
    wood=(-18, 48000, [("183450d", 0, 1.2), ("183453d", 0, .85, dict(split=2)), ("164472d", 0, 1.2), ("144945d", 0, 1.2), ("144890d", 0, 1.2), ("109359d", .9, 1.4), ("349271d", 0, 1.6), ("378292d", 0, 1.4)]),
    thud=(-19, 48000, [("369076d", 0, 1.0), ("369079d", 0, .9), ("369096d", 0, 1.0), ("369109d", 0, .8), ("369114d", 0, .7)]),
    boom=(-12, 48000, [("132929d", 0, 6.0), ("367622d", 0, 5.0), ("388329d", .1, 4.0), ("186965d", 0, 3.4), ("67527d", 0, 3.7)]),
    horn=(-19, 48000, [("331542d", 0, 1.6, dict(split=5)), ("331540d", 0, 1.6, dict(split=5)), ("164625d", .25, .9), ("164626d", .5, 1.6), ("371833d", 0, .9), ("210254e", .2, 1.2), ("118070e", .35, .9)]),
    woman=(-18, 48000, [("219693e", .1, 1.9), ("222537d", 0, 2.4, dict(fade=.5)), ("169811d", .3, 1.6), ("241515d", .1, 1.8), ("241591d", .3, 1.5)]),
    man=(-18, 48000, [("203594e", 0, 1.0), ("416545e", 0, 1.1), ("221548e", .2, 1.9), ("131709d", 0, 1.7, dict(split=4)), ("344415d", .1, .6), ("344416d", .1, .5), ("344417d", .1, .5), ("242628d", 0, .8), ("242629d", 0, .7), ("241578d", 0, .9)]),
    ding=(-24, 48000, [("434627d", 0, 1.1), ("323128d", 0, 1.6), ("383594d", 0, 1.8)]),
    church=(-26, 24000, [("120833e", 0, 6.0), ("321628e", 0, 7.0)]),
    note=(-26, 24000, [("373577d", 0, 2.2), ("373585d", 0, 2.2)]),
    bird=(-32, 48000, [("189523d", 0, 2.6), ("189530d", 0, 1.7), ("189539d", 0, 2.2)]),
    alarm=(-22, 48000, [("51747d", 0, 2.6)]),
    airbrake=(-20, 48000, [("393663d", .5, 1.4)]))
# steady sounds: (level, rate, clip, from s, to s, options); the end is folded over the start and the joint is placed where both sides look alike.
LOOP = dict(
    ev=(-24, 48000, "93344e", 1.0, 13.5, dict(hp=90, lp=6000)), road=(-22, 24000, "404975d", 2, 20, dict(hp=40)), setts=(-22, 24000, "84909e", 1, 19, dict(hp=60, lp=5000)), gravel=(-22, 48000, "97605e", 3, 21, dict(hp=60)), wind=(-24, 24000, "162417d", 0, 6.1, dict(hp=120)),
    skid=(-19, 48000, "233558e", .2, 1.8, dict(hp=180)), skid2=(-19, 48000, "104026d", .5, 1.5, dict(hp=180)), spin=(-20, 48000, "152657d", .95, 1.95, dict(hp=60)), scrape=(-20, 48000, "391752d", .15, 1.75, dict(hp=200)), scrape2=(-20, 48000, "51105d", 1.3, 7.2, dict(hp=120)), fire=(-24, 24000, "387924d", 1, 17, {}),
    idle=(-22, 48000, "401552d", .05, 3.0, dict(hp=35)), mid=(-22, 48000, "401555d", .05, 2.7, dict(hp=35)), high=(-22, 48000, "401551d", .05, 1.95, dict(hp=35)), diesel=(-22, 48000, "386792d", .1, 8.5, dict(hp=35)), bus=(-22, 48000, "379383d", .3, 9.0, dict(hp=35)),
    honk=(-19, 48000, "164627d", .5, 1.3, {}), wail=(-20, 48000, "268809d", 4.4, 9.0, dict(hp=420, fold=.12)), yelp=(-20, 48000, "268221d", 0, .69, dict(hp=420, fold=.02)), tram=(-22, 24000, "398683d", 6, 13, dict(hp=40)), squeal=(-24, 48000, "417657d", 1.2, 5.6, dict(hp=700)),
    day=(-30, 48000, "263523d", 1, 24, dict(hp=60, stereo=1)), night=(-34, 24000, "251960d", 3, 18, dict(hp=50, stereo=1)))
# the radio: songs their authors released as CC0 on opengameart.org (file, from s, to s)
RADIO = [("Cyberpunk%20Moonlight%20Sonata%20v2_0.mp3", 0, 117), ("S31-Night%20Prowler_0.ogg", 0, 153), ("Bartender_0.mp3", 0, 170), ("007_Synthwave_421k.mp3", 60, 240)] # joth, Section 31, TAD, cynicmusic
CRUSH, STONES = "164747e", "369981e"

def fetch(t, cache):
    f = f"{cache}/{t[:-1]}.wav"
    if not os.path.exists(f):
        d = urllib.request.urlopen(urllib.request.Request(URL+dict(d="dev", e="eval")[t[-1]]+f"/{t[:-1]}.wav", headers={"User-Agent": "asset-build/1.0"}), timeout=90).read()
        open(f, "wb").write(d)
def read(t, cache, ch=1):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{cache}/{t[:-1]}.wav", "-f", "f32le", "-ac", str(ch), "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(r, "<f4").reshape(-1, ch).T.astype(np.float64)
def hp(x, f): return sosfiltfilt(butter(2, f, "high", fs=SR, output="sos"), x)
def lp(x, f): return sosfiltfilt(butter(2, f, "low", fs=SR, output="sos"), x)
def k_weight(x): # ITU-R BS.1770 at 48 kHz
    return sosfilt([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585], [1, -2, 1, 1, -1.99004745483398, .99007225036621]], x)
def loud(x, win=.4): # loudest window, LUFS
    p = (k_weight(np.atleast_2d(x))**2).sum(0); n = min(int(win*SR), len(p)); c = np.cumsum(np.r_[0, p]); return -.691+10*np.log10(((c[n:]-c[:-n]).max()/(win*SR))+1e-12)
def limit(x, top=.84): # peaks are rounded off, never cut
    e = np.abs(np.atleast_2d(x)).max(0); n = int(.002*SR); m = uniform_filter1d(maximum_filter1d(e, 2*n+1), n); return x*np.minimum(1, top/np.maximum(m, 1e-9))
def level(x, target):
    for _ in range(3): x = limit(x*10**((target-loud(x))/20))
    return x
def onsets(x, want, gap=.3):
    n = int(.005*SR); e = 20*np.log10(np.sqrt((x[:len(x)//n*n].reshape(-1, n)**2).mean(1))+1e-6); top = e.max(); out = []
    for i in range(len(e)):
        if e[i] > top-22 and e[i]-e[max(0, i-14):max(1, i-2)].mean() > 14 and (not out or (i-out[-1])*.005 > gap): out.append(i)
    out.sort(key=lambda i: -e[i:i+30].max()); return sorted(i*n for i in out[:want])
def shot(x, a, n, fade=None): # starts 2 ms before the attack, ends in silence
    x = x[int(a*SR):int((a+n)*SR)] if a else x[:int(n*SR)]; e = np.abs(x); i = int(np.argmax(e > e.max()*.06)); x = x[max(0, i-96):].copy(); f = int((fade or min(.35, len(x)/SR*.4))*SR); x[-f:] *= np.cos(np.linspace(0, np.pi/2, f))**2; x[:48] *= np.linspace(0, 1, 48); return x
def loop(x, a, b, fold=.25): # x: channels x samples
    n = int(min(fold, (b-a)*.2)*SR); w = int(.04*SR); s = int(a*SR); e0 = min(int(b*SR), x.shape[1]-max(n, w)-1); m = x.mean(0); ref = m[s:s+w]; best = (-9, e0)
    for e in range(max(s+4*n, e0-int(.12*SR)), e0, 3): # the joint sits where the wave goes on as it began
        q = m[e:e+w]; c = (q@ref)/np.sqrt((q@q)*(ref@ref)+1e-12)
        if c > best[0]: best = (c, e)
    e = best[1]; y = x[:, s:e].copy(); t = np.linspace(0, np.pi/2, n); y[:, :n] = y[:, :n]*np.sin(t)+x[:, e:e+n]*np.cos(t); return y, best[0]
def opus(x, rate, kbps): # x: channels x samples at 48 kHz
    x = np.atleast_2d(x); r = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ac", str(len(x)), "-ar", str(SR), "-i", "-", "-c:a", "libopus", "-b:a", f"{kbps}k", "-vbr", "on", "-application", "audio", "-map_metadata", "-1", "-fflags", "+bitexact", "-f", "ogg", "-"], input=x.T.astype("<f4").tobytes(), capture_output=True, check=True); return r.stdout
def back(d, ch): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-f", "ogg", "-i", "-", "-f", "f32le", "-ac", str(ch), "-ar", str(SR), "-"], input=d, capture_output=True, check=True).stdout, "<f4").reshape(-1, ch).T
if __name__ == "__main__":
    out = sys.argv[1]; cache = sys.argv[2] if len(sys.argv) > 2 else out+"/clips"; os.makedirs(cache, exist_ok=True); os.makedirs(out, exist_ok=True)
    ids = {t[0] for _, _, l in SHOT.values() for t in l} | {v[2] for v in LOOP.values()} | {CRUSH, STONES}
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda t: fetch(t, cache), sorted(ids)))
    def song(i): # levelled once as a whole, faded where it is cut
        u, a, b = RADIO[i]; f = f"{cache}/song{i}"
        if not os.path.exists(f): d = urllib.request.urlopen(urllib.request.Request("https://opengameart.org/sites/default/files/"+u, headers={"User-Agent": "asset-build/1.0"}), timeout=120).read(); open(f, "wb").write(d)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a), "-t", str(b-a), "-i", f, "-vn", "-map_metadata", "-1", "-af", f"loudnorm=I=-18:TP=-2:LRA=9,afade=t=in:d={1.5 if a else .01},afade=t=out:st={b-a-5}:d=5", "-ar", "48000", "-ac", "2", "-c:a", "libopus", "-b:a", "48k", "-vbr", "constrained", "-fflags", "+bitexact", f"{out}/radio{i}.ogg"], check=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(song, range(len(RADIO))))
    items, raw = [], {}
    for fam, (lv, rate, takes) in SHOT.items():
        raw[fam] = []
        for t, a, n, *o in takes:
            o = o[0] if o else {}; x = hp(read(t, cache)[0], 30)
            raw[fam] += [shot(x[i:], 0, n, o.get("fade")) for i in (max(0, j-240) for j in onsets(x, o["split"]))] if "split" in o else [shot(x, a, n, o.get("fade"))]
    grit = hp(read(CRUSH, cache)[0], 60); drops = hp(read(STONES, cache)[0], 30); hits = [shot(drops[max(0, i-240):], 0, .9) for i in onsets(drops, 8)]; r = np.random.default_rng(4); at = lambda s, x, y, g=1: s.__setitem__(slice(x, min(len(s), x+len(y))), s[x:x+len(y)]+y[:max(0, len(s)-x)]*g)
    def fall(sec, body, n, dec, slow=1): # masonry coming down: a dull blow, single stones, and the grind of broken pieces
        s = np.zeros(int(sec*SR)); b = level(raw["thud"][body % 5], -16); at(s, 0, b, 1.3); a = int(r.uniform(1, 22)*SR); g = grit[a:a+int(sec*SR/slow)]; g = np.interp(np.arange(len(s))/slow, np.arange(len(g)), g); t = np.arange(len(s))/SR; at(s, 0, g/np.sqrt((g**2).mean())*np.exp(-t*dec)*(1-np.exp(-t*40)), .10)
        for _ in range(n): at(s, int(r.beta(1.1, 2.6)*sec*.8*SR), level(hits[r.integers(len(hits))], -20), r.uniform(.3, 1))
        return shot(s, 0, sec)
    raw["stone"] = [fall(1.7, i, 4+i, 3.2) for i in range(6)]
    def collapse(i): # a whole house: the blast body slowed down under many falls
        s = np.zeros(int(7*SR)); low = lp(raw["boom"][i], 900); low = np.interp(np.arange(int(len(low)*1.6))/1.6, np.arange(len(low)), low); at(s, 0, level(low, -15)); t = np.arange(len(s))/SR; a = int((2+i*9)*SR); g = np.interp(np.arange(len(s))/1.5, np.arange(int(5*SR)), grit[a:a+int(5*SR)]); at(s, 0, g/np.sqrt((g**2).mean())*np.minimum(1, t*3)*np.exp(-np.maximum(0, t-2.2)*.9), .16)
        for k in range(11): at(s, int(r.beta(1.3, 2)*5*SR), level(raw["stone"][r.integers(6)], -19), r.uniform(.4, 1))
        for k in range(3): at(s, int(r.uniform(.1, 2)*SR), level(raw["wood"][r.integers(6)], -22)); at(s, int(r.uniform(.1, 2.5)*SR), level(raw["glass"][r.integers(8)], -25))
        return shot(s, 0, 7, 2)
    raw["collapse"] = [collapse(i) for i in range(2)]; LV = {k: v[:2] for k, v in SHOT.items()} | dict(stone=(-17, 48000), collapse=(-12, 48000)); rep = []
    for fam, l in raw.items():
        for i, x in enumerate(l): items.append((fam, i, level(x, LV[fam][0])[None], LV[fam][1], 0, 0, 1))
    for fam, (lv, rate, t, a, b, o) in LOOP.items():
        x = read(t, cache, 2 if o.get("stereo") else 1); x = np.array([hp(c, o.get("hp", 30)) for c in x]); x = np.array([lp(c, o["lp"]) for c in x]) if "lp" in o else x; y, c = loop(x, a, b, o.get("fold", .25)); y = level(y, lv); p = int(.06*SR); L = y.shape[1]; items.append((fam, 0, np.concatenate([y[:, -p:], y, y[:, :p]], 1), rate, .06, L/SR, c))
    with ThreadPoolExecutor(4) as ex: enc = list(ex.map(lambda q: opus(q[2], q[3], (96 if len(q[2]) > 1 else 64) if q[3] == 48000 else 48 if len(q[2]) > 1 else 32), items))
    H, B, off = [], [], 0
    for (fam, i, x, rate, a, L, c), d in zip(items, enc):
        y = back(d, len(x)); pk = 20*np.log10(np.abs(y).max()); H.append([fam, off, len(d), rate, round(a, 4), round(L, 5)]); B.append(d); off += len(d); rep.append(f"{fam:9s}{i:3d} {x.shape[1]/SR:6.2f} s  {loud(y):6.1f} LUFS  peak {pk:5.1f} dB  {len(d)//1024:4d} KB  length {y.shape[1]-x.shape[1]:+d}"+(f"  joint {c:.2f}" if L else ""))
        if pk > -.1 or abs(y.shape[1]-x.shape[1]) > 960: rep[-1] += "  CHECK"
    j = json.dumps(H, separators=(",", ":")).encode(); j += b" "*(-len(j) % 4); open(out+"/sounds.bin", "wb").write(struct.pack("<I", len(j))+j+b"".join(B))
    rep.append(f"{len(H)} sounds, {sum(x.shape[1] for _, _, x, *_ in items)/SR:.0f} s, {(off+len(j))//1024} KB; decoded {sum(x.size*q/SR*4 for _, _, x, q, *_ in items)/1e6:.0f} MB"); open(out+"/sounds.txt", "w").write("\n".join(rep)); print("\n".join(rep))
