"""Sculpt the facade modules as height fields and bake albedo, normal, occlusion and height. Runs on a CI runner."""
import os, sys, math
import numpy as np
from PIL import Image
from scipy import ndimage
from concurrent.futures import ProcessPoolExecutor
OUT = sys.argv[1]; R = 512; SS = 2; N = R*SS
WALL, TRIM, OWN, GLASS = 1.0, .72, .40, 0.0
sst = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a+1e-9), 0, 1))
def noise(seed, scale, oct=4, n=N, stretch=(1, 1)):
    r = np.random.default_rng(seed); o = np.zeros((n, n)); a = 1; t = 0
    for k in range(oct):
        s = max(2, int(scale*2**k)); g = r.random((max(2, int(s*stretch[1])), max(2, int(s*stretch[0])))); g = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
        yy, xx = np.mgrid[0:n, 0:n]/n; o += a*ndimage.map_coordinates(g, [yy*(g.shape[0]-1), xx*(g.shape[1]-1)], order=1, mode="wrap"); t += a; a *= .5
    return o/t
class M:
    def __init__(s, W, H, seed=0):
        s.W, s.H, s.seed = W, H, seed
        s.x = (np.arange(N)+.5)/N*W; s.y = (N-.5-np.arange(N))/N*H; s.X, s.Y = np.meshgrid(s.x, s.y)
        s.h = np.zeros((N, N)); s.m = np.full((N, N), WALL); s.c = np.full((N, N, 3), .82); s.dirt = np.zeros((N, N)); s.px = H/N
    def rect(s, x0, x1, y0, y1): return np.maximum(np.maximum(x0-s.X, s.X-x1), np.maximum(y0-s.Y, s.Y-y1))
    def circ(s, x, y, r): return np.hypot(s.X-x, s.Y-y)-r
    def arch(s, x0, x1, y0, y1):  # round-topped opening, y1 = crown
        r = (x1-x0)/2; cx = (x0+x1)/2; return np.where(s.Y > y1-r, s.circ(cx, y1-r, r), s.rect(x0, x1, y0, y1))
    def tri(s, x0, x1, y0, y1):
        cx = (x0+x1)/2; k = (y1-y0)/((x1-x0)/2); n = math.hypot(1, k)
        return np.maximum(y0-s.Y, np.maximum((s.Y-y1+k*np.abs(s.X-cx))/n, y0-s.Y))
    def seg(s, x0, x1, y0, y1):
        w = (x1-x0)/2; f = y1-y0; r = (w*w+f*f)/(2*f); cx = (x0+x1)/2; return np.maximum(y0-s.Y, s.circ(cx, y1-r, r))
    def put(s, d, h, mat=None, col=None, bev=.015, add=False):
        k = sst(0, bev, -d); s.h = s.h+h*k if add else s.h*(1-k)+h*k; i = d < 0
        if mat is not None: s.m[i] = mat
        if col is not None: s.c[i] = col
    def frame(s, d, w, h, mat=TRIM, prof=2):  # moulded band just outside shape d
        i = (d > 0) & (d < w); t = np.clip(d/w, 0, 1)
        p = h*(1-.35*t)*(1+.22*np.cos(t*math.pi*2*prof)); s.h = np.where(i, np.maximum(s.h, p), s.h); s.m[i] = mat
    def cornice(s, x0, x1, y0, y1, h, mat=TRIM):  # stepped ledge, deepest on top
        d = s.rect(x0, x1, y0, y1); i = d < 0; t = np.clip((s.Y-y0)/(y1-y0), 0, 1)
        p = h*(np.floor(t*4)/4*.55+.3+.15*np.sin(t*math.pi*4)**2); s.h = np.where(i, np.maximum(s.h, p), s.h); s.m[i] = mat
        b = (s.Y < y0) & (s.X > x0) & (s.X < x1); s.dirt += np.where(b, np.exp(-(y0-s.Y)/.45)*.6, 0)
    def dentils(s, x0, x1, y0, y1, h, n):
        u = ((s.X-x0)/(x1-x0)*n) % 1; i = (s.rect(x0, x1, y0, y1) < 0) & (u > .22) & (u < .78); s.h[i] = np.maximum(s.h[i], h); s.m[i] = TRIM
    def rust(s, y0, y1, ch=.42, bw=.95, d=.028, w=.03, x0=-9, x1=99):
        r = np.floor((s.Y-y0)/ch); v = (s.Y-y0) % ch; u = (s.X+(r % 2)*bw/2) % bw
        e = np.minimum(np.minimum(v, ch-v), np.minimum(u, bw-u)); i = (s.Y > y0) & (s.Y < y1) & (s.X > x0) & (s.X < x1)
        s.h = np.where(i, s.h+d*(sst(0, w, e)-1)+.03, s.h); s.m[i] = np.where(e < w*.6, .9, WALL)[i]
    def panel(s, x0, x1, y0, y1, h=.03, w=.05):
        d = s.rect(x0, x1, y0, y1); i = (d < 0) & (d > -w); s.h = np.where(i, np.maximum(s.h, h*np.sin(np.clip(-d/w, 0, 1)*math.pi)), s.h)
    def keystone(s, cx, y0, y1, w0, w1, h):
        t = np.clip((s.Y-y0)/(y1-y0), 0, 1); d = np.maximum(np.abs(s.X-cx)-(w0+(w1-w0)*t), np.maximum(y0-s.Y, s.Y-y1)); s.put(d, h, TRIM, bev=.02)
    def rosette(s, x, y, r, h=.05):
        q = np.hypot(s.X-x, s.Y-y); a = np.arctan2(s.Y-y, s.X-x); i = q < r
        s.h = np.where(i, np.maximum(s.h, h*(1-(q/r)**2)*(.62+.38*np.cos(a*6))+.012), s.h); s.m[i] = TRIM
    def garland(s, x0, x1, y, sag, h=.05):
        t = (s.X-x0)/(x1-x0); yy = y-sag*4*t*(1-t); w = .035+.05*np.sin(np.clip(t, 0, 1)*math.pi); d = np.abs(s.Y-yy); i = (t > 0) & (t < 1) & (d < w)
        s.h = np.where(i, np.maximum(s.h, h*np.sqrt(np.clip(1-(d/w)**2, 0, 1))*(.75+.25*np.sin(s.X*70+s.Y*40))), s.h); s.m[i] = TRIM
    def window(s, d, x0, x1, y0, y1, dep=-.2, fc=(.86, .84, .78), mull=1, trans=.7, fw=.07, curtain=True, bars=0):
        """glazed opening with casements; d is the opening's distance field"""
        s.put(d, dep+.03, OWN, fc, bev=.012); s.dirt[d < 0] = 0
        g = d < -fw; cols = mull+1; cw = (x1-x0)/cols; ty = y0+(y1-y0)*trans if trans else 99
        for k in range(1, cols): g &= np.abs(s.X-(x0+k*cw)) > fw*.8
        g &= np.abs(s.Y-ty) > fw*.75
        if bars: 
            for k in range(1, bars+1): g &= np.abs(s.Y-(y0+(ty-y0 if trans else y1-y0)*k/(bars+1))) > .017
        s.h[g] = dep; s.m[g] = GLASS
        t = (s.Y-y0)/(y1-y0); base = np.stack([.035+.03*t, .04+.03*t, .045+.03*t], -1)
        if curtain:
            u = np.abs((s.X-(x0+x1)/2)/((x1-x0)/2)); fold = .5+.5*np.sin(s.X*95+np.sin(s.Y*3)*1.2); cu = sst(.42+.2*(1-t), .5+.2*(1-t), u)
            cl = (np.array([.52, .49, .43])[None, None]*(.55+.45*fold)[..., None]); base = base*(1-cu[..., None])+cl*cu[..., None]
        s.c[g] = base[g]
    def bake(s, wear=.5):
        s.h += (noise(s.seed+1, 60, 3)-.5)*.0035*(s.m > .6)
        h1 = ndimage.uniform_filter(s.h, SS); gy, gx = np.gradient(ndimage.gaussian_filter(h1, .9))
        nx, ny = -gx/(s.W/N), gy/(s.H/N); k = .85; nx, ny = nx*k, ny*k; l = np.sqrt(nx*nx+ny*ny+1); nx, ny = nx/l, ny/l
        oc = np.zeros_like(s.h); tw = 0
        for dy, dx, w in [(.04, 0, 1.2), (.1, 0, 1.4), (.22, 0, 1.4), (.42, 0, 1.2), (.05, .05, .7), (.05, -.05, .7), (.16, .14, .8), (.16, -.14, .8), (0, .08, .6), (0, -.08, .6), (-.07, 0, .5)]:
            q = ndimage.shift(s.h, (dy/s.px, dx/(s.W/N)), order=0, mode="nearest"); oc += w*np.clip((q-s.h)/math.hypot(dx, dy)*.55, 0, 1); tw += w
        ao = np.clip(1-1.25*oc/tw, .12, 1); ao = ndimage.gaussian_filter(ao, 1.2)
        st = noise(s.seed+5, 26, 3, stretch=(2.2, .12)); blot = noise(s.seed+9, 3, 5)
        d = np.clip(s.dirt*(.35+1.1*st)+(blot-.55)*.5*wear+np.clip(1-ao, 0, 1)*.28, 0, .75); wa = s.m > .6
        c = s.c.copy(); tone = np.array([.80, .77, .72]); c = np.where(wa[..., None], c*(1-d[..., None]*(1-tone*.55)), c*(1-.25*np.clip(1-ao, 0, 1))[..., None])
        c = np.where((s.m == TRIM)[..., None], c*1.06, c)
        ds = lambda a: a.reshape(R, SS, R, SS, *a.shape[2:]).mean((1, 3)); to = lambda a: (np.clip(a, 0, 1)*255+.5).astype(np.uint8)
        srgb = lambda v: np.where(v <= .0031308, v*12.92, 1.055*np.clip(v, 1e-6, 1)**(1/2.4)-.055)
        a = np.concatenate([srgb(ds(c)), ds(s.m)[..., None]], -1); n = np.stack([ds(nx)*.5+.5, ds(ny)*.5+.5, ds(ao), np.clip(ds(s.h)/.8+.5, 0, 1)], -1)
        return to(a), to(n)

W, H, HG = 3.3, 3.9, 4.6; C = W/2
WHITE, BROWN, GREEN, DARK = (.80, .79, .74), (.20, .115, .06), (.10, .17, .12), (.05, .05, .055)
def upper(k, seed):
    s = M(W, H, seed)
    if k == "pediment":
        o = s.rect(C-.6, C+.6, .78, 3.02); s.panel(C-.62, C+.62, .12, .56); s.frame(o, .2, .075); s.window(o, C-.6, C+.6, .78, 3.02, fc=WHITE); s.cornice(C-.92, C+.92, .60, .78, .16)
        t = s.tri(C-1.02, C+1.02, 3.36, 3.82); s.put(t, .05, TRIM); s.frame(-t-.10, .1, .13); s.cornice(C-1.02, C+1.02, 3.24, 3.4, .16); s.rosette(C, 3.53, .11); 
        for q in (-.84, .84): s.put(s.rect(C+q-.07, C+q+.07, 2.94, 3.26), .12, TRIM, bev=.03)
    elif k == "segment":
        o = s.rect(C-.62, C+.62, .78, 3.0); s.frame(o, .17, .07); s.window(o, C-.62, C+.62, .78, 3.0, fc=BROWN); s.cornice(C-.95, C+.95, .60, .78, .16)
        t = s.seg(C-1.0, C+1.0, 3.34, 3.78); s.put(t, .06, TRIM); s.frame(-t-.09, .09, .14); s.cornice(C-1.02, C+1.02, 3.22, 3.36, .15); s.garland(C-.55, C+.55, 3.62, .12)
        for i in range(6): s.put(s.rect(C-.75+i*.27, C-.62+i*.27, .16, .54), .055, TRIM, bev=.05)
    elif k == "entab":
        o = s.rect(C-.58, C+.58, .8, 3.02); s.frame(o, .18, .06, prof=3); s.window(o, C-.58, C+.58, .8, 3.02, fc=WHITE); s.cornice(C-.88, C+.88, .64, .8, .15)
        s.cornice(C-.96, C+.96, 3.42, 3.64, .22); s.dentils(C-.9, C+.9, 3.32, 3.42, .1, 15); s.garland(C-.5, C+.5, 3.33, .08, .035)
        for q in (-1.4, 1.4): s.panel(C+q-.17, C+q+.17, .5, 3.5, .035)
    elif k == "arch":
        o = s.arch(C-.62, C+.62, .8, 3.3); s.rust(0, H, .39, 1.1, .02, .022); s.frame(o, .22, .07); s.window(o, C-.62, C+.62, .8, 3.3, fc=BROWN, trans=.72); s.keystone(C, 3.24, 3.66, .1, .16, .14); s.cornice(C-.94, C+.94, .62, .8, .16)
    elif k == "double":
        for q in (-.46, .46): 
            o = s.arch(C+q-.36, C+q+.36, .84, 3.0); s.frame(o, .1, .06); s.window(o, C+q-.36, C+q+.36, .84, 3.0, fc=WHITE, mull=0, trans=.7)
        i = np.abs(s.X-C) < .085; z = i & (s.Y > .84) & (s.Y < 2.62); s.h[z] = (.10*np.sqrt(np.clip(1-((s.X-C)/.085)**2, 0, 1)))[z]; s.m[z] = TRIM
        s.cornice(C-1.1, C+1.1, .66, .84, .16); s.cornice(C-1.1, C+1.1, 3.3, 3.48, .17); s.rosette(C, 3.1, .13)
    elif k == "simple":
        o = s.rect(C-.55, C+.55, .8, 2.75); s.frame(o, .14, .045); s.window(o, C-.55, C+.55, .8, 2.75, fc=WHITE); s.cornice(C-.75, C+.75, .68, .8, .11); s.cornice(C-.78, C+.78, 2.9, 3.0, .09)
        for q in range(4): s.rosette(.41+q*.826, 3.45, .16, .06)
        s.panel(.02, W-.02, 3.2, 3.7, .03)
    elif k == "balcony":
        o = s.rect(C-.62, C+.62, .04, 3.0); s.frame(o, .2, .075); s.window(o, C-.62, C+.62, .04, 3.0, fc=BROWN, trans=.76, bars=1); s.cornice(C-1.0, C+1.0, 3.26, 3.44, .2)
        for q in (-.86, .86): s.put(s.rect(C+q-.08, C+q+.08, 2.8, 3.28), .13, TRIM, bev=.05)
        s.garland(C-.6, C+.6, 3.7, .14)
    elif k == "baroque":
        o = s.rect(C-.52, C+.52, .85, 2.7); s.put(s.rect(C-.72, C+.72, .66, 2.96), .03, TRIM, bev=.02); s.frame(o, .1, .05); s.window(o, C-.52, C+.52, .85, 2.7, dep=-.12, fc=WHITE, bars=2, trans=.68); s.keystone(C, 2.7, 3.05, .08, .13, .07); s.cornice(C-.76, C+.76, .7, .84, .1)
        if seed % 2:
            for q in (-1, 1):
                x0 = C+q*.79-.24; d = s.rect(x0, x0+.48, .85, 2.7); s.put(d, .045, OWN, GREEN); u = (s.Y*14) % 1; i = d < -.04; s.h[i] += (.02*u)[i]
    elif k == "court":
        o = s.rect(C-.5, C+.5, .85, 2.6); s.window(o, C-.5, C+.5, .85, 2.6, dep=-.14, fc=WHITE); s.cornice(C-.6, C+.6, .76, .85, .07)
        s.put(s.rect(.03, W-.03, 3.62, 3.72), .02, OWN, (.22, .2, .19))
    elif k == "panel":
        s.put(np.minimum(np.minimum(s.X, W-s.X), np.minimum(s.Y, H-s.Y))-.022, -.02, OWN, (.3, .29, .28)); s.c[:] = np.where((s.m == WALL)[..., None], .74+.1*noise(seed, 140, 2)[..., None], s.c)
        o = s.rect(.55, W-.55, 1.1, 3.05); s.window(o, .55, W-.55, 1.1, 3.05, dep=-.09, fc=WHITE, mull=2, trans=0); s.put(s.rect(.5, W-.5, 1.04, 1.1), .05, OWN, (.45, .45, .46))
    elif k == "loggia":
        s.put(s.rect(.15, W-.15, .2, 3.6), -.34, WALL, bev=.01); o = s.rect(.5, 1.5, .25, 3.0); s.window(o, .5, 1.5, .25, 3.0, dep=-.38, fc=WHITE, mull=0, trans=0); o = s.rect(1.75, 2.8, 1.1, 3.0); s.window(o, 1.75, 2.8, 1.1, 3.0, dep=-.38, fc=WHITE, mull=1, trans=0)
        s.put(s.rect(.1, W-.1, .1, 1.25), .06, OWN, [(.42, .5, .56), (.6, .42, .28), (.55, .55, .5)][seed % 3]); u = (s.X*9) % 1; i = s.rect(.14, W-.14, .16, 1.18) < 0; s.h[i] += (.015*(u > .15))[i]
    elif k == "curtain":
        s.put(s.rect(-1, 99, -1, 99), -.02, OWN, (.12, .125, .13)); 
        for q in range(2): s.window(s.rect(q*W/2+.03, (q+1)*W/2-.03, .95, H-.05), q*W/2+.03, (q+1)*W/2-.03, .95, H-.05, dep=-.05, fc=DARK, mull=0, trans=0, fw=.025, curtain=False); s.window(s.rect(q*W/2+.03, (q+1)*W/2-.03, .05, .9), 0, W, 0, .9, dep=-.05, fc=DARK, mull=0, trans=0, fw=.025, curtain=False)
    elif k == "strip":
        s.c[:] = .7; s.put(np.abs(s.Y-.02)-.015, -.015, OWN, (.3, .3, .3)); o = s.rect(-.2, W+.2, 1.0, 3.1); s.window(o, 0, W, 1.0, 3.1, dep=-.13, fc=(.16, .17, .18), mull=1, trans=0, fw=.05, curtain=False); i = np.abs((s.X % (W/2))) < .03; s.h[i & (o < 0)] = -.08; s.m[i & (o < 0)] = OWN; s.c[i & (o < 0)] = (.16, .17, .18)
    elif k == "blank":
        s.dirt += .25*noise(seed, 5, 4); b = noise(seed+3, 4, 5); i = b > .66
        r = np.floor(s.Y/.077); u = (s.X+(r % 2)*.14) % .28; e = np.minimum(np.minimum(s.Y % .077, .077-s.Y % .077), np.minimum(u, .28-u)); br = np.where(e[..., None] < .006, np.array([.5, .47, .43]), np.array([.42, .2, .13])*(.8+.4*noise(seed+4, 40, 1))[..., None])
        s.h -= .025*sst(.64, .67, b); s.h[i] += (.006*sst(0, .01, e))[i]; s.m[i] = OWN; s.c[i] = br[i]
    elif k == "church":
        s.rust(0, H, .5, 1.2, .012, .016); o = s.arch(C-.55, C+.55, .5, 3.4); s.frame(o, .28, .1, prof=3); s.window(o, C-.55, C+.55, .5, 3.4, dep=-.3, fc=(.25, .25, .25), mull=1, trans=.7, curtain=False, bars=3)
    elif k == "ashlar": s.rust(0, H, .5, 1.2, .014, .018)
    return s.bake()
def ground(k, seed):
    s = M(W, HG, seed)
    if k in ("shoparch", "gate", "rustwin", "rustblank"):
        s.rust(.75, HG-.42, .42, 1.0, .038, .04); s.put(s.rect(-1, 99, -1, .72), .07, TRIM, bev=.03); s.cornice(-1, 99, HG-.4, HG, .24); s.dirt += .5*np.exp(-s.Y/.5)
    if k == "shoparch":
        o = s.arch(C-1.12, C+1.12, .5, 3.85); s.frame(o, .2, .1); s.window(o, C-1.12, C+1.12, .5, 3.85, dep=-.28, fc=GREEN, mull=1, trans=.68, curtain=False); s.keystone(C, 3.8, 4.2, .13, .2, .17)
        i = (s.m == GLASS) & (s.Y < 2.2); g = noise(seed, 9, 3); s.c[i] = (np.array([.16, .12, .08])*(.35+.9*g)[..., None])[i]
    elif k == "gate":
        o = s.arch(C-1.05, C+1.05, .0, 3.8); s.frame(o, .24, .12); s.put(o, -.3, OWN, BROWN); 
        for q in (-.52, .52):
            for a, b in ((.25, 1.0), (1.15, 2.35)): s.panel(C+q-.4, C+q+.4, a, b, .0); d = s.rect(C+q-.38, C+q+.38, a, b); s.h = np.where(d < 0, -.3+.05*sst(0, .06, -d)*(1-.6*sst(.1, .16, -d)), s.h); s.c[d < 0] = np.array(BROWN)*1.2
        s.h[np.abs(s.X-C) < .012] -= .02*(o < 0)[np.abs(s.X-C) < .012]; t = np.maximum(o, 2.55-s.Y); s.window(t, C-1.05, C+1.05, 2.55, 3.8, dep=-.3, fc=BROWN, mull=3, trans=0, curtain=False); s.keystone(C, 3.74, 4.18, .14, .22, .2); s.put(s.rect(C-.95, C+.95, 2.42, 2.55), -.22, OWN, BROWN)
    elif k == "rustwin":
        o = s.rect(C-.62, C+.62, 1.15, 3.35); s.frame(o, .16, .07); s.window(o, C-.62, C+.62, 1.15, 3.35, fc=BROWN); s.keystone(C, 3.35, 3.8, .12, .2, .12); i = (o < -.02) & ((np.abs((s.X*8) % 1-.5) < .08) | (np.abs((s.Y*2.2) % 1-.5) < .03)) & (s.Y < 2.7); s.h[i] = -.06; s.m[i] = OWN; s.c[i] = DARK
    elif k == "shop":
        fc = [(.07, .16, .13), (.30, .07, .06), (.08, .10, .17), (.17, .11, .07)][seed % 4] if seed < 32 else [(.11, .19, .10), (.19, .05, .09)][seed-32]; s.put(s.rect(.06, W-.06, .0, 3.95), .05, OWN, fc); s.cornice(0, W, 3.95, 4.2, .24); s.m[s.rect(0, W, 3.95, 4.2) < 0] = OWN; s.c[s.rect(0, W, 3.95, 4.2) < 0] = fc
        o = s.rect(.2, 2.05, .55, 3.15); s.window(o, .2, 2.05, .55, 3.15, dep=-.1, fc=fc, mull=0, trans=0, curtain=False); d = s.rect(2.2, 3.1, .05, 3.15); s.window(d, 2.2, 3.1, .05, 3.15, dep=-.25, fc=fc, mull=0, trans=.75, curtain=False)
        i = s.m == GLASS; r = np.random.default_rng(seed); s.c[i] = (np.array([.055, .048, .04])*(1+1.6*np.exp(-((s.Y-2.7)/.5)**2))[..., None])[i]
        for y0 in (.72, 1.16, 1.6, 2.02):   # shelves with goods
            q = i & (np.abs(s.Y-y0) < .015); s.c[q] = (.3, .22, .14); x = .26
            while x < 3.05:
                w = r.uniform(.05, .2); hh = r.uniform(.1, .34); q = i & (s.X > x) & (s.X < x+w*.86) & (s.Y > y0+.015) & (s.Y < y0+hh); s.c[q] = np.array([[.42, .28, .12], [.5, .4, .24], [.3, .08, .06], [.12, .2, .14], [.5, .46, .4]][r.integers(5)])*r.uniform(.35, .9); x += w
        for x in (.7, 1.5, 2.6): q = i & (np.hypot(s.X-x, s.Y-2.62) < .055); s.c[q] = (1, .86, .55)
        b = s.rect(.2, 3.1, 3.3, 3.82); s.put(b, .085, OWN, np.array(fc)*1.35); from PIL import ImageDraw, ImageFont
        word = {24: "BAKERY", 25: "BOOKS", 26: "CAFE", 32: "FLOWERS", 33: "WINE BAR"}[seed]; f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 92); im = Image.new("L", (N, N)); d_ = ImageDraw.Draw(im); w_ = d_.textlength(word, font=f)
        d_.text((N/2-w_/2, N-3.75/HG*N), word, font=f, fill=255); t = np.asarray(im)/255.; i = t > .5; s.h = np.where(i, .115, s.h); s.m[i] = OWN; s.c[i] = (.88, .76, .46)
        for a, b_ in ((.25, 2.0),): s.panel(a, b_, .1, .45, .03)
        s.put(s.rect(-1, 99, HG-.3, HG), .02, WALL)
    elif k == "barground":
        s.put(s.rect(-1, 99, -1, .8), .045, TRIM, bev=.02); s.dirt += .55*np.exp(-s.Y/.55); o = s.rect(C-.55, C+.55, 1.25, 3.05); s.put(s.rect(C-.74, C+.74, 1.06, 3.28), .035, TRIM, bev=.02); s.window(o, C-.55, C+.55, 1.25, 3.05, dep=-.12, fc=WHITE, bars=2); i = (o < 0) & ((np.abs((s.X*7) % 1-.5) < .07) | (np.abs((s.Y*2) % 1-.5) < .03)); s.h[i] = .02; s.m[i] = OWN; s.c[i] = DARK; s.cornice(-1, 99, HG-.22, HG, .13)
    elif k == "modground":
        s.put(s.rect(-1, 99, -1, 99), -.02, OWN, (.14, .145, .15)); s.window(s.rect(.04, W-.04, .12, 3.7), .04, W-.04, .12, 3.7, dep=-.1, fc=DARK, mull=1, trans=0, fw=.035, curtain=False); s.put(s.rect(-1, 99, 3.75, HG), .04, OWN, (.55, .56, .57)); g = noise(seed, 5, 3); i = (s.m == GLASS); s.c[i] += (np.array([.07, .06, .045])*g[..., None])[i]
    elif k == "panground":
        s.c[:] = .62; o = s.rect(.6, W-.6, 1.4, 2.9); s.window(o, .6, W-.6, 1.4, 2.9, dep=-.1, fc=WHITE, mull=2, trans=0); s.put(s.rect(-1, 99, -1, .9), .03, OWN, (.33, .32, .31)); s.dirt += .5*np.exp(-s.Y/.6)
    elif k == "garage":
        o = s.rect(.35, W-.35, .0, 2.9); u = (s.Y*7) % 1; s.put(o, -.12, OWN, (.36, .37, .36)); s.h[o < 0] += (.025*np.abs(u-.5))[o < 0]; s.dirt += .5*np.exp(-s.Y/.5)
    return s.bake(.7)
JOBS = [(upper, "pediment", 3), (upper, "segment", 4), (upper, "entab", 5), (upper, "arch", 6), (upper, "double", 7), (upper, "simple", 8), (upper, "balcony", 9), (upper, "baroque", 10), (upper, "baroque", 11), (upper, "court", 12),
        (upper, "panel", 13), (upper, "loggia", 15), (upper, "curtain", 16), (upper, "strip", 17), (upper, "blank", 18), (upper, "church", 19), (upper, "ashlar", 20),
        (ground, "shoparch", 21), (ground, "gate", 22), (ground, "rustwin", 23), (ground, "shop", 24), (ground, "shop", 25), (ground, "shop", 26), (ground, "rustblank", 27), (ground, "barground", 28), (ground, "modground", 29), (ground, "panground", 30), (ground, "garage", 31), (ground, "shop", 32), (ground, "shop", 33)]
def run(i): f, k, s = JOBS[i]; return f(k, s)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); n = len(JOBS); cols = 7; rows = (n+cols-1)//cols
    with ProcessPoolExecutor() as ex: res = list(ex.map(run, range(n)))
    for nm, pick in (("fa", lambda r: r[0][..., :3]), ("fn", lambda r: r[1][..., :3]), ("fm", lambda r: np.stack([r[0][..., 3], r[1][..., 3], r[1][..., 2]], -1))):
        sh = np.zeros((rows*R, cols*R, 3), np.uint8)
        for i, r in enumerate(res): sh[i//cols*R:i//cols*R+R, i % cols*R:i % cols*R+R] = pick(r)
        Image.fromarray(sh).save(f"{OUT}/{nm}.webp", quality=88 if nm != "fm" else 93, method=5); print(nm, os.path.getsize(f"{OUT}/{nm}.webp")//1024, "KB")
    a, nn = [np.concatenate([np.concatenate([res[r*cols+c][q] if r*cols+c < n else np.zeros((R, R, 4), np.uint8) for c in range(cols)], 1) for r in range(rows)], 0).astype(float)/255 for q in (0, 1)]
    L = np.array([-.45, .6, .66]); nx, ny = nn[..., 0]*2-1, nn[..., 1]*2-1; nz = np.sqrt(np.clip(1-nx*nx-ny*ny, 0, 1)); d = np.clip(nx*L[0]+ny*L[1]+nz*L[2], 0, 1)
    t = np.where(a[..., 3:] > .6, np.array([.93, .84, .66]), 1); im = np.clip((a[..., :3]**2.2*t)*((d*1.5+.45)*nn[..., 2])[..., None], 0, 1)**(1/2.2); Image.fromarray((im*255).astype(np.uint8)).resize((cols*230, rows*230), 3).save(f"{OUT}/lit_view.png"); print("facades", n)
