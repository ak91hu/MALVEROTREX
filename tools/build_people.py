# Builds the pedestrians from the CC0 MakeHuman body, clothes, hair and skins: assets/people.bin.gz and assets/people*.webp.
# python tools/build_people.py <cache folder>   (needs numpy, pillow and node with meshoptimizer)
import threading,sys,os,json,struct,zlib,gzip,re,io,subprocess,urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np
from PIL import Image,ImageFilter, ImageDraw
from scipy.spatial import cKDTree
Image.MAX_IMAGE_PIXELS=None; CACHE=sys.argv[1]; ONLY=sys.argv[2].split(',') if len(sys.argv)>2 else None; HDR={'User-Agent':'asset-build/1.0'}
RAW='https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/'; PACK='https://files.makehumancommunity.org/asset_packs/'
def get(u,a=None,b=None):
    for t in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={**HDR,**({'Range':f'bytes={a}-{b}'} if a is not None else {})}),timeout=90).read()
        except Exception:
            if t==4: raise
def put(f,d): # whole or not at all: several workers share the folder
    t=f'{f}.{os.getpid()}.{threading.get_ident()}'; open(t,'wb').write(d); os.replace(t,f)
def core(p):
    f=os.path.join(CACHE,'core',p)
    if not os.path.exists(f): os.makedirs(os.path.dirname(f),exist_ok=True); put(f,get(RAW+p))
    return f
class Zip: # reads single files out of a remote zip
    def __init__(s,n):
        s.n=n; s.u=f'{PACK}{n}/{n}_cc0.zip'; ix=os.path.join(CACHE,n+'.json')
        if os.path.exists(ix): s.f=json.load(open(ix)); return
        L=int(urllib.request.urlopen(urllib.request.Request(s.u,method='HEAD',headers=HDR),timeout=60).headers['Content-Length']); e=get(s.u,max(0,L-65600),L-1); i=e.rfind(b'PK\5\6'); _,sz,off=struct.unpack('<HII',e[i+10:i+20]); d=get(s.u,off,off+sz-1); p=0; s.f={}
        while d[p:p+4]==b'PK\1\2': m,=struct.unpack('<H',d[p+10:p+12]); cs,us,nl,xl,cl=struct.unpack('<IIHHH',d[p+20:p+34]); lo,=struct.unpack('<I',d[p+42:p+46]); s.f[d[p+46:p+46+nl].decode('utf8','replace')]=(m,cs,us,lo); p+=46+nl+xl+cl
        put(ix,json.dumps(s.f).encode())
    def get(s,n):
        f=os.path.join(CACHE,s.n,n)
        if not os.path.exists(f):
            m,cs,us,lo=s.f[n]; d=get(s.u,lo,lo+600+cs); nl,xl=struct.unpack('<HH',d[26:30]); r=d[30+nl+xl:30+nl+xl+cs]; r=r if m==0 else zlib.decompress(r,-15); os.makedirs(os.path.dirname(f),exist_ok=True); put(f,r)
        return f
ZIPS={}
def zf(z): return ZIPS.setdefault(z,None) or ZIPS.__setitem__(z,Zip(z)) or ZIPS[z]
SYS='makehuman_system_assets'
def asset(ref,kind='clothes'): # 'pack:name' or 'name' -> mhclo, obj, diffuse, ao
    z,n=ref.split(':') if ':' in ref else (SYS,ref); q=zf(z); d=f'{kind}/{n}/'; fs=[k for k in q.f if k.startswith(d) and not k.endswith('/')]; clo=q.get(next(k for k in fs if k.endswith('.mhclo'))); t=open(clo,encoding='utf8',errors='replace').read(); obj=q.get(d+re.search(r'^obj_file\s+(\S+)',t,re.M)[1]); m=re.search(r'^material\s+(.+?)\s*$',t,re.M)[1]; mt=open(q.get(os.path.normpath(d+m).replace('\\','/')),encoding='utf8',errors='replace').read(); g=lambda k:(lambda r:q.get(os.path.normpath(d+r[1].strip()).replace('\\','/')) if r and os.path.normpath(d+r[1].strip()).replace('\\','/') in q.f else None)(re.search(r'^'+k+r'\s+(.+)$',mt,re.M)); return t,obj,g('diffuseTexture'),g('aomapTexture'),g('normalmapTexture')
def loadobj(p,groups=None):
    V=[];T=[];F=[];cur=''
    for l in open(p,encoding='utf8',errors='replace'):
        a=l.split()
        if not a: continue
        if a[0]=='v': V.append(a[1:4])
        elif a[0]=='vt': T.append(a[1:3])
        elif a[0]=='g': cur=a[1] if len(a)>1 else ''
        elif a[0]=='f' and (groups is None or cur in groups):
            q=[(int(c.split('/')[0])-1,int(c.split('/')[1])-1 if '/' in c and c.split('/')[1] else 0) for c in a[1:]]
            for i in range(1,len(q)-1): F.append((q[0],q[i],q[i+1]))
    return np.array(V,float),np.array(T,float) if T else np.zeros((1,2)),np.array(F,int)
BV,BT,BF=loadobj(core('3dobjs/base.obj'),{'body'}); SK=json.load(open(core('rigs/default.mhskel'))); WJ=json.load(open(core('rigs/default_weights.mhw')))['weights']
KEEP=['root','spine03','spine01','neck01','head','clavicle.L','clavicle.R','upperarm01.L','upperarm01.R','lowerarm01.L','lowerarm01.R','wrist.L','wrist.R','upperleg01.L','upperleg01.R','lowerleg01.L','lowerleg01.R','foot.L','foot.R','toe1-1.L','toe1-1.R']; NB=len(KEEP); PAR=[-1,0,1,2,3,2,2,5,6,7,8,9,10,0,0,13,14,15,16,17,18]
def owner(b):
    if re.match(r'toe\d',b): return KEEP.index('toe1-1.'+b[-1])
    while b not in KEEP: b=SK['bones'][b]['parent']
    return KEEP.index(b)
BW=np.zeros((len(BV),NB))
for b,l in WJ.items():
    k=owner(b); a=np.array(l,float); np.add.at(BW[:,k],a[:,0].astype(int),a[:,1])
BW/=np.maximum(BW.sum(1,keepdims=True),1e-9)
def target(p):
    a=np.array([l.split() for l in open(core('targets/'+p)) if l.strip() and l[0]!='#'],float).reshape(-1,4); return a[:,0].astype(int),a[:,1:4]
def body(c):
    V=BV.copy(); g=c['g']; old=c.get('old',0); T={}
    def add(p,w):
        if w>1e-3: T[p]=T.get(p,0)+w
    for age,wa in (('young',1-old),('old',old)):
        for e,we in c['eth'].items(): add(f'macrodetails/{e}-{g}-{age}.target',wa*we)
        for ms,wm in (('averagemuscle',1-abs(c.get('mus',0))),('maxmuscle',max(0,c.get('mus',0))),('minmuscle',max(0,-c.get('mus',0)))):
            for wt,ww in (('averageweight',1-abs(c.get('fat',0))),('maxweight',max(0,c.get('fat',0))),('minweight',max(0,-c.get('fat',0)))):
                add(f'macrodetails/universal-{g}-{age}-{ms}-{wt}.target',wa*wm*ww); h=c.get('h',0); add(f'macrodetails/height/{g}-{age}-{ms}-{wt}-{"max" if h>0 else "min"}height.target',wa*wm*ww*abs(h)); add(f'macrodetails/proportions/{g}-{age}-{ms}-{wt}-idealproportions.target',wa*wm*ww*.45)
    for p,w in {'expression/units/caucasian/mouth-corner-puller':.22,'expression/units/caucasian/eyebrows-left-inner-up':.35,'expression/units/caucasian/eyebrows-right-inner-up':.35,**c.get('face',{})}.items(): add(p+'.target',w)
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda p:core('targets/'+p),T))
    for p,w in T.items(): i,d=target(p); V[i]+=d*w
    return V
def fit(t,V): # clothes follow the body through their reference triangles
    s=np.ones(3)
    for ax,k in enumerate('xyz'):
        m=re.search(rf'^{k}_scale\s+(\d+)\s+(\d+)\s+(\S+)',t,re.M)
        if m: s[ax]=abs(V[int(m[1])][ax]-V[int(m[2])][ax])/float(m[3])
    R=[];W=[];D=[];on=False;cut=[];cn=False
    for l in t.splitlines():
        a=l.split()
        if not a: continue
        if a[0]=='verts': on=True;continue
        if a[0]=='delete_verts': on=False;cn=True;continue
        if on:
            if not re.match(r'^-?\d',a[0]):
                if R: on=False
                continue
            if len(a)==1: R.append([int(a[0])]*3);W.append([1,0,0]);D.append([0,0,0])
            else: R.append([int(x) for x in a[:3]]);W.append([float(x) for x in a[3:6]]);D.append([float(x) for x in a[6:9]])
        elif cn:
            if not re.match(r'^\d',a[0]): cn=False;continue
            i=0
            while i<len(a):
                if i+2<len(a) and a[i+1]=='-': cut+=range(int(a[i]),int(a[i+2])+1);i+=3
                else: cut.append(int(a[i]));i+=1
    R=np.array(R);W=np.array(W,float);P=(V[R]*W[:,:,None]).sum(1)+np.array(D)*s; w=np.maximum(W,0); w/=np.maximum(w.sum(1,keepdims=True),1e-9); return P,(BW[R]*w[:,:,None]).sum(1),np.array(cut,int),R,W
def img(p,mode='RGB',mx=2048):
    m=Image.open(p); m=m.convert(mode)
    if max(m.size)>mx: k=mx/max(m.size); m=m.resize((round(m.width*k),round(m.height*k)),Image.LANCZOS)
    return m
def brows(skin,ref,V): # paint the eyebrows into the skin picture
    t,obj,dif,_,_=asset(ref,'eyebrows'); _,T,F=loadobj(obj); _,_,_,R,W=fit(t,V); uvof={}
    for f in BF.reshape(-1,2): uvof.setdefault(f[0],BT[f[1]])
    S=skin.size; UV=np.array([sum(np.array(uvof.get(R[i][k],(0,0)))*W[i][k] for k in range(3)) for i in range(len(R))])*S; src=np.asarray(img(dif,'RGBA')).astype(float); a=np.asarray(skin).astype(float).copy(); H=S[1]
    for f in F:
        q=UV[f[:,0]].copy(); q[:,1]=H-q[:,1]; u=T[f[:,1]]; x0,y0=np.floor(q.min(0)).astype(int); x1,y1=np.ceil(q.max(0)).astype(int)
        if x1-x0>S[0]/3 or x1<=x0 or y1<=y0: continue
        X,Y=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5); d=(q[1]-q[0])[0]*(q[2]-q[0])[1]-(q[2]-q[0])[0]*(q[1]-q[0])[1]
        if abs(d)<1e-9: continue
        l1=((X-q[0,0])*(q[2]-q[0])[1]-(q[2]-q[0])[0]*(Y-q[0,1]))/d; l2=((q[1]-q[0])[0]*(Y-q[0,1])-(X-q[0,0])*(q[1]-q[0])[1])/d; ok=(l1>=0)&(l2>=0)&(l1+l2<=1); U=u[0]+(u[1]-u[0])*l1[...,None]+(u[2]-u[0])*l2[...,None]; sx=np.clip((U[...,0]*src.shape[1]).astype(int),0,src.shape[1]-1); sy=np.clip(((1-U[...,1])*src.shape[0]).astype(int),0,src.shape[0]-1); c=src[sy,sx]; al=(c[...,3:]/255*ok[...,None])*.85; ys,xs=np.clip(Y.astype(int),0,H-1),np.clip(X.astype(int),0,S[0]-1); a[ys,xs]=a[ys,xs]*(1-al)+c[...,:3]*al
    return Image.fromarray(a.clip(0,255).astype(np.uint8))
def roots(skin,V,H,top): # hair fades into the skin: stubble and shade painted where the hair meets the head (decimetres)
    P,T,F,_,_,m=H; a=np.asarray(m).astype(float); rs=np.random.RandomState(4); fv=P[F[:,:,0]]; ft=T[F[:,:,1]]; ar=np.linalg.norm(np.cross(fv[:,1]-fv[:,0],fv[:,2]-fv[:,0]),axis=1); k=rs.choice(len(F),160000,p=ar/ar.sum()); u,v=rs.rand(2,len(k),1); q=u+v>1; u,v=np.where(q,1-u,u),np.where(q,1-v,v); mix=lambda z:z[k,0]*(1-u-v)+z[k,1]*u+z[k,2]*v; X=mix(fv); t=mix(ft)%1; c=a[((1-t[:,1])*a.shape[0]).astype(int).clip(0,a.shape[0]-1),(t[:,0]*a.shape[1]).astype(int).clip(0,a.shape[1]-1)]; o=c[:,3]>115; X=X[o]; col=np.median(c[o][:,:3],0)
    S=np.asarray(skin).astype(float).copy(); h,w=S.shape[:2]; xs=[];ys=[];ps=[]
    G=BF[(V[BF[:,:,0]][:,:,1]>top).all(1)]
    for f in np.concatenate([G[:,[0,1,2]],G[:,[0,2,3]]]) if G.shape[1]==4 else G:
        q=BT[f[:,1]]*[w,-h]+[0,h]; x0,y0=np.floor(q.min(0)).astype(int); x1,y1=np.ceil(q.max(0)).astype(int); d=(q[1]-q[0])[0]*(q[2]-q[0])[1]-(q[2]-q[0])[0]*(q[1]-q[0])[1]
        if x1-x0>w/6 or abs(d)<1e-9: continue
        x,y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1)); l1=((x+.5-q[0,0])*(q[2]-q[0])[1]-(q[2]-q[0])[0]*(y+.5-q[0,1]))/d; l2=((q[1]-q[0])[0]*(y+.5-q[0,1])-(x+.5-q[0,0])*(q[1]-q[0])[1])/d; k=(l1>=-.12)&(l2>=-.12)&(l1+l2<=1.12)&(x>=0)&(x<w)&(y>=0)&(y<h); p=V[f[:,0]]; l1=l1[k][:,None]; l2=l2[k][:,None]; xs.append(x[k]);ys.append(y[k]);ps.append(p[0]*(1-l1-l2)+p[1]*l1+p[2]*l2)
    x=np.concatenate(xs);y=np.concatenate(ys); Y=np.concatenate(ps); d=cKDTree(X).query(Y,distance_upper_bound=.6)[0]; J=lambda b:V[SK['joints'][SK['bones'][b]['head']]].mean(0); up=np.maximum(((Y[:,1]-J('eye.L')[1]+.55)/.4).clip(0,1),((J('head')[2]+.25-Y[:,2])/.25).clip(0,1)); n=np.asarray(Image.fromarray((rs.rand(h,w)*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8))).astype(float)[y,x]/255; k=(np.exp(-(d/.10)**2)*(.35+1.2*n)*up).clip(0,.92)[:,None]; S[y,x]=S[y,x]*(1-.22*np.exp(-d/.25))[:,None]*(1-k)+col*.8*k
    return Image.fromarray(S.clip(0,255).astype(np.uint8))
def tint(m,f): # f: colour change on a float picture 0..1
    a=np.asarray(m).astype(float)/255; b=np.broadcast_to(f(a[...,:3]),a.shape[:2]+(3,)); r=np.concatenate([b.clip(0,1),a[...,3:]],2) if a.shape[2]==4 else b.clip(0,1); return Image.fromarray((r*255).astype(np.uint8),m.mode)
lum=lambda a:(a*[.3,.59,.11]).sum(-1,keepdims=True)
def flat(col): # recolour the blue shirt and cover its print with plain cloth, leave denim alone
    col=np.array(col)
    def f(a):
        h,w=a.shape[:2]; y,x=np.mgrid[0:h,0:w]; r=np.hypot((x/w-.791)/.084,(y/h-.231)/.084); k=np.clip((1-r)/.12,0,1)[...,None]; a=a*(1-k)+np.roll(a,int(.172*w),1)*k; b=a[...,2:3]-a[...,0:1]; org=(a[...,0:1]-a[...,2:3])>.12; L=np.where(org,.42,lum(a)); s=np.asarray(Image.fromarray((L[...,0]*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))).astype(float)[...,None]/255; return np.where((b>.28)|org,col*s/.36,a)
    return f
grey=lambda c,k=1.0:(lambda a:lum(a)**k*np.array(c)); mul=lambda *c:(lambda a:a*np.array(c))
def plain(col): # drop the prints on the white shirt and dye it
    col=np.array(col)
    def f(a):
        h,w=a.shape[:2]; a=a.copy()
        for x0,x1,y0,y1 in ((.195,.292,.112,.165),(.44,.628,.118,.206),(.732,.752,.152,.178)): a[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]=.815
        n=np.random.RandomState(3).rand(h,w,1)*.05-.025; a[:int(.42*h)]=((a+n)*col/.815)[:int(.42*h)]; return a
    return f
def shirt(col): # recolour everything but blue denim
    return lambda a:np.where(a[...,2:3]>a[...,0:1]*1.04,a,(lum(a)*1.6+.12)*np.array(col))
stain=lambda a:np.where((a[...,2:3]>a[...,0:1]*.80)&(lum(a)>.30),np.array([.44,.38,.31]),a)*np.array([.8,.74,.66])
def iris(col):
    def f(a): k=np.clip((a[...,0:1]-a[...,2:3]-.1)/.1,0,1); return a*(1-k)+np.array(col)*(a[...,0:1]*2.3)*k
    return f
def relax(V): # half-closed, gathered fingers in place of the spread rest pose
    J=lambda n,e:V[SK['joints'][SK['bones'][n][e]]].mean(0); w={b:np.zeros(len(V)) for b in WJ if b.startswith('finger')}; J2={b:J(b,'head') for b in w}; O=V.copy()
    for b in w: a=np.array(WJ[b],float); w[b][a[:,0].astype(int)]=a[:,1]
    def R(ax,g): x,y,z=ax/np.linalg.norm(ax); K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+np.sin(g)*K+(1-np.cos(g))*K@K
    for s in 'LR':
        d=lambda f,k:(lambda v:v/np.linalg.norm(v))(J(f'finger{f}-{k}.{s}','tail')-J(f'finger{f}-{k}.{s}','head')); m=d(3,1); cr=J(f'finger2-1.{s}','head')-J(f'finger5-1.{s}','head'); cr-=m*(cr@m); cr/=np.linalg.norm(cr); up=np.cross(m,cr); b=sum(d(f,3)-d(f,1) for f in range(2,6)); sg=np.sign(np.cross(m,b)@cr)
        for f in range(1,6):
            if f==1: turn=[R(m,(1 if np.cross(m,d(1,1))@(b-m*(b@m))>0 else -1)*.30)@np.eye(3),np.eye(3),np.eye(3)]
            else: v=d(f,1)-up*(d(f,1)@up); g=np.arctan2(np.cross(v,m)@up,v@m); bend=[.30+.05*f,.42+.04*f,.24]; turn=[R(up,g*.62)@R(cr*sg,bend[0]),R(cr*sg,bend[1]),R(cr*sg,bend[2])]
            M=np.eye(4)
            for k in range(3): n=f'finger{f}-{k+1}.{s}'; h=J2[n]; T=np.eye(4); T[:3,:3]=turn[k]; T[:3,3]=h-turn[k]@h; M=M@T; O+=w[n][:,None]*((V@M[:3,:3].T+M[:3,3])-V)
    return O
Y,O='young','old'; CAST=[
 dict(n='m1',g='male',eth={'caucasian':1},old=.12,mus=.15,h=.12,skin='young_caucasian_male',brow='eyebrow001',cloth=[('male_casualsuit05',None)],shoe=('shoes02',None),hair=('short02',mul(1.05,.92,.82))),
 dict(n='m2',eye=[.30,.38,.42],g='male',eth={'caucasian':1},old=.45,fat=.35,h=.02,skin='middleage_caucasian_male',brow='eyebrow001',cloth=[('suits01:toigo_male_suit_3',None)],shoe=('shoes03',None),hair=('short04',mul(1.7,1.5,1.35))),
 dict(n='m3',g='male',eth={'caucasian':1},old=.95,fat=.1,h=-.12,skin='old_caucasian_male',brow='eyebrow001',cloth=[('male_casualsuit03',shirt([.62,.68,.74]))],shoe=('shoes04',None),hair=('short04',lambda a:lum(a)*2.6+.12),hat=('fedora01',stain)),
 dict(n='m4',eye=[.20,.12,.08],g='male',eth={'african':1},old=.05,mus=.3,h=-.02,skin='young_african_male',brow='eyebrow001',cloth=[('shirts01:toigo_fisherman_sweater',lambda a:lum(a)*np.array([.62,.66,.60])*1.5),('pants01:toigo_wool_pants',mul(.75,.72,.68))],shoe=('shoes05',None),hair=('short01',mul(.6,.55,.5))),
 dict(n='m5',eye=[.20,.12,.08],g='male',eth={'asian':1},old=.1,h=-.05,skin='young_asian_male',brow='eyebrow001',cloth=[('male_casualsuit06',plain([.30,.33,.30]))],shoe=('shoes05',None),hair=('short04',mul(.8,.75,.75))),
 dict(n='m6',eye=[.33,.36,.22],g='male',eth={'caucasian':.8,'african':.2},old=.35,fat=.55,mus=.1,h=.0,skin='middleage_caucasian_male',brow='eyebrow001',cloth=[('male_casualsuit01',None)],shoe=('shoes01',mul(.55,.42,.36)),hair=('hair01:culturalibre_hair_02',lambda a:lum(a)*np.array([1.35,.95,.68])+.02)),
 dict(n='f1',eye=[.28,.40,.46],g='female',eth={'caucasian':1},old=.08,h=.05,skin='young_caucasian_female',brow='eyebrow002',cloth=[('female_casualsuit01',flat([.78,.75,.70]))],shoe=('shoes05',None),hair=('ponytail01',None)),
 dict(n='f2',g='female',eth={'caucasian':1},old=.42,fat=.1,h=.0,skin='middleage_caucasian_female',brow='eyebrow002',cloth=[('suits01:toigo_female_suit',None)],shoe=('shoes03',None),hair=('hair01:toigo_curled_under_bob',None),skirt=(0,.2)),
 dict(n='f3',eye=[.34,.42,.46],g='female',eth={'caucasian':1},old=.95,fat=.3,h=-.2,skin='old_caucasian_female',brow='eyebrow002',cloth=[('shirts01:toigo_fisherman_sweater',lambda a:lum(a)*np.array([1.15,.92,.74])*1.25),('skirts01:toigo_long_full_skirt',mul(.8,.8,.8))],shoe=('shoes04',None),hair=('hair01:toigo_blunt_bob',lambda a:lum(a)*np.array([.95,.94,.93])+.30),skirt=(1,.5)),
 dict(n='f4',eye=[.20,.12,.08],g='female',eth={'asian':1},old=.08,fat=-.2,h=.06,skin='young_asian_female',brow='eyebrow002',cloth=[('dress01:toigo_shift_dress',grey([.62,.16,.14],.6))],shoe=('shoes03',None),hair=('hair01:culturalibre_hair_01',lambda a:lum(a)*np.array([.62,.55,.52])),skirt=(0,.2)),
 dict(n='f5',eye=[.20,.12,.08],g='female',eth={'african':1},old=.1,h=.1,skin='young_african_female',brow='eyebrow002',cloth=[('female_casualsuit01',flat([.62,.42,.14]))],shoe=('shoes06',None),hair=('afro01',None)),
 dict(n='f6',g='female',eth={'caucasian':1},old=.2,h=.08,skin='young_caucasian_female2',brow='eyebrow002',cloth=[('female_elegantsuit01',lambda a:np.where(a[...,0:1]>a[...,1:2]*1.12,(lum(a)*1.5+.25)*np.array([.86,.83,.78]),a*np.array([.45,.5,.72])))],shoe=('shoes03',None),hair=('hair01:rehmanpolanski_hair_bun_brown',None),skirt=(0,.2)),
]
SZ=2048; SKINC,CLOTH,SHOE,HAIR,EYE,HAT,PHONE,LASH=range(8)
def weld(vi,ti): # one vertex per position and picture corner
    k=vi.astype(np.int64)*1000003+ti; u,ix,inv=np.unique(k,return_index=True,return_inverse=True); return ix,inv.reshape(-1)
def charts(F,uv): # islands of the unwrap, merged where their boxes overlap
    n=len(uv); p=np.arange(n)
    def fd(a):
        while p[a]!=a: p[a]=p[p[a]]; a=p[a]
        return a
    for f in F:
        a=fd(f[0])
        for b in f[1:]: p[fd(b)]=a
    g={}
    for t,f in enumerate(F): g.setdefault(fd(f[0]),[]).append(t)
    B=[[*uv[F[t].ravel()].min(0),*uv[F[t].ravel()].max(0),t] for t in g.values()]; go=True
    while go:
        go=False; B.sort(key=lambda b:-(b[2]-b[0])*(b[3]-b[1])); o=[]
        for b in B:
            for q in o:
                ox=min(q[2],b[2])-max(q[0],b[0]); oy=min(q[3],b[3])-max(q[1],b[1])
                if ox>0 and oy>0 and ox*oy>.25*max((b[2]-b[0])*(b[3]-b[1]),1e-9): q[0]=min(q[0],b[0]);q[1]=min(q[1],b[1]);q[2]=max(q[2],b[2]);q[3]=max(q[3],b[3]);q[4]=q[4]+b[4];go=True;break
            else: o.append(b)
        B=o
    return B
def pack(R,S): # skyline; R: list of (w,h); returns places or None
    sk=[(0,0,S)]; out=[None]*len(R)
    for i in sorted(range(len(R)),key=lambda i:-R[i][1]):
        w,h=R[i]; best=None
        for a in range(len(sk)):
            x=sk[a][0]
            if x+w>S: break
            y=0;b=a;r=w
            while r>0: y=max(y,sk[b][1]); r-=sk[b][2] if b>a else sk[b][2]; b+=1
            if y+h<=S and (best is None or y+h<best[0]): best=(y+h,x,y)
        if best is None: return None
        t,x,y=best; out[i]=(x,y); ns=[]
        for sx,sy,sw in sk:
            if sx+sw<=x or sx>=x+w: ns.append((sx,sy,sw));continue
            if sx<x: ns.append((sx,sy,x-sx))
            if sx+sw>x+w: ns.append((x+w,sy,sx+sw-x-w))
        ns.append((x,t,w)); ns.sort(); sk=ns
    return out
def shade(P,N,F,ext=2.2,eps=.022,mid=None): # open sky seen from every vertex, by depth maps from many sides
    a,b,c=P[F[:,0]],P[F[:,1]],P[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); n=np.clip((ar/ar.sum()*150000).astype(int)+1,1,60); t=np.repeat(np.arange(len(F)),n); rs=np.random.RandomState(1); u=rs.rand(len(t)); v=rs.rand(len(t)); m=u+v>1; u[m]=1-u[m]; v[m]=1-v[m]; Q=a[t]+(b-a)[t]*u[:,None]+(c-a)[t]*v[:,None]; Q=np.concatenate([Q,P]); S=np.zeros(len(P)); W=np.zeros(len(P)); G=200; g=(1+5**.5)/2; mid=np.zeros(3) if mid is None else mid
    for i in range(72):
        y=1-(i+.5)/72*1.35; r=max(0,1-y*y)**.5; th=2*np.pi*i/g; d=np.array([np.cos(th)*r,y,np.sin(th)*r]); x=np.cross(d,[0,1,0] if abs(y)<.9 else [1,0,0]); x/=np.linalg.norm(x); z=np.cross(d,x); U=((np.stack([(Q-mid)@x,(Q-mid)@z],1)/ext+.5)*G).astype(int).clip(0,G-1); k=U[:,0]*G+U[:,1]; D=np.full(G*G,-9.); np.maximum.at(D,k,Q@d); w=np.maximum(N@d,0)*(1 if y>0 else .5); see=(D[k[-len(P):]]-P@d)<eps; S+=w*see; W+=w
    return S/np.maximum(W,1e-6)
def inside(V): # faces of the mouth cavity, never seen
    neck=V[SK['joints'][SK['bones']['head']['head']]].mean(0); F=BF[:,:,0]; h=(V[F][:,:,1].min(1)>neck[1]-.9); G=F[h]; n=np.zeros_like(V); fn=np.cross(V[G[:,1]]-V[G[:,0]],V[G[:,2]]-V[G[:,0]])
    for k in range(3): np.add.at(n,G[:,k],fn)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9); u=np.unique(G); m=np.zeros(len(V),int); m[u]=np.arange(len(u)); a=np.zeros(len(V)); a[u]=shade(V[u]*.1,n[u],m[G],.5,.006,(neck+[0,1,.3])*.1); return h&(a[F]<.012).all(1)&(abs(V[F][:,:,0])<.33).all(1)&(V[F][:,:,2]>neck[2]+.15).all(1)&(V[F][:,:,2]<V[u][:,2].max()-.45).all(1),np.where(np.isin(np.arange(len(V)),u),(a/.2).clip(0,1),1)
def normals(P,F):
    n=np.zeros_like(P); fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    for k in range(3): np.add.at(n,F[:,k],fn)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
def under(P,F,C,CF,near=.55,rim=.6): # tuck a surface below the cloth over it; returns the faces that are never seen (decimetres)
    fn=np.cross(C[CF[:,1]]-C[CF[:,0]],C[CF[:,2]]-C[CF[:,0]]); ar=np.linalg.norm(fn,axis=1); fn/=np.maximum(ar[:,None],1e-12); k=np.clip((ar/ar.sum()*60000).astype(int)+1,1,400); t=np.repeat(np.arange(len(CF)),k); q=np.random.RandomState(2); u=q.rand(len(t)); v=q.rand(len(t)); m=u+v>1; u[m]=1-u[m]; v[m]=1-v[m]; X=C[CF[t,0]]+(C[CF[t,1]]-C[CF[t,0]])*u[:,None]+(C[CF[t,2]]-C[CF[t,0]])*v[:,None]
    N=normals(P,F); d,i=cKDTree(X).query(P); w=(X[i]-P); side=(w*N).sum(1); ok=(d<near)&((fn[t[i]]*N).sum(1)>.25)&(np.linalg.norm(w-N*side[:,None],axis=1)<.13); e=np.sort(np.concatenate([CF[:,[0,1]],CF[:,[1,2]],CF[:,[2,0]]]),1); _,wi=np.unique(np.round(C,4),axis=0,return_inverse=True); e=np.sort(wi.reshape(-1)[e],1); ue,c=np.unique(e,axis=0,return_counts=True); first=np.zeros(wi.max()+1,int); first[wi.reshape(-1)]=np.arange(len(C)); B=C[first[ue[c==1]]]; edge=np.full(len(P),9.)
    if len(B): L=np.concatenate([B[:,0]*(1-a)+B[:,1]*a for a in (0,.25,.5,.75)]); edge=cKDTree(L).query(P)[0]
    gap=.09; push=np.where(ok,np.clip(gap-side,0,.3),0)*np.clip(edge/.12,0,1); P=P-N*push[:,None]; hid=ok&(edge>rim); return P,hid[F].all(1)
def make(c):
    global BW; V=relax(body(c)); M=[] # pieces: P uv F W kind picture; W ends with the way each point moves (z, y) when the eyes close
    E=np.zeros((len(V),2))
    for q in ('left','right'): i,d=target(f'expression/units/caucasian/eye-{q}-closure.target'); E[i]+=d[:,[2,1]]
    ins,cav=inside(V); BW=np.hstack([BW[:,:NB],E,cav[:,None]])
    cut=set(); skin=brows(img(zf(SYS).get(next(k for k in zf(SYS).f if k.startswith('skins/'+c['skin']+'/') and k.endswith('.png')))),c['brow'],V); hip=V[SK['joints'][SK['bones']['upperleg01.L']['head']]].mean(0)[1]; dr=ImageDraw.Draw(skin)
    for q in BF[((abs(V[BF[:,:,0]][:,:,1]-hip)<1.7)&(abs(V[BF[:,:,0]][:,:,0])<2.4)).all(1)]: dr.polygon([(BT[k][0]*skin.width,(1-BT[k][1])*skin.height) for k in q[:,1]],fill=(30,30,34)) # shorts
    def add(ref,kind,k,fn):
        t,obj,dif,ao,_=asset(ref,k); _,T,F=loadobj(obj); P,W,cu,_,_=fit(t,V); m=img(dif,'RGBA' if kind in (HAIR,LASH) else 'RGB'); m=tint(m,fn) if fn else m
        if ao and kind==CLOTH: a=np.asarray(img(ao,'L').resize(m.size)).astype(float)[...,None]/255; m=Image.fromarray((np.asarray(m)*(.35+.65*a)).clip(0,255).astype(np.uint8))
        M.append((P,T,F,W,kind,m)); return cu
    for ref,fn in c['cloth']: cut|=set(add(ref,CLOTH,'clothes',fn) if ref[:5]!='dress' else add(ref,CLOTH,'clothes',fn)[:0])
    cut|=set(add(c['shoe'][0],SHOE,'clothes',c['shoe'][1])); add(c['hair'][0],HAIR,'hair',c['hair'][1]); skin=roots(skin,V,M[-1],V[SK['joints'][SK['bones']['head']['head']]].mean(0)[1]-.4)
    if 'hat' in c: add(c['hat'][0],HAT,'clothes',c['hat'][1]); p,t,f,w,k,m=M[-2]; H=M[-1]; p,h=under(p,f[:,:,0],H[0],H[2][:,:,0],.6,.25); M[-2]=(p,t,f[~h],w,k,m)
    add('eyelashes01',LASH,'eyelashes',None); t=open(core('eyes/high-poly/high-poly.mhclo'),encoding='utf8').read(); _,T,F=loadobj(core('eyes/high-poly/high-poly.obj')); P,W,*_=fit(t,V); F=F[~((T[F[:,:,1]][:,:,0]>.87)&(T[F[:,:,1]][:,:,1]<.13)).all(1)]; W[:,NB:]=0; M.append((P,T,F,W,EYE,tint(img(core('eyes/materials/brown_eye.png')),iris(c.get('eye',[.36,.22,.13])))))
    if True: # a phone in the right hand, folded away until it is used
        j=lambda n,e:V[SK['joints'][SK['bones'][n][e]]].mean(0); u=j('finger3-1.R','head')-j('wrist.R','head'); u/=np.linalg.norm(u); v=j('finger2-1.R','head')-j('finger5-1.R','head'); v-=u*(u@v); v/=np.linalg.norm(v); n=np.cross(u,v); n*=np.sign(n@(j('finger3-2.R','tail')-j('finger3-1.R','head'))); o=j('finger3-1.R','head')+n*.33+u*.25; P=np.array([o+u*a*.74+v*b*.36+n*c*.04 for c in (-1,1) for a in (-1,1) for b in (-1,1)]); q=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]; vi=np.array([p for a in q for p in a]); T=np.array([[.05,.05],[.05,.95],[.95,.95],[.95,.05]]*6)*[.5,1]+[[.5*(k==1),0] for k in range(6) for _ in range(4)]; F=np.array([[(4*k+a,4*k+a) for a in t] for k in range(6) for t in ((0,1,2),(0,2,3))]); W=np.zeros((24,NB+3)); W[:,KEEP.index('wrist.R')]=1; m=np.zeros((64,64,3),np.uint8)+18; m[4:60,36:60]=[150,175,205]; m[10:22,38:58]=[225,228,232]; m[26:54:6,38:54]=[90,100,120]; M.append((P[vi],T,F,W,PHONE,Image.fromarray(m)))
    keep=~np.isin(BF[:,:,0],list(cut)).any(1)&~ins; BB=BF[keep]; nc=len(c['cloth']); V0=V
    for i in range(nc): V,h=under(V,BB[:,:,0],M[i][0],M[i][2][:,:,0]); BB=BB[~h]
    if nc>1: p,t,f,w,k,m=M[1]; p,h=under(p,f[:,:,0],M[0][0],M[0][2][:,:,0]); M[1]=(p,t,f[~h],w,k,m)
    if 'skirt' in c: # cloth hanging from the hips swings with both legs
        i,low=c['skirt']; p,t,f,w,k,m=M[i]; w=w.copy(); g=[KEEP.index(b+x) for b in ('upperleg01','lowerleg01','foot','toe1-1') for x in ('.L','.R')]; tot=w[:,g].sum(1); w[:,g]=0; knee=V0[SK['joints'][SK['bones']['lowerleg01.L']['head']]].mean(0)[1]; x=np.clip(p[:,0]/1.5+.5,0,1); x=x*x*(3-2*x); d=np.clip((knee+1-p[:,1])/3,0,1)*low; hp=.06+.34*(1-abs(x-.5)*2); w[:,0]+=tot*hp
        for j,sx in ((0,x),(1,1-x)): w[:,g[j]]=tot*(1-hp)*sx*(1-d); w[:,g[2+j]]=tot*(1-hp)*sx*d
        M[i]=(p,t,f,w,k,m)
    M.insert(0,(V,BT,BB,BW,SKINC,skin))
    lo=min(m[0][np.unique(m[2][:,:,0])][:,1].min() for m in M); PP=[];UU=[];FF=[];WW=[];KK=[];CH=[];off=0; neck=(V0[SK['joints'][SK['bones']['head']['head']]].mean(0)[1]-lo)*.1
    for mi,(P,T,F,W,kind,m) in enumerate(M):
        ix,inv=weld(F[:,:,0].ravel(),F[:,:,1].ravel()); vi=F[:,:,0].ravel()[ix]; ti=F[:,:,1].ravel()[ix]; f=inv.reshape(-1,3); p=(P[vi]-[0,lo,0])*.1; uv=T[ti]; f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]
        for b in (charts(f,uv) if kind not in (HAIR,LASH) else [[*uv.min(0),*uv.max(0),list(range(len(f)))]]):
            tr=f[b[4]]; ar3=np.linalg.norm(np.cross(p[tr[:,1]]-p[tr[:,0]],p[tr[:,2]]-p[tr[:,0]]),axis=1).sum(); d1,d2=uv[tr[:,1]]-uv[tr[:,0]],uv[tr[:,2]]-uv[tr[:,0]]; ar2=np.abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]).sum(); dens={SKINC:1.0 if ar3<.05 else 3.0 if (p[tr.ravel(),1]>neck).mean()>.3 else 1.0,CLOTH:1.0,SHOE:.8,HAIR:.75,EYE:3.4,LASH:2.6,HAT:1.0,PHONE:.6}[kind]; CH.append(dict(m=mi,b=b,k=dens*(ar3/max(ar2,1e-9))**.5,tr=tr+off))
        PP.append(p);UU.append(uv);FF.append(f+off);WW.append(W[vi]);KK.append(np.full(len(p),kind));off+=len(p)
    P=np.concatenate(PP);UV=np.concatenate(UU);W=np.concatenate(WW);K=np.concatenate(KK)
    # one picture per person: every island gets room by its real size
    lo_,hi_=50,3000
    for _ in range(18):
        s=(lo_+hi_)/2; R=[(int(min(SZ-8,(q['b'][2]-q['b'][0])*q['k']*s))+7,int(min(SZ-8,(q['b'][3]-q['b'][1])*q['k']*s))+7) for q in CH]; r=pack(R,SZ)
        if r: lo_=s; best=(R,r)
        else: hi_=s
    R,r=best; A=np.zeros((SZ,SZ,4),np.uint8); A[...,3]=255; nuv=np.zeros_like(UV); done=np.zeros(len(P),bool); F2=[]; exP=[];exU=[];exS=[]
    for q,(w,h),(x,y) in zip(CH,R,r):
        m=M[q['m']][5]; b=q['b']; w-=6;h-=6; bx=(b[0]*m.width,(1-b[3])*m.height,b[2]*m.width,(1-b[1])*m.height); px=(b[2]-b[0])*m.width/w; py=(b[3]-b[1])*m.height/h; ext=(bx[0]-3*px,bx[1]-3*py,bx[2]+3*px,bx[3]+3*py); mw=m
        if ext[0]<0 or ext[1]<0 or ext[2]>m.width or ext[3]>m.height: # pictures repeat past their edge
            x0,y0,x1,y1=[int(np.floor(v)) for v in ext[:2]]+[int(np.ceil(v)) for v in ext[2:]]; a=np.asarray(m); mw=Image.fromarray(a[np.arange(y0,y1)%m.height][:,np.arange(x0,x1)%m.width]); ext=(ext[0]-x0,ext[1]-y0,ext[2]-x0,ext[3]-y0)
        fac=max(1,int(min(px,py))); mw=mw.reduce(fac) if fac>1 else mw; ext=[v/fac for v in ext]; ext=(max(0,ext[0]),max(0,ext[1]),min(mw.width,ext[2]),min(mw.height,ext[3]))
        if mw.mode=='RGBA': # keep hair colour under the see-through parts
            a=np.asarray(mw).astype(float); al=a[...,3:]/255; bl=np.asarray(Image.fromarray((np.concatenate([a[...,:3]*al,a[...,3:]],2)).astype(np.uint8),'RGBA').filter(ImageFilter.BoxBlur(12))).astype(float); av=(a[...,:3]*al).sum((0,1))/max(al.sum(),1); fb=np.where(bl[...,3:]>8,bl[...,:3]*255/np.maximum(bl[...,3:],1),av); mw=Image.fromarray(np.concatenate([a[...,:3]*al+fb*(1-al),a[...,3:]],2).clip(0,255).astype(np.uint8),'RGBA')
        t=np.asarray(mw.resize((w+6,h+6),Image.LANCZOS,box=ext)); A[y:y+h+6,x:x+w+6,:t.shape[2]]=t
        tr=q['tr']; vs=np.unique(tr); dup=vs[done[vs]]; mp={}
        if len(dup): mp={v:len(P)+sum(map(len,exP))+i for i,v in enumerate(dup)}; exP.append(dup)
        pos=lambda v:np.stack([(x+3+(UV[v,0]-b[0])/(b[2]-b[0]+1e-12)*w)/SZ,1-(y+3+(b[3]-UV[v,1])/(b[3]-b[1]+1e-12)*h)/SZ],1)
        fresh=vs[~done[vs]]; nuv[fresh]=pos(fresh); done[fresh]=True
        if len(dup): exU.append(pos(dup)); tr=np.vectorize(lambda v:mp.get(v,v))(tr)
        F2.append(tr)
    if exP: d=np.concatenate(exP); P=np.concatenate([P,P[d]]);W=np.concatenate([W,W[d]]);K=np.concatenate([K,K[d]]);nuv=np.concatenate([nuv]+exU)
    F=np.concatenate(F2); fk=K[F[:,0]]; o=np.round(P/2e-5).astype(np.int64); _,wi=np.unique(np.concatenate([o,K[:,None]],1),axis=0,return_inverse=True); wi=wi.reshape(-1); fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); N=np.zeros((wi.max()+1,3))
    for k in range(3): np.add.at(N,wi[F[:,k]],fn)
    N=N[wi]; N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
    hr=K==HAIR; hc=P[hr].mean(0); d=P[hr]-hc; N[hr]=N[hr]*np.sign((N[hr]*d).sum(1,keepdims=True)+1e-9); N[hr]=N[hr]*.65+d/np.linalg.norm(d,axis=1,keepdims=True)*.35; N/=np.linalg.norm(N,axis=1,keepdims=True); AO=.3+.7*shade(P,N,F)**.8; E=np.zeros((len(P),4)); E[:,:2]=W[:,NB:NB+2]*1e3/127; AO=np.where(K==SKINC,AO*(.1+.9*W[:,NB+2]),AO); hv=np.where((K==SKINC)&(P[:,1]>neck-.1)&(P[:,1]<neck+.004)&(abs(P[:,0])<.032))[0]; q=hv[cKDTree(P[hv]).query_pairs(.005,output_type='ndarray')]; q=np.concatenate([q,q[:,::-1]]); d=P[q[:,1]]-P[q[:,0]]; l=np.linalg.norm(d,axis=1); a,b=N[q[:,0]],N[q[:,1]]; o=((a*b).sum(1)<-.15)&((l<1e-4)|(((d*a).sum(1)>.3*l)&((d*b).sum(1)<-.3*l))|(((a*b).sum(1)<-.4)&(l<.0045)&((d*a).sum(1)>-.7*l)&((d*b).sum(1)<.7*l))); m=np.ones(len(P)); np.minimum.at(m,q[o,0],l[o]/.005); AO*=.12+.88*m # surfaces that face each other: lips, nostrils
    va=np.zeros(len(P)); fa=np.linalg.norm(fn,axis=1); [np.add.at(va,F[:,k],fa) for k in range(3)]; q=cKDTree(P).query_pairs(.035,output_type='ndarray'); B=N*va[:,None]; Sn=B.copy(); w_=va.copy()
    for a,b in ((0,1),(1,0)):
        w_+=np.bincount(q[:,a],va[q[:,b]],len(P)); Sn+=np.stack([np.bincount(q[:,a],B[q[:,b],k],len(P)) for k in range(3)],1)
    Sn=Sn/np.maximum(w_,1e-12)[:,None]+N*.35; Sn=np.stack([Sn[:,2],Sn[:,1],-Sn[:,0]],1); Sn/=np.maximum(abs(Sn).sum(1,keepdims=True),1e-9); g=lambda v:np.where(v>=0,1,-1); E[:,2:]=np.where(Sn[:,2:]<0,(1-abs(Sn[:,[1,0]]))*g(Sn[:,:2]),Sn[:,:2]) # the way the body faces around each point, for its own shadow
    e=np.sort(np.concatenate([wi[F[:,[0,1]]],wi[F[:,[1,2]]],wi[F[:,[2,0]]]])[np.tile(fk==HAIR,3)],1); ue,ct=np.unique(e,axis=0,return_counts=True); bd=np.zeros(wi.max()+1,bool); bd[ue[ct==1].ravel()]=True; ed=np.ones(len(P)); ed[hr]=(cKDTree(P[bd[wi]&hr]).query(P[hr])[0]/.022).clip(0,1) if (bd[wi]&hr).any() else 1; E[hr,0]=ed[hr] if np.median(ed[hr])>.5 else 1 # caps of hair fray towards their rim
    J=np.array([(V0[SK['joints'][SK['bones'][b]['head']]].mean(0)-[0,lo,0])*.1 for b in KEEP]); top=P[:,1].max(); print(c['n'],'tris',len(F),'by kind',np.bincount(fk,minlength=8).tolist(),'height %.2f'%top,'head %.3f'%((top-J[4][1]+.02)/top),'hand z %.2f'%P[:,0].max(),'atlas scale %.0f'%lo_,flush=True)
    return dict(n=c['n'],skirt=int('skirt' in c),P=P,N=N,UV=nuv,W=W[:,:NB],E=E,K=K,AO=AO,F=F,J=J,A=Image.fromarray(A,'RGBA'))
def person(i): return make(CAST[i])
if __name__=='__main__':
    out=os.path.join(CACHE,'out'); os.makedirs(out,exist_ok=True); H=[]; B=[]; cast=[c for c in CAST if not ONLY or c['n'] in ONLY]
    for r in Pool(min(3,len(cast))).imap(person,[CAST.index(c) for c in cast]):
        c=r; r['A'].save(os.path.join(out,c['n']+'.png')); w4=np.argsort(-r['W'],1)[:,:4]; wv=np.take_along_axis(r['W'],w4,1); wv/=wv.sum(1,keepdims=True); q=np.floor(wv*255).astype(int); q[:,0]+=255-q.sum(1); H.append(dict(n=c['n'],skirt=c['skirt'],nv=len(r['P']),nf=len(r['F']),J=np.round(r['J'],4).tolist())); B+=[r['P'].astype('<f4').tobytes(),r['N'].astype('<f4').tobytes(),r['UV'].astype('<f4').tobytes(),w4.astype(np.uint8).tobytes(),q.astype(np.uint8).tobytes(),r['K'].astype(np.uint8).tobytes(),(r['AO']*255).clip(0,255).astype(np.uint8).tobytes(),np.round(r['E']*127).clip(-127,127).astype(np.int8).tobytes(),r['F'].astype('<u4').tobytes()]
    
    for i,c in enumerate(cast): Image.open(os.path.join(out,c['n']+'.png')).save(os.path.join('assets' if not ONLY else out,f'people{i}.webp'),quality=84,method=6,exact=True)
    open(os.path.join(out,'raw.json'),'w').write(json.dumps(dict(people=H,par=PAR,bones=KEEP))); open(os.path.join(out,'raw.bin'),'wb').write(b''.join(B)); print('raw',sum(map(len,B))>>10,'KB')
