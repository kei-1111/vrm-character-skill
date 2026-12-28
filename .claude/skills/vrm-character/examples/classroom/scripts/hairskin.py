"""今の髪型が、肌と頭の下地とえりに落とす影。体と上着の部品には描かず、髪の部品が薄い面で持つ(髪型を替えると一緒に変わる)。
体と上着を「髪の影あり」「なし」の2通りで作り、絵が違う所だけを、同じ面の上に .3mm 浮かせて重ねる。だから髪を付けた時の見え方は変わらない"""
import sys,os,pickle,hashlib; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
import numpy as np
from PIL import Image
from scipy import ndimage as nd
S2='/home/user/w/s2/'; LIFT=.0003
def two(kind):
    """(影なし, 影あり) の部品。スクリプトが変わらない間は前の結果を使う"""
    fs=('face','base','shade','body','paint','expr') if kind=='base' else('top','face','body','paint','shade'); h=hashlib.md5(b''.join(open(S2+f+'.py','rb').read() for f in fs)).hexdigest(); p=f'/tmp/hairskin_{kind}_{h}.pkl'
    if os.path.exists(p): return pickle.load(open(p,'rb'))
    import face; o0=face.HSH; r=[]
    for v in(0.,1.):
        face.HSH=v
        if kind=='base': import base; r.append([m for m in base.meshes() if m['name'] in('face','body_neck','body_chest')])
        else: import top; q=top.top(); q=q[0] if isinstance(q,tuple) else q; r.append([m for m in(q if isinstance(q,list) else [q]) if m['name']=='top_sailor'])
    face.HSH=o0; pickle.dump(r,open(p,'wb')); return r
F=lambda im:np.asarray(im.convert('RGB')).astype(float)/255
def tris(U,T,a):
    """絵 a(0..1) に少しでも掛かる三角形"""
    n=9; bc=np.array([(i,j,1-i-j) for i in np.linspace(0,1,n) for j in np.linspace(0,1-i,max(int(round(n*(1-i))),1))]); H,W=a.shape; b=nd.maximum_filter(a,5); uv=np.einsum('kb,tbd->tkd',bc,U[T]); return b[np.clip((uv[...,1]*H).astype(int),0,H-1),np.clip((uv[...,0]*W).astype(int),0,W-1)].max(1)>.02
def crop(U,ims,pad=6):
    """使う範囲だけを、2のべき乗の大きさの窓で切り出す(画素は拡大縮小しない)。ims: [(絵, 倍率の元)]"""
    W,H=ims[0].size; g=min(min(i.size) for i in ims if i is not None); lo=np.floor(U.min(0)*[W,H]-pad); hi=np.ceil(U.max(0)*[W,H]+pad); wh=[]; o=[]
    for k,n in((0,W),(1,H)):
        s=64
        while s<hi[k]-lo[k] and s<n: s*=2
        s=min(s,n); wh.append(s); o.append(int(np.clip(lo[k],0,n-s))//4*4)
    r=[None if i is None else i.crop([int(round(q)) for q in(o[0]*i.size[0]/W,o[1]*i.size[1]/H,(o[0]+wh[0])*i.size[0]/W,(o[1]+wh[1])*i.size[1]/H)]) for i in ims]; return (U*[W,H]-o)/wh,r
def part(m,al,name,cols,tex,mask,shT,lift=LIFT,**k):
    U,T=np.asarray(m['U'],float),np.asarray(m['T']); t=T[tris(U,T,al)]
    if not len(t): return None
    ix,inv=np.unique(t.ravel(),return_inverse=True); D=m.get('D') or {}
    if D: mv=max(float(np.abs(d[ix]).max()) for d in D.values()) if not hasattr(next(iter(D.values())),'indices') else 0; print(name,'表情で動く量 mm',round(mv*1e3,3))
    tx=tex.convert('RGB'); tx.putalpha(Image.fromarray((al*255).round().astype(np.uint8)).resize(tx.size)); u,(tx,mk,sh)=crop(U[ix],[tx,mask.resize(tx.size),None if shT is None else shT[0]])
    W=[m['W'][i] for i in ix]; print(name,'三角形',len(t),'絵',tx.size); P,N=np.asarray(m['P'],float)[ix],np.asarray(m['N'],float)[ix]
    r=dict(name=name,P=P+N*lift,N=N,U=u,T=inv.reshape(-1,3),W=W,tex=tx,mask=mk,cols=cols,**k)
    if shT is not None: r['shT']=(sh,shT[1])
    return r
def skin(which):
    A,B=two('base'); g=lambda L,n:next(m for m in L if m['name']==n); o=[]; a,b=g(A,'face'),g(B,'face'); d=np.abs(F(a['tex'])-F(b['tex'])).max(-1)>.008; hr=F(b['mask'].resize(b['tex'].size))[...,2]; hz=nd.maximum_filter(hr,9)>.4
    al=nd.binary_dilation(d&(hz if which=='back' else ~hz),iterations=1)*1.; k=F(b['mask'].resize(b['tex'].size)); mk=Image.fromarray((np.stack([k[...,2],k[...,0],0*hr],-1)*255).round().astype(np.uint8)); key=('shade','shift','toony'); SK=b['cols'][0]
    o.append(part(b,al,f'hair_{which}_skin',['#f7f7fa',SK],b['tex'],mk,b.get('shT'),alpha='MASK',**{q:b[q] for q in key if q in b}))
    if which=='back':
        for n in('body_neck',):
            a,b=g(A,n),g(B,n); s0,s1=[np.asarray(q['shT'][0]).astype(float)/255 for q in(a,b)]; al=nd.binary_dilation(np.abs(s1-s0)>.01,iterations=1)*1.; k=F(b['mask'].resize(b['tex'].size)); mk=Image.fromarray((np.stack([0*k[...,0],k[...,0],k[...,0]*0],-1)*255).round().astype(np.uint8))
            o.append(part(b,al,'hair_back_neck',['#f7f7fa',SK],b['tex'],mk,b['shT'],alpha='MASK',**{q:b[q] for q in key if q in b}))
    return [q for q in o if q]
def collar():
    # 直線の明るさで混ざるので、絵の差から透け具合を画素ごとに解く(縁に濃い線が出ない)
    a,b=[L[0] for L in two('top')]; x,y=F(a['tex']),F(b['tex']); ln=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4); d=1-ln(y[...,1])/np.maximum(ln(x[...,1]),1e-3); al=np.clip(d,0,1); al[al<.012]=0; g_=ln(x[...,1]); e_=.42*np.clip((nd.maximum_filter(g_,5)-nd.minimum_filter(g_,5))/.2,0,1); al=al*(1-e_)+nd.minimum_filter(al,3)*e_; tx=Image.fromarray(np.uint8(np.ones(y.shape)*np.array([0,0,.38])*255)); U,T=np.asarray(b['U'],float),np.asarray(b['T'])
    m=part(b,al,'hair_front_collar',[None],tx,Image.fromarray(np.zeros((16,16,3),np.uint8)),None,lift=.0006,alpha='BLEND',shade=(1,1,1),shift=1.)
    if m: t=np.asarray(m['tex']).copy(); pass; m['tex']=Image.fromarray(t,'RGBA')
    return [m] if m else []
