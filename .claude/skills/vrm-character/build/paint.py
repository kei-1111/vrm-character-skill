"""絵を描く部品: 面の位置からテクスチャに塗る, 線や面を高い解像度で描いて縮める, 影の出やすさの絵を作る。"""
import numpy as np,cv2
from PIL import Image
from scipy import ndimage as nd
def hx(h): return np.array([int(h[i:i+2],16)/255 for i in(1,3,5)])
def sm(a,b,x): t=np.clip((x-a)/(b-a+1e-12),0,1); return t*t*(3-2*t)
def posmap(U,T,A,w,h):
    """テクスチャの各画素に、頂点属性 A(位置など)を書き込む。(h,w,k), 有効マスク"""
    A=np.asarray(A,float); O=np.zeros((h,w,A.shape[1])); M=np.zeros((h,w),bool)
    for t in T:
        uv=U[t]*[w,h]-.5; x0,y0=np.floor(uv.min(0)).astype(int); x1,y1=np.ceil(uv.max(0)).astype(int)+1; x0=max(x0,0);y0=max(y0,0);x1=min(x1,w);y1=min(y1,h)
        if x1<=x0 or y1<=y0: continue
        X,Y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1)); K=np.array([uv[:,0],uv[:,1],[1,1,1]]); d=np.linalg.det(K)
        if abs(d)<1e-9: continue
        L=np.linalg.inv(K)@np.stack([X.ravel(),Y.ravel(),np.ones(X.size)]); e=.55*max(1e-3,0)/1; s=(L>-1e-3).all(0)
        O[Y.ravel()[s],X.ravel()[s]]=(L.T@A[t])[s]; M[Y.ravel()[s],X.ravel()[s]]=True
    return O,M
def bleed(C,M,px=None):
    ix=nd.distance_transform_edt(~M,return_distances=False,return_indices=True); return C[ix[0],ix[1]]
def mix(a,b,m): return a*(1-m[...,None])+b*m[...,None]
def to(c,al=None):
    if al is not None: c=np.concatenate([c[...,:3],al[...,None]],2)
    c=(np.clip(c,0,1)*255+.5).astype(np.uint8); return Image.fromarray(c,'RGBA' if c.shape[2]==4 else 'RGB')
def tint(tex,mask,cols):
    """mask の RGB の場所に cols[0..2](#hex か None) を掛ける"""
    a=np.asarray(tex.convert('RGBA')).astype(float)/255; m=np.asarray(mask.convert('RGB')).astype(float)/255; o=a[...,:3].copy()
    for k,c in enumerate(cols):
        if c: o=o*(1-m[...,k:k+1])+o*hx(c)*m[...,k:k+1]
    return to(o,a[...,3])
class Vec:
    """高解像度で線や面を描いて縮小する。座標は 0..w,0..h の画素"""
    def __init__(s,w,h,k=4): s.w,s.h,s.k=w,h,k; s.im=np.zeros((h*k,w*k,4),np.float32)
    def _on(s,m,c,x=0,y=0):
        """m を左上 (x,y) の所へ重ねる"""
        I=s.im[y:y+m.shape[0],x:x+m.shape[1]]; m=m.astype(np.float32)/255; c=np.array(c,np.float32); a=I[...,3]; na=m+a*(1-m); I[...,:3]=np.where(na[...,None]>1e-6,(c*m[...,None]+I[...,:3]*(a*(1-m))[...,None])/np.maximum(na,1e-6)[...,None],I[...,:3]); I[...,3]=na
    def poly(s,p,c,op=1.):
        p=np.array(p,float)*s.k; h,w=s.im.shape[:2]; x0,y0=np.clip(np.floor(p.min(0)).astype(int)-2,0,[w,h]); x1,y1=np.clip(np.ceil(p.max(0)).astype(int)+3,0,[w,h])
        if x1<=x0 or y1<=y0: return
        m=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(m,[np.round((p-[x0,y0])*16).astype(np.int32)],int(255*op),cv2.LINE_AA,4); s._on(m,c,x0,y0)
    def stroke(s,p,wd,c,op=1.):
        """p: 点列, wd: 点ごとの太さ"""
        p=spl(np.array(p,float),60); wd=np.interp(np.linspace(0,1,60),np.linspace(0,1,len(wd)),wd); d=np.gradient(p,axis=0); n=np.stack([-d[:,1],d[:,0]],1); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
        s.poly(np.concatenate([p+n*wd[:,None]/2,(p-n*wd[:,None]/2)[::-1]]),c,op)
    def ell(s,cx,cy,rx,ry,c,op=1.): t=np.linspace(0,2*np.pi,72); s.poly(np.stack([cx+rx*np.cos(t),cy+ry*np.sin(t)],1),c,op)
    def done(s): a=s.im; pm=a.copy(); pm[...,:3]*=a[...,3:]; r=cv2.resize(pm,(s.w,s.h),interpolation=cv2.INTER_AREA); r[...,:3]/=np.maximum(r[...,3:],1e-6); return r
def spl(P,n):
    from scipy.interpolate import CubicSpline
    P=np.asarray(P,float); 
    if len(P)==2: return P[0]+(P[1]-P[0])*np.linspace(0,1,n)[:,None]
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1)**.6)]; return CubicSpline(t/t[-1],P)(np.linspace(0,1,n))
def smooth_normals(U,T,N,w,h):
    """テクスチャの各画素の法線"""
    A,M=posmap(U,T,N,w,h); n=bleed(A,M); return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9),M
def shift_map(U,T,N,mask,light,shift,ppm,depth=9.,most=.35,scale=1.6):
    """光で動く影の絵(shadingShiftTexture)を作る。返り値を partglb の shT にそのまま渡す。

    mask   設定画で影になっている所(0〜1, テクスチャと同じ大きさ)
    light  設定画の光の向き(物から光へ向かうベクトル)
    shift  材質の shift の値
    ppm    テクスチャの上で 1m が何画素か
    設定画と同じ光の時は mask の形の影になり、光が動くと縁から順に変わる。影の縁は、縁からの距離に比例させてあるので段にならない"""
    h,w=mask.shape; n,M=smooth_normals(U,T,N,w,h); l=np.array(light,float); l/=np.linalg.norm(l); n0=n@l+shift; S=bleed(mask[...,None].astype(float),M)[...,0]; on=S>.5
    q=np.where(on,nd.distance_transform_edt(on)-.5,-(nd.distance_transform_edt(~on)-.5))/ppm; e=1.3/ppm
    v=np.where(q>0,np.minimum(n0,-(.05*np.minimum(q/e,1)+np.minimum(q*depth,most))),np.minimum(n0,np.minimum(-q/e*.05,1)+np.maximum(-q-e,0)/.004*np.maximum(n0,.02)))
    t=np.clip((n0-v)/scale,0,1); return Image.fromarray((t*255+.5).astype(np.uint8),'L'),-scale
def line_width(mask,soft=2.):
    """輪郭線の太さの絵(0〜1)。谷, すき間, 口の中など、線を出したくない所を 0 にする"""
    m=np.clip(nd.gaussian_filter(np.asarray(mask,float),soft),0,1); return to(np.repeat(m[...,None],3,2))
