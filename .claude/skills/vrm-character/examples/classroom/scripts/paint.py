import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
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
    def _on(s,m,c): 
        m=m.astype(np.float32)/255; c=np.array(c,np.float32); a=s.im[...,3]; na=m+a*(1-m); s.im[...,:3]=np.where(na[...,None]>1e-6,(c*m[...,None]+s.im[...,:3]*(a*(1-m))[...,None])/np.maximum(na,1e-6)[...,None],s.im[...,:3]); s.im[...,3]=na
    def poly(s,p,c,op=1.):
        m=np.zeros(s.im.shape[:2],np.uint8); cv2.fillPoly(m,[np.round(np.array(p)*s.k*16).astype(np.int32)],int(255*op),cv2.LINE_AA,4); s._on(m,c)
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
