"""33周目: 頬の毛束。前の縁と後ろの縁を、少ない制御点のなめらかな曲線で決め、その間に薄い葉の形の面を張る。
 y と z は真横の絵、x は正面の絵を基にし、横髪と顔の面より必ず外へ置く。縁の線も同じ曲線から描き、毛先と付け根で0まで細くする"""
import numpy as np
from scipy.interpolate import CubicSpline as CS, PchipInterpolator as PC
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from mathutils import Vector
# 付け根から毛先へ (x,y,z) cm
F={-1:[(7.62,137.3,3.50),(7.50,135.6,3.63),(7.22,134.1,3.86),(6.98,132.8,4.28),(6.80,131.2,5.15)]}
B={-1:[(8.95,137.4,2.15),(8.66,135.6,2.32),(8.12,134.1,2.88),(7.45,132.6,3.85),(6.80,131.2,5.15)]}
F[1]=[(7.50,137.3,4.00),(7.38,135.6,4.15),(7.10,134.1,4.40),(6.86,132.8,4.80),(6.72,131.2,5.45)]
B[1]=[(8.93,137.4,2.75),(8.64,135.6,2.95),(8.10,134.1,3.50),(7.43,132.6,4.35),(6.72,131.2,5.45)]
WF=([0,.09,.19,.5,.85,1],[0,.0,1.,1.05,.75,.10])      # 線の太さ mm。付け根は前髪の角に重なるので、そこを過ぎてから描く
WB=([0,.10,.35,.6,.88,1],[0,.25,.95,1.10,.75,.10])
BUL=.0011; LFT=.0012; FLT=.0016
def curve(Q,n=401):
    Q=np.array(Q,float)/100; t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]; c=CS(t/t[-1],Q)(np.linspace(0,1,n)); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; return np.stack([np.interp(np.linspace(0,L[-1],n),L,c[:,i]) for i in range(3)],1)
def edges(sg,sheet,face,bvh):
    lb=bvh(sheet.Po,sheet.T); T=np.linspace(0,1,401); out=[]
    fx_=lambda y,z:(lambda h:abs(h[0]) if h is not None else 0.)(face.ray_cast(Vector((sg*.2,y,z)),Vector((-sg,0,0)),.17)[0])
    lz_=lambda x,y:(lambda h:h[2] if h is not None else -1.)(lb.ray_cast(Vector((sg*x,y,.25)),Vector((0,0,-1)),.26)[0])
    sm_=lambda d:nd.gaussian_filter1d(nd.maximum_filter1d(d,41,mode='nearest'),16,mode='nearest')
    for nm,Q in(('前',F[sg]),('後ろ',B[sg])):      # 正面の x は絵のまま。横髪の面より手前になるよう、奥行きだけを足りない分だけ前へ
        c=curve(Q); z0=c[:,2].copy(); fx=np.array([fx_(y,z) for _,y,z in c]); c[:,0]+=sm_(np.maximum(np.where(fx>0,fx+FLT,0)-c[:,0],0))
        lz=np.array([lz_(x,y) for x,y,_ in c]); c[:,2]+=sm_(np.maximum(np.where(lz>-.5,lz+LFT,-1)-c[:,2],0))
        k=np.clip((.13-T)/.13,0,1); k=k*k*(3-2*k); c[:,2]=np.where(lz>-.5,c[:,2]*(1-k)+(lz-.0020)*k,c[:,2])      # 付け根は横髪の中へ沈める
        print('毛束',sg,nm,'x',(c[::50,0]*100).round(2),'絵のz',(z0[::50]*100).round(2),'横髪z',(lz[::50]*100).round(2),'決めたz',(c[::50,2]*100).round(2)); out.append(c)
    e=(out[0][-1]+out[1][-1])/2; w=np.clip((T-.8)/.2,0,1)[:,None]**2; out=[c+(e-c[-1])*w for c in out]; return out
def loft(Loft,sg,bone,sheet,face,bvh,wblend):
    f,b=edges(sg,sheet,face,bvh); f=f*[sg,1,1]; b=b*[sg,1,1]; T=np.linspace(0,1,401); cf,cb=CS(T,f),CS(T,b)
    def pos(u,v):
        u=np.clip(np.asarray(u,float),-.06,1.06); v=np.clip(np.asarray(v,float),0,1); p=cf(v)*(1-u)[...,None]+cb(v)*u[...,None]; c=cb(v)-cf(v); w=np.linalg.norm(c,axis=-1,keepdims=True); t=cf(np.minimum(v+.01,1))-cf(np.maximum(v-.01,0)); n=np.cross(c,t); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-12; n=n*np.sign(n[...,:1]*sg+1e-12); return p+n*(np.minimum(w*.09,BUL)*(4*u*(1-u))[...,None])
    ys=[1.385,1.325,1.27,1.225]; k=np.array([.10,.2,.3,.4,.5,.6,.69,.77,.84,.9,.95,1.])
    olf=lambda D:np.interp(D[:,1],[0,.16,.32,.7,1.],[0,0,.55,.55,.15])
    s=Loft('cheek',pos,0.,lambda q:0*q,lambda q:0*q+1,[(0,.06),(1,.06)],[([(0,.06),(0,.5),(0,1)],[(1,.06),(1,.5),(1,1)])],[6],2,[30],.0012,lambda p:wblend(p,[(1.,bone,ys)]),olf,mid=.5,edge=.003,lens=0.,rimw=.35,two=True)
    q=np.linspace(0,1,3000); kf,kb=cKDTree(pos(0*q,q)),cKDTree(pos(0*q+1,q)); wf,wb=PC(*WF),PC(*WB)
    def paint(P,D,C,LN,SHD,mix,sm):
        v=np.clip(D[:,1],0,1); P=pos(D[:,0],D[:,1]); e=np.minimum(kf.query(P)[0]-wf(v)*1e-3,kb.query(P)[0]-wb(v)*1e-3); return mix(C,np.broadcast_to(LN,C.shape),1-sm(-.00012,.00012,e))
    s.paint=paint; s.cf,s.cb=f,b; return s
