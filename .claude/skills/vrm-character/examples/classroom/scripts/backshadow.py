"""後ろ髪がえりに落とす、縁のくっきりした影(後ろの絵)。上着には描かず、後ろ髪の部品の薄い半透明の面で持つ(髪型を替えると一緒に変わる)"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
import numpy as np,cv2,glb
from PIL import Image
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
X0,X1,Y0,Y1=-.140,.140,1.105,1.265; W=2048; H=int(W*(Y1-Y0)/(X1-X0)); DX,DY=-.0015,-.0045; COL=np.array([0,4,92.])/255; AL=.52; SP=.0055; SL=2.2
def topmesh():
    """出来あがった上着の面と重みを top.glb から読む"""
    j,b=glb.load('/home/user/w/tmp/top.glb'); mi=[i for i,q in enumerate(j['meshes']) if q['name']=='top_sailor'][0]; m=j['meshes'][mi]['primitives'][0]
    def rd(i):
        a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; dt={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]; n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        r=np.frombuffer(bytes(b),dt,a['count']*n,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n).squeeze(); return r/np.iinfo(r.dtype).max if a.get('normalized') else r
    A=m['attributes']; sk=j['skins'][[n for n in j['nodes'] if n.get('mesh')==mi][0]['skin']]; nm=[j['nodes'][k]['name'] for k in sk['joints']]; J,Q=rd(A['JOINTS_0']).astype(int),rd(A['WEIGHTS_0'])
    return rd(A['POSITION']).astype(float),rd(A['NORMAL']).astype(float),rd(m['indices']).reshape(-1,3).astype(int),lambda i:{nm[k]:float(w) for k,w in zip(J[i],Q[i]) if w>0}
def build(hair):
    P,N,T,wt=topmesh(); s=W/(X1-X0); px=lambda q:np.stack([(q[...,0]-X0)*s,(Y1-q[...,1])*s],-1)
    im=np.zeros((H,W),np.uint8); h=hair.P[hair.T]; k=h[:,:,2].mean(1)<-.045
    for t in np.round((px(h[k])+[DX*s,-DY*s])*16).astype(np.int32): cv2.fillPoly(im,[t],255,cv2.LINE_AA,4)
    if hasattr(hair,'cutp'):      # 切り抜いたすそは、三角形でなく輪郭の形で影を作る
        im[:]=0; q=hair.cutp[(hair.cutp[:,2]<-.045)|(hair.cutp[:,1]<1.2)]; q=np.vstack([q,[[q[-1,0],1.27,0],[q[0,0],1.27,0]]]); cv2.fillPoly(im,[np.round((px(q)+[DX*s,-DY*s])*16).astype(np.int32)],255,cv2.LINE_AA,4)
    im0=im.copy()      # 房を少し横上へずらして重ね、すき間の上の方をうめる(斜めから見て、すじに見えない)。下の毛先は細いまま
    for dx in np.arange(-SP,SP+1e-6,.0004): im=np.maximum(im,cv2.warpAffine(im0,np.float32([[1,0,dx*s],[0,1,-abs(dx)*SL*s]]),(W,H)))
    im=np.maximum(im,cv2.morphologyEx(im,cv2.MORPH_CLOSE,np.ones((1,int(.009*s)|1),np.uint8))); im=np.maximum(im,cv2.morphologyEx(np.pad(im,((0,0),(400,400))),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(.007*s)|1,)*2))[:,400:-400])      # 切れ目の上の細い所と、ずらした影どうしの細いすき間は埋める(絵では切れ目の奥まで濃い)
    im=cv2.GaussianBlur(im,(0,0),3.); im=(np.clip((im/255.-.5)*3+.5,0,1)*255).astype(np.uint8); yy=(Y1-(np.arange(H)+.5)/s)[:,None]; a=im/255.*np.clip((1.234-yy)/.014,0,1)
    # えりの面だけ(つながった面のうち、後ろの真ん中を含むもの)
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as CC
    _,wi=np.unique(np.round(P/2e-5).astype(np.int64),axis=0,return_inverse=True); wi=wi.ravel(); e=wi[T]; lb=CC(coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,2]])),shape=(wi.max()+1,)*2),directed=False)[1][wi]
    q=np.flatnonzero((np.abs(P[:,0])<.02)&(np.abs(P[:,1]-1.15)<.02)); q=q[np.argsort(P[q,2])[:3]]; col=np.isin(lb[T[:,0]],lb[q]); print('えりの面',col.sum(),'/',len(T))
    c=P[T]; f=col&(c[:,:,2].max(1)<-.02)&(N[T][:,:,2].mean(1)<-.05)&(c[:,:,1].min(1)>Y0)&(c[:,:,1].max(1)<Y1)&(np.abs(c[:,:,0]).max(1)<X1-.002)
    bv=BVHTree.FromPolygons([Vector(p) for p in P],[tuple(map(int,t)) for t in T])
    for i in np.flatnonzero(f):      # いちばん外の面だけ
        o=c[i].mean(0); q=bv.ray_cast(Vector((o[0],o[1],-.5)),Vector((0,0,1)),1.)
        if q[0] is None or q[0][2]<o[2]-.0015: f[i]=False
    e_=np.sort(np.concatenate([wi[T][:,[0,1]],wi[T][:,[1,2]],wi[T][:,[2,0]]]),1); _,ei=np.unique(e_,axis=0,return_inverse=True); ei=ei.ravel()      # まわりを影の面に囲まれた三角形も入れる(折り目に明るい細い線が残らない)
    for _ in range(3):
        c_=np.bincount(ei,np.tile(f,3)*1.,ei.max()+1)[ei]-np.tile(f,3); f=f|(col&(((c_>0).reshape(3,-1).sum(0))>=2)&(c[:,:,2].max(1)<-.02))
    bc=np.array([(i,j,1-i-j) for i in np.linspace(0,1,7) for j in np.linspace(0,1-i,7)]); uv=px(np.einsum('kb,tbd->tkd',bc,c)); v=a[np.clip(uv[...,1].astype(int),0,H-1),np.clip(uv[...,0].astype(int),0,W-1)]; use=f&(v.max(1)>.02)
    # 肩の上から前は、上着に描いた折り返しの影が受け持つ。二重に暗くならないよう、入れ替わる所で同じ割合だけ薄くする(前は z=-.02 の三角形の境目が、角ばった段に見えた)
    from scipy.interpolate import LinearNDInterpolator as LI,NearestNDInterpolator as NI
    k=np.unique(T[f]); g4=np.stack(np.meshgrid(X0+(np.arange(0,W,4)+2)/s,Y1-(np.arange(0,H,4)+2)/s),-1); zm=LI(P[k,:2],P[k,2])(g4); zn=NI(P[k,:2],P[k,2])(g4); zm=np.where(np.isnan(zm),zn,zm); ss_=lambda t:(lambda q:q*q*(3-2*q))(np.clip(t,0,1)); up=ss_((g4[...,1]-1.2125-.5*g4[...,0]**2)/.010); r=(1-up*(1-ss_((-.042-zm)/.016)))*ss_((-.026-zm)/.020); a=a*cv2.resize(r.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    v=a[np.clip(uv[...,1].astype(int),0,H-1),np.clip(uv[...,0].astype(int),0,W-1)]; use=f&(v.max(1)>.02)
    t=T[use]; ix,inv=np.unique(t.ravel(),return_inverse=True); u=px(P[ix])/[W,H]; print('後ろ髪の影',len(t))
    I=Image.fromarray((np.dstack([np.ones((H,W,3))*COL,a*AL])*255).round().astype(np.uint8),'RGBA').resize((1024,1024),Image.LANCZOS)
    return dict(name='hair_back_shadow',P=P[ix]+N[ix]*.0011,N=N[ix],U=u,T=inv.reshape(-1,3),W=[wt(i) for i in ix],tex=I,mask=Image.fromarray(np.zeros((16,16,3),np.uint8)),shade=(1,1,1),shift=1.,alpha='BLEND',cols=[None,None,None])
