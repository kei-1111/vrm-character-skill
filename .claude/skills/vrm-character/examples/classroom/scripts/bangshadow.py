"""前髪が額に落とす、細い赤みの影。体の絵には描かず、前髪の部品の薄い面で持つ(髪型を替えると一緒に変わる)。色は肌の色替えに従う"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
import numpy as np,cv2,glb
from PIL import Image
from face import skinf,EC,SKC
X0,X1,Y0,Y1=-.080,.080,1.345,1.475; W=2048; H=int(W*(Y1-Y0)/(X1-X0))
YW=np.array([-.03,.004,.012,.022,.042,.075]); WW=np.array([1.5,1.5,1.4,1.8,3.1,5.0])/1000
def basemesh(name='face'):
    """出来あがった顔の面を base.glb から読む(目鼻の作り直しの後の形)"""
    j,b=glb.load('/home/user/w/tmp/base.glb'); m=[q for q in j['meshes'] if q['name']==name][0]['primitives'][0]
    def rd(i):
        a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; dt={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]; n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        return np.frombuffer(bytes(b),dt,a['count']*n,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n).squeeze()
    return rd(m['attributes']['POSITION']).astype(float),rd(m['attributes']['NORMAL']).astype(float),rd(m['indices']).reshape(-1,3).astype(int)
LF=.55; CAP=.009; PK=.0      # 影の面を、顔から前髪の裏までのどこに置くか(0=顔の上, 1=前髪の裏)。前髪に近いほど、斜めから見ても影が細いまま
def lift(hair,P):
    from scipy import ndimage as nd
    s=2000.; w,h=int((X1-X0)*s),int((Y1-Y0)*s); Z=np.full((h,w),9.,np.float32); q=np.stack([(hair.P[:,0]-X0)*s,(Y1-hair.P[:,1])*s],-1)[hair.T]; z=hair.P[hair.T][:,:,2]; m=z.min(1)>.02
    for t,v in sorted(zip(q[m],z[m].mean(1)),key=lambda k:-k[1]): cv2.fillPoly(Z,[np.round(t*16).astype(np.int32)],float(v),cv2.LINE_8,4)
    ix=nd.distance_transform_edt(Z>8,return_distances=False,return_indices=True); Z=nd.gaussian_filter(Z[ix[0],ix[1]],8.)-.0015; u=np.clip(np.round((P[:,0]-X0)*s).astype(int),0,w-1); v=np.clip(np.round((Y1-P[:,1])*s).astype(int),0,h-1); g=np.maximum(Z[v,u]-P[:,2],0); t=CAP*(1-np.exp(-g*LF/CAP))
    # 真ん中は横から見て線に見えるように、同じ高さで奥行きをそろえる
    c=np.abs(P[:,0])<.004; o=np.argsort(P[c,1]); yc=P[c,1][o]; zc=nd.gaussian_filter1d((P[c,2]+np.minimum(t[c],PK))[o],3,mode='nearest'); pl=np.interp(P[:,1],yc,zc)-P[:,2]; k=1-np.clip((np.abs(P[:,0])-.026)/.014,0,1); t=np.maximum(t,np.minimum(pl,g)*k); t=np.maximum(np.minimum(t,pl),0); y=P[:,1]; zn=np.clip((1.420-y)/.013,0,1); zn=zn*zn*(3-2*zn); t=np.minimum(t,CAP*(1-zn)+.0016*zn)      # まゆが動く範囲では、面をまゆの線より前へ出さない(表情でまゆが隠れたり、線が残ったりしない)
    print('前髪と顔のすき間 mm',np.round(np.percentile(g,[10,50,90,100])*1e3,1),'影の浮き',np.round(np.percentile(t,[10,50,90,100])*1e3,1)); return t
def build(hair):
    P,N,T=basemesh(); s=W/(X1-X0); px=lambda q:np.stack([(q[...,0]-X0)*s,(Y1-q[...,1])*s],-1)
    im=np.zeros((H,W),np.uint8); q=np.round(px(hair.P)[hair.T]*16).astype(np.int32); zz=hair.P[hair.T][:,:,2].mean(1)
    for t in q[zz>.02]: cv2.fillPoly(im,[t],255,cv2.LINE_AA,4)
    e=im<128; I=np.arange(W)[None]*np.ones((H,1)); L_=np.maximum.accumulate(np.where(e,-1e6,I),1); R_=np.minimum.accumulate(np.where(e,1e6,I)[:,::-1],1)[:,::-1]; dh=np.minimum(I-L_,R_-I)/s; d=np.maximum(cv2.distanceTransform(e.astype(np.uint8),2,5)/s,dh*.80)      # 横向きの距離を使い、毛先の下に丸い影を出さない
    yy=(Y1-(np.arange(H)+.5)/s)-EC[1]; w=np.interp(yy,YW,WW)[:,None]
    rl=np.zeros((H,W))      # いちばん近い房の、その高さでの幅。毛先に近いほど影も細くする
    for r in range(H):
        g=np.flatnonzero(np.diff(np.r_[0,(~e[r]).astype(int),0])); [rl.__setitem__((r,slice(p0,p1)),p1-p0) for p0,p1 in zip(g[::2],g[1::2])]
    li=np.clip(L_,0,W-1).astype(int); ri=np.clip(R_,0,W-1).astype(int); rr=np.arange(H)[:,None]; near=np.where(I-L_<R_-I,rl[rr,li],rl[rr,ri])/s; w=np.minimum(w,near*.55)*np.clip((yy+.031)/.022,0,1)[:,None]
    a=np.clip((w-d)*s/1.5+.5,0,1); a=np.maximum(a,(im>0)*((yy>.026)[:,None]|(np.abs(X0+(I+.5)/s)<.058)))      # 髪の下も塗っておき、斜めから見ても切れ目が出ないようにする
    a*=~((np.abs(X0+(I+.5)/s)>.0635)&(yy<.019)[:,None])      # 目の横の頬の毛のわきに、離れた小さな影を残さない
    a*=np.clip((yy+.030)/.006,0,1)[:,None]>.5
    c=P[T]; f=(c[:,:,2].min(1)>.025)&(N[T][:,:,2].mean(1)>.12)&(c[:,:,1].min(1)>Y0+.001)&(c[:,:,1].max(1)<Y1-.001)&(np.abs(c[:,:,0]).max(1)<.0795)
    bc=np.array([(i,j,1-i-j) for i in np.linspace(0,1,7) for j in np.linspace(0,1-i,7)]); uv=px(np.einsum('kb,tbd->tkd',bc,c)); v=a[np.clip(uv[...,1].astype(int),0,H-1),np.clip(uv[...,0].astype(int),0,W-1)]; h=im[np.clip(uv[...,1].astype(int),0,H-1),np.clip(uv[...,0].astype(int),0,W-1)]>0
    use=f&(v.max(1)>.02); t=T[use]; ix,inv=np.unique(t.ravel(),return_inverse=True); P=P[ix]; N=N[ix]; T=inv.reshape(-1,3); u=px(P)/[W,H]
    kx=np.clip((np.abs(P[:,0])-.056)/.007,0,1)*np.clip((P[:,1]-1.408)/.010,0,1)      # 33周目: こめかみは髪が肌から約1mmしかなく、浮かせた影が髪の外へ出て斑点に見えた。そこは浮かせない
    P=P+(lift(hair,P)*(1-kx))[:,None]*[0,0,1.]
    rat=np.array([221,183,170])/np.array([253,231,217.]); rgb=np.ones((H,W,3))*rat; I=Image.fromarray((np.dstack([rgb,a])*255).round().astype(np.uint8),'RGBA').resize((1024,1024),Image.LANCZOS)
    print('前髪の影',len(T)); mk=Image.fromarray(np.uint8(np.ones((16,16,3))*[0,255,0]))
    return dict(name='hair_front_shadow',P=P+N*.0005,N=N,U=u,T=T,W=[{'head':1.}]*len(P),tex=I,mask=mk,shade=(1,1,1),shift=1.,alpha='MASK',cols=[None,'#fde7d9'])
