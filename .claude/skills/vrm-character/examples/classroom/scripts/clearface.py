"""33周目: こめかみで、前髪の粗い面が顔の肌より内側へ入り、下の縁が欠けて段に見えた。そこだけ面を細かく分け、肌より MG 以上外へ出す。
 顔は動かさない(髪の部品だけ)。前髪の内側の線の下の端も、横髪の前の縁へなめらかにつなぐ"""
import numpy as np
from scipy import ndimage as nd
from mathutils import Vector
from mathutils.bvhtree import BVHTree as BV
Y=(1.352,1.500); Z=(.020,.078); XX=.050; EL=.0034; MG=.0017; DEEP=.010      # 上の方も(前髪の付け根を後ろへ下げた分、頭の肌に近づく)
def _bvh(P,T): return BV.FromPolygons([tuple(map(float,p)) for p in P],[tuple(map(int,t)) for t in T])
def _hit(b,sg,y,z):
    h=b.ray_cast(Vector((sg*.2,y,z)),Vector((-sg,0,0)),.16)[0]; return abs(h[0]) if h is not None else np.nan
def split(m,ol):
    """領域の長い辺を、同じ位置の点(絵の継ぎ目)でも同じ所で割る。すき間は出来ない"""
    P=[p for p in m.P]; N=[n for n in m.N]; U=[u for u in m.U]; W=list(m.W); O=list(np.asarray(ol,float)) if ol is not None else None; T=[tuple(t) for t in m.T]; key=lambda i:tuple(np.round(P[i]*1e6).astype(int))
    sh=m.shT; n0=len(T); src=list(range(n0))
    for it in range(12):
        E={}; 
        for k,t in enumerate(T):
            c=np.array([P[i] for i in t]); 
            if (np.abs(c[:,0]).max()<XX) or c[:,1].max()<Y[0] or c[:,1].min()>Y[1] or c[:,2].max()<Z[0] or c[:,2].min()>Z[1]: continue
            l=[np.linalg.norm(c[i]-c[(i+1)%3]) for i in range(3)]; i=int(np.argmax(l))
            if l[i]>EL: e=tuple(sorted((key(t[i]),key(t[(i+1)%3])))); E[e]=l[i]
        if not E: break
        # 一度に割るのは、三角形ごとに1辺まで
        used=set(); nt=[]; ns=[]; mid={}
        for k,t in enumerate(T):
            es=[tuple(sorted((key(t[i]),key(t[(i+1)%3])))) for i in range(3)]; c=[i for i in range(3) if es[i] in E]
            if not c: nt.append(t); ns.append(src[k]); continue
            # 割る辺が複数なら順に割る(どの順でも、隣と共有する点は同じ位置)
            stack=[t]
            for e in sorted({es[i] for i in c},key=lambda e:-E[e]):
                new=[]
                for q in stack:
                    d=0
                    for i in range(3):
                        a,b=q[i],q[(i+1)%3]
                        if tuple(sorted((key(a),key(b))))==e:
                            kk=tuple(sorted((a,b)))
                            if kk not in mid:
                                P.append((P[a]+P[b])/2 if key(a)<key(b) else (P[b]+P[a])/2); n=N[a]+N[b]; N.append(n/np.linalg.norm(n) if np.linalg.norm(n)>1e-6 else N[a]); U.append((U[a]+U[b])/2); w={}
                                for v in(W[a],W[b]):
                                    for g,x in v.items(): w[g]=w.get(g,0)+x/2
                                w=dict(sorted(w.items(),key=lambda x:-x[1])[:4]); s=sum(w.values()); W.append({g:x/s for g,x in w.items()}); mid[kk]=len(P)-1
                                if O is not None: O.append((O[a]+O[b])/2)
                            o=q[(i+2)%3]; new+=[(a,mid[kk],o),(mid[kk],b,o)]; d=1; break
                    if not d: new.append(q)
                stack=new
            nt+=stack; ns+=[src[k]]*len(stack)
        T=nt; src=ns
    m.P=np.array(P); m.N=np.array(N); m.U=np.array(U); m.W=W; m.T=np.array(T); print('こめかみの面を分けた',n0,'→',len(T)); return (np.array(O) if O is not None else None)
GX=np.array([(0,0),(.006,.4),(.012,1.8),(.018,4.6),(.024,8.6),(.030,11.8),(.036,12.0),(.042,9.6),(.048,7.4),(.054,5.2),(.060,2.6),(.068,0)])/[1,1000]
def pull(m,fb,K=float(__import__('os').environ.get('FZ','0')),keep=float(__import__('os').environ.get('KP','.0045'))):
    """34周目: 前髪の断面を、絵の真横のように、中央から外へ早く後ろへ回り込む形にする。奥行き(z)だけを動かすので、正面の形は変わらない。肌から keep より近づけない"""
    if K<=0: return
    ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); hb=_bvh(m.P,m.T); q=.0015; xs=np.arange(-.075,.0751,q); ys=np.arange(1.352,1.50,q); G=np.full((len(ys),len(xs)),np.nan)
    for i,y in enumerate(ys):
        for j,x in enumerate(xs):
            f=fb.ray_cast(Vector((x,y,.3)),Vector((0,0,-1)),.3)[0]
            if f is None: continue
            h=hb.ray_cast(Vector((x,y,f[2]+.0002)),Vector((0,0,1)),.05)[0]
            if h is not None: G[i,j]=h[2]-f[2]
    ix=nd.distance_transform_edt(np.isnan(G),return_distances=False,return_indices=True); G=G[tuple(ix)]; D=np.interp(np.abs(xs),GX[:,0],GX[:,1])[None]*ss(1.488,1.440,ys)[:,None]*K; D=np.minimum(D,np.maximum(nd.minimum_filter(G,3)-keep,0)); D=nd.gaussian_filter(D,2.2)
    f_=lambda P:nd.map_coordinates(D,[(P[:,1]-ys[0])/q,(P[:,0]-xs[0])/q],order=1,mode='nearest')*(np.abs(P[:,0])<.074)*ss(.058,.070,P[:,2])
    m.P=np.array(m.P,float); d=f_(m.P); inn=abs(np.asarray(m.U,float)-[.252,.997]).max(1)<.004      # 内側の面は、向かい合う外側の面と同じだけ動かす(別々に動かすと、束の縁で内側が前へはみ出す)
    from scipy.spatial import cKDTree as KD
    oi=np.flatnonzero(~inn); ii=np.flatnonzero(inn&(np.abs(m.P[:,0])<.08)&(m.P[:,2]>.055)); dd,jj=KD(m.P[oi]).query(m.P[ii],k=4); w=1/np.maximum(dd,1e-5)**2; d[ii]=(d[oi][jj]*w).sum(1)/w.sum(1); print('内側の点',len(ii),'外側までの距離 mm',(dd[:,0].mean()*1e3).round(2))
    m.P[:,2]-=d; print('前髪を後ろへ mm 最大',(d.max()*1e3).round(1),'点',int((d>1e-4).sum()))
    for A in(m.line,m.plate): d=f_(A[0]); A[0][:,2]-=d
def innerlock(m):
    """34周目: 前髪の内側の束(innerbang)のうち、額に白い細い筋で見える1本目を外し、残す灰色の束は後ろの縁にも線を付ける(縁の線が片側だけだと、切れた板に見える)。形は動かさない"""
    A=list(m.plate); g=np.array([0,.3,.954]); T=np.asarray(A[3]); U=np.array(A[2],float); q=np.abs(np.asarray(A[1])-g).max(1)<.01; v=np.flatnonzero(q); f=np.flatnonzero(q[T].all(1)); assert len(v)==624 and len(f)==600,(len(v),len(f))
    b=np.full(len(q),-1); b[v]=np.arange(624)//156; bt=b[T[f]]; assert (bt==bt[:,:1]).all(); T=np.delete(T,f[bt[:,0]%2==0],0)
    for k in(1,3): c=v[k*156:(k+1)*156].reshape(26,6); U[c[:,:2].ravel(),0]=.1
    A[2]=U; A[3]=T; m.plate=tuple(A); print('内側の束: 白い筋を外し、灰色の束の後ろの縁に線を付けた')
def fix(m,ol):
    from bangshadow import basemesh
    F,_,FT=basemesh(); fb=_bvh(F,FT); pull(m,fb); innerlock(m); h0=_bvh(m.P,m.T); ol=split(m,ol)
    for sg in(-1,1):
        ys=np.arange(Y[0],Y[1],.0008); zs=np.arange(Z[0],Z[1],.0008)
        for it in range(3):
            hb=_bvh(m.P,m.T); D=np.zeros((len(ys),len(zs)))
            for i,y in enumerate(ys):
                for j,z in enumerate(zs):
                    f=_hit(fb,sg,y,z); h=_hit(hb,sg,y,z)
                    if f==f and h==h and h<f+MG and h>f-DEEP: D[i,j]=f+MG-h
            print('こめかみ',sg,it,'肌より内側の所',int((D>MG).sum()),'最大の不足 mm',round(D.max()*1e3,2))
            if D.max()<.0003: break
            G=nd.gaussian_filter(nd.maximum_filter(D,5),1.6); P=m.P; k=np.flatnonzero((P[:,0]*sg>XX)&(P[:,1]>Y[0])&(P[:,1]<Y[1])&(P[:,2]>Z[0])&(P[:,2]<Z[1]))
            f=np.array([_hit(fb,sg,P[i,1],P[i,2]) for i in k]); ok=np.isfinite(f)&(np.abs(P[k,0])<f+MG+.002)&(np.abs(P[k,0])>f-DEEP); q=k[ok]; d=nd.map_coordinates(G,[(P[q,1]-Y[0])/.0008,(P[q,2]-Z[0])/.0008],order=1,mode='nearest'); m.P[q,0]+=sg*d
    # 面を外へ出した分だけ、上に重ねた線と影の帯も外へ動かす
    h1=_bvh(m.P,m.T)
    for A in(m.line,m.plate):
        L=A[0]; n=len(L)//2; dl=np.zeros(n)
        for i in range(n):
            q=L[2*i:2*i+2]; sg=np.sign(q[0,0])
            if (np.abs(q[:,0]).max()<XX) or q[:,1].max()<Y[0] or q[:,1].min()>Y[1] or q[:,2].max()<Z[0] or q[:,2].min()>Z[1] or np.ptp(q[:,1])>1e-4: continue
            dl[i]=max([0.]+[b-a for t in np.linspace(-.3,1.3,7) for p in [q[0]*(1-t)+q[1]*t] for a,b in [(_hit(h0,sg,p[1],p[2]),_hit(h1,sg,p[1],p[2]))] if a==a and b==b and b-a<.004 and abs(abs(p[0])-a)<.005])
        dl=nd.gaussian_filter1d(nd.maximum_filter1d(dl,3),1.)*(dl>0); L[:2*n,0]+=np.repeat(dl,2)*np.sign(L[:2*n,0]); print('線を外へ',int((dl>0).sum()),np.round(dl.max()*1e3,2))
    # 左の内側の線の下の端: かぎ形に曲がらず、横髪の前の縁へまっすぐつなぐ
    L=m.line[0]; k=np.flatnonzero((L[:,0]>.06)&(L[:,1]<1.372)&(L[:,1]>1.362)&(L[:,2]>.036)&(L[:,2]<.044)); a,b=k[k%2==0],k[k%2==1]
    for i,z in((a,.0403),(b,.0425)): L[i,2]=np.maximum(L[i,2],z)
    print('左の線の端',len(k)); return ol

def lines(m,ol):
    """33周目(続き): 1. 前髪と横髪の境の線が、斜め後ろ(105〜145度)で途中から消えていた。真横の線の帯は面のふくらみに隠れるので、その高さだけ面の輪郭線の太さを戻す
     2. 頬の毛束は、描いた線と面の輪郭線が重なって太いので、面の方を細くする。正面で顔の輪郭の線と二重に見えないよう、わずかに顔へ寄せる"""
    from paint import posmap
    from PIL import Image
    ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); a=np.asarray(ol.convert('L')).astype(float)/255; H,W=a.shape; P=m.P; T=np.asarray(m.T); r=m.rng
    y,z,x=P[:,1],P[:,2],np.abs(P[:,0]); k=.37*ss(.102,.098,x)*ss(1.366,1.392,y)*ss(1.475,1.455,y)*ss(.062,.068,x)*ss(.024,.032,z)*ss(.075,.065,z)
    oth=np.zeros(len(P),bool)
    for nm,i,j in r[1:]: oth[i:j]=True
    t=T[~oth[T].any(1)]; t=t[k[t].max(1)>0]; A,M=posmap(m.U,t,k[:,None],W,H); ND=__import__('scipy.ndimage',fromlist=['x']); dd,ix=ND.distance_transform_edt(~M,return_indices=True); A=A[ix[0],ix[1]]; M=dd<=3; a=np.where(M,np.maximum(a,A[...,0]),a)
    # 内側の面は、下の帯(横位置で輪郭線の太さが変わる)の一点だけを使っている。外側と同じ太さにそろえないと、75度で線の切れ端が見える
    m.U=np.array(m.U,float); q=(abs(m.U-[.252,.997]).max(1)<.004)&~oth&(k>0); sz=2048; m.U[q,0]=((.25+.75*k[q])*(sz-40)+20)/sz
    c=np.zeros(len(P),bool)
    for nm,i,j in r: c[i:j]|=nm=='cheek'
    t=T[c[T].all(1)]; A,M=posmap(m.U,t,np.ones((len(P),1)),W,H); M=__import__('scipy.ndimage',fromlist=['x']).binary_dilation(M,iterations=3); a=np.where(M,a*CW,a); m.P=m.P.copy(); m.P[c,0]-=np.sign(m.P[c,0])*CX*ss(1.362,1.350,y[c])*ss(1.311,1.322,y[c]); print('境の線を戻した画素',int(M.sum()),'頬の毛束を寄せた点',int(c.sum()))
    # 35周目: 斜め前から見て奥になる左の前髪の縁だけ、面の輪郭線が太さ1で二重に見えていた。右と同じくらいに細くする(形は動かさない)
    y,z=m.P[:,1],m.P[:,2]; g=ss(.040,.052,m.P[:,0])*ss(.090,.082,m.P[:,0])*ss(.040,.055,z)*ss(1.352,1.366,y)*ss(1.500,1.482,y); t=T[(m.U[T][:,:,1]<.95).all(1)&(g[T].max(1)>0)]
    G,M=posmap(m.U,t,g[:,None],W,H); dd,ix=ND.distance_transform_edt(~M,return_indices=True); G=np.where(dd<=3,G[ix[0],ix[1]][...,0],0.); a=a*(1-G)+np.minimum(a,FE)*G; print('左の縁を細くした画素',int((G>.01).sum()))
    return Image.fromarray(np.clip(np.stack([a]*3,2)*255+.5,0,255).astype(np.uint8))
FE=.40
def thin(m,ol,th=.15):
    """35周目: 輪郭線の太さがほぼ0の三角形は、輪郭の殻が面とほとんど重なり、斜めから見ると細かく切れた線になる。その面だけ、輪郭線を付けない別のメッシュに分ける"""
    a=np.asarray(ol.convert('L')).astype(float)/255; H,W=a.shape; U=np.asarray(m.U,float); w=__import__('scipy.ndimage',fromlist=['x']).map_coordinates(a,[U[:,1]*H-.5,U[:,0]*W-.5],order=1,mode='nearest'); T=np.asarray(m.T); lo=(w[T]<th).all(1)
    def part(t): k,i=np.unique(t,return_inverse=True); return k,i.reshape(t.shape)
    print('輪郭線なしに分けた三角形',int(lo.sum()),len(T)); return part(T[~lo]),part(T[lo])
CW=.45; CX=.0011
