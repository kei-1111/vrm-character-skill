"""髪(作り直し版)。左右の縁のなめらかな曲線の間に張った格子(房ごとに先が1点に集まる)だけで作る。三角形の切り抜きはしない"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
from soup import *
from scipy.interpolate import PchipInterpolator as PC, CubicSpline as CS, RegularGridInterpolator as RG
cm=lambda L:np.array(L,float)/100
def tb(L,k=PC):
    """[(y,値...)] cm -> y(m) の関数(m)"""
    a=cm(sorted(L)); f=k(a[:,0],a[:,1:]); lo,hi=a[0,0],a[-1,0]; return (lambda y:f(np.clip(y,lo,hi))[...,0]) if a.shape[1]==2 else (lambda y:f(np.clip(y,lo,hi)))
def tn(L): a=np.array(sorted(L),float); f=PC(a[:,0]/100,a[:,1]); return lambda y:f(np.clip(y,a[0,0]/100,a[-1,0]/100))
# ---- 頭の外形(前後の髪の共通の面)。絵の5方向の輪郭から: (高さ, 半幅, 前, 後ろ, 中心z, 前のふくらみp, 後ろのp) ----
EU=[(152.0,0,-.4,-.4,-.4,2.0,2.1),(151.93,1.6,1.2,-2.0,-.4,2.0,2.1),(151.75,3.1,2.6,-3.4,-.4,2.05,2.2),(151.5,4.15,3.8,-4.35,-.35,2.1,2.3),(151.25,4.85,4.7,-5.15,-.3,2.13,2.38),(151,5.35,5.45,-5.75,-.25,2.17,2.42),(150.5,6.15,6.65,-6.6,-.15,2.26,2.45),(150,6.85,7.65,-7.4,-.05,2.36,2.45),(149,7.95,9.1,-8.55,0,2.46,2.42),(148,8.8,10.05,-9.48,0,2.53,2.39),(147,9.48,10.8,-10.18,0,2.58,2.36),(146,10.02,11.36,-10.78,0,2.64,2.34),(145,10.45,11.82,-11.22,0,2.71,2.34),(144,10.78,12.18,-11.55,0,2.77,2.33),(143,11.05,12.43,-11.82,0,2.82,2.32),(142,11.27,12.61,-12.0,0,2.87,2.31),(141,11.42,12.70,-12.13,0,2.91,2.30),(140,11.52,12.68,-12.2,0,2.95,2.30),(139,11.6,12.56,-12.22,0,2.97,2.30),(138,11.65,12.3,-12.22,0,2.97,2.3),(137,11.66,11.9,-12.22,0,2.95,2.3),(136,11.6,11.4,-12.22,0,2.92,2.3),(134,11.4,10.3,-12.3,0,2.9,2.3)]
EN=[(142,11.35,12.5,-12.0,-3.0,1.44),(141,11.45,12.5,-12.1,-3.4,1.4),(139,11.6,12.4,-12.2,-5.2,1.38),(137,11.85,11.75,-12.2,-6.4,1.4),(135,12.15,11.0,-12.25,-6.7,1.42),(133,12.35,10.6,-12.4,-6.6,1.45),(130,12.45,10.4,-13.0,-6.2,1.5),(127,12.5,10.4,-13.9,-5.6,1.6),(124,12.65,10.4,-14.85,-5.5,1.7),(121,12.4,10.4,-14.9,-5.5,1.7),(118,11.5,10.4,-13.7,-5.5,1.7),(115,10.2,10.4,-11.4,-5.5,1.7),(112,9.0,10.4,-9.4,-5.5,1.7)]
def _tab(T): e=np.array(T,float); e[:,:5]/=100; return e
_u=_tab(EU); _u[:,5]=2+(_u[:,5]-2)*.15; _u[:,6]=2+(_u[:,6]-2)*.4; _l=_tab(EN)
def _gs(v,sg,odd):
    n=200; v=np.asarray(v,float); lo=(2*v[0]-v[1:n+1][::-1]) if odd else v[1:n+1][::-1]; hi=2*v[-1]-v[-n-1:-1][::-1]; return nd.gaussian_filter1d(np.r_[lo,v,hi],sg)[n:-n]
_s=np.r_[0,np.cumsum(np.hypot(np.diff(_u[:,0]),np.diff((_u[:,1]+(_u[:,2]-_u[:,3])/2)/2)))]; _s=np.r_[_s,_s[-1]+.22]; _q=np.vstack([_u,_u[-1:]]); _q[-1,0]=1.12
_sd=np.linspace(0,_s[-1],1200); _ed=np.stack([PC(_s,_q[:,k])(_sd) for k in range(7)],1)
_ed=np.stack([_gs(_ed[:,k],.0085/(_sd[1]-_sd[0]),k in(1,2,3)) for k in range(7)],1); _ed[0,1]=0; _ed[0,2:5]=-.004
Stot=_s[-1]; _ld=np.linspace(1.12,1.42,600); _le=np.stack([_ld]+[nd.gaussian_filter1d(PC(_l[::-1,0],_l[::-1,k])(np.clip(_ld,1.12,1.42)),16,mode='nearest') for k in range(1,6)],1)
def Ev(s): s=np.clip(s,0,Stot); return [np.interp(s,_sd,_ed[:,k]) for k in range(7)]
def sY(y): return np.interp(-np.asarray(y,float),-_ed[:,0],_sd)
def Ys(s): return np.interp(s,_sd,_ed[:,0])
def out(p,o):
    c=np.stack([0*p[...,1],np.minimum(p[...,1],1.40),0*p[...,1]-.005],-1); v=p-c; return p+v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)*np.asarray(o)[...,None]
def envU(az,s,o=0.):
    """共通の外形。az: 0=正面, +がキャラの左。s: 頭頂からの長さ(m)"""
    y,a,f,b,zc,p1,p2=Ev(s); a=np.maximum(a,1e-6); sn,c=np.sin(az),np.cos(az); fr=c>=0; pp=np.where(fr,p1,p2); d=np.maximum(np.where(fr,f-zc,zc-b),1e-6)
    r=((np.abs(sn)/a)**pp+(np.abs(c)/d)**pp)**(-1/pp); x=r*sn; P=np.stack([x,y+0*r-.0016*np.exp(-(x/.009)**2)*ss(.075,.02,s),zc+r*c],-1)
    return P if np.ndim(o)==0 and o==0 else out(P,np.broadcast_to(o,r.shape))
def env(az,s,o=0.):
    """上は共通の外形、眉より下は後ろ髪の形(耳を見せるため前がすぼむ)。形の値を混ぜる"""
    az,s=np.broadcast_arrays(np.asarray(az,float),np.asarray(s,float)); y=Ys(s); k=ss(1.424,1.366,y); P=envU(az,s)
    if np.any(k>0):
        _,a0,f0,b0,z0,p0,q0=Ev(s); a,f,b,zc,p=[np.interp(y,_ld,_le[:,i])*k+v*(1-k) for i,v in zip(range(1,6),(a0,f0,b0,z0,p0))]; a=np.maximum(a,1e-6); sn,c=np.sin(az),np.cos(az); fr=c>=0; q=2.0+.16*ss(1.34,1.26,y)-.16*np.exp(-((y-1.355)/.032)**2); pp=np.where(fr,p,q*k+q0*(1-k)); d=np.maximum(np.where(fr,f-zc,zc-b),1e-6); e=.10*ss(0,.30,c)*k; as_=np.sqrt(sn**2+e**2)-e*np.exp(-np.abs(sn)/.35); ec=.30*k
        r=((np.maximum(as_,0)/a)**pp+(np.maximum(np.sqrt(c**2+ec**2)-ec*np.exp(-np.abs(c)/.45),0)/d)**pp)**(-1/pp); P=np.where((k>0)[...,None],np.stack([r*sn,y+0*r,zc+r*c],-1),P)
    return P if np.ndim(o)==0 and o==0 else out(P,np.broadcast_to(o,az.shape))
# ---- 束の境の線(横から見た高さ->z)。L2: 前髪と横髪, L3: 横髪と後ろ髪 ----
L2z=[(151.4,3.6),(150.6,5.4),(150,6.0),(149.2,6.3),(148.3,6.0),(147,5.45),(146,5.0),(145,4.6),(144,4.3),(143,4.05),(142,3.9),(141,3.8),(140,3.75),(134,3.7)]
L3z=[(151.4,2.5),(150.6,2.8),(150,2.8),(149.4,2.55),(148.4,1.9),(147,1.1),(146,.65),(145,.15),(144,-.08),(143,-.27),(142,-.4),(140,-.52),(134,-.62)]
L3zL=[(151.4,2.9),(150.6,3.4),(150,3.55),(149.4,3.5),(148.4,3.3),(147,3.1),(146,3.0),(145,2.95),(144,2.9),(143,2.85),(142,2.75),(134,1.7)]   # キャラの左側(斜め前の絵に合わせる)
def _azl(T):
    y=np.linspace(1.34,1.514,240); f=tb(T); r=[]
    for v in y: q=envU(np.linspace(0,np.pi,721),np.full(721,sY(v)))[:,2]; r.append(np.interp(-float(f(v)),-q,np.linspace(0,np.pi,721)))
    r=nd.gaussian_filter1d(np.array(r),5,mode='nearest'); return lambda s:np.interp(Ys(s),y,r)

aL2,aL3=_azl(L2z),(lambda r:lambda s,sd=-1:r(s)+0*np.asarray(sd))(_azl(L3z)); SC=float(sY(1.5125))   # SC: 頭頂の丸いふた(後ろの部品)の縁
_AZ=np.linspace(0,np.pi,361); _SS=np.linspace(0,Stot,500); _G=env(_AZ[None].repeat(500,0),_SS[:,None].repeat(361,1))
def _row(s): i=np.clip(s/Stot*499,0,498.999); j=int(i); return _G[j]*(1-(i-j))+_G[j+1]*(i-j)
def az_x(x,y,front=True):
    q=_row(sY(y)); i=int(np.argmax(q[:,0])); sg=np.sign(x) or 1; return sg*(np.interp(abs(x),q[:i+1,0],_AZ[:i+1]) if front else np.interp(-abs(x),-q[i:,0],_AZ[i:]))
def az_z(z,y): q=_row(sY(y))[:,2]; return np.interp(-z,-q,_AZ)
def seg(a,b,P): d=b-a; t=np.clip(((P[:,None]-a[None])*d[None]).sum(2)/np.maximum((d**2).sum(1),1e-14)[None],0,1); return np.linalg.norm(P[:,None]-(a[None]+d[None]*t[...,None]),axis=2).min(1)
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
_wa=np.linspace(-17.6,17.6,3521)
# ---- 房つきの格子 ----
class Loft:
    """pos(a,b)->3D。上: 左右の縁 aL(b),aR(b) の間の格子。下: 房ごとに縁2本が毛先の1点に集まる。
    V: 谷の点[(a,b)]*(K+1)  lobes: [(左の縁, 右の縁)] (a,b)の点列。谷から毛先へ"""
    def __init__(s,name,pos,btop,aL,aR,V,lobes,nc,nu,nl,th,wf,olf,mid=0.,ub=None,seam=None,lens=0.,rimw=.35,flow=None,yy=None,edge=.006,two=False,keep=(9.,0.),fade=None,itop=lambda D:9.,paths={},unit=None,warp=None,under=((),())):
        rs0=lambda P,n:(lambda c:np.stack([np.interp(np.linspace(0,1,n+1),(lambda d:np.r_[0,np.cumsum(d)]/d.sum())(np.linalg.norm(np.diff(c*[unit or 1.,1.],axis=0),axis=1)),c[:,i]) for i in(0,1)],1))(spl(np.asarray(P,float)*[unit or 1.,1.],160)/[unit or 1.,1.]); s.name,s.pos0=name,pos; V=np.asarray(V,float); K=len(lobes); C=sum(nc); st=np.r_[0,np.cumsum(nc)]
        VL=np.concatenate([(rs0(paths[k],nc[k]) if k in paths else V[k]+(V[k+1]-V[k])*np.linspace(0,1,nc[k]+1)[:,None])[(0 if k==0 else 1):] for k in range(K)]); VA=VL[:,0] if warp is None else np.array([np.interp(v,warp(_wa,np.full(len(_wa),t)),_wa) for v,t in VL]); w=(VA-aL(VL[:,1]))/(aR(VL[:,1])-aL(VL[:,1])); w[0],w[-1]=0,1
        ub=np.linspace(0,1,nu+1) if ub is None else ub; D=[];ix={}; lob=[]; cur=[-1]; RG_={}
        def add(a,b): D.append((a,b)); lob.append(cur[0]); return len(D)-1
        for r in range(nu+1):
            b=btop+(VL[:,1]-btop)*ub[r]; ww=w if flow is None else flow(w,b); a=aL(b)*(1-ww)+aR(b)*ww; a=a if warp is None else warp(a,b)
            for c in range(C+1): ix[r,c]=add(a[c],b[c])
        tp_=[]; T=[]; QL=[]; q=lambda i,j,k,l:(QL.append((len(T),i,j,k,l)),T.extend([(i,j,k),(i,k,l)]))
        for r in range(nu):
            for c in range(C): q(ix[r,c],ix[r+1,c],ix[r+1,c+1],ix[r,c+1])
        rs=lambda P,n:(lambda c:(lambda L:np.stack([np.interp(np.linspace(0,1,n+1),L,c[:,i]) for i in(0,1)],1))((lambda d:np.r_[0,np.cumsum(d)]/d.sum())(np.linalg.norm(np.diff(c*[s.asp,1.],axis=0),axis=1))))(spl(np.asarray(P,float)*[s.asp,1.],160)/[s.asp,1.])
        g0=pos(np.array([mid,mid+1e-3]),np.full(2,V[:,1].mean())); s.asp=np.linalg.norm(g0[1]-g0[0])/1e-3
        for k,(l,r_) in enumerate(lobes):
            if l is None: continue
            cur[0]=k; n=nl[k]; L,R=rs(l,n),rs(r_,n); L[0],R[0]=V[k],V[k+1]; tip=(L[-1]+R[-1])/2; row=[ix[nu,c] for c in range(st[k],st[k+1]+1)]; m=nc[k]; el,er=[],[]
            for j in range(1,n):
                u=np.linspace(0,1,m+1)[:,None]; p=L[j]*(1-u)+R[j]*u; new=[add(*x) for x in p]
                for c in range(m): q(row[c],new[c],new[c+1],row[c+1])
                row=new; el.append(new[0]); er.append(new[-1])
            RG_[k]=(len(T),el,er)
            t=add(*tip); tp_.append(t); T.extend([(row[c],t,row[c+1]) for c in range(m)]); RG_[k]+=(t,)
        s.D=D=np.array(D); T=np.array(T); s.un=un=np.isin(lob,under[0]); s.tu=np.isin(lob,under[1]); f=pos_=lambda D:pos(D[:,0],D[:,1])
        if len(under[0]): f=lambda D:(lambda q:q+np.where(s.un,LKUP(q[:,0]*100,q[:,1]*100),np.where(s.tu,TFUP(q[:,0]*100,q[:,1]*100),0))[:,None]*[0,0,.01])(pos_(D))
        P=f(D); g=np.arange(0,2*nu*C,2); i,j,k,l=T[g,0],T[g,1],T[g,2],T[g+1,2]; h=lambda a,b:np.linalg.norm((P[a]+P[b])/2-[0,1.40,-.005],axis=1); m=(h(j,l)>h(i,k)+1e-5)&(P[i,1]>1.42); T[g[m]]=np.stack([i,j,l],1)[m]; T[g[m]+1]=np.stack([j,k,l],1)[m]   # 上の方は外へふくらむ対角線を選ぶ
        if name=='sheet':      # 細長くつぶれた四角は、面の向きがそろう方の対角線を選ぶ
            g,i,j,k,l=np.array(QL).T; e_=np.array([3e-2,0]); u_=np.array([0,1e-3]); Dc=np.stack([D[:,0],np.clip(D[:,1],btop+1e-3,D[:,1].max()-1e-3)],1); N0=nz(np.cross(f(Dc+e_)-f(Dc-e_),f(Dc+u_)-f(Dc-u_))); nq=nz(N0[i]+N0[j]+N0[k]+N0[l])
            def ql(a,b,c):
                u,v=P[b]-P[a],P[c]-P[a]; x=np.cross(u,v); ar=np.linalg.norm(x,axis=1); return (x*nq).sum(1)/(ar+1e-12),3.4641*.5*ar/((u**2).sum(1)+(v**2).sum(1)+((v-u)**2).sum(1)+1e-12)*2
            sg=np.sign(np.median(ql(i,j,k)[0])); sc=lambda A,B:np.minimum(np.minimum(A[0]*sg,B[0]*sg),.85)+.25*np.minimum(A[1],B[1])
            A=sc(ql(i,j,k),ql(i,k,l)); B=sc(ql(i,j,l),ql(j,k,l)); isA=(T[g]==np.stack([i,j,k],1)).all(1); lo_=P[i,1]<1.40; m=np.where(isA,(B>A+.02),(A>B+.02))&(lo_|(np.where(isA,A,B)<.7))
            print('対角線の入れかえ',m.sum(),'残り',(np.maximum(A,B)<.5).sum()); toA=m&~isA; toB=m&isA; T[g[toA]]=np.stack([i,j,k],1)[toA]; T[g[toA]+1]=np.stack([i,k,l],1)[toA]; T[g[toB]]=np.stack([i,j,l],1)[toB]; T[g[toB]+1]=np.stack([j,k,l],1)[toB]
        if len(under[0]):      # 頬の毛の下へもぐる横髪は、片側の谷がずっと高いので、格子でなく点をちらして三角形を作り直す
            from scipy.spatial import Delaunay; c2_=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
            D=[tuple(v) for v in D]; lob=list(lob); drop=np.zeros(len(T),bool); add_=[]; ts=set(map(tuple,np.sort(T,1))); r0=nu-20
            for k in under[0]:
                _,el,er,t=RG_[k]; c0,c1=st[k],st[k+1]; bd=[ix[r,c0] for r in range(r0,nu+1)]+el+[t]+er[::-1]+[ix[r,c1] for r in range(nu,r0-1,-1)]+[ix[r0,c] for c in range(c1-1,c0,-1)]; pg=np.array([D[i] for i in bd])*[1,100]
                ins=set(bd)|{ix[r,c] for r in range(r0,nu+1) for c in range(c0,c1+1)}|{i for i,l_ in enumerate(lob) if l_==k}; own=np.isin(T,list(ins)).all(1); drop|=own
                x_,y_=np.meshgrid(np.arange(pg[:,0].min(),pg[:,0].max(),.62),np.arange(pg[:,1].min(),pg[:,1].max(),.8)); x_=x_+.31*(np.arange(len(x_))%2)[:,None]; c=np.stack([x_.ravel(),y_.ravel()],1); C_=(pg*1000).astype(np.float32).reshape(-1,1,2); dd=np.array([cv2.pointPolygonTest(C_,(float(u*1000),float(v*1000)),True) for u,v in c])/1000; c=c[dd>.27]
                rs=lambda q:(lambda L:np.stack([np.interp(np.linspace(0,L[-1],max(int(L[-1]/.55),6)),L,q[:,j]) for j in(0,1)],1))(np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]); rl_=[rs(np.array([D[i] for i in e+[t]])*[1,100]) for e in(el,er)]; dp_=lambda q:np.array([cv2.pointPolygonTest(C_,(float(u*1000),float(v*1000)),True) for u,v in q])/1000
                md=(rl_[0]+rl_[1][cKDTree(rl_[1]).query(rl_[0])[1]])/2; hw=np.linalg.norm(rl_[0]-rl_[1][cKDTree(rl_[1]).query(rl_[0])[1]],axis=1); cand=[md[(hw<.75)&(hw>.05)]]      # 細い所は真ん中の線、広い所は縁から一定の内側に点を並べる(縁がでこぼこしない)
                for q in rl_: t_=np.gradient(q,axis=0); n_=np.stack([-t_[:,1],t_[:,0]],1); n_/=np.linalg.norm(n_,axis=1)[:,None]+1e-9; k_=np.array([q+n_*.33,q-n_*.33]); w_=dp_(k_.reshape(-1,2)).reshape(2,-1); b_=np.where(w_[0]>w_[1],0,1); q_=k_[b_,np.arange(len(q))]; cand.append(q_[w_.max(0)>.27])
                acc=[]; [acc.append(v) for q in cand for v in q if (cv2.pointPolygonTest(C_,(float(v[0]*1000),float(v[1]*1000)),True)>15) and (not acc or np.linalg.norm(np.array(acc)-v,axis=1).min()>.24)]; acc=np.array(acc).reshape(-1,2); c=np.vstack([acc,c[cKDTree(acc).query(c)[0]>.5]]) if len(acc) else c
                n0=len(D); D+=[(u,v/100) for u,v in c]; lob+=[k]*len(c); ids=np.r_[bd,np.arange(n0,len(D))]; q_=np.array([D[i] for i in ids])*[1,100]; tr=Delaunay(q_).simplices; ce=q_[tr].mean(1); tr=tr[[cv2.pointPolygonTest(C_,(float(u*1000),float(v*1000)),False)>0 for u,v in ce]]; ar_=np.abs(c2_(q_[tr[:,1]]-q_[tr[:,0]],q_[tr[:,2]]-q_[tr[:,0]])); tr=tr[ar_>1e-5]
                e_=set(); [e_.add(frozenset((a,b))) for t_ in tr for a,b in((t_[0],t_[1]),(t_[1],t_[2]),(t_[2],t_[0]))]; m=len(bd); print('作り直した房',k,'三角形',own.sum(),'->',len(tr),'欠けた縁',sum(frozenset((i,(i+1)%m)) not in e_ for i in range(m)))
                rl=np.zeros(len(ids),bool); rl[nu-r0:nu-r0+len(el)+len(er)+3]=1; ff=rl[tr].all(1)      # 三点とも縁の三角形は表と裏がぴったり重なってちらつくので、真ん中に点を足して分ける
                if ff.any():
                    cc=q_[tr[ff]].mean(1); n1=len(D); D+=[(u,v/100) for u,v in cc]; lob+=[k]*len(cc); w0=len(ids); ids=np.r_[ids,np.arange(n1,len(D))]; q_=np.vstack([q_,cc]); w=w0+np.arange(len(cc)); a_,b_,c_=tr[ff].T; tr=np.vstack([tr[~ff],np.stack([a_,b_,w],1),np.stack([b_,c_,w],1),np.stack([c_,a_,w],1)]); print('縁だけの三角形',len(cc))
                o_=c2_(q_[tr[:,1]]-q_[tr[:,0]],q_[tr[:,2]]-q_[tr[:,0]])<0; tr[o_]=tr[o_][:,::-1]; add_.append(ids[tr])
            Dn=np.array(D); g_=lambda t:np.sign(np.median(c2_((Dn[t[:,1]]-Dn[t[:,0]])*[1,100],(Dn[t[:,2]]-Dn[t[:,0]])*[1,100]))); T0=T[~drop]; n_=np.concatenate(add_); n_=n_ if g_(T0)==g_(n_) else n_[:,::-1]; T=np.concatenate([T0,n_]); us,iv=np.unique(T,return_inverse=True); T=iv.reshape(-1,3); mp=np.full(len(D),-1); mp[us]=np.arange(len(us)); tp_=[int(mp[i]) for i in tp_]; s.D=D=Dn[us]; lob=np.array(lob)[us]; s.un=un=np.isin(lob,under[0]); s.tu=np.isin(lob,under[1]); P=f(D)
        # テクスチャの並べ方: 横=幅の実寸, 縦=長さの実寸
        yy=np.linspace(D[:,1].min(),D[:,1].max(),500) if yy is None else yy; lo,hi=D[:,0].min(),D[:,0].max(); ps=np.linspace(lo,hi,81); G=pos(ps[None].repeat(len(yy),0),yy[:,None].repeat(81,1)); W=np.linalg.norm(np.diff(G,axis=1),axis=2).sum(1)/(hi-lo); m=G[:,int(np.argmin(np.abs(ps-mid)))]; ar=np.r_[0,np.cumsum(np.linalg.norm(np.diff(m,axis=0),axis=1))]; W=np.maximum(np.interp(np.arange(len(yy)),np.arange(len(yy)),nd.gaussian_filter1d(nd.median_filter(W,9),6,mode='nearest')),1e-4)
        if unit: W=0*W+unit
        s.yy=yy; s.g=lambda y:np.interp(y,yy,W); s.ar=lambda y:np.interp(y,yy,ar); s.iar=lambda a:np.interp(a,ar,yy); s.mid=mid
        s.q=lambda P:np.stack([(P[:,0]-mid)*s.g(P[:,1]),s.ar(P[:,1])],1); s.iq=lambda Q:(lambda y:np.stack([Q[:,0]/s.g(y)+mid,y],1))(s.iar(Q[:,1])); s.Q=Q=s.q(D)
        P=f(D); fT=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); T=T[np.linalg.norm(fT,axis=1)>1e-10]
        N=np.zeros_like(P); e=3e-4; dp=np.stack([e/s.g(D[:,1]),0*D[:,0]],1); tu=f(D+dp)-f(D-dp); lb,ub_=yy[0],yy[-1]; Dm,Dp=D.copy(),D.copy(); Dm[:,1]=np.clip(D[:,1]-e*3,lb,ub_); Dp[:,1]=np.clip(D[:,1]+e*3,lb,ub_); tv=f(Dp)-f(Dm); N=nz(np.cross(tu,tv)); c=np.stack([0*P[:,1],np.minimum(P[:,1],1.40),0*P[:,1]-.01],1)
        fT=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); sg=np.sign((fT*(P[T].mean(1)-c[T].mean(1))).sum()); T=T if sg>0 else T[:,::-1]
        fn=vn(P,T,np.unique(np.round(P/2e-5).astype(np.int64),axis=0,return_inverse=True)[1].ravel()); N=np.where(((N*fn).sum(1)<0)[:,None],-N,N); bad=(N*fn).sum(1)<.8; N[bad]=fn[bad]; bad=np.linalg.norm(N,axis=1)<.5; N[bad]=[0,1,0]
        # 縁
        E=set()
        for t in T:
            for a in range(3): E.add((t[a],t[(a+1)%3]))
        rimE=[(i,j) for i,j in E if (j,i) not in E]
        if seam is not None: rimE=[(i,j) for i,j in rimE if not(seam(D[i]) and seam(D[j]))]
        s.rimE=rimE; R=np.zeros_like(P)
        for i,j in rimE: v=nz(np.cross(P[j]-P[i],N[i]+N[j])); R[i]+=v; R[j]+=v
        s.rim=np.zeros(len(P),bool); s.rim[list({i for e_ in rimE for i in e_})]=True; ln_=np.linalg.norm(R,axis=1)*(1 if fade is None else fade(P[:,1])); R=nz(R)
        s.d=seg(P[[i for i,_ in rimE]],P[[j for _,j in rimE]],P); b=1-(1-np.clip(s.d/edge,0,1))**2; up_=ss(1.434,1.412,P[:,1]); P=P+N*(lens*b*up_)[:,None]
        # 線を絵で描く縁(keepol=0): 輪郭線は前へだけふくらませる。正面では見えず、横や斜めで縁の線になる
        No=N.copy(); No[s.rim]=nz(N[s.rim]*rimw+R[s.rim]*np.clip(ln_[s.rim],0,1)[:,None]); No[tp_]=nz(N[tp_]*.25+R[tp_]); No=nz(np.stack([No[:,0],np.where((No[:,1]<0)&(P[:,1]>1.33),No[:,1]*(1-.9*ss(1.33,1.36,P[:,1])),No[:,1]),No[:,2]],1)); No=No if name!='sheet' else (lambda k:nz(No*k+nz(np.stack([N[:,0]*.12,N[:,1]*.05,np.maximum(N[:,2],.35)],1))*(1-k)))(np.maximum(keepol(D),un*ss(1.324,1.330,P[:,1]))[:,None]); No=No if name!='tuft' else np.stack([No[:,0],No[:,1],No[:,2]*(1-.85*ss(1.434,1.444,P[:,1]))],1); No=No if name!='wisp' else nz(np.stack([No[:,0],No[:,1]*.5,No[:,2]*.15],1)); s.Nr=No; s.T,s.Po,s.No,s.R=T,P,N,R; t_=(th(D) if callable(th) else th)*up_+.0004; s.Pi=P-N*(t_*np.clip(s.d/edge,0,1)**.6)[:,None]; s.wf,s.olf=wf,olf; s.two=two; s.flip(); s.keep=keep; s.itop=itop; s.box=np.r_[Q.min(0),Q.max(0)]; vq=s.q(V[1:-1]) if K>1 else np.zeros((0,2)); s.vq=vq; o0=olf; s.olf=lambda D:(lambda P_:1-.95*ss(.009,.004,np.abs(P_[:,0]))*ss(.018,.026,P_[:,2])*ss(1.47,1.49,P_[:,1]))(pos(D[:,0],D[:,1]))*o0(D)*(1-(.8 if name=='sheet' else .92)*np.exp(-(((s.q(D)[:,None]-vq[None])**2).sum(2)/(.0022 if name=='sheet' else .0028)**2)).max(1) if len(vq) else 1)
def _flip(s):
    """広げた面の上で裏返った細い三角形(となりの三角形に隠れている)を取り除く"""
    if s.name in('sheet','shell'):
        P=s.Po; T=s.T; fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); c=P[T].mean(1); m=(c[:,1]>1.485)&((fn*(c-[0,1.40,-.005])).sum(1)<0); s.T=T=np.where(m[:,None],T[:,::-1],T); print('頭頂で裏返っていた三角形',m.sum())
    if s.name!='sheet': return
    q=s.Q[s.T]; u=q[:,1]-q[:,0]; v=q[:,2]-q[:,0]; g=u[:,0]*v[:,1]-u[:,1]*v[:,0]; m_=g*np.sign(np.median(g))>-1e-12; print('裏返りで消した三角形',(~m_).sum(),np.round(s.Po[s.T[~m_]].mean(1)[:12]*100,1).tolist()); s.T=s.T[m_]
Loft.flip=_flip
def meshP(s,x,y,f,l,w,r0=0):
    """テクスチャの画素 -> 三角形の上の本当の位置。曲面の式ではなく面そのものの位置で描くと、線や影が揺れない"""
    u=(s.Q-s.box[:2])*f+4-.5-np.array([0,r0]); M=np.full((l,w,3),np.nan)
    for t in s.T:
        a,b,c=u[t]; x0,y0=np.floor(np.minimum(np.minimum(a,b),c)-.6).astype(int); x1,y1=np.ceil(np.maximum(np.maximum(a,b),c)+.6).astype(int); x0,y0=max(x0,0),max(y0,0); x1,y1=min(x1,w-1),min(y1,l-1); d=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(d)<1e-9 or x1<x0 or y1<y0: continue
        gy,gx=np.mgrid[y0:y1+1,x0:x1+1]; v=((gx-a[0])*(c[1]-a[1])-(gy-a[1])*(c[0]-a[0]))/d; r=((b[0]-a[0])*(gy-a[1])-(b[1]-a[1])*(gx-a[0]))/d; k=(v>-.02)&(r>-.02)&(v+r<1.02)
        if k.any(): p=s.Po[t]; M[gy[k],gx[k]]=p[0]+(p[1]-p[0])*v[k][:,None]+(p[2]-p[0])*r[k][:,None]
    bad=np.isnan(M[...,0]); dd,ix=nd.distance_transform_edt(bad,return_indices=True); N_=M[ix[0],ix[1]]; return np.where((dd<8)[...,None],N_,np.nan).reshape(-1,3)
SHD=np.array([.765,.762,.806]); LN=hx('#2b2b38'); BASE=np.array([.9676,.9676,.964]); INN=np.array([.772,.768,.812])
LIN={}
def assemble(sheets,size,paint):
    # 24周目: 頬の毛の下にもぐる横髪は、広げた面の上で頬の毛と重なるので、別の場所に描く(重なりの線が二重にならない)
    bx=[s.box for s in sheets]; SUB=[]
    for i,s in enumerate(sheets):
        if s.name=='sheet' and s.un.any():
            m=s.un[s.T].any(1)
            for sd in(-1,1):
                k=m&(np.sign(s.D[s.T][:,:,0].mean(1))==sd); c=__import__('copy').copy(s); c.T=s.T[k]; v=np.unique(c.T); q=s.Q[v]; c.box=(q[:,0].min(),q[:,1].min(),q[:,0].max(),q[:,1].max()); c.lk=True; c.vs=v; c.km=k; c.__dict__.pop('_rq',None); SUB.append((i,c)); bx.append(c.box)
    o_=sorted(range(len(bx)),key=lambda i:-(bx[i][3]-bx[i][1]))
    for f in np.geomspace(size*9,size*.8,120):
        x=y=6;h=0;pl={};ok=True
        for i in o_:
            b=bx[i]; w,l=int((b[2]-b[0])*f)+9,int((b[3]-b[1])*f)+9
            if x+w+4>size: x=6; y+=h+5; h=0
            if x+w+4>size or y+l+30>size: ok=False; break
            pl[i]=(x,y,w,l); x+=w+5; h=max(h,l)
        if ok: break
    assert ok; C=np.ones((size,size,3)); C[:]=BASE; K=np.ones((size,size)); AL_=np.ones((size,size)); rng=[]; O=np.ones((size,size)); H_=np.zeros((size,size)); L=[[] for _ in range(5)];o=0; C[-26:,:]=INN; H_[-34:]=1; _g=np.clip((np.arange(size)-20)/(size-40),0,1); O[-26:]=np.clip((_g-.25)/.75,0,1); C[-26:]=mix(np.tile(INN,(26,size,1)),np.tile(LN,(26,size,1)),np.tile(ss(.075,.055,_g),(26,1)))
    for i,s in enumerate(sheets):
        x,y,w,l=pl[i]; b=s.box; U=((s.Q-b[:2])*f+[x+4,y+4])/size; lo,hi=s.D[:,0].min(),s.D[:,0].max()
        sb=[(len(sheets)+j,c) for j,(i__,c) in enumerate(SUB) if i__==i]; Ta=s.T
        if sb: s.T=s.T[~np.any([c.km for _,c in sb],0)]
        H_[y:y+l,x:x+w]=float(s.name=='tuft'); bh=l if l*w<4e6 else (400 if hasattr(s,"cut") else 800); pd=int(3.2*f/100)      # 大きな面は、横の帯に分けて描く(記憶の量を抑える)。帯の外を 3.2cm 重ねて、ぼかしの差を出さない
        for r0 in range(0,l,bh):
            r1=min(r0+bh,l); p0,p1=max(r0-pd,0),min(r1+pd,l); lb_=p1-p0; gy,gx=np.mgrid[p0:p1,0:w]; q=np.stack([(gx.ravel()+.5-4)/f+b[0],(gy.ravel()+.5-4)/f+b[1]],1); del gx,gy; D=s.iq(q); D[:,1]=np.clip(D[:,1],s.yy[0],s.yy[-1]); D[:,0]=np.clip(D[:,0],lo-.05*(hi-lo),hi+.05*(hi-lo))
            s.PM=meshP(s,x,y,f,lb_,w,p0); c_,h_=paint(s,D,lb_,w); k0,k1=r0-p0,r1-p0; C[y+r0:y+r1,x:x+w]=c_.reshape(lb_,w,3)[k0:k1]
            if hasattr(s,'cut'): AL_[y+r0:y+r1,x:x+w]=s.AA.reshape(lb_,w)[k0:k1]
            if 1: K[y+r0:y+r1,x:x+w]=1-.65*h_.reshape(lb_,w)[k0:k1]; O[y+r0:y+r1,x:x+w]=s.olf(D).reshape(lb_,w)[k0:k1]
        s.T=Ta
        W=[s.wf(p) for p in s.Po] if s.name!='sheet' else [s.wf(p,d) for p,d in zip(s.Po,s.D)]; n=len(s.Po); Ni=-s.No.copy(); Ni[s.rim]=getattr(s,'Nr0',s.Nr)[s.rim]; ou=s.olf(s.D); oi=np.where(s.rim&(Ys(s.D[:,1])>1.262)&((keepol(s.D) if s.name=='sheet' else ou)<.25),0,np.maximum(ou*np.maximum(ss(13.6,14.4,np.abs(s.D[:,0])),s.obk),.25)) if s.name=='sheet' else ou if s.name=='tuft' else ou*.75+.25; px_=(U*size).astype(int)
        for i_ in np.nonzero(ou<.05)[0]: X_,Y_=px_[i_]; O[max(Y_-3,0):Y_+4,max(X_-3,0):X_+4]=ou[i_]
        for a,v in zip(L,([s.Po,s.Pi],[s.Nr,Ni],[U,U if s.two else np.stack([(20+(size-40)*oi)/size,np.full(n,(size-13)/size)],1)],[s.T+o,s.T[(s.Po[s.T][:,:,1].min(1)>getattr(s,'iny',-9))&(s.Po[s.T][:,:,1].max(1)<s.itop(s.D[s.T].mean(1)))&((s.d[s.T].min(1)<s.keep[1])|(s.Po[s.T][:,:,1].min(1)<(s.keep[0](s.D[s.T].mean(1)) if callable(s.keep[0]) else s.keep[0])))][:,::-1]+o+n],W+W)): a+=v
        rng.append((s.name,o,o+2*n)); o+=2*n
        for j,c in sb:
            x,y,w,l=pl[j]; b=c.box; gy,gx=np.mgrid[0:l,0:w]; q=np.stack([(gx.ravel()+.5-4)/f+b[0],(gy.ravel()+.5-4)/f+b[1]],1); D=s.iq(q); D[:,1]=np.clip(D[:,1],s.yy[0],s.yy[-1]); c.PM=meshP(c,x,y,f,l,w); c_,h_=paint(c,D,l,w); C[y:y+l,x:x+w]=c_.reshape(l,w,3); K[y:y+l,x:x+w]=1-.65*h_.reshape(l,w); O[y:y+l,x:x+w]=s.olf(D).reshape(l,w)
            mp=np.full(n,-1); mp[c.vs]=np.arange(len(c.vs)); t_=L[3][-2]; t_[c.km]=mp[s.T[c.km]]+o; L[3][-2]=t_
            for a,v in zip(L,([s.Po[c.vs]],[s.Nr[c.vs]],[((s.Q[c.vs]-b[:2])*f+[x+4,y+4])/size],[],[W[i_] for i_ in c.vs])): a+=v
            o+=len(c.vs)
        if s.name in LIN:      # 頭の上の裏側の粗い内張り(前だけ・後ろだけで使ったとき、上から裏が黒く見えないように)
            nu_,nv_,b0,b1,mg=LIN[s.name]; b0=max(b0,s.D[:,1].min()); b1=b1 if b1<9 else LB(b1/1000) ; ga,gb=np.meshgrid(np.linspace(lo+mg,hi-mg,nu_+1),np.linspace(b0,b1,nv_+1)); ga,gb=ga.ravel(),gb.ravel(); e_=1e-3; G=s.pos0(ga,gb); n_=np.cross(s.pos0(ga+e_,gb)-s.pos0(ga-e_,gb),s.pos0(ga,np.minimum(gb+e_,s.yy[-1]))-s.pos0(ga,np.maximum(gb-e_,s.yy[0]))); r_=nz(G-[0,1.40,-.005]); bd_=np.linalg.norm(n_,axis=1)<1e-12; n_=nz(np.where(bd_[:,None],r_,n_)); n_=np.where(((n_*r_).sum(1)<0)[:,None],-n_,n_); G=G-n_*(.0014+.0045*ss(1.480,1.495,G[:,1]))[:,None]; t_=[]
            for r in range(nv_):
                for c in range(nu_): k_=r*(nu_+1)+c; t_+=[(k_,k_+1,k_+nu_+2),(k_,k_+nu_+2,k_+nu_+1)]
            t_=np.array(t_); fn_=np.cross(G[t_[:,1]]-G[t_[:,0]],G[t_[:,2]]-G[t_[:,0]]); ok_=np.linalg.norm(fn_,axis=1)>1e-9; fl=(fn_*n_[t_[:,0]]).sum(1)>0; t_[fl]=t_[fl][:,::-1]; t_=t_[ok_]; m_=len(G)
            for a,v in zip(L,([G],[-n_],[np.stack([np.full(m_,(20+(size-40)*.25)/size),np.full(m_,(size-13)/size)],1)],[t_+o],[s.wf(p) for p in G] if s.name!='sheet' else [s.wf(p,(u_,0)) for p,u_ in zip(G,ga)])): a+=v
            o+=m_
    P,N,U,T=[np.concatenate(a) for a in L[:4]]; print('px/cm',round(f/100,1),'三角形',len(T)); m__=M(P,N,U,T,L[4]); m__.shT=(to(np.repeat(H_[...,None],3,2)).resize((size//4,size//4)),.55) if H_.any() else None; m__.rng=rng; return m__,to(np.dstack([C,AL_])) if (AL_<1).any() else to(C),to(np.repeat(O[...,None],3,2)).resize((size//2,size//2)),to(np.stack([K,0*O,0*O],2))
# ---- 重み ----
def wblend(p,sets):
    o={}
    for w,b,ys in sets:
        if w<.004: continue
        if p[1]>=ys[0]: o['head']=o.get('head',0)+w; continue
        i=int(np.searchsorted(-np.array(ys),-p[1]))-1; nx=ys[i+1] if i+1<len(ys) else ys[i]-.05; f=float(np.clip((ys[i]-p[1])/(ys[i]-nx),0,1)); f=f*f*(3-2*f); a='head' if i==0 else f'{b}_{i-1}'; o[a]=o.get(a,0)+w*(1-f); o[f'{b}_{i}']=o.get(f'{b}_{i}',0)+w*f
    t=sum(o.values()); return {k:v/t for k,v in sorted(o.items(),key=lambda q:-q[1])[:4]}
def part_u(v,c):
    c=np.asarray(c,float); w=np.zeros(len(c)); i=int(np.clip(np.searchsorted(c,v)-1,0,len(c)-2)); t=float(np.clip((v-c[i])/(c[i+1]-c[i]),0,1)); t=t*t*(3-2*t); w[i]=1-t; w[i+1]=t; return w
# ---- 前(1枚の面)。案内の曲線15本(中央, 前髪2本, A=前髪と横髪の境, M, B=横髪の外の線, Q, R=後ろの縁)を高さごとに置き、横は曲線でつなぐ ----
def cut(L):
    """角(第3要素)で区切った折れ線 -> 区間のリスト"""
    r=[];c=[L[0][:2]]
    for p in L[1:]:
        c.append(p[:2])
        if len(p)>2: r.append(c); c=[p[:2]]
    return r
def under(m): return -.0003*ss(-.005,-.0005,m)-.0006*ss(.0,.009,m)   # ほかの部品の下へ入る量(m: 境から中への長さ)
LIM=tb([(150,20),(144,13),(142,11.2),(140.5,10.6),(139.3,9.8),(138.3,8.5),(137.4,6.9),(136.6,5.8),(135,5.1),(133,5.1),(131,5.5),(129,6.7),(127,8.5),(124,11.5),(112,20)])   # 斜め後ろから見た後ろ髪の前の端
LIML=tb([(150,20),(144,14),(141,12.6),(138,12.1),(135,12.1),(133,12.3),(131,12.7),(129,13.4),(127,14.7),(125,15.6),(122,18),(112,20)])
YT=[144,142,140,138.3,136.8,135,132.5,130,127.3,125,123,121,118.5,116.5]
# x, z(キャラの右), z(左)。None は外形の上
# 案内の線(左右とも同じ形)。i: 1,2=前髪, 3=前髪と横髪の境(AL), 4, 5=横髪の外の線(OL), 6, 7=横髪の後ろの縁。点は少なく、間はなめらかな曲線
_GX={1:[2.6]*8+[2.5,2.3,2.0,1.6,1.2,.9],2:[4.85,5.0,5.1,5.15,5.15,5.15,5.1,5.0,4.8,4.5,4.0,3.3,2.5,1.9],3:[6.95,7.33,7.42,7.5,7.55,7.5,7.4,7.35,7.1,6.75,6.35,5.5,4.6,3.9],4:[8.3,8.75,8.85,8.95,9.0,9.0,8.9,8.8,8.6,8.3,7.85,7.1,6.0,5.1],5:[9.6,10.05,10.05,9.98,9.93,9.92,9.9,9.86,9.68,9.45,9.15,8.65,7.3,6.2]}
_zs=lambda L:[float(PC(*(lambda q:(q[:,0],q[:,1]))(np.array(sorted(L),float)))(np.clip(v,min(q[0] for q in L),max(q[0] for q in L)))) for v in YT]
ZL={1:[(144,11.25),(142,11.45),(140,11.05),(138,10.3),(136.5,9.9),(132,9.7),(116.5,9.7)],2:[(144,9.6),(142,9.75),(140,9.4),(138,8.8),(136.5,8.2),(132,7.3),(127,6.9),(121,7.0),(116.5,7.2)],
 3:[(144,7.6),(142,7.4),(140,6.6),(138,5.6),(136.5,4.9),(132,4.3),(127,4.6),(121,6.0),(116.5,7.2)],4:[(144,6.3),(142,6.2),(140,5.7),(138,5.0),(136.5,4.4),(132,3.8),(127,4.1),(121,5.6),(116.5,7.0)],5:[(144,4.8),(142,5.0),(140,4.8),(138,4.2),(136.5,3.8),(132,2.9),(127,3.1),(121,4.5),(116.5,6.4)]}
_RX=[(144,None),(142,11.0),(140,10.62),(138.5,10.38),(137,10.17),(134,9.96),(131,9.75),(127,9.65),(123,9.4),(121,8.7),(118.5,7.4),(116.5,6.6)]; _RX7=[(142,11.0),(140,10.5),(137,9.6),(134,9.05),(131,8.85),(127,8.95),(123,8.95),(121,8.4),(118.5,7.3),(116.5,6.6)]
RZ={6:([(144,2.0),(140,2.2),(136.5,1.6),(132,1.3),(127,1.6),(121,3.3),(116.5,5.2)],[(144,3.6),(142,3.85),(140,3.9),(136.5,3.8),(132,3.5),(127,3.3),(121,4.2),(116.5,5.6)]),7:([(144,-.1),(140,-.3),(136.5,-.6),(132,-.6),(127,.1),(121,2.1),(116.5,4.4)],[(144,2.85),(140,2.9),(136.5,2.75),(132,2.3),(127,2.2),(121,3.4),(116.5,5.0)])}
RB=PC([116.5,127,132,136,139,142,144,146],[0,0,0,.45,.75,.75,.6,.2])      # キャラの右の横髪を、斜め前の絵の外形に少しだけ寄せる量(cm)
LF=PC([116.5,121,124,130,134,138,142,150],[0,.1,.35,.85,.9,.5,.1,0])      # キャラの左の横髪を前へ寄せて、斜め前から耳を見せる量(cm)
LF2=PC([116.5,121,124,127,130.5,150],[.6,.95,.9,.45,0,0])      # キャラの左の横髪の毛先を前へ(横から見て、あごの下に見える)
RS={3:PC([112,130,134,136.5,138,140,142,144,147],[0,0,-.2,-.6,-.9,-1.0,-.8,-.4,0]),4:PC([112,130,136.5,138,140,142,144,147],[0,0,-.3,-.45,-.5,-.4,-.2,0])}      # キャラの右: 横から見た前髪と横髪の境を後ろへ戻す量(cm)
GT={i:(_GX[i],[z+(float(RS[i](v)) if i in RS else 0)+{1:0,2:0,3:0,4:.9,5:1.5}[i]*float(RB(v)) for z,v in zip(_zs(ZL[i]),YT)],[z+float(LF2(v))+{1:0,2:0,3:0,4:.6,5:1.5}[i]*float(LF(v)) for z,v in zip(_zs(ZL[i]),YT)]) for i in range(1,6)}
for i,T_ in((6,_RX[1:]),(7,_RX7)): GT[i]=([None]+_zs(T_)[1:],_zs(RZ[i][0]),_zs(RZ[i][1])); GT[i][1][0]=None; GT[i][2][0]=None
# 22周目: 左の横髪の奥行きを右と同じにする。後ろの縁は耳のすぐ前で頭のほうへ回り込ませる
_X7=[None,10.9,10.0,9.2,8.7,8.45,8.4,8.5,8.75,8.9,8.95,8.4,7.3,6.6]; _k=lambda v:float(ss(127.5,124,v))
for i in range(3,8): GT[i]=(GT[i][0] if i<7 else _X7,GT[i][1],[None if a is None else (a+(b-a)*max({3:.35}.get(i,0),_k(v)*.6)) for a,b,v in zip(GT[i][1],GT[i][2],YT)])
import os as _os; HEM=_os.environ.get('HEM','B'); HB=_os.environ.get('HB','B')=='B'; HB_=HB
if HB:      # 23周目: 横髪を、前へふくらんだ板でなく、頭にそって後ろへ回る帯にする。外の線を後ろへ、後ろの縁を耳の前へ
    _z5=[5.2,5.3,5.1,4.65,4.1,3.5,2.94]; _z4=[6.3,6.1,5.6,5.0,4.45,4.05,3.7]; _d7=lambda v:.5*float(ss(143,140,v)*ss(124,128,v)); _d6=lambda v:.25*float(ss(143,140,v)*ss(124,128,v))
    for i in(4,5,6,7):
        x_,a_,b_=GT[i]; g_=lambda L:[None if z is None else (_z4[k] if i==4 else _z5[k]) if i<6 and k<7 else z+(_d7(v) if i==7 else _d6(v) if i==6 else 0) for k,(z,v) in enumerate(zip(L,YT))]; GT[i]=(x_,g_(a_),g_(b_))
# キャラの右の前髪: 上の丸みから少しずつ頭へ寄せる量(cm)。高さ 150,149,148,147,146,145.2
DZR={1:[0,-.05,-.15,-.3,-.45,-.5],2:[-.05,-.2,-.4,-.7,-.9,-1.0],3:[-.1,-.3,-.6,-.95,-1.2,-1.3],4:[-.05,-.2,-.4,-.7,-.95,-1.1],5:[0,-.1,-.2,-.35,-.5,-.55]}
LKX=.50
AG=np.array([0,2.7,5.5,8.8,10.6,12.5,15.2,17.6])   # 案内の線の横の位置(cm, 広げた長さ)
AP=np.r_[-AG[:0:-1],AG]; aR_=AG[-1]
_CB=CS(AP,np.eye(15),bc_type='natural'); BMAX=float(sY(1.165))
_sh=None
def _dz(i,y): return 0*y if i not in DZR else PC([1.44,1.452,1.46,1.47,1.48,1.49,1.50,1.522,1.60],np.r_[DZR[i][5],DZR[i][::-1],0,0]*.01)(np.clip(y,1.44,1.60))
def _guides():
    """案内の線を細かい高さで作る -> (b の列, 位置[n,15,3], 方位[n,15])"""
    b=np.linspace(0,BMAX,900); y=Ys(b); ya=np.array(YT)/100; azA=np.interp(y,[1.45,1.475,1.50,1.513],[.585,.60,.66,.75]); azB=np.interp(y,[1.45,1.475,1.50,1.513],[.955,.98,1.02,1.08]); P=np.zeros((900,15,3)); Z=np.zeros((900,15))
    for sd in(-1,1):
        r=aL3(b,sd); azB=np.minimum(azB,r*.78); azA=np.minimum(azA,r*.47); az=[0*b,.33*azA,.66*azA,azA,(azA+azB)/2,azB,(azB+r)/2,r]
        for i in range(8):
            j=7+sd*i; Z[:,j]=sd*az[i]; up=envU(sd*az[i],b)
            if i==0: q=envU(0*b,b); lo=np.maximum(y,1.37); e_=lambda v:float(envU(0.,sY(v))[2]); q[:,2]=PC([1.32,1.35,1.36,1.37,1.38,1.39,1.40,1.415,1.43],[.1025,.1050,.1090,.1140,.1185,.1220,.1246,e_(1.415),e_(1.43)])(np.clip(y,1.32,1.43))*(y<1.415)+q[:,2]*(y>=1.415); P[:,j]=q; continue
            gx,zr,zl=GT[i]; gz=zl if sd>0 and zl else zr; X=[];ZZ=[]
            for k,v in enumerate(YT):
                sv=float(sY(v/100)); x=gx[k]; z=gz[k]; x=x+.14*float(ss(142,139,v)*ss(120,124,v)) if (x and sd<0 and i in(5,6)) else x; x=x+.09*float(ss(126.5,123,v)*ss(118.5,120,v)) if (x and i in(5,6)) else x
                if x is None: e=envU(np.interp(sv,b,az[i]),sv) if z is None else envU(np.interp(-z/100,-(q:=_row(sv))[:,2],_AZ),sv); X.append(e[0]); ZZ.append(e[2])
                elif z is None: q=_row(sv); n=int(np.argmax(q[:,0])); X.append(x/100); ZZ.append(np.interp(x/100,q[:n+1,0],q[:n+1,2]))
                else: X.append(x/100); ZZ.append(z/100)
            ye=np.r_[1.50,1.49,1.48,1.47,1.46,1.452]; se=sY(ye); e=envU(np.interp(se,b,az[i]),se); e=e+(np.array(DZR[i])[:,None]*[0,0,.01] if i in DZR else 0); s_=np.r_[se,sY(ya)]; f=PC(s_,np.stack([np.r_[e[:,0],X],np.r_[e[:,2],ZZ]],1)); lw=f(np.clip(b,s_[0],s_[-1]))*[sd,1]; k=ss(1.485,1.465,y); up=up+(_dz(i,y)[:,None]*[0,0,1] if i in DZR else 0); q=np.stack([up[:,0]*(1-k)+lw[:,0]*k,y,up[:,2]*(1-k)+lw[:,1]*k],1); P[:,j]=q
    db=b[1]-b[0]
    for j in range(15):
        for c in(0,2): v=P[:,j,c]; P[:,j,c]=v+(_gs(v,.007/db,True)-v)*ss(1.49,1.475,y)
    return b,P,Z
# キャラの右のこめかみ: 面そのものを前へ張り出させる量(cm)。正面からの形は変わらない(奥行きだけ動かす)
BA=np.array([5.5,7,8.8,9.7,10.6,11.6,12.5,13.2,14,15.2,16.4,17.6]); BYT={v:None for v in(153,151,149,147,145,143,141,139,137)}
_bz=[None]
# 前髪の外の線(AL)の奥行きを、横から見てなめらかな1本になるように直す量(cm)
_AX=np.array([(-3.47,149),(-4.5,148),(-5.26,147),(-5.96,146),(-6.5,145),(-6.89,144),(-7.15,143),(-7.32,142),(-7.45,141),(-7.54,140),(-7.6,139)]); _AD=np.array([(150,0),(149,.08),(148,.06),(147,.04),(146,-.07),(145,-.27),(144,-.42),(143,-.70),(142,-.75),(141,-.62),(140,-.4),(139,-.12),(138,0)])
_ZC=[]      # 面の上の長い線が、横から見てもなめらかに見えるように、線のまわりの奥行きだけをならす量
def _zc(x,y):
    o=0*x
    for yl,xl,dl in _ZC: o=o+np.interp(y,yl,dl,left=0,right=0)*np.exp(-((x-np.interp(y,yl,xl))/.012)**2)
    return o
def _zc0(x,y): y=y*100; xa=np.interp(-y,-_AX[:,1],_AX[:,0]); return np.interp(-y,-_AD[:,0],_AD[:,1])*.01*np.exp(-((x*100-xa)/1.35)**2)*(x<-.02)
def _dzup():
    y=Ys(np.linspace(0,BMAX,900)); Z=np.zeros((900,15))
    for i in DZR: Z[:,7-i]=Z[:,7+i]=_dz(i,y)
    return Z
UNDER=[(8.75,136.2),(8.3,135.75),(7.95,135.1),(7.68,134.2),(7.5,133.3)]
CT=__import__('os').environ.get('CT','1')=='1'      # 33周目: 頬の毛束を横髪の面から切り離し、少ない点の曲線から作る独立した束(s2/cheek.py)にする
UNDER_={-1:[(7.6,136.47),(7.66,135.6),(7.70,134.8),(7.70,134.0),(7.65,133.2)],1:[(7.42,136.47),(7.49,135.6),(7.54,134.8),(7.55,134.0),(7.51,133.2)]} if CT else {-1:UNDER,1:UNDER}
# 頬の毛を横髪から切り離し、横から見て細い束にする。正面からの形は変わらない(奥行きだけ)
TZ=np.array([(136.2,4.2),(135.5,4.0),(135,4.0),(134.3,4.2),(133.7,4.5),(133.1,4.95),(132.6,5.45),(132,6.2),(131.5,6.95),(131.05,7.6)])      # 頬の毛の後ろの縁の奥行き(y,z)
LKZ=PC([112,118,121,124,127,130,132,133.3,134.6,135.5,136.2],[-.3,-.5,-.75,-.9,-1.1,-1.15,-1.1,-.95,-.65,-.25,0]); LKW={-1:1.,1:.6}; LKU=.8      # 横髪の前の縁を後ろへ戻す量(cm)
TKW={1:.08}      # 右は f の中で、先の方だけ前へ(根元は横髪に近づける)      # 左は斜め前から見て、重なりの線が何本にも見えないように、横髪に近づける
TZR=np.array([(136.2,4.45),(135.5,4.62),(134.8,4.9),(134.2,5.12),(133.5,5.38),(132.9,5.68),(132.4,6.02),(131.9,6.45),(131.5,6.82),(131.05,7.2)])      # 27周目: キャラの左の頬の毛(斜め前の絵で手前に見える側)。絵では z=6 前後のほぼ平らな三日月なので、前へ寄せて折れをなくす
TIR=np.array([(136.4,5.85),(135.8,5.68),(135.2,5.58),(134.5,5.55),(133.8,5.6),(133.1,5.72),(132.4,5.95),(131.7,6.3),(131.05,6.7)])
TI=np.array([(136.2,5.42),(135.5,5.25),(134.8,5.15),(134,5.18),(133.2,5.45),(132.4,5.8),(131.6,6.2),(131.05,6.5)])      # 頬の毛の前の縁の奥行き。横から見て、なめらかな1本の線にする
RO=lambda y:.075*ss(136.2,135.6,y)*ss(131.05,131.5,y)      # 面の縁は、線の中心より線の半分だけ外にある
def tuftz_(pos,AA):
    F={}
    for k,sd in(('L',-1),('R',1)):
        g=lambda n,j=0:(lambda q:(q[::-1,1],np.abs(q[::-1,0])))(spl(np.array(HLN.E[n%k][0],float),160)); i=lambda n,y:np.interp(y,*g(n)); y=np.linspace(131.05,136.2,120); xo=i('t%s_o',y); xk=i('2%s_%s'%('%s','i' if k=='L' else 'i'),y); xi=i('t%s_i',y); xl=np.where(y>132.6,xo,(xo+xk)/2); zc=[]
        for a_,b_ in zip(xo,y): r=pos(sd*AA,np.full(400,float(sY(b_/100)))); zc.append(np.interp((a_+RO(b_))/100,np.maximum.accumulate(np.abs(r[:,0]))+AA*1e-9,r[:,2])*100)
        dz=np.interp(y,TZ[::-1,0],TZ[::-1,1])-np.array(zc); dz=nd.gaussian_filter1d(np.maximum(dz,0),3)*ss(136.2,135.6,y)*.42*ss(134.0,132.6,y)-.32*ss(135.4,134.4,y)*ss(132.3,133.2,y) if sd<0 else nd.gaussian_filter1d(np.interp(y,TZR[::-1,0],TZR[::-1,1])-np.array(zc),3)*ss(136.25,135.3,y); print('頬の毛の後ろの縁を前へ',k,np.round(dz[::15],2)); zn=[]
        for a_,b_ in zip(xi,y): r=pos(sd*AA,np.full(400,float(sY(b_/100)))); zn.append(np.interp(a_/100,np.maximum.accumulate(np.abs(r[:,0]))+AA*1e-9,r[:,2])*100)
        zn=np.array(zn); fb_=facebvh(); fc=np.array([max([h_[0][2]*100+(.14 if sd<0 else .22) for q_ in(-.02,.1,.25,.45) if (h_:=fb_.ray_cast(Vector((sd*(a_+q_)/100,b_/100,.2)),Vector((0,0,-1)),.17))[0] is not None],default=-9) for a_,b_ in zip(xi,y)]); TI_=TI if sd<0 else TIR; tg=np.maximum(np.interp(y,TI_[::-1,0],TI_[::-1,1]),fc); tg=np.maximum(tg,nd.gaussian_filter1d(nd.maximum_filter1d(tg,15,mode='nearest'),13,mode='nearest')); di=nd.gaussian_filter1d(tg-zn,4)*ss(136.35,135.85,y);
        if sd>0: dz=np.maximum(dz,nd.gaussian_filter1d((tg-.03-np.array(zc))*ss(132.5,131.7,y)-9*ss(131.7,132.5,y),2))      # 30周目: 毛先では後ろの縁を前の縁と同じ奥行きにそろえ、斜め前から線が二重に見えないようにする
        print('頬の毛の前の縁',k,'今',np.round(zn[::15],2),'目標',np.round(tg[::15],2)); F[sd]=(y,xo,xl,xi,dz,di)
    def f(x,y):
        o=0.*x
        for sd,(ya,xo,xl,xi,dz,di) in F.items():
            X=np.abs(x); m=np.sign(x)==sd; Yc=np.clip(y,131.05,136.2); L_=np.interp(Yc,ya,xl); t=m&(y<136.2)&(y>130.6)&(X<L_)&(X>3.5); I_=np.interp(Yc,ya,xi); O_=np.interp(Yc,ya,xo)+RO(Yc); o=np.where(t,((fr_:=np.clip((X-I_)/np.maximum(O_-I_,.08),0,1))*np.interp(Yc,ya,dz)+(1-fr_)*np.interp(Yc,ya,di)),o)
            k=m&(y<136.2)&~t&(X>5); o=np.where(k,lk(X,y,sd),o)
        return o
    if CT: f=lambda x,y:np.where((y<136.2)&(np.abs(x)>5),np.where(x<0,lk(np.abs(x),y,-1),lk(np.abs(x),y,1)),0)
    lk=lambda X,y,sd:LKZ(np.clip(y,112,136.2))*(LKW[sd] if sd>0 else LKW[sd]*(1-(1-LKU)*ss(127.0,132.0,y)))*ss(10.0,8.0,X)*(y<136.2)
    def tf(X,y,sd): ya,xo,xl,xi,dz,di=F[sd]; Yc=np.clip(y,131.05,136.2); I_=np.interp(Yc,ya,xi); O_=np.interp(Yc,ya,xo)+RO(Yc); return ((fr_:=np.clip((X-I_)/np.maximum(O_-I_,.08),0,1))*np.interp(Yc,ya,dz)+(1-fr_)*np.interp(Yc,ya,di))
    global LKUP,TFUP; TFUP=lambda x,y:np.where(x<0,tf(np.abs(x),y,-1),tf(np.abs(x),y,1))-f(x,y); LKUP=lambda x,y:np.where(x<0,lk(np.abs(x),y,-1),lk(np.abs(x),y,1))-f(x,y)      # 頬の毛の下にもぐる横髪の、奥行きの差
    if CT: TFUP=LKUP=lambda x,y:0*x
    return f
ALW=float(__import__('os').environ.get('ALW','.55')); ALZ=float(__import__('os').environ.get('ALZ','.75'))
_ALX=PC([134,137,139,141,143,145,146,147,148,149],[7.5,7.5,7.5,7.33,6.94,6.28,5.8,5.24,4.52,3.52]); _ALD=PC([134,135,136,137,138,139.5,141,143,145,147,149,151,153],[0,0,0,.35,.9,1.4,1.55,1.4,1.2,.85,.4,.1,0])
_FZG=[None]
BKZ=float(__import__('os').environ.get('BKZ','.016'))
BKL=float(__import__('os').environ.get('BKL','.013'))      # 33周目: 左も同じように後ろへ(左の真横の絵と、斜め前の絵の両方で約1cm前に出ていた)
CHM=float(__import__('os').environ.get('CHM','1')); CHX=float(__import__('os').environ.get('CHX','0')); CHD=[None]; CHA={}; CHS=.12; FLE=float(__import__('os').environ.get('FLE','0'))
def chamtab(pos,AA):
    """33周目: 頬の毛束がのる所の横髪の前の面を、束の後ろの縁の奥行きまで下げる量の表。角ばった箱のままだと、束の後ろの縁が正面か真横のどちらかで絵から外れる"""
    import cheek; X=np.linspace(.070,.106,73); Y=np.linspace(1.295,1.475,73); out={}
    for sd in(-1,1):
        b=cheek.curve(cheek.B[sd])[::-1]; ZF=np.zeros((73,73))
        for i,y in enumerate(Y):
            r=pos(sd*AA,np.full(len(AA),float(sY(y)))); x_=np.abs(r[:,0]); ok=np.r_[True,np.diff(np.maximum.accumulate(x_))>1e-7]; ZF[i]=np.interp(X,x_[ok],r[ok,2])
        xb=np.interp(Y,b[:,1],b[:,0]); zb=np.interp(Y,b[:,1],b[:,2])-.0012+.27*np.maximum(Y-1.374,0); dx=X[None]-xb[:,None]; e=.0012; ZT=zb[:,None]-CHS*dx+.3*e*np.logaddexp(0,-dx/e); k=(ss(1.312,1.340,Y)*ss(1.470,1.425,Y))[:,None]*ss(.0735,.0785,X)[None]
        D=nd.gaussian_filter(np.maximum(ZF-ZT,0)*k,(1.6,1.6),mode='nearest'); out[sd]=(RG((Y,X),D),RG((Y,X),nd.gaussian_filter(ZF,(1.5,1.5),mode='nearest'))); print('横髪の前の面を下げる量cm',sd,'最大',(D.max()*100).round(2)); [print('  y%.1f'%(Y[i]*100),(ZF[i,::8]*100).round(1),(D[i,::8]*100).round(1)) for i in range(4,73,8)]
    CHD[0]=out; aa=AA[::2]
    for sd in(-1,1):      # 横から見ると、横髪の前の角が折り目の輪郭線になって出る。前を向く面だけ、輪郭線を細くする(正面の外形の線は、外を向く面が作るので残る)
        Y_=np.linspace(1.31,1.47,41); a0,a1=[],[]
        for y in Y_:
            r=pos(sd*aa,np.full(len(aa),float(sY(y)))); X_=np.abs(r[:,0]); dx,dz=np.gradient(X_),np.gradient(r[:,2]); i=int(np.argmax(X_>.083)); k=np.flatnonzero((np.arange(len(aa))>i)&(-dz>1.0*np.abs(dx))&(X_>.092)); a0.append(aa[i]); a1.append(aa[k[0]] if len(k) else aa[-1])
        a1=nd.gaussian_filter1d(nd.median_filter(np.array(a1),5,mode='nearest'),1.5); a0=nd.gaussian_filter1d(np.array(a0),1.5); CHA[sd]=(Y_,a0,a1); print('折り目',sd,a0[::8].round(2),a1[::8].round(2))
def cham_(p):
    if not CHM or CHD[0] is None: return p
    x,y,z=p[...,0],p[...,1],p[...,2]; X=np.abs(x); m=(X>.070)&(y>1.295)&(y<1.475)&(z>-.02)
    if not np.any(m): return p
    q=p.copy(); g=np.stack([np.clip(y,1.2951,1.4749),np.clip(X,.0701,.1059)],-1)
    for sd in(-1,1):
        d,zf=CHD[0][sd]; w=np.clip((z-.006)/np.maximum(zf(g)-.006,.012),0,1); w=w*w*(3-2*w); o=np.where(m&(np.sign(x)==sd),w*d(g),0); q[...,2]-=o; q[...,0]-=np.where(m&(np.sign(x)==sd),sd*CHX*w*ss(.080,.099,X)*ss(1.295,1.325,y)*ss(1.475,1.44,y),0)
    return q
BKT0,BKT1,BKR0,BKR1=1.512,1.440,.013,.054      # 33周目の見比べの後: 上の端をなだらかに(真横の前髪の線の折れ)、後ろ半分は動かさない(斜め前で耳が隠れた)
def bkw_(y,z,B=None): return (BKZ if B is None else B)*ss(1.306,1.352,y)*ss(BKT0,BKT1,y)*ss(.088,.056,z)*ss(BKR0,BKR1,z)
_FZ2=[None]
def facez2(x,y):      # 右の顔の前の面 z(|x|,y)。顔の端より外は急に下がる坂にする
    if _FZ2[0] is None:
        fb=facebvh(); gx=np.linspace(.03,.095,131); gy=np.linspace(1.27,1.48,71); Z=np.zeros((71,131))
        for i,yy in enumerate(gy):
            for j,xx in enumerate(gx):
                h=fb.ray_cast(Vector((-xx,yy,.2)),Vector((0,0,-1)),.2)
                Z[i,j]=h[0][2] if h[0] is not None and h[0][2]>.0 else (Z[i,j-1]-9*(gx[1]-gx[0]) if j else 0)
        _FZ2[0]=RG((gy,gx),nd.gaussian_filter(Z,(1.2,1.)))
    return _FZ2[0](np.stack([np.clip(y,1.27,1.48),np.clip(x,.03,.095)],-1))
def _facez(x,y):
    if _FZG[0] is None:
        fb=facebvh(); gx=np.linspace(-.095,.095,96); gy=np.linspace(1.34,1.54,81); Z=np.full((81,96),-.05)
        for i,yy in enumerate(gy):
            for j,xx in enumerate(gx):
                h=fb.ray_cast(Vector((xx,yy,.2)),Vector((0,0,-1)),.3)
                if h[0] is not None: Z[i,j]=max(h[0][2],-.05)
        _FZG[0]=RG((gy,gx),nd.maximum_filter(Z,(3,3)))
    return _FZG[0](np.stack([np.clip(y,1.34,1.54),np.clip(x,-.095,.095)],-1))
def _alp(p,a_):
    d=alz(np.abs(p[...,0])*100,p[...,1]*100)*ss(14.0,12.6,np.abs(a_))*.01; m=d>1e-6; q=p.copy()
    if np.any(m):
        r=np.where(m,p[...,2]-_facez(p[...,0],p[...,1])-.0040,1.); e=.0015; lim=np.maximum(r,0); d=np.where(m,-e*np.logaddexp(-d/e,-lim/e),0); q[...,2]-=np.clip(d,0,None)
    return q
ALE=float(__import__('os').environ.get('ALE','-.3')); ALS=float(__import__('os').environ.get('ALS','.8'))
def alz(X,y):      # 24周目: 横髪と前髪の境(正面の線AL)を後ろへ。真横と斜め後ろで、前髪が横髪の前に見える
    d=X-_ALX(np.clip(y,134,149)); g_=_ALD(np.clip(y,134,153)); return ALZ*g_*(ss(-1.5,ALE,d)*ss(2.8,1.0,d)+ALS*(-d)*np.exp(-(d/.35)**2))
_TOL=lambda d:{'0':1+0*d,'a':ss(.45,.6,d),'b':ss(.6,.45,d)}[__import__('os').environ.get('TOL','0')]
EDL=.0008      # 横髪の後ろの縁を後ろ髪より少し浮かせて、線が途切れないようにする
def sheet_():
    """a: 広げた横の長さ(cm, ±17.6), b: 頭頂からの長さ(m) -> 3D"""
    global _sh
    if _sh: return _sh
    gb,GP,GZ=_guides(); db=gb[1]-gb[0]; DU=_dzup()
    def at(b): i=np.clip(b/db,0,898.999); j=i.astype(int); return j,(i-j)
    def pos0(a,b):
        a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float)); a=np.clip(a,-aR_-.6,aR_+.6); b=np.clip(b,0,BMAX); w=_CB(np.clip(a,-aR_,aR_)); dw=_CB(np.clip(a,-aR_,aR_),1); w=w+dw*(a-np.clip(a,-aR_,aR_))[...,None]
        j,t=at(b); g=GP[j]*(1-t)[...,None,None]+GP[j+1]*t[...,None,None]; z=GZ[j]*(1-t)[...,None]+GZ[j+1]*t[...,None]; y=Ys(b); k=ss(1.485,1.465,y); E_=envU((z*w).sum(-1),b); E_[...,2]+=((DU[j]*(1-t)[...,None]+DU[j+1]*t[...,None])*w).sum(-1); p=E_*(1-k)[...,None]+(g*w[...,None]).sum(-2)*k[...,None]; p[...,1]=np.where(k>0,y-.0016*np.exp(-(p[...,0]/.009)**2)*ss(.075,.02,b),p[...,1]); p[...,2]=p[...,2]+(np.where((a<-5.5)&(y>1.37)&(y<1.53),_bz[0].ev(np.clip(y,1.37,1.53),np.clip(-a,5.5,17.6)),0.)+_zc(p[...,0],p[...,1]) if _bz[0] is not None else 0.); return p
    from scipy.interpolate import RectBivariateSpline as RBS
    yk=sorted(BYT); T_=[]
    for v in yk: z0=pos0(-BA,np.full(len(BA),float(sY(v/100))))[:,2]; T_.append(0*BA if BYT[v] is None else np.r_[0,np.array(BYT[v])*.01-z0[1:-1],0])
    _bz[0]=RBS(np.array(yk)/100,BA,np.array(T_),kx=3,ky=2,s=0)
    _ZC.clear(); new=[]
    for k in('AL','AR','OL','OR'):
        q=spl(np.array(HLN.L[k][0],float),200)/100; q=q[np.argsort(q[:,1])]; yl=np.linspace(max(q[0,1],1.335),min(q[-1,1],1.482),160); xl=nd.gaussian_filter1d(np.interp(yl,q[:,1],q[:,0]),2); a_=np.linspace(0,14.6,500); sg=np.sign(xl.mean()); z=[]
        for y,x in zip(yl,xl): r=pos0(sg*a_,np.full(500,float(sY(y)))); z.append(np.interp(abs(x),np.maximum.accumulate(np.abs(r[:,0])),r[:,2]))
        z=np.array(z); t=np.linspace(-1,1,160); sm3=np.polyval(np.polyfit(t,z,4),t); d=(sm3-z); d=nd.gaussian_filter1d(d,3)*ss(0,.12,(1+t)/2)*ss(0,.12,(1-t)/2); print(k,'線の奥行きのならし mm',np.round(d[::20]*1e3,1)); new.append((yl,xl,np.clip(d,-.006,.006)))
    _ZC.extend(new)
    # 顔の面から 2.5mm 以上外へ
    ga=np.linspace(-aR_,aR_,129); gy=np.linspace(1.30,1.47,86); Q=pos0(ga[None].repeat(86,0),sY(gy)[:,None].repeat(129,1)); fb=facebvh(); g=np.zeros((86,129))
    for i in range(86):
        for j in range(129):
            h=fb.find_nearest(Vector(Q[i,j]),.05)
            if h[0] is not None: v=Q[i,j]-np.array(h[0]); s_=v@np.array(h[1]); g[i,j]=max(0,.0041-.0012*float(ss(.064,.070,abs(Q[i,j,0]))*ss(1.333,1.342,Q[i,j,1]))-s_)*1.35*(abs(Q[i,j,0])<.088)*(np.linalg.norm(v)<abs(s_)*1.3+1e-3)
    if __name__=='__main__' or os.environ.get('DBG'): print('顔から押し出す最大mm',g.max()*1e3)
    g=np.minimum(g,.012); gt_=nd.gaussian_filter(np.maximum(g,nd.maximum_filter(g,(3,3))*.9),(1.5,1.1),mode='nearest'); g=nd.gaussian_filter(np.maximum(g,nd.maximum_filter(g,(5,5))*.95),(2.5,2.),mode='nearest'); k_t=ss(5.6,7.0,-ga)[None]; g=g*(1-k_t)+gt_*k_t; gi=RG((gy,ga),g*ss(1.30,1.31,gy)[:,None])
    g2=[None]; tz_=[None]
    def round_(p,a_):      # 22周目: 横髪の後ろ半分を頭のほうへ丸く回り込ませる(斜め前から耳が見える)。横と正面の見え方は変えない
        x=np.abs(p[...,0]); lm=.0835+.55*p[...,2]; e=.0025; d=e*np.logaddexp(0,(x-lm)/e); d=np.minimum(d,.014)*ss(9.5,12.5,a_)*ss(1.452,1.400,p[...,1])*ss(1.24,1.28,p[...,1]); q=p.copy(); q[...,0]-=np.sign(p[...,0])*d; return q
    lk_=[None]; LRE=PC([1.20,1.235,1.26,1.28,1.31,1.34,1.38,1.42,1.445,1.475],np.array([1.5,1.5,.5,0,-.5,-.7,-.7,-.5,0,1.0])/100)      # 横の絵の、横髪の後ろの縁 z
    def lkb_(p,a_):      # 24周目: 横髪の後ろの縁を、斜め前からの見え方を変えずに、横の絵の位置まで下げる(後ろへ下げた分だけ頭のほうへ寄せる)
        if lk_[0] is None: return p
        y=np.clip(p[...,1],1.18,1.50); d=lk_[0](y)*ss(12.6,17.2,np.abs(a_)); q=p.copy(); q[...,0]+=np.where(a_<0,-1,1)*d*LKX; q[...,2]+=d; return q
    LTI,LTO,LTZ=PC([1.18,1.19,1.20,1.215,1.24,1.26],[.052,.055,.059,.0625,.066,.068]),PC([1.18,1.20,1.2075,1.215,1.2225,1.24,1.26],[.080,.0835,.0875,.0905,.0945,.0975,.099]),PC([1.18,1.20,1.2075,1.215,1.225,1.235,1.245,1.255,1.27],np.array([2.3,2.2,2.0,1.65,1.3,.95,.6,.3,.0])/100)
    def lkt_(p,a_):      # 27周目: 右の横髪の毛先。横から見て、外の細い毛先が後ろ、内の太い毛先が前になるよう、外の縁ほど奥行きを下げる(正面の見え方は変えない)
        y=np.clip(p[...,1],1.18,1.27); i_,o_=LTI(y),LTO(y); u=np.clip((np.abs(p[...,0])-i_)/(o_-i_),0,1.05); d=.0130*u**1.15*ss(1.262,1.226,p[...,1])*(a_<0)*ss(1.30,1.28,p[...,1]); q=p.copy(); z=p[...,2]; w=np.maximum(z-d,np.minimum(z,LTZ(y))); q[...,2]=np.where(d>0,w,z); return q
    def bkz_(p,a_):      # 30周目: 右の横髪の前の縁(目じりの横)を、正面の x を変えずに奥行きだけ後ろへ。横の絵は目じりと髪のあいだが約1cm空く。斜め前の絵(左の横髪が手前)と食い違うので右だけ
        if not on_[0]: return p
        y,z=p[...,1],p[...,2]; d=ss(4.,7.,np.abs(a_))*bkw_(y,z,np.where(a_<0,BKZ,BKL)); m=d>1e-6
        if not np.any(m): return p
        q=p.copy(); lo=np.minimum(facez2(np.abs(p[...,0]),y)+.0022+.0016*ss(1.376,1.384,y)*ss(1.412,1.404,y),z); e=.0012; t=z-d; q[...,2]=np.where(m,np.minimum(z,e*np.logaddexp(t/e,lo/e)),z); return q
    on_=[False]
    def pos(a,b):
        p=pos0(a,b); y=p[...,1]; m=(y>1.30)&(y<1.47); a_=np.broadcast_to(a,y.shape); b_=np.broadcast_to(b,y.shape)
        if np.any(m): o=np.where(m,gi(np.stack([np.clip(y,1.30,1.47),np.clip(a_,-aR_,aR_)],-1)),0); n=nz(np.stack([np.sign(p[...,0])*np.minimum(np.abs(p[...,0])/.075,1)*.40,0*y,0*y+.92],-1)); p=p+n*o[...,None]
        if g2[0] is not None and np.any(m): p=p+np.where(m,g2[0](np.stack([np.clip(y,1.30,1.47),np.clip(a_,-aR_,aR_)],-1)),0)[...,None]*np.array([0,0,1.])
        p=out(p,under(SC+.004-b_)*(b_<SC+.02)+EDL*ss(aR_-2.2,aR_-.6,np.abs(a))*ss(1.425,1.437,p[...,1])*ss(1.476,1.462,p[...,1])); p=p if tz_[0] is None else p+(tz_[0](p[...,0]*100,p[...,1]*100)*ss(14.0,12.6,np.abs(a_)))[...,None]*np.array([0,0,.01]); p=p if tz_[0] is None else _alp(p,a_); return cham_(bkz_(lkt_(lkb_(round_(p,a_),a_),a_),a_))
    # 正面から見て顔に隠れる所(頬の毛の先)を、奥行きだけ前へ出す
    Q=pos(ga[None].repeat(86,0),sY(gy)[:,None].repeat(129,1)); g_=np.zeros((86,129))
    for i in range(86):
        for j in range(129):
            if abs(Q[i,j,0])<.080:
                h=fb.ray_cast(Vector((Q[i,j,0],Q[i,j,1],.2)),Vector((0,0,-1)),.2)
                if h[0] is not None: g_[i,j]=float(np.clip(h[0][2]+.0022-Q[i,j,2],0,.025))
    if os.environ.get('DBG'): k_=np.unravel_index(g_.argmax(),g_.shape); print('顔より後ろにあった最大mm',g_.max()*1e3,'x,y',Q[k_][:2]*100)
    g_=nd.gaussian_filter(np.maximum(g_,nd.maximum_filter(g_,(3,3))*.97),(1.4,1.1),mode='nearest'); g2[0]=RG((gy,ga),g_*ss(1.30,1.308,gy)[:,None])
    yk_=np.linspace(1.18,1.50,161); ze_=pos(np.full(161,aR_),np.array([sY(v) for v in yk_])); dk_=nd.gaussian_filter1d(np.clip(LRE(yk_)-ze_[:,2],-.012,.0)*ss(1.475,1.455,yk_)*ss(1.225,1.255,yk_),4); lk_[0]=lambda y:np.interp(y,yk_,dk_)
    if _os.environ.get('LKP'): [print('%.3f x %.2f z %.2f -> %.2f d %.2f'%(yk_[i_],ze_[i_,0]*100,ze_[i_,2]*100,LRE(yk_)[i_]*100,dk_[i_]*100)) for i_ in range(0,161,8)]
    AA=np.linspace(0,AG[5]+.5,400)
    tz_[0]=tuftz_(pos,AA)
    on_[0]=True
    if CT and CHM: chamtab(pos,AA)
    def fx(x,y):
        """正面の x,y(cm) -> a (前を向いている側)"""
        sd=1 if x>=0 else -1; r=np.abs(pos(sd*AA,np.full(400,float(sY(y/100))))[:,0]); r=np.maximum.accumulate(r)+AA*1e-9; return float(sd*np.interp(abs(x)/100,r,AA))
    def fz(z,y,sd): A=np.linspace(AG[3],aR_,300); r=pos(sd*A,np.full(300,float(sY(y/100))))[:,2]; return float(sd*np.interp(-z/100,-np.minimum.accumulate(r)+A*1e-9,A))
    _sh=(pos,fx,fz); return _sh
# キャラの右のこめかみの外に浮く束。y, 後ろの縁 z, 前の縁 (x,z), 角の z
TF=np.array([(146.0,4.7,8.6,.5,9.4,5.0),(145.4,4.7,8.85,.35,9.9,5.6),(144.7,4.55,9.15,.18,10.1,5.9),(143.8,4.35,9.42,.05,10.6,6.4),(142.6,4.05,9.75,4.45,11.05,6.55),(141.4,3.8,9.98,4.12,11.36,6.3),(140.1,3.7,10.15,3.98,11.52,6.0),(138.9,3.65,10.25,3.93,11.62,5.6),(137.6,3.7,10.35,3.95,11.7,5.1),(136.4,3.7,10.38,4.0,11.72,4.75),(135.2,3.75,10.38,4.0,11.45,4.45),(134.2,3.85,10.4,4.0,11.0,4.2),(133.4,3.95,10.5,4.0,10.6,4.0)])   # y, 後ろの縁z, 正面の線OLのx,z(面にのせる), ふくらみの頂点x,z
def tuft():
    y=TF[:,0]; b=sY(y/100); I_=lambda *q:np.interp(-y,[-v[0] for v in q],[v[1] for v in q]); xe=lambda z,m:np.array([np.interp(v/100,(q:=envU(np.linspace(-np.pi/2-.3,0,500),np.full(500,k)))[:,2],-q[:,0])*100+w for v,k,w in zip(z,b,m)])
    c0=np.stack([np.minimum(xe(TF[:,1],I_((146.0,-.9),(145.4,-.5),(144.7,-.15),(143.8,.03),(140,.08))),I_((139,20),(137,11.4),(135.2,11.1),(134.2,10.8),(133.4,10.5))),y,TF[:,1]],1); c2=np.stack([TF[:,2],y,TF[:,3]],1); c1=np.stack([TF[:,4],y,TF[:,5]],1); pz,fx_,_=sheet_(); dp=I_((146.0,1.0),(145.4,.6),(144.7,.18),(143.8,.03),(142.6,0)); z_=np.array([float(np.ravel(pz(fx_(-x,v),k))[2])*100 for x,v,k in zip(TF[:,2],y,b)]); c2[:,2]=np.where(y>139.5,z_-dp,c2[:,2]); e=(c0[-1]+c2[-1])/2; e[0]=10.5
    for c in(c0,c1,c2): c[-1]=e
    t=np.linspace(0,1,len(y)); K=[CS(t,cm(c)) for c in(c0,c1,c2)]
    def pos(u,b):
        u,b=np.broadcast_arrays(np.asarray(u,float),np.asarray(b,float)); u=np.clip(u,-.05,1.05)[...,None]; b=np.clip(b,0,1); a,m,c=[k(b) for k in K]; g=2*m-(a+c)/2; return (a*(1-u)**2+2*g*u*(1-u)+c*u**2)*[-1,1,1]
    ty=lambda v:float(np.interp(-v,-y,t)); v0=ty(141.4)
    L=Loft('tuft',pos,0.,lambda b:0*b,lambda b:0*b+1,[(0,v0),(1,v0)],[([(0,v0),(0,.8),(0,1)],[(1,v0),(1,.8),(1,1)])],[4],13,[12],.0004,lambda p:wblend(p,[(1.,'hair_sideR',[1.385,1.325,1.27,1.225])]),lambda D:ss(ty(144.6),ty(143.4),D[:,1])*(1-.8*ss(ty(137.4),ty(136.2),D[:,1]))*np.clip((1-np.abs(2*D[:,0]-1))/.45,0,1)*_TOL(D[:,0]),mid=.5,edge=.003,lens=.0002,two=True)
    # 縁の線は絵で描く: (u, 長さ) -> 線の太さ(cm)。u=1 は正面の線 OL、u=0 は横から見た後ろの縁
    L.ink=lambda D:np.where(D[:,0]>.5,np.interp(D[:,1],[ty(144.2),ty(142.8),ty(138.4),ty(137.2),ty(136.6),1],[0,.11,.13,.05,.004,.004]),np.interp(D[:,1],[ty(144.9),ty(144.0),ty(140),1],[0,.09,.12,.09])); L.ew=lambda D:np.where(D[:,0]>.5,1-D[:,0],D[:,0]); L.E0,L.E1=K[0],K[2]
    return L
BL=[[(-3.4,144.4),(-3.33,142.4),(-3.0,140.6),(-2.35,138.7),(-1.15,136.65)],[(-2.3,140.8),(-2.15,139.5),(-1.85,138.3),(-1.15,136.65)]]
import os
import hairlines as HLN
import tufttip as TT
def warp(a,b):
    """頬の毛と横髪の間: 格子の縦の線を、頬の毛の先の下へ回り込ませる"""
    y=Ys(b); k=ss(1.366,1.31,y); u=np.abs(a); return np.sign(a)*(u-1.35*k*np.clip((u-7.9)/2.1,0,1)*np.clip((14.0-u)/3.2,0,1))
def front():
    pos,fx,fz=sheet_(); s_=lambda y:float(sY(y/100)); X=lambda L:[(fx(x,y),s_(y)) for x,y in L]; I=lambda L,sd:[(sd*float(np.interp(i,range(8),AG)),s_(y)) for i,y in L]
    lobes=[];nc=[];nl=[];paths={}; PE=[]; s_=lambda y:float(sY(y/100))
    def lb(l,r,c,n): lobes.append((l,r)); nc.append(c); nl.append(n)
    E_={k:np.array(q,float) for k,(q,w) in HLN.E.items()}; W_={k:np.array(w,float) for k,(q,w) in HLN.E.items()}
    for k,sd in(('2L_i',-1),('2R_i',1)): E_[k]=np.vstack([np.array(UNDER_[sd])*[sd,1],E_[k]]); E_[k][0]=E_['t%s_%s'%(k[1],'i' if CT else 'o')][0]; W_[k]=np.r_[[.03,.03,.07,.11,.13],W_[k]]      # 横髪の前の縁は、頬の毛の下へもぐる
    ORD=[('4L_o','4L_i',5,11),('3L_o','3L_i',5,12),('2L_o','2L_i',3,15),('tL_o','tL_i',3,16),(None,'N_l',7,0),('D_l','D_r',4,10),('E_l','E_r',4,12),(None,'S_0',4,0),('S_l','S_r',2,6),('M_l','M_r',6,8),('B_l','B_r',3,11),('C_l','C_r',4,11),(None,'N_r',7,0),('tR_i','tR_o',3,16),('2R_i','2R_o',3,15),('3R_i','3R_o',5,12),('4R_i','4R_o',5,11)]
    if CT: ORD=[o for o in ORD if (o[0] or ' ')[0]!='t']; [E_.pop(k) for k in('tL_i','tL_o','tR_i','tR_o')]
    E_['N_l']=E_['N_l'][::-1]; W_['N_l']=W_['N_l'][::-1]
    # 隣り合う縁の始まり(谷)をそろえる
    def join(a,ia,b,ib): v=(E_[a][ia]+E_[b][ib])/2; E_[a][ia]=v; E_[b][ib]=v
    for i in range(1,len(ORD)-2):
        if i==0: continue
        l,r=ORD[i],ORD[i+1]
        if l[0] and r[0]: join(l[1],0,r[0],0)
        elif r[0] is None: join(l[1],0,r[1],0)
        else: join(l[1],-1,r[0],0)
    join('4L_i',0,'3L_o',0); join('3R_o',0,'4R_i',0)
    for a_,b_ in((('4L_o','4L_i')),('4R_i','4R_o')): join(a_,-1,b_,-1)
    # インクの線の中心から、線の太さの半分だけ外へ = 面の縁
    al=np.concatenate([spl(q,60) for q in E_.values()]); id_=np.concatenate([np.full(60,i) for i in range(len(E_))]); nm_=list(E_); EG={}
    for l,r,_,_ in ORD:
        for k,o in((l,r),(r,l)):
            if k is None: continue
            c=spl(E_[k],41); w=np.interp(np.linspace(0,1,41),np.linspace(0,1,len(W_[k])),W_[k]); w=nd.gaussian_filter1d(w,3); t=np.gradient(c,axis=0); n=np.stack([-t[:,1],t[:,0]],1); n/=np.linalg.norm(n,axis=1,keepdims=True)
            q=(spl(E_[o],41)[20] if o else c[20]+[0,2.])-c[20]; n=n*(-1 if (n[20,0]*c[20,0]>0 if k in('tL_i','tR_i') else n[20]@q>0) else 1); g=cKDTree(al[(id_!=nm_.index(k))&(id_!=(nm_.index(o) if o else -1))]).query(c)[0]; u=np.linspace(0,1,41); f=np.minimum(w/2-.005,.42*g-.004)*(1-u**14); f[0]=0; f=np.minimum(f,np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]*.16)
            if k in('4L_o','4R_o'): f=np.minimum(w/2-.005,(1-u**14)*9)
            elif k=='S_0': f[-9:]=f[-10]
            elif o is None: f=np.minimum(f,f[::-1])
            if k=='S_l': f[:9]=f[9]
            if k in('tL_o','tR_o'): f=np.maximum(np.minimum(w/2-.005,(1-u**14)*.3),0)*ss(136.2,135.7,c[:,1])
            EG[k]=(c+n*f[:,None])[::(4 if k[0]!='t' else 2)]
    v=(EG['S_0'][-1]+EG['S_l'][0])/2; EG['S_0'][-1]=v; EG['S_l'][0]=v
    HB=I([(7,127.0),(6.78,125.5),(6.3,124.15),(5.8,123.1),(5.42,122.35)],-1),I([(7,127.0),(6.78,125.5),(6.3,124.15),(5.8,123.1),(5.42,122.35)],1)
    for i,(l,r,c,n) in enumerate(ORD):
        if l is None: q=X(EG[r]); paths[len(lobes)]=q; lb(None,q,c,1); PE.append(q); continue
        L_,R_=X(EG[l]),X(EG[r])
        if l=='4L_o': L_=[q for q in L_ if q[1]>s_(121.9)]; PE.append(L_[:]); L_=HB[0]+L_
        else: PE.append(L_)
        if r=='4R_o': R_=[q for q in R_ if q[1]>s_(121.9)]; PE.append(R_[:]); R_=HB[1]+R_
        else: PE.append(R_)
        if l[0]=='t' or l in('2L_o','2R_i'):      # 格子の縦の線の順が入れかわらないように、曲げる前の a で等間隔に
            p0,p1=np.array(L_[0]),np.array(R_[0]); i0,i1=[float(np.interp(v[0],warp(_wa,np.full(len(_wa),v[1])),_wa)) for v in(p0,p1)]; t=np.linspace(0,1,12); B_=p0[1]*(1-t)+p1[1]*t; paths[len(lobes)]=np.stack([warp(i0*(1-t)+i1*t+np.sign(i0)*(.05 if l[0]=='t' else .14)*np.sin(np.pi*t),B_),B_],1)
        lb(L_,R_,c,n)
    V=[(paths[k][0] if l is None else l[0]) for k,(l,_) in enumerate(lobes)]+[lobes[-1][1][0]]; global PED,PE4,keepol; PE4=cKDTree(np.concatenate([np.stack([np.interp(np.linspace(0,len(q)-1,80),np.arange(len(q)),q[:,i]) for i in(0,1)],1)*[1,100] for q in(np.array(PE[0],float),np.array(PE[-1],float))])); PED=cKDTree(np.concatenate([(lambda q:np.stack([np.interp(np.linspace(0,len(q)-1,80),np.arange(len(q)),q[:,i]) for i in(0,1)],1)*[1,100])(np.array(q,float)) for q in PE])); keepol=lambda D:ss(.12,.45,PED.query(np.stack([D[:,0],D[:,1]*100],1))[0])
    bch=[('hair_bangR',[1.435,1.395]),('hair_bangC',[1.435,1.395]),('hair_bangL',[1.435,1.395])]; ys=[1.385,1.325,1.27,1.225]
    def wf(p,d): k=float(ss(AG[3]-1.6,AG[3]+.4,abs(d[0]))); return wblend(p,[(w*(1-k),b,y_) for w,(b,y_) in zip(part_u(p[0],[-.055,0,.055]),bch)]+[(k,'hair_sideL' if p[0]>0 else 'hair_sideR',ys)])
    EDT=cKDTree(np.concatenate([(lambda L,c:np.stack([np.interp(c,np.arange(len(L)),L[:,0]),np.interp(c,np.arange(len(L)),L[:,1]*100)],1))(np.array(l_,float),np.linspace(0,len(l_)-1,60)) for p_ in lobes for l_ in p_ if l_ is not None]))
    TOE=cKDTree(np.concatenate([(lambda L:np.stack([np.interp(np.linspace(0,len(L)-1,60),np.arange(len(L)),L[:,j]) for j in(0,1)],1)*[1,100])(np.array(X(EG[k]),float)) for k in('tL_o','tR_o')])) if not CT else None
    LTE=cKDTree(np.concatenate([(lambda L:np.stack([np.interp(np.linspace(0,len(L)-1,60),np.arange(len(L)),L[:,j]) for j in(0,1)],1)*[1,100])(np.array(X(EG[k]),float)) for k in EG if k[0] in'234']))
    def lte(D): y=Ys(D[:,1]); return (ss(.30,.08,LTE.query(np.stack([D[:,0],D[:,1]*100],1))[0])*ss(1.266,1.252,y) if HB_ else 0*y)      # 横髪の毛先の縁: 殻の線は横から見ると束になるので細くし、絵で描く
    global LTE_; LTE_=lte
    def fold_(D):
        if not CHA: return 1.
        y=Ys(D[:,1]); a=np.abs(D[:,0]); o=np.ones(len(D))
        for sd,(Y_,a0,a1) in CHA.items(): e0,e1=np.interp(y,Y_,a0),np.interp(y,Y_,a1); o=np.where(np.sign(D[:,0])==sd,1-ss(e0,e0+.5,a)*ss(e1+FLE+.25,e1+FLE-.25,a)*ss(1.335,1.345,y)*ss(1.462,1.450,y),o)
        return o
    def olf(D): y=Ys(D[:,1]); a=np.abs(D[:,0]); return fold_(D)*(1-.45*lte(D))*(1-ss(AG[5]-.6,AG[5]+.6,a)*ss(1.368,1.385,y)*ss(1.45,1.43,y))*(1-ss(aR_-1.6,aR_-.4,a)*ss(1.38,1.392,y))*(1-ss(aR_-6.2+3.8*ss(1.487,1.475,y),aR_-4.4+3.6*ss(1.487,1.475,y),a)*ss(1.455,1.47,y))*ss(SC+.004,SC+.016,D[:,1])*np.where((y<1.225)&(a>8),.62+.38*ss(1.215,1.225,y),1)*(.8+.2*keepol(D))*ss(.12,.45,PE4.query(np.stack([D[:,0],D[:,1]*100],1))[0])*(1 if CT else .05+.95*ss(.2,.6,TOE.query(np.stack([D[:,0],D[:,1]*100],1))[0]))*(1-ss(6.4,6.9,a)*ss(9.8,9.2,a)*ss(1.326,1.334,y)*ss(1.376,1.366,y))*(1-.95*(D[:,0]<0)*ss(4.6,5.0,a)*ss(8.6,8.1,a)*ss(1.352,1.362,y)*ss(1.475,1.462,y))*(1-ss(8.4,8.8,a)*ss(12.6,12.0,a)*ss(1.352,1.358,y)*ss(1.49,1.475,y))
    S=[Loft('sheet',pos,SC,lambda b:0*b-aR_,lambda b:0*b+aR_,V,lobes,nc,34,nl,lambda D:.0001+.0042*ss(12.6,14.5,np.abs(D[:,0])),wf,olf,lens=.0010,edge=.007,rimw=.6,keep=(lambda D:0*D[:,0]+1.452,.010),itop=lambda D:np.where((np.abs(D[:,0])>aR_-1.5)&(Ys(D[:,1])>1.388),0.,1.475),seam=lambda d:d[1]<=SC+1e-6 or (abs(d[0])>aR_-1e-6 and Ys(d[1])>1.392),fade=lambda y:ss(1.445,1.425,y),paths=paths,unit=.01,warp=warp,under=[[i for i,o_ in enumerate(ORD) if o_[0] in q_] for q_ in(('2L_o','2R_i'),('tL_o','tR_i'))],flow=lambda w,b:(lambda k:w*k+np.linspace(0,1,len(w))*(1-k))(.15+.85*ss(1.505,1.43,Ys(b))))]
    OB=cKDTree(np.concatenate([(lambda q:np.stack([np.interp(np.linspace(0,len(q)-1,120),np.arange(len(q)),q[:,i]) for i in(0,1)],1)*[1,100])(np.array(q,float)) for q in(lobes[0][0],lobes[-1][1])])); S[0].obk=ss(.9,.45,OB.query(S[0].D*[1,100])[0])
    if CT: import cheek; S+=[cheek.loft(Loft,sg,b_,S[0],facebvh(),bvh,wblend) for sg,b_ in((-1,'hair_sideR'),(1,'hair_sideL'))]
    # 横髪の裏: 横髪と首のあいだの奥に見える、内側の髪(斜め前の絵)。正面と横からは横髪にかくれる
    for sg,b_,zo,zi in((-1,'hair_sideR',[1.0,.4,.1,.3,.9,2.4,4.2],[1.2,.8,.8,1.0,1.5,2.9,4.5]),(1,'hair_sideL',[1.0,.4,.1,.5,1.3,3.0,4.4],[1.2,.8,.8,1.2,1.9,3.4,4.7])):
        yq=np.array([134.5,131.6,129,127,125,123,121.2]); tt=np.linspace(0,1,7); c1=CS(tt,cm(np.stack([[9.3,9.5,9.6,9.55,9.4,9.0,7.6] if not HB_ else [9.2,9.25,9.2,9.1,8.95,8.6,7.5],yq,zo],1))); c2=CS(tt,cm(np.stack([[9.1,8.2,7.6,7.3,7.0,6.9,6.8],yq,zi],1)))
        wp=lambda u,b,sg=sg,c1=c1,c2=c2:(lambda u_,v_:(c1(v_)*(1-u_)+c2(v_)*u_)*[sg,1,1])(np.clip(u,-.06,1.06)[...,None],np.clip(b,0,1))
        S.append(Loft('fill',wp,0.,lambda b:0*b,lambda b:0*b+1,[(0,.2),(1,.2)],[([(0,.2),(0,.6),(0,1)],[(1,.2),(1,.6),(1,1)])],[3],3,[8],.0004,lambda p,b_=b_:wblend(p,[(1.,b_,[1.385,1.325,1.27,1.225])]),lambda D:0*D[:,0],mid=.5,edge=.003,lens=.0002,two=True))
    # 横髪の下の方の、後ろ側の束(横の絵: 毛先まで幅がある)。正面からは外側の束にかくれる
    for sg,b_,dz in((-1,'hair_sideR',0.),(1,'hair_sideL',.35)):
        yq=np.array([128.2,127,126,124.2,122.7,121.6,120.5]); tt=np.linspace(0,1,7); oz=np.array([1.,1.,1.,.95,.8,.7,.6])*dz
        A1=np.stack([[8.85,8.85,8.82,8.72,8.35,7.80,7.0],yq,np.array([-.05,-.02,.08,.50,1.05,1.55,2.35])+oz],1); A2=np.stack([[9.35,9.35,9.32,9.05,8.45,7.80,7.0],yq,np.array([1.2,1.5,1.9,2.7,3.1,3.05,2.6])+oz],1)
        if globals()['HB_']:      # 横の絵: 後ろの縁がそのまま細い毛先(z 2.2, y 121)へ続く
            yq=np.array([128.2,127,126,124.2,122.9,121.9,121.0]); A1=np.stack([[8.85,8.85,8.82,8.5,8.2,7.8,7.3],yq,np.array([-.05,.05,.35,1.02,1.5,1.85,2.22])+oz],1); A2=np.stack([[8.95,9.0,8.98,8.65,8.25,7.82,7.32],yq,np.array([1.2,1.5,1.9,2.55,2.6,2.45,2.3])+oz],1)
        r_=np.array([pos(np.array([sg*(aR_-.02)]),np.array([sY(v/100)]))[0]*100 for v in yq]); print('横髪の下の束の付け根',sg,r_[:4].round(2).tolist())
        for i_,(ix_,iz_) in enumerate(((.16,.42),(.12,.25),(.06,.08))): A1[i_]=[abs(r_[i_,0])-ix_,yq[i_],r_[i_,2]+iz_]      # 付け根は横髪の後ろの縁の内側へかくす
        c1=CS(tt,cm(A1)); c2=CS(tt,cm(A2))
        wp=lambda u,b,sg=sg,c1=c1,c2=c2:(lambda u_,v_:(c1(v_)*(1-u_)+c2(v_)*u_)*[sg,1,1])(np.clip(u,-.06,1.06)[...,None],np.clip(b,0,1))
        S.append(Loft('lockr',wp,0.,lambda b:0*b,lambda b:0*b+1,[(0,.2),(1,.2)],[([(0,.2),(0,.6),(0,1)],[(1,.2),(1,.6),(1,1)])],[3],3,[9],.0004,lambda p,b_=b_:wblend(p,[(1.,b_,[1.385,1.325,1.27,1.225])]),lambda D:np.where(D[:,0]<.5,ss(.10,.30,D[:,1]),ss(.86,.96,D[:,1])),mid=.5,edge=.003,lens=.0002,two=True))
    # 横髪の後ろの縁と頭のあいだをふさぐ内側の髪(斜め後ろから、こめかみの肌が三角に見えないように)
    for sg,b_ in((-1,'hair_sideR'),(1,'hair_sideL')):
        yq=np.array([141.2,139.6,138,136.4,134.6,132.6,130.4]); tt=np.linspace(0,1,7); e_=np.array([pos(np.array([sg*(aR_-.02)]),np.array([s_(v)]))[0]*100 for v in yq]); print('横髪の後ろの縁',sg,e_.round(2).tolist())
        c1=CS(tt,cm(np.stack([np.abs(e_[:,0])-.06,yq,e_[:,2]+.12],1))); c2=CS(tt,cm(np.stack([np.abs(e_[:,0])-[.28,.8,1.5,1.75,1.05,.45,.18] if sg<0 else np.abs(e_[:,0])-[.30,.8,1.5,1.75,1.05,.45,.18],yq,e_[:,2]+[.45,.45,.45,.45,.4,.3,.14]],1)))
        wp=lambda u,b,sg=sg,c1=c1,c2=c2:(lambda u_,v_:(c1(v_)*(1-u_)+c2(v_)*u_)*[sg,1,1])(np.clip(u,-.06,1.06)[...,None],np.clip(b,0,1))
        S.append(Loft('fill',wp,0.,lambda b:0*b,lambda b:0*b+1,[(0,.2),(1,.2)],[([(0,.2),(0,.6),(0,1)],[(1,.2),(1,.6),(1,1)])],[2],2,[6],.0004,lambda p,b_=b_:wblend(p,[(1.,b_,[1.385,1.325,1.27,1.225])]),lambda D:0*D[:,0],mid=.5,edge=.003,lens=.0006,two=True)); S[-1].flat=True
    global REDGE; REDGE={}; v_=np.linspace(aR_*.55,aR_-.02,300)      # 斜め前(30度)から見た時の、横髪の右端(面が裏へ回る所)
    for sg in(-1,1): REDGE[sg]=np.array([(lambda r:r[np.argmax(r@np.array([sg*.866,0,-.5]))])(pos(sg*v_,np.full(300,s_(v)))) for v in np.linspace(135.6,123.6,60)])
    ch={'hair_bangR':cm([(-4.6,143.5,11.0),(-5.5,139.5,10.8)]),'hair_bangC':cm([(-.3,143.5,11.8),(0,139.5,11.8)]),'hair_bangL':cm([(4.6,143.5,11.0),(5.7,139.5,10.8)])}
    for sg,b in((1,'hair_sideL'),(-1,'hair_sideR')): ch[b]=cm([(sg*8.8,138.5,3.0),(sg*8.8,132.5,2.6),(sg*8.4,127,3.0),(sg*7.6,122.5,4.2)])
    return S,{},[],ch
_fb=None
def facebvh():
    global _fb
    if _fb is None:
        c_='/tmp/facec.npz'; h_='|'.join(str(os.path.getmtime(f'/home/user/w/s2/{q}.py')) for q in('face','facesmooth'))
        if os.path.exists(c_) and str(np.load(c_)['h'])==h_: q_=np.load(c_); P_,T_=q_['P'],q_['T']
        else: import face; f=face.build(load())[0]; P_,T_=f.P,f.T; np.savez(c_,P=P_,T=T_,h=h_)
        _fb=bvh(P_,T_[P_[T_].mean(1)[:,1]>1.0])
    return _fb
# ---- 後ろ ----
# 前のふち: 高さ -> (x,z)。上は外形の上(x は計算)、下は耳の後ろへ回す
ED=[(151.25,None,3.9),(150.6,None,4.3),(149.4,None,4.1),(148.5,None,3.8),(147,None,3.4),(146,None,3.2),(144.5,None,3.0),(143.2,None,2.8),(142.4,10.3,2.3),(141.5,9.4,1.8),(140.5,8.6,1.3),(139.3,8.1,.8),(138.2,7.95,.35),(137.35,8.0,-.4),(136.9,8.35,-1.4),(136.6,8.6,-2.3),(136.1,8.7,-3.1),(135,8.6,-3.65),(133.6,8.45,-3.55),(132.4,8.3,-3.0),(131,8.2,-2.3),(129.5,8.15,-2.1),(128,8.1,-2.4),(126,8.1,-3.2),(124.5,8.3,-4.1),(122.5,8.7,-4.8),(112,8.8,-5)]
# ---- 後ろの面も案内の曲線で作る。中央から前の縁へ: 0, 1, 2, 3(後ろの角), 4(正面から見た端), 5, 6(縁。耳の後ろを通る) ----
YB=[142,140,138.0,136.8,135,133,131,129,127,125,123,121,118.5,116,113.5]
BB=[12.0,12.17,12.2,12.2,12.2,12.38,12.68,13.1,13.85,14.55,15.05,15.2,14.85,14.1,13.2]    # 後ろ中央の奥行き
BW=[11.35,11.65,11.8,11.85,12.0,12.35,12.65,12.7,12.8,12.8,12.7,12.2,10.9,9.4,7.9]
# 左右とも同じ、なめらかな形。3=後ろの角, 4=いちばん外, 5, 6=前の縁(耳の後ろ)
BR={2:([7.9,8.0,8.0,8.0,8.05,8.1,8.15,8.2,8.2,8.2,8.0,7.5,6.6,5.5,4.6],2.2),
 3:[(10.5,-6.9),(10.95,-8.0),(11.25,-9.0),(11.45,-9.7),(11.75,-10.2),(12.05,-10.5),(12.25,-10.7),(12.35,-10.7),(12.4,-10.7),(12.35,-10.8),(12.0,-11.1),(11.3,-11.5),(10.0,-12.0),(8.4,-12.4),(7.0,-12.7)],
 4:[(11.3,-3.2),(11.25,-5.4),(11.1,-7.1),(11.0,-8.0),(11.0,-8.6),(11.15,-8.8),(11.25,-8.9),(11.35,-8.9),(11.45,-8.9),(11.5,-9.0),(11.35,-9.3),(10.9,-9.9),(9.8,-10.7),(8.6,-11.3),(7.4,-11.7)],
 5:[(11.1,.2),(10.6,-2.1),(9.95,-4.3),(9.55,-5.5),(9.35,-6.0),(9.4,-6.1),(9.45,-6.0),(9.5,-5.9),(9.6,-5.9),(9.75,-6.2),(9.8,-6.9),(9.6,-7.8),(8.8,-9.1),(7.9,-10.0),(7.0,-10.7)],
 6:[(10.5,2.5),(9.7,.9),(9.0,.3),(8.1,-3.9),(7.8,-4.4),(7.6,-3.6),(6.9,-2.3),(6.2,-1.8),(6.1,-1.9),(6.9,-2.9),(8.0,-4.9),(8.3,-6.3),(7.9,-7.7),(7.35,-8.8),(6.7,-9.7)]}
BLT={2:BR[2],      # 左は角を少し丸く(斜め後ろの絵の外形)。違いは小さく、なめらかに
 3:[(10.2,-5.2),(10.5,-5.6),(10.7,-6.0),(10.85,-6.3),(11.1,-6.6),(11.4,-7.0),(11.8,-7.4),(12.1,-7.9),(12.3,-8.5),(12.35,-9.2),(12.0,-9.9),(11.3,-10.6),(10.0,-11.3),(8.4,-12.0),(7.0,-12.4)],
 4:[(11.35,-1.6),(11.55,-2.2),(11.65,-2.9),(11.7,-3.5),(11.85,-4.0),(12.1,-4.4),(12.25,-4.7),(12.35,-5.1),(12.45,-5.7),(12.4,-6.5),(12.1,-7.5),(11.5,-8.5),(10.3,-9.8),(8.9,-10.8),(7.6,-11.4)],
 5:[(11.0,1.0),(10.9,.1),(10.7,-.9),(10.5,-1.8),(10.4,-2.8),(10.5,-3.3),(10.6,-3.5),(10.7,-3.8),(10.8,-4.2),(10.8,-4.9),(10.6,-5.8),(10.2,-7.0),(9.2,-8.5),(8.2,-9.6),(7.2,-10.3)],6:[(10.5,2.5),(9.7,.9),(9.0,.3),(8.1,-3.9),(7.8,-4.4),(7.6,-3.6),(6.9,-2.3),(6.2,-1.8),(6.1,-1.9),(7.0,-3.0),(8.2,-4.8),(8.3,-6.1),(7.9,-7.6),(7.35,-8.8),(6.7,-9.7)]}
BR0=BR; RB=1.   # 10周目: 刃のような角(耳の後ろの張り出し)をやめ、前寄りの所でいちばん広く、後ろへなめらかに回り込む断面にする
BR={2:BR[2],3:[(10.5,-6.5),(10.8,-7.4),(10.9,-8.5),(10.9,-9.1),(11.0,-9.6),(11.1,-9.9),(11.2,-10.0),(11.2,-10.0),(11.2,-10.0),(11.1,-10.1),(10.8,-10.4),(10.3,-10.9),(9.3,-11.5),(8.1,-12.1),(7,-12.6)],
 4:[(11.3,-2.8),(11.45,-4.7),(11.5,-6.3),(11.55,-7.3),(11.7,-8.0),(11.95,-8.3),(12.15,-8.3),(12.3,-8.1),(12.4,-7.9),(12.35,-8.1),(12.0,-8.6),(11.3,-9.3),(10.1,-10.3),(8.7,-11.1),(7.5,-11.6)],
 5:[(11.1,.4),(10.75,-1.5),(10.2,-3.4),(9.85,-4.6),(9.7,-5.1),(9.8,-5.3),(9.95,-5.1),(10.1,-4.9),(10.2,-4.9),(10.3,-5.3),(10.2,-6.2),(9.9,-7.3),(9,-8.8),(8.05,-9.8),(7.1,-10.5)],6:BR[6]}
_m=lambda A,B,w:[tuple(np.round(np.array(p)*(1-k)+np.array(q)*k,2)) for p,q,k in zip(A,B,w)]; _w=[0,.3,.6,.8,.85,.85,.85,.85,.8,.7,.6,.4,.2,0,0]; BR={2:BR[2],3:_m(BR[3],[(x_-.25,z_) for x_,z_ in BR0[3]],np.array(_w)*.75),4:_m(BR[4],[(x_,z_-.3) for (x_,_),(_,z_) in zip(BR[4],BR0[4])],_w),5:_m(BR[5],BR0[5],_w),6:BR[6]}   # 斜め後ろから耳が見えるように、いちばん広い所を後ろへ戻す
BLT0=BLT; BLT={2:BLT[2],3:[(10.2,-5.2),(10.35,-5.8),(10.2,-6.6),(10.1,-7.1),(10.15,-7.5),(10.3,-7.8),(10.4,-7.9),(10.5,-8.0),(10.6,-8.2),(10.6,-8.6),(10.35,-9.3),(9.9,-10.1),(9.0,-11.0),(7.9,-11.8),(6.9,-12.4)],
 4:[(11.35,-1.6),(11.5,-2.2),(11.6,-2.9),(11.65,-3.4),(11.8,-3.8),(12.05,-4.0),(12.25,-4.1),(12.35,-4.3),(12.45,-4.6),(12.4,-5.2),(12.1,-6.2),(11.5,-7.4),(10.3,-9.0),(8.9,-10.3),(7.6,-11.2)],5:BLT[5],6:BLT[6]}
_w=np.r_[np.zeros(9),.3,.7,1,1,1,1]; BLT[3]=_m(BLT[3],BLT0[3],_w); BLT[4]=_m(BLT[4],BLT0[4],_w)      # すそは前の形(左端の房がねじれない)
_ad=lambda T,v:[(round(x_+w,2),z_) for (x_,z_),w in zip(T,np.interp(YB,[113.5,116,118.5,121,123,125,127],v))]
BR={**BR,3:_ad(BR[3],[0,1.1,1.1,.55,.25,0,0]),4:_ad(BR[4],[.6,1.4,1.3,.7,.3,0,0]),5:_ad(BR[5],[.6,1.4,1.7,1.4,1.1,.5,0]),6:_ad(BR[6],[0,1,1.5,1.8,1.8,.8,0])}
BLT={**BLT,3:_ad(BLT[3],[0,.4,.6,.4,.2,0,0]),4:_ad(BLT[4],[0,.5,.85,.55,.25,0,0]),5:_ad(BLT[5],[.3,1.0,1.4,1.2,.9,.4,0]),6:_ad(BLT[6],[0,1,1.5,1.8,1.8,.8,0])}      # 20周目: すその外側の房を、後ろの絵の外形まで広げ、前の縁は外へ寄せて、後ろから切れ目の奥に見えないようにする
# 22周目: 羽のような角をやめ、左右とも同じ、卵形の断面にする(左の真横と左後ろ斜めの絵も、右と同じ流れだった)
_B3=[(10.3,-5.9),(10.35,-7.0),(10.3,-7.9),(10.25,-8.4),(10.35,-8.8),(10.5,-9.0),(10.65,-9.2),(10.8,-9.3),(10.95,-9.5),(11.15,-9.8),(11.3,-10.2),(11.1,-10.7),(10.3,-11.4),(8.9,-12.0),(7.0,-12.5)]
_B4=[(11.3,-2.8),(11.45,-4.6),(11.5,-6.0),(11.55,-6.8),(11.7,-7.2),(11.95,-7.3),(12.15,-7.3),(12.3,-7.2),(12.4,-7.2),(12.35,-7.4),(12.3,-8.0),(12.0,-8.9),(11.3,-10.1),(9.8,-10.95),(7.9,-11.5)]
_B5=[(11.0,.4),(10.75,-1.6),(10.3,-3.6),(10.0,-4.8),(10.0,-5.3),(10.1,-5.3),(10.2,-5.2),(10.3,-5.1),(10.45,-5.1),(10.8,-5.5),(11.2,-6.3),(11.2,-7.3),(10.6,-8.75),(9.35,-9.7),(7.6,-10.4)]
_B4=[(11.3,-2.8),(11.45,-4.6),(11.5,-6.1),(11.55,-7.0),(11.7,-7.5),(11.95,-7.7),(12.15,-7.7),(12.3,-7.6),(12.4,-7.6),(12.35,-7.9),(12.3,-8.5),(12.0,-9.3),(11.2,-10.3),(9.8,-11.0),(7.9,-11.5)]
_B5=[(11.0,.4),(10.75,-1.6),(10.3,-3.6),(9.75,-5.1),(9.55,-5.8),(9.6,-5.8),(9.75,-5.7),(9.95,-5.6),(10.2,-5.5),(10.6,-5.9),(11.0,-6.7),(11.05,-7.7),(10.5,-9.0),(9.35,-9.8),(7.6,-10.4)]
_B4[:3]=[(11.15,-4.1),(11.35,-5.4),(11.5,-6.4)]; _B5[:4]=[(10.45,-1.0),(9.95,-2.9),(9.65,-4.3),(9.5,-5.2)]      # 耳の上から耳の後ろへ、急に引っ込まないように(斜め前から線がS字に曲がらない)
_eg=lambda f,pw=1.95:[(round(f*xw,2),round(zw-(bb+zw)*(1-f**pw)**(1/pw),2)) for (xw,zw),bb in zip(_B4,BB)]
_B1,_B2,_B3=_eg(.355),_eg(.665),_eg(.885)      # 後ろの中央から、いちばん広い所まで
_B6=[(10.2,2.0),(9.4,.7),(8.4,-.6),(8.05,-2.9),(7.7,-3.4),(7.45,-3.0),(6.9,-2.1),(6.2,-1.75),(6.1,-1.9),(7.5,-2.9),(9.3,-4.6),(9.9,-6.1),(9.4,-7.7),(8.35,-8.8),(6.7,-9.7)]
if 1:      # 右のすそより上は、21周目の形(斜め後ろから耳が見える)
    _w=np.interp(YB,[118,123],[1,0]); _B4=_m(BR[4],_B4,_w); _B5=_m(BR[5],_B5,_w); _g=lambda f,pw=1.95:[(round(f*xw,2),round(zw-(bb+zw)*(1-f**pw)**(1/pw),2)) for (xw,zw),bb in zip(_B4,BB)]; _B1,_B2,_B3=_g(.355),_g(.665),_g(.885)
BR={1:_B1,2:_B2,3:_B3,4:_B4,5:_B5,6:_B6}
# 左は21周目の、いちばん広い所が前寄りの形(斜め前の絵の外形と耳の見え方に合う)。すそは右と同じ
_w=np.interp(YB,[118,123],[1,0]); _L4,_L5=_m(BLT[4],_B4,_w),_m([(x_-.35*float(np.interp(y_,[125,128,136,139],[0,1,1,0])),min(z_,float(np.interp(y_,[125,128,135,136.8,138,140,142],[-4.6,-4.5,-4.6,-4.1,-3.1,-1.5,.3])))) for (x_,z_),y_ in zip(BLT[5],YB)],_B5,_w)
_el=lambda f,pw=1.85:_m([(round(f*xw,2),round(zw-(bb+zw)*(1-f**pw)**(1/pw),2)) for (xw,zw),bb in zip(_L4,BB)],_eg(f),_w)
BLT={1:_el(.355),2:_el(.665),3:_el(.885),4:_L4,5:_L5,6:_B6}
if HB:      # 23周目の試し: 正面、斜め前、斜め後ろ、横の輪郭を同時に、一番小さいずれで満たす左右同じ断面(高さごとに 幅W, いちばん広い所の奥行き, 前の縁)
    _W=np.array(BW)-np.interp(YB,[121,124,127,129,132,136,140,142],[0,.05,.2,.35,.45,.42,.15,.05]); _zw=np.interp(YB,[113.5,116,118.5,121,123,125,127,129,131,135,138,140,142],[-11.3,-10.7,-9.8,-8.6,-7.4,-6.4,-5.8,-5.5,-5.4,-5.4,-5.1,-4.3,-3.3]); _pw=np.interp(YB,[118,123,130,142],[2.05,1.93,1.80,1.86])
    _zf=np.interp(YB,[113.5,116,118.5,121,123,125,127,129,131,135,136.8,138,140,142],[-10.2,-9.5,-8.5,-7.2,-6.0,-5.1,-4.6,-4.4,-4.3,-4.2,-4.0,-3.6,-1.9,.2]); _xf=np.interp(YB,[113.5,116,118.5,121,123,125,129,131,135,138,140,142],[7.5,9.2,10.3,10.8,10.9,10.6,10.1,9.9,9.8,9.9,10.2,10.5])
    _B4=[(round(a,2),round(b,2)) for a,b in zip(_W,_zw)]; _B5=[(round(a,2),round(b,2)) for a,b in zip(_xf,_zf)]; _B1,_B2,_B3=[[(round(f*xw,2),round(zw-(bb+zw)*(1-f**q)**(1/q),2)) for (xw,zw),bb,q in zip(_B4,BB,_pw)] for f in(.355,.665,.885)]
    _L4,_L5=_B4,_B5; BR={1:_B1,2:_B2,3:_B3,4:_B4,5:_B5,6:_B6}; BLT=BR
PG=np.array([0,.2,.41,.67,.81,.905,1.])
_CP=CS(np.r_[-PG[:0:-1],PG],np.eye(13),bc_type='natural')
DX={-1:PC([113.5,150],[0,0]),1:PC([113.5,150],[0,0])}   # 正面の外形を絵に合わせる(cm)
PR=[2.2,2.3,2.6,2.9,3.2,3.2,3.2,3.2,3.0,2.7,2.4,2.2,2.2,2.2,2.2]   # 右後ろの角ばり。角(3)が2より後ろへ出ると横から折れて見える
def back_guides():
    b=np.linspace(0,Stot,1000); y=Ys(b); P=np.zeros((1000,13,3)); Z=np.zeros((1000,13)); db=b[1]-b[0]; ya=np.array(YB)/100; ye=np.r_[1.51,1.50,1.49,1.48,1.47,1.46,1.45,1.44]; se=sY(ye); s_=np.r_[se,sY(ya)]
    for sd in(-1,1):
        T=BR if sd<0 else BLT; r=aL3(b,sd)-.15; ea=r*ss(SC+.005,SC+.026,b); ea=nd.gaussian_filter1d(ea,8,mode='nearest')*(b>SC)
        for i in range(7):
            j=6+sd*i; az=np.pi-(np.pi-ea)*PG[i]; Z[:,j]=sd*az; up=envU(sd*az,b)
            if i==0: tb_=np.array([(0,-v) for v in BB])
            elif 0:
                X,p=(([4.2]*11+[4.1,3.9,3.4,2.8]),2.1) if i==1 else T[2]; tb_=np.array([(x,-bb*(1-(x/w)**e_)**(1/e_)) for x,bb,w,e_ in zip(X,BB,BW,(PR if i==2 and sd<0 else [p]*15))])
            else: tb_=np.array(T[i]); tb_=tb_+np.stack([DX[sd](np.array(YB))*{5:.5,6:0}.get(i,1),0*tb_[:,0]],1)
            e=envU(np.interp(se,b,az),se); f=PC(s_,np.vstack([e[:,[0,2]],tb_/100])); lw=f(np.clip(b,s_[0],s_[-1]))*[sd,1]; k=ss(1.475,1.435,y); P[:,j]=np.stack([up[:,0]*(1-k)+lw[:,0]*k,y,up[:,2]*(1-k)+lw[:,1]*k],1)
    for j in range(13):
        for c in(0,2): v=P[:,j,c]; P[:,j,c]=v+(_gs(v,.0065/db,True)-v)*ss(1.48,1.465,y)
    return b,P,Z
_paz=lambda sp,D:(lambda q:np.abs(np.arctan2(q[:,0],q[:,2])))(sp(D[:,0],D[:,1]))
NRW=.050
def nar_(q,lo,hi):
    return q
    ax=np.abs(q[...,0]); lim=(NRW-.5*q[...,2])/.866; d=ax-lim; d=np.where(d>-.004,(d+.004)**2/(np.maximum(d,0)+.004)*.5+np.maximum(d,0)*.5,0); d=np.clip(d,0,.02)*ss(lo,hi,q[...,1])*ss(1.366,1.350,q[...,1])*ss(-.070,-.046,q[...,2])*(q[...,0]<0); q=q.copy(); q[...,0]-=np.sign(q[...,0])*d; return q
WZR=[-9.2,-9.3,-8.8,-8.4,-8.9,-10.2]      # 右の離れた束の奥行き。横から見て、長い線の続きに見える所
LWZ=[-6.0,-5.9,-6.1,-6.5,-6.7,-6.9,-7.3,-7.0]
WZ_=lambda y,sg=-1:PC(YB[::-1],[z_+.5 for _,z_ in (_B4 if sg<0 else _L4)][::-1])(y)
HEMP=[(-10.0,116.9,1),(-10.5,117.95),(-10.8,118.95),(-11.03,119.85),(-11.13,120.7),(-11.08,121.5),(-10.95,122.2,1),(-10.72,121.3),(-10.3,120.35),(-9.7,119.4),(-8.7,118.2),(-7.5,117.2),(-6.75,116.65),(-5.95,115.85,1),(-6.5,116.7),(-6.9,117.6),(-7.2,118.7),(-7.36,119.8),(-7.38,121),(-7.3,122.3,1),(-7.08,121.0),(-6.6,119.6),(-5.9,118.4),(-5.0,117.3),(-4.1,116.5),(-3.3,116.0),(-2.75,115.65,1),(-3.4,116.4),(-3.9,117.4),(-4.25,118.5),(-4.5,119.8),(-4.62,121),(-4.65,122.0,1),
 (-4.43,120.5),(-4.0,119.2),(-3.3,118),(-2.4,117),(-1.5,116.1),(-.7,115.35,1),(-1.1,115.9),(-1.5,116.8),(-1.97,118.0,1),(-1.5,117.0),(-.9,116.0),(-.45,115.3),(-.3,114.8),(-.4,114.15,1),(.1,114.7),(.6,115.3),(1.1,116.1),(1.6,117.0),(2.07,118.3,1),(1.7,116.9),(1.35,116.0),(1.0,115.35,1),(1.8,115.9),(2.7,116.9),(3.4,118),(3.9,119.2),(4.25,120.4),(4.5,122.0,1),(4.46,120.6),(4.3,119.2),(4.05,118),(3.7,116.9),(3.2,116.0),(2.65,115.35,1),
 (3.7,115.8),(4.9,116.6),(5.9,117.8),(6.6,119),(7.0,120.1),(7.25,121.2),(7.38,122.4,1),(7.41,120.9),(7.3,119.3),(7.1,118.1),(6.75,117.0),(6.05,115.9,1),(7.2,116.8),(8.2,117.6),(9.2,118.7),(9.9,119.9),(10.3,120.8),(10.55,121.6),(10.72,122.4,1),(10.9,121.6),(10.95,120.7),(10.9,119.8),(10.78,118.75),(10.5,117.9),(10.0,116.9,1)]
def back():
    SB=SC
    S=[]; gb_,GP,GZ=back_guides(); db=gb_[1]
    def sp0(p,b):
        p,b=np.broadcast_arrays(np.asarray(p,float),np.asarray(b,float)); b=np.clip(b,0,Stot); w=_CP(np.clip(p,-1,1)); w=w+_CP(np.clip(p,-1,1),1)*(p-np.clip(p,-1,1))[...,None]; i=np.clip(b/db,0,998.999); j=i.astype(int); t=i-j; y=Ys(b)
        z=(GZ[j]*(1-t)[...,None]+GZ[j+1]*t[...,None]); a=np.abs((z[...,6:]*0).sum(-1)); ap=np.abs(p); eR=z[...,0]; eL=z[...,12]; a=np.pi-(np.pi-np.where(p<0,-eR,eL))*ap; sg=np.where(p<0,-1.,1.); k=ss(1.475,1.435,y); up=envU(sg*a,b); up=out(up,under(np.minimum((aL3(b,p)-a)*.10,b-SB-.004)))
        q=((GP[j]*(1-t)[...,None,None]+GP[j+1]*t[...,None,None])*w[...,None]).sum(-2); q=up*(1-k)[...,None]+q*k[...,None]; q[...,1]=np.where(k>=1,y,up[...,1]*(1-k)+y*k); return q
    # 横髪の下へ入る所は、横髪より 2.5mm 以上内側に沈める
    gu=np.linspace(0,1.,41); gy=np.linspace(1.352,1.478,73); gp=np.linspace(.45,1.,56); ax_=lambda q:np.stack([q[...,0],0*q[...,0],q[...,2]+.01],-1); gg_=[]
    for sd in(-1,1):
        Q=sheet_()[0](sd*(AG[5]-1.5+(aR_-AG[5]+1.8)*gu[None].repeat(121,0)),sY(np.linspace(1.484,1.340,121))[:,None].repeat(41,1))*[sd,1,1]; bv=bvh(Q.reshape(-1,3),grid_tris(121,41))
        P_=sp0(sd*gp[None].repeat(73,0),sY(gy)[:,None].repeat(56,1)); P_=P_*[sd,1,1]; v_=ax_(P_); r_=np.linalg.norm(v_,axis=-1); v_=v_/r_[...,None]; g=np.zeros((73,56))
        for i in range(73):
            for j in range(56):
                h=bv.ray_cast(Vector((0,P_[i,j,1],-.01)),Vector(v_[i,j]),.3)
                if h[0] is not None: g[i,j]=max(0,r_[i,j]-(h[3]-.0032))
        g=np.minimum(g,.02); g=np.maximum(g,nd.maximum_filter(g,(5,5))*.97); g=nd.gaussian_filter(g,(3.2,2.0),mode='nearest')*ss(1.476,1.464,gy)[:,None]*ss(1.353,1.360,gy)[:,None]; gg_.append((lambda S_:(lambda K:np.maximum(S_.ev(K[...,0],K[...,1]),0)))(__import__('scipy.interpolate',fromlist=['x']).RectBivariateSpline(gy,gp,nd.gaussian_filter(g,(2.2,1.6),mode='nearest'),kx=3,ky=3)))
    CZY=PC([113.5,115,116,117,118.5,121,124,150],[2.6,2.05,1.55,1.05,.45,.08,0,0] if _os.environ.get('CZ','1')=='1' else [3.9,3.2,2.2,1.2,.35,.05,0,0]); CZM=PC([113.5,115,116,117,118.5,121,124,150],[3.4,2.9,2.4,1.9,1.2,.45,0,0] if _os.environ.get('CZ','1')=='1' else [3.0,2.6,2.2,1.75,1.1,.45,0,0])
    def czl(p,q): a=np.abs(p); m=ss(.18,.42,a)*(1-ss(.55,.72,a)); c=1-ss(.18,.42,a); Y=np.clip(q[...,1]*100,113.5,150); q=q.copy(); q[...,2]+=.01*(CZY(Y)*c+CZM(Y)*m+PC([113.5,115,116,117,118.5,120.5,150],[1.5,1.3,1.1,.8,.4,0,0])(Y)*ss(.36,.46,a)*(1-ss(.60,.72,a))); return q
    def nar(q): q=q.copy(); q[...,0]-=np.sign(q[...,0])*.007*ss(1.348,1.356,q[...,1])*ss(1.384,1.372,q[...,1])*ss(-.050,-.036,q[...,2])*(q[...,0]<0); q[...,0]-=.0024*(1-RB)*np.exp(-((q[...,1]-1.396)/.013)**2)*ss(-.004,-.020,q[...,2])*ss(-.112,-.09,q[...,2])*ss(-.09,-.105,q[...,0]); m_=(q[...,1]>1.5085)&(q[...,1]<1.5150)&(q[...,2]>.03)&(np.abs(q[...,0])<.0024); q[...,0]=np.where(m_,0,q[...,0]); return nar_(q,1.312,1.330)      # 斜め後ろから見て耳が隠れないように、耳の後ろの縁を内へ寄せる
    # 斜め前(30度)から見た外形を、上の土台と耳の横の断面の間でなめらかな1本の弧にする
    _KD={}
    for sd in(-1,1):
        yk=np.arange(1.30,1.601,.005); n_=np.array([sd*.866,0,-.5]); pk=np.linspace(.35,1,131)
        bk=np.array([sY(v) for v in yk]); Q=sp0(sd*pk[None].repeat(len(yk),0),bk[:,None].repeat(131,1))@n_; h=Q.max(1); p0=pk[Q.argmax(1)]
        hf=PC(np.arange(1.36,1.485,.01),np.array([130.8,129.8,128.2,126.5,124.7,122.5,119.9,116.7,112.9,108.7,103.9,98.2,91.3])/1000)(np.clip(yk,1.36,1.48)); m_=ss(1.36,1.38,yk)*(1-ss(1.465,1.48,yk)); d_=np.zeros(len(yk)); pc=nd.gaussian_filter1d(p0,4); W=np.exp(-((pk[None]-pc[:,None])/np.where(pk[None]>pc[:,None],.11,.18))**2)
        for _ in range(30): d_+=.7*(hf-(Q+d_[:,None]*W).max(1))*m_
        d_=nd.gaussian_filter1d(d_,1.); _KD[sd]=(PC(yk,d_),PC(yk,pc))
        if _os.environ.get('KDP'): print(sd); [print('%.3f h %.1f -> %.1f  d %.1f p %.2f'%(a*100,b*1000,c*1000,(c-b)*1000,e)) for a,b,c,e in zip(yk[12:37],h[12:37],(Q+d_[:,None]*W).max(1)[12:37],pc[12:37])]
    _XT=PC([115,117,118,119,120,121.4,122.5,124,126,130],[9.0,9.4,10.1,10.7,11.2,11.65,11.8,11.9,11.9,11.9])
    # 25周目: 耳の上の後ろ髪を、左右(X)だけに引っこめて、横髪の下の層にする。真横の見え方は変わらない。斜め前で線と影が耳の幅に収まり、正面では横髪の裏に隠れる
    _DV=PC([134,136,138,140,142,144,146,148],[8.1,8.3,8.55,8.85,9.25,9.75,10.2,10.5]); _DZ=PC([134,137,139,141,143,146,148],[-3.0,-2.9,-2.6,-2.1,-1.7,-1.4,-1.2])
    _DB=[lambda y:0*y]; _ZC=PC([138,142,144,146,148,149.5],[-4.5,-4.2,-3.4,-2.6,-1.8,-1.4])      # 押しこんで細くなった分を戻し、正面と後ろから見た輪郭を変えない(量は下で計算する)
    DZE=float(_os.environ.get('DZE','4.7'))
    def dent(P):
        x,y,z=P[...,0],P[...,1]*100,P[...,2]*100; a=np.abs(x)*100; yc=np.clip(y,134,148); v=_DV(yc); z0=_DZ(yc); t=np.clip((z0-z)/(z0+DZE),0,1); h=t*t*(3-2*t)*.5+t*.5; d=a-(v+(11.35-v)*h-.12*np.clip(z-z0,0,4))
        d=.5*(d+np.sqrt(d*d+.03))*ss(148,145.2,y)*ss(135.5,138,y)*ss(-DZE-.5,-DZE+.6,z); d=np.minimum(d,np.maximum(a-6,0)); d=d-_DB[0](np.clip(y,137,149.5))*np.exp(-((z-_ZC(np.clip(y,138,149.5)))/1.3)**2); Q=P.copy(); Q[...,0]=np.sign(x)*(a-d)/100; return Q
    _SM={}
    def sp(p,b):      # 横の面の、段ごとの細かい波をならす。面の波は、斜め前で線と影の縁がぎざぎざに見える元になる
        q=dent(sp_(p,b)) if _os.environ.get('DENT','1')=='1' else sp_(p,b)
        if HEM!='B': return q
        gy=np.arange(1.195,1.475,.0008); gp=np.linspace(.74,1.,40)
        if not _SM:
            for sg in(-1,1):
                G=dent(sp_(sg*gp[None].repeat(len(gy),0),sY(gy)[:,None].repeat(40,1))); H=nd.gaussian_filter(G,(6.,1.2,0),mode='nearest'); D_=(H-G)*(ss(.77,.84,gp)[None]*ss(1.212,1.232,gy)[:,None]*ss(1.462,1.440,gy)[:,None])[...,None]; D_[...,1]=0; print('面の波 mm 最大',np.round(np.abs(D_).max((0,1))*1e3,2).tolist(),'平均',np.round(np.abs(D_[60:300,15:]).mean((0,1))*1e3,2).tolist())
                _SM[sg]=[__import__('scipy.interpolate',fromlist=['x']).RectBivariateSpline(gy,gp,D_[...,c],kx=1,ky=1) for c in(0,2)]
        p_=np.broadcast_to(np.asarray(p,float),q.shape[:-1]); y=q[...,1]; a_=np.abs(p_); m=(a_>.77)&(y>1.21)&(y<1.465)
        if np.any(m):
            q=q.copy(); K=[np.clip(y,gy[0],gy[-1]),np.clip(a_,.74,1)]
            for c,i in((0,0),(2,1)): q[...,c]=q[...,c]+np.where(m,np.where(p_<0,_SM[-1][i].ev(*K),_SM[1][i].ev(*K)),0)
        return q
    def sp_(p,b):
        q=sp0(p,b); p_=np.broadcast_to(np.asarray(p,float),q.shape[:-1]); q=czl(p_,q); y=q[...,1]
        if HB:
            for sd in(-1,1): yk_=np.clip(y,1.301,1.599); a_=np.abs(p_)-_KD[sd][1](yk_); d_=_KD[sd][0](yk_)*np.exp(-(a_/np.where(a_>0,.11,.18))**2)*(p_*sd>0); q=q+d_[...,None]*np.array([sd*.866,0,-.5])
        if HB: a_=np.abs(p_); t_=np.minimum(_XT(np.clip(y*100,115,130))/100,(.0195-.81*q[...,2])/.59); ax_n=np.abs(q[...,0]); k_=ss(1.265,1.238,y)*ss(.74,.86,a_); q=q.copy(); q[...,0]=np.where(p_<0,-1,1)*(ax_n+np.maximum(t_-ax_n,0)*k_)      # すその横の房の前半分を内へ巻かない(後ろから、すき間に裏が見える)
        m=(np.abs(p_)>.45)&(y>1.352)&(y<1.478)
        if not np.any(m): return nar(q)
        K=np.stack([np.clip(y,1.352,1.478),np.clip(np.abs(p_),.45,1)],-1); g=np.where(m,np.where(p_<0,gg_[0](K),gg_[1](K)),0); v=ax_(q); return nar(q-v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)*g[...,None])
    gy_=np.arange(1.365,1.4951,.004); G_=np.stack([sp_(sg_*np.linspace(.45,1.,90)[None].repeat(len(gy_),0),sY(gy_)[:,None].repeat(90,1)) for sg_ in(-1,1)]); H0_=np.abs(G_[...,0]).max(2).mean(0)*100; A_=0*gy_
    for _ in range(25): _DB[0]=(lambda y,A=A_.copy():np.interp(y,gy_*100,A)); A_=A_+.8*(H0_-np.abs(dent(G_)[...,0]).max(2).mean(0)*100); A_=np.clip(nd.gaussian_filter1d(A_,1.),0,.8)
    _DB[0]=(lambda y,f_=PC(gy_*100,A_):f_(y)); print('輪郭を戻す量',A_.round(2).tolist(),'残り mm',np.abs(H0_*10-np.abs(dent(G_)[...,0]).max(2).mean(0)*1000).max().round(2))
    pp=np.linspace(0,1,401)
    def fx(X,y):
        """後ろの絵の X(キャラの左が負) -> p"""
        q=sp(pp,np.full(401,sY(y/100)))[:,0]; i=int(np.argmax(q)); return (-1 if X>0 else 1)*float(np.interp(abs(X)/100,q[:i+1],pp[:i+1]))
    fz=lambda z,y:float(np.interp(z,sp(pp,np.full(401,sY(y/100)))[:,2]*100,pp))
    fzR=lambda z,y:float(np.interp(z,sp(-pp,np.full(401,sY(y/100)))[:,2]*100,pp))
    B=lambda L:[(fx(*p) if len(p)<3 else p[2] if p[0]==0 or abs(p[0])>1.01 else p[0],float(sY(p[1]/100))) for p in L]
    # すそ(後ろの絵の座標): 谷と毛先
    HV=[(0,123.6,1.),(-10.95,124.3),(-7.5,121.7),(-4.65,121.5),(-1.95,118.4),(1.95,118.7),(4.5,121.6),(7.35,121.7),(10.72,124.3),(0,123.6,-1.)]
    HT=[(-9.7,117.45),(-6.15,116.2),(-3.0,115.75),(-.3,115.0),(.95,115.4),(2.8,115.45),(6.1,116.2),(9.75,117.4)]
    def lb(a,le,re,b,t): return (B([a]+le+[t]),B([b]+re+[t]))
    L_=[lb(HV[0],[(fz(-5.75,121.6),121.6,1),(fz(-7.0,120.4),120.4,1),(fz(-8.1,119.1),119.1,1),(fz(-9.0,118.0),118.0,1)],[(-11.2,121.4),(-11.0,119.9),(fz(-10.9,118.5),118.5,1)],HV[1],(fz(-9.9,117.1),117.1,1)),
        lb(HV[1],[(-10.3,120.3),(-8.9,118.3),(-7.4,117.0)],[(-7.4,120.0),(-6.95,117.9)],HV[2],HT[1]),
        lb(HV[2],[(-6.9,120.2),(-5.4,117.4)],[(-4.6,120.1),(-3.95,117.5)],HV[3],HT[2]),
        lb(HV[3],[(-4.05,120.0),(-2.9,117.3),(-1.6,116.0)],[(-1.8,117.4),(-1.4,116.4)],HV[4],(-.85,115.5)),
        lb(HV[4],[(-1.4,117.3),(-.7,115.9)],[(1.5,117.3),(.75,115.9)],HV[5],HT[3]),
        lb(HV[5],[(1.85,117.4),(1.5,116.4)],[(4.05,120.2),(2.95,117.5),(1.85,116.0)],HV[6],HT[4]),
        lb(HV[6],[(4.45,120.2),(3.8,117.6)],[(6.75,120.2),(5.2,117.3)],HV[7],HT[5]),
        lb(HV[7],[(7.25,120.2),(6.95,118.0)],[(10.35,121.3),(9.6,119.9),(8.2,118.4)],HV[8],HT[6]),
        lb(HV[8],[(10.85,121.4),(10.75,119.9),(-fzR(-10.9,118.5),118.5,1)],[(-fzR(-5.75,121.6),121.6,1),(-fzR(-7.0,120.4),120.4,1),(-fzR(-8.1,119.1),119.1,1),(-fzR(-9.0,118.0),118.0,1)],HV[9],(-fzR(-9.9,117.1),117.1,1))]
    if _os.environ.get('LBP'):
        for y_ in(125,124,122.5,121.4,120,119,118): print(y_,' '.join('%.2f:(%.1f,%.1f)'%(p_,*(sp(-p_,sY(y_/100))[[0,2]]*100)) for p_ in np.arange(.5,1.01,.05)))
        for k_ in(0,1): print(k_,[[(round(float(a_),3),round(float(Ys(b_))*100,1)) for a_,b_ in e_] for e_ in L_[k_]])
    if HEM=='B':      # 25周目の試し: なめらかな1枚の面を、絵のすその形に透明で切り抜く
        sd_=lambda f:[(1.,float(sY(1.243)))]+[(f(z,y),float(sY(y/100))) for z,y in((-4.5,123.5),(-5.6,122.85),(-6.6,122.3),(-7.5,121.7),(-8.3,120.8),(-8.95,119.6),(-9.4,118.4))]
        sd_=lambda f:[(1.,float(sY(1.225)))]+[(f(z,y),float(sY((y-d)/100))) for z,y,d in((-5.75,121.6,.9),(-7.0,120.4,.9),(-8.1,119.1,.8),(-9.0,118.0,.6))]; A_=np.array(sd_(fz)); Z_=np.array(sd_(fzR)); Z_=Z_*[-1,1]; hp=[]
        for c in cut(HEMP): hp.append(np.array(B([tuple(v) for v in (spl(np.array(c,float),14) if len(c)>2 else np.linspace(c[0],c[1],6))]))[:-1])
        hp=np.concatenate(hp+[np.array(B([HEMP[-1][:2]]))]); sm_=lambda q:np.asarray(spl(q,40)); L0=sm_(np.vstack([A_,hp[:1]]))[:-1]; R0=sm_(np.vstack([hp[-1:],Z_[::-1]]))[1:]; hm_=hp.copy(); hp=np.vstack([L0,hp,R0])
        q0_=np.linspace(.7,1,41); pg_=np.r_[-q0_[::-1],np.linspace(-.7,.7,36)[1:-1],q0_]; NC_=len(pg_)-1; yb_=np.array([Ys(hp[np.abs(hp[:,0]-v)<.05,1]).min() if (np.abs(hp[:,0]-v)<.05).any() else 1.2 for v in pg_])-.004; yb_=np.array([yb_[np.abs(pg_-v)<.037].min() for v in pg_])
        for f,sg in((fz,1),(fzR,-1)):
            e_=np.array([(1.,123.6)]+[(f(z,y),y) for z,y in((-5.75,121.6),(-7.0,120.4),(-8.1,119.1),(-9.0,118.0),(-9.9,117.1))]); print('横の縁',np.round(e_,3).tolist()); o_=np.argsort(e_[:,0]); m_=pg_*sg>=e_[:,0].min(); yb_[m_]=PC(e_[o_,0],e_[o_,1]/100)(pg_[m_]*sg)
        yb_=np.min(yb_[None]+.10*np.abs(pg_[:,None]-pg_[None]),1)      # すその格子を横の縁で急に持ち上げない(四角がつぶれて、描いた境目がぎざぎざになる)。余りは透明で切れる
        L_=[(None,None)]*NC_
    V=[(v,float(sY(y_))) for v,y_ in zip(pg_[::-1],yb_[::-1])] if HEM=='B' else [l[0][0] for l in L_]+[L_[-1][1][0]]; ys=[1.355,1.29,1.225]; nm=['hair_back3R','hair_back2R','hair_back1R','hair_backC','hair_back1L','hair_back2L','hair_back3L']; ca=np.radians([-78,-52,-24,0,24,52,78])
    wf=lambda p:wblend(p,[(w,b,ys) for w,b in zip(part_u(np.arctan2(p[0],-(p[2]+.02)),ca),nm)])
    n=68; ubr=np.interp(np.linspace(0,1,n+1),[0,.03,.22,.42,.72,1],[0,.012,.205,.47,.74,1])
    S.append(Loft('shell',sp,.0,lambda b:0*b+1,lambda b:0*b-1,V,L_,[1]*NC_ if HEM=='B' else [10,6,6,5,5,5,6,6,10],n,[1]*NC_ if HEM=='B' else [10,8,8,7,7,7,8,8,10],lambda D:.0035-.0029*ss(1.252,1.236,Ys(D[:,1]))*ss(.60,.68,np.abs(D[:,0])),wf,lambda D:(1-(1-.62*ss(1.434,1.405,Ys(D[:,1])))*ss(.93,1.,np.abs(D[:,0]))*ss(1.372,1.385,Ys(D[:,1])))*ss(.002,.014,D[:,1])*(1-(ss(.76,.82,-D[:,0])*ss(1.335,1.345,Ys(D[:,1]))*ss(1.415,1.400,Ys(D[:,1]))))*(1-.6*ss(.95,.985,np.abs(D[:,0]))*ss(1.33,1.322,Ys(D[:,1]))*ss(1.228,1.24,Ys(D[:,1])))*(1-(.78 if HB else .62)*ss(.66,.54,np.abs(D[:,0]))*ss(1.240,1.222,Ys(D[:,1])))*(1-(0 if HB else .99)*ss(.93,.965,D[:,0])*ss(1.275,1.265,Ys(D[:,1])))*(1-ss(.93,.97,np.abs(D[:,0]))*ss(1.326,1.334,Ys(D[:,1]))),itop=lambda D:np.where(np.abs(D[:,0])>.76,1.475,1.415),seam=lambda d:abs(d[0])>.999 and Ys(d[1])>1.430,fade=lambda y:ss(1.425,1.40,y),edge=.008,ub=ubr,keep=(lambda D:np.where(np.abs(D[:,0])>.76,1.425,1.385),.012)))
    if HEM=='B':
        def shin_(p,b,e=.012,f=.0015):      # 面の向きにそって1.4mm内側。中心からの向きだと、前の縁の近くで表へ突き抜ける
            p,b=np.broadcast_arrays(np.asarray(p,float),np.asarray(b,float)); g=np.cross(sp(np.minimum(p+e,1),b)-sp(np.maximum(p-e,-1),b),sp(p,b+f)-sp(p,b-f)); return sp(p,b)-nz(g)*.0014*sg_
        S[0].edg=[(sg,[(float(q[2])*100,float(q[1])*100) for q in sp(np.array([1.*sg]*5+[f(z,y)*1. for z,y in((-5.75,121.6),(-7.0,120.4),(-8.1,119.1),(-9.0,118.0),(-9.9,117.1))]),sY(np.array([130.5,129,127,125,123.6,121.6,120.4,119.1,118.0,117.1])/100))]) for sg,f in((1,fz),(-1,fzR))]; print('縁',np.round(S[0].edg[0][1],1).tolist()); global EDG; EDG=S[0].edg
        o3_=S[0].olf; S[0].olf=lambda D:o3_(D)*(1-ss(.82,.87,np.abs(D[:,0]))*ss(1.262,1.252,Ys(D[:,1])))
        g_=np.cross(sp(.05,.2)-sp(-.05,.2),sp(0.,.21)-sp(0.,.19)); sg_=-1. if g_[2]>0 else 1.; print('内の面の向き',sg_)
        S[0].cut=hp; s0=S[0]; o1=wf; c_=s0.Po[s0.T][:,:,1].min(1); s0.iny=1.275; hq_=[np.array([(sg*f(z,y),float(sY(y/100))) for z,y in spl(np.array([(-3.62,127.2),(-4.35,125.95),(-5.15,124.5),(-6.05,123.2)],float),14)[:-1].tolist()+spl(np.array([(-6.05,123.2),(-5.1,123.65),(-4.35,124.4),(-3.95,125.5),(-3.62,127.2)],float),18)[:-1].tolist()]) for sg,f in((1,fz),(-1,fzR)) if _os.environ.get('HOLE')]; s0.hole=hq_; s0._hq=(lambda q:np.concatenate([q[i]+(q[i+1]-q[i])*np.linspace(0,1,8,endpoint=False)[:,None] for i in range(len(q)-1)]))(s0.q(hm_)); s0._ht=cKDTree(np.vstack([s0._hq]+[s0.q(h) for h in hq_])); pg0=np.vstack([s0.q(hp),s0.q(np.array([[-4,hp[-1,1]],[-4,0],[4,0],[4,hp[0,1]]]))]); s0.inn=lambda D,q=s0.q,pg0=pg0,hs=[s0.q(h) for h in hq_]:(lambda Q:pip(Q[:,0],Q[:,1],pg0)&~np.any([pip(Q[:,0],Q[:,1],h) for h in hs],0))(q(D)); o2_=s0.olf; s0.olf=lambda D:o2_(D)*(lambda d,y:1-(1-ss(.001,.009,d))*ss(1.285,1.270,y))(s0._ht.query(s0.q(D))[0]*s0.inn(D),Ys(D[:,1])); s0.vt=s0.q(np.array(B([c[-1][:2] for c in cut(HEMP) if c[-1][1]>117.9])))      # 裏の面は、すその近くでは切り抜きつきの別の面にする
        i_=Loft('shin',shin_,float(sY(1.285)),lambda b:0*b+1,lambda b:0*b-1,V,L_,[1]*NC_,26,[1]*NC_,.0002,wf,lambda D:0*D[:,0],mid=0.); i_.cut=hp; i_.hole=hq_; i_.inn=lambda D,q=i_.q,pg0=np.vstack([i_.q(hp),i_.q(np.array([[-4,hp[-1,1]],[-4,0],[4,0],[4,hp[0,1]]]))]),hs=[i_.q(h) for h in hq_]:(lambda Q:pip(Q[:,0],Q[:,1],pg0)&~np.any([pip(Q[:,0],Q[:,1],h) for h in hs],0))(q(D)); i_.sv=S[0]; S.append(i_)
    if HEM=='B':
        WL=[]; hs_=[np.asarray(c,float)[:,:2] for c in cut(HEMP)]
        for sd,(I_,O_) in((-1,(hs_[-2],hs_[-1])),(1,(hs_[1],hs_[0]))):
            I_,O_=[(lambda q:q[np.argsort(q[:,1])])(np.asarray(spl(q,60))) for q in(I_,O_)]; ya=I_[-1,1]; rw=[]
            for y in np.linspace(ya-.02,118.2,18):
                X=np.interp(y,I_[:,1],I_[:,0]); a=sp(np.array([fx(X-np.sign(X)*.10,y)]),np.array([sY(y/100)]))[0]; Xo=np.interp(y,O_[:,1],O_[:,0]); b=sp(np.array([fx(Xo,y)]),np.array([sY(y/100)]))[0]; e=(b[2]+.006-a[2])*ss(118.1,119.6,y)+.002; rw.append([a+[0,0,.001+e*t] for t in(0,.5,1)])
            WL.append((-sd,np.array(rw)))
        S[0].wl=WL
        s_=S[0]; k=ss(.90,.93,np.abs(s_.D[:,0]))*ss(1.235,1.250,s_.Po[:,1])*ss(1.350,1.340,s_.Po[:,1]); g=np.sign(s_.Po[:,0]); n_=s_.Nr.copy(); n_[:,0]=np.where(n_[:,0]*g<.05,.05*g,n_[:,0]); s_.Nr[:]=nz(s_.Nr*(1-k[:,None])+nz(n_)*k[:,None]); print('前の縁の線の向き',int((k>.5).sum()))      # 前の縁の輪郭線は前へだけふくらませる: 横から見ると縁の線、正面からは見えない
        for s_ in(S[0],i_): k=ss(1.275,1.245,s_.Po[:,1])*ss(.86,.78,np.abs(s_.D[:,0])); s_.No[:,1]*=1-.8*k; s_.No[:]=nz(s_.No); s_.Nr[:]=nz(s_.Nr*(1-k[:,None])+s_.No*k[:,None])
    def sm_z(y): return sp(pp,np.full(401,sY(y)))[:,2]
    _zy=np.linspace(1.12,1.50,150); _zt=np.array([np.maximum.accumulate(sm_z(y)) for y in _zy])
    def line(L,n=160,sg=.035):
        '''横の絵の (z,y)cm の曲線 -> (p,長さ)。なめらかに'''
        c=spl(np.array(L,float),n) if len(L)>2 else np.linspace(L[0],L[1],n); c=np.asarray(c)/100; q=np.array([np.interp(z,_zt[int(np.clip((y-1.12)/.38*149+.5,0,149))]+np.arange(401)*1e-9,pp) for z,y in c]); m=n//2; q=nd.gaussian_filter1d(np.r_[2*q[0]-q[1:m][::-1],q,2*q[-1]-q[-m:-1][::-1]],n*sg)[m-1:m-1+n]; return np.stack([q,sY(c[:,1])],1)
    S[0].line=line
    def xsh(sg,y,z): q=sp(sg*np.linspace(0,1,401),np.full(401,float(sY(y/100)))); return float(np.interp(z/100,np.maximum.accumulate(q[:,2])+np.arange(401)*1e-9,np.abs(q[:,0])))*100   # 後ろ髪の面の x
    # 外へ離れた細い束
    for sg,c in((1,'R'),(-1,'L')):      # 体の束の上に重なって生え、下で離れる。正面の絵の内と外の線の間
        L3=lambda k:np.abs(np.array(HLN.L[k][0],float)); yq=np.array([134.4,133.6,132.8,132,131,130,129,128,127,126,125,124,123,122,121,120.2]); iy=lambda q,y:np.interp(-y,-q[:,1],q[:,0]) if y>=q[-1,1] else q[-1,0]+(q[-1,1]-y)*(q[-2,0]-q[-1,0])/(q[-2,1]-q[-1,1])*-1
        wo=L3('W'+c+'o'); w1=L3('W'+c); w2=L3('W'+c+'i'); wi=np.vstack([w1[:-1],w2]); xo=np.array([iy(wo,y) for y in yq])-.075-np.interp(yq,[132,134.4],[0,.34]); xi=np.array([iy(wi,y) if y<w1[0,1] else w1[0,0] for y in yq])+.07; xi=np.minimum(xi,xo-.12)
        q=[sp(sg*pp,np.full(401,float(sY(y/100)))) for y in yq]; mx=np.array([100*np.abs(v[:,0]).max() for v in q]); mz=np.array([100*v[int(np.argmax(np.abs(v[:,0]))),2] for v in q]); mz=nd.gaussian_filter1d(mz,1.5,mode='nearest')
        zc=WZ_(yq,sg); k=ss(131.6,133.8,yq); xo=xo*(1-k)+np.minimum(xo,mx-.55)*k; xi=np.where(yq>130.5,np.minimum(xi,xo-.35+.2*k),xi); zq=WZ_(yq,sg); xm=np.array([xsh(sg,y,z) for y,z in zip(yq,zq-(.75 if sg>0 else 0))]); k5=ss(132.2,133.4,yq); xo=xo*(1-k5)+np.minimum(xo,xm-.5-.25*ss(133,134.4,yq))*k5; xi=xi*(1-k5)+np.minimum(xi,xm-.7)*k5; w_=np.interp(-yq,[-134.4,-133,-131,-129,-124,-120.2],[.05,.2,.7,.8,.5,.0])
        w_=w_*.12; E2=[np.stack([xo,yq,zc+w_*.35],1),np.stack([xi,yq,zc-w_*.65],1)]; tt=np.linspace(0,1,len(yq)); yc=next((v for v in np.linspace(134,130,81) if np.interp(-v,-yq,xo)>np.interp(-v,-yq,mx)+.02),132.6); tv=lambda v:float(np.interp(-v,-yq,tt))
        c1,c2=CS(tt,cm(E2[0])),CS(tt,cm(E2[1])); wp=lambda u,b,sg=sg,c1=c1,c2=c2:(lambda u_,b_:(c1(b_)*(1-u_)+c2(b_)*u_)*[sg,1,1])(np.clip(u,-.06,1.06)[...,None],np.clip(b,0,1))
        S.append(Loft('wisp',wp,0.,lambda b:0*b,lambda b:0*b+1,[(0,.2),(1,.2)],[([(0,.2),(0,.6),(0,1)],[(1,.2),(1,.6),(1,1)])],[2],5,[15],.0004,lambda p,sg=sg:wblend(p,[(1.,'hair_back3'+('L' if sg>0 else 'R'),ys)]),lambda D,a=tv(yc+.3),b=tv(yc-.7),sg=sg:np.where(D[:,0]<.5,ss(a,b,D[:,1]),.75*ss(tv(131.5),tv(130),D[:,1]))*np.clip(np.abs(2*D[:,0]-1)*1.3-.3,0,1)*.9,mid=.5,edge=.003,lens=.0002,two=True))
    ch={}
    for n_,a in(('hair_backC',180),('hair_back1L',156),('hair_back2L',128),('hair_back3L',102),('hair_back1R',-156),('hair_back2R',-128),('hair_back3R',-102)): ch[n_]=np.array([env(np.radians(a),sY(y)) for y in ys])
    return S,{},[],ch
LIN.update(sheet=(22,4,-1.,float(sY(1.468)),.10),shell=(72,20,-1.,float(sY(1.436)),0.))
# ---- 絵(テクスチャ)。影と光の形は絵から取り出したもの(hairpaint.npz: 170..255 を3倍, 4000px/m, 中心 x=0,y=1.33) ----
_hp=None
def art(v,x,y):
    global _hp
    if _hp is None: d=np.load(__file__.replace('hair5.py','hairpaint.npz')); _hp={k:d[k].astype(np.float32)/255 if k[0]=='h' else d[k].astype(np.float32)/3+170 for k in d.files}
    return nd.map_coordinates(_hp[v],[(1.54-y)*4000-.5,(x+.17)*4000-.5],order=1,mode='nearest')
_sa=None
def sideart(z,y):
    '''真横の絵から取り出した影と線 (mksideart.py)。0..1 を返す'''
    global _sa
    if _sa is None: _sa=np.load(__file__.replace('hair5.py','sideart.npz'))
    c=[(float(_sa['Y0'])-y)*float(_sa['K'])-.5,(z-float(_sa['Z0']))*float(_sa['K'])-.5]
    return [nd.map_coordinates(_sa[k].astype(np.float32)/255,c,order=1,mode='nearest') for k in('sh','li')]
LK=1.3      # 22周目: 描いた線を、絵の線の量に合わせて太くする
def stroke(X,Y,p,wd,n=2400):
    wd=[v*LK for v in wd]
    q=spl(cm(p),n) if len(p)>2 else np.linspace(cm(p)[0],cm(p)[1],n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(wd)),wd)/100; D=np.full(X.shape,9.); s=(X>q[:,0].min()-.004)&(X<q[:,0].max()+.004)&(Y>q[:,1].min()-.004)&(Y<q[:,1].max()+.004)
    if s.any(): t=cKDTree(q); k=t.query(np.stack([X[s],Y[s]],1),k=3); D[s]=(k[0]-w[k[1]]/2).min(1)
    return D
_t=lambda L:[((X-622)/47.6,-1.5-(Y-385)/36) for X,Y in L]
F1=(.0,.09,.10,.02); F2=(.0,.055,.07); F3=(.0,.07,.08,.0)
FV2=(.01,.07,.09,.10)      # 谷へつながる線
LINES={
 'shell':[('b',[(1.0,150.8),(2.08,150.4),(3.2,149.1),(4.35,146.8),(4.9,144.5),(5.26,142.4)],(.02,.07,.09,.09,.08,.02)),('b',[(-1.06,150.5),(-2.27,149.45),(-3.4,147.75),(-4.1,145.85),(-4.6,143.65)],(.02,.07,.09,.08,.02)),('b',[(-3.2,150.0),(-2.3,150.62),(-1.3,150.85)],(.0,.07,.02)),
  ('b',[(3.2,138),(2.9,134),(2.2,130),(1.2,126.4),(.2,123.8),(-.45,122.1)],(.0,.08,.09,.09,.0)),('b',[(-3.2,138),(-2.9,134),(-2.3,130.6),(-1.4,127),(-.45,124.7)],(.0,.08,.09,.02)),('b',[(8.4,138.4),(8.6,135),(8.85,131.3)],F3),('b',[(-8.2,137.8),(-8.35,133),(-8.65,128.4)],F3),
  ('b',[(-7.55,124.8),(-7.45,123.5),(-7.3,122.25)] if HEM=='B' else [(-7.6,124.4),(-7.5,121.6)],FV2),('b',[(-10.6,127.4),(-10.82,124.5),(-10.95,122.15)],(.01,.06,.07,.09)) if HEM=='B' else ('b',[(-10.72,127.4),(-10.95,124.2)],FV2),('b',[(4.6,123.8),(4.5,121.95 if HEM=='B' else 121.5)],FV2),('b',[(7.45,124.0),(7.38,122.35) if HEM=='B' else (7.35,121.6)],FV2),('b',[(10.45,128.4),(10.62,125),(10.72,122.35)] if HEM=='B' else [(10.45,128.4),(10.72,124.0)],(.01,.06,.07,.09) if HEM=='B' else FV2),
  
  ('s',[(-12.1,129.1),(-13.1,126.6),(-13.55,124.8),(-13.5,122.6),(-12.7,119.7),(-11.9,117.4)],(.0,.07,.11,.13,.11,.05)),('s',[(-12.2,122),(-12.05,119.7),(-11.75,117.8)],(.0,.10,.08)),
  ('s',[(-3.3,127.9),(-3.8,126.2),(-4.9,124.3),(-6.4,122.6)],(.0,.07,.11,.05)),('s',[(-3.6,126.4),(-3.75,124.9),(-4.4,123.4)],(.0,.06,.0)),('s',[(-1.0,141.7),(-1.75,140.25),(-2.55,138.6)],(.0,.06,.06,.0)),('s',[(-1.1,139.9),(-1.8,138.8),(-2.55,137.7)],(.0,.05,.05,.0)),
  ('s',[(-4.3,140.6),(-4.6,137.3),(-4.95,134.4),(-5.55,131.4),(-6.4,128.5),(-7.5,125.6),(-8.6,122.8),(-9.4,120.0),(-9.7,117.6)],(.0,.06,.09,.10,.11,.12,.12,.12,.07))],
 'sheet_':[('r',[(5.85,148.4),(5.15,146.8),(4.62,145.2),(4.2,143.5),(3.95,142),(3.75,140.4),(3.6,138.9)],(.0,.02,.035,.04,.04,.035,.02))]}
RSH=[[(6.2,148.2,1),(5.55,146),(5.1,144),(4.65,142),(4.1,139.8,1),(3.8,141.5),(4.1,143.3),(4.5,145.2),(5.0,146.8),(5.8,148.3,1),(6.2,148.2,1)]]   # 真横から見た、前髪と横髪の境の影(キャラの右だけ)
# 横から見た影(1)と、影の中の明るい筋(0)。(z,y)、角は第3要素
LSS=[[(.15,132.5,1),(.35,130),(.95,127),(1.8,124.3),(2.7,122.0,1),(1.35,124.5),(.65,127.2),(.25,130),(.15,132.5,1)],[(2.2,131.2,1),(2.5,128),(3.2,125.5),(4.3,122.8,1),(3.1,126.5),(2.65,129),(2.2,131.2,1)]]
BSS=[[(5.4,144.7,1),(4.75,143),(4.2,141.5),(3.85,140.3),(3.5,139),(3.0,136,1),(4.9,137.6),(6.1,139.6),(6.9,143.3,1),(6.5,141.8),(5.6,140.3),(4.7,139.35),(4.2,139.0,1),(4.25,140.3),(4.6,142),(5.05,143.6),(5.4,144.7,1)],[(6.2,148.2,1),(5.5,146.2),(5.0,144.6),(4.4,142.8),(3.9,141.2,1),(3.4,140.6),(3.9,143),(4.6,146),(5.7,148.3,1),(6.2,148.2,1)],[(8.1,146.0,1),(8.2,143.8),(9.1,140.6),(9.1,137.5,1),(9.75,138.0,1),(9.4,141),(8.7,143.6),(8.1,146.0,1)]]
LSH=[[(8.45,134.6,1),(8.42,132.4),(8.3,130.2),(7.95,127.6,1),(8.12,130.2),(8.1,131.6),(8.05,132.8,1),(7.2,132.0,1),(7.8,133.3),(8.45,134.6,1)],[(9.28,127.2,1),(9.12,125.6),(8.8,124.4,1),(8.45,122.9),(7.9,121.3,1),(8.4,123.2),(8.95,125.3),(9.28,127.2,1)]]
# キャラの左側の耳の上の影 (z,y)
FQS=[[(7.55,144.2,1),(7.95,142.2),(8.4,139.6,1),(8.42,141.0),(8.32,142.6,1),(8.62,140.6),(8.85,138.4),(8.95,136.4,1),(6,136.2,1),(6,143.6,1),(7.55,144.2,1)]]
_sp=lambda L:[((q[0]/39.2-16),(141.5-q[1]/39.2),*q[2:]) for q in L]      # 横の絵の画素 -> (z,y)cm
SID2=[(1,[(-2.75,132.8,1),(-1.6,131.0),(-1.2,128.5),(-1.6,126.5),(-3.2,124.6,1),(-2.9,126.4),(-2.75,129.0),(-2.75,132.8,1)]),(1,[(-4.3,133.6,1),(-5.0,131),(-5.5,128.5),(-6.2,126.4),(-7.4,124.2),(-8.8,121.8),(-9.6,120.0,1),(-7.6,121.0),(-6.6,122.6),(-5.2,125),(-4.5,127.2),(-4.1,130),(-4.3,133.6,1)]),(1,[(-3.2,133.5,1),(-3.2,129.5),(-3.7,126.6),(-4.7,124.2,1),(-4.35,126.4),(-3.85,129.5),(-3.2,133.5,1)]),(0,[(-7.1,130.0,1),(-7.2,127.3),(-7.75,124.5),(-9.0,121.0,1),(-8.45,124.3),(-7.7,127.3),(-7.1,130.0,1)])]
SID3=[(1,[(-13.3,126.6,1),(-13.0,124.0),(-12.1,121.4,1),(-12.05,124.5),(-11.55,129.0,1),(-11.45,126.0),(-10.75,122.6,1),(-10.65,124.4),(-10.3,126.8,1),(-10.1,125.0),(-9.5,122.9,1),(-9.2,125.6),(-8.6,129.6),(-7.75,134.8,1),(-7.85,131.0),(-8.1,128.0),(-8.0,124.0,1),(-7.0,126.6),(-6.0,129.2),(-5.2,133.0,1),(-4.9,130.0),(-4.6,127.0),(-4.4,124.0,1),(-6.5,120.5),(-9.5,114,1),(-13.8,114,1),(-13.9,121),(-13.3,126.6,1)]),(0,[(-5.5,133.0,1),(-6.05,129.5),(-7.1,126),(-8.4,122.6),(-9.6,119.6,1),(-8.2,121.2),(-6.9,123.4),(-5.7,126),(-5.0,129.2),(-4.75,132.6,1),(-5.5,133.0,1)])]
# 斜め前から見た、耳の後ろの影 (u=.8704x-.4924z, y)
FQ2=[(0,[(8.05,134.4,1),(8.35,132),(8.75,130),(9.1,128),(9.42,125.9),(9.62,124.4,1),(9.85,126.2),(9.8,128.5),(9.6,130.5),(9.3,132.7),(9.1,134.6,1),(8.05,134.4,1)]),(0,[(8.75,125.6,1),(8.65,124),(8.8,121.5,1),(9.45,121.5,1),(9.1,123.4),(8.75,125.6,1)])]
EA_S=[[(-2.9,138.9,1),(-3.15,137.3),(-3.3,135.5),(-3.5,134.5,1),(.8,134.5,1),(.9,141),(.42,143.7,1),(.30,146,1),(.10,145.8,1),(-.35,144.4),(-.85,142.9),(-1.6,141.0),(-2.5,138.9,1),(-2.9,138.9,1)]]
EA_L=[([(-1.93,143.4),(-2.5,141.2),(-2.9,139),(-3.08,137.7)],(.0,.06,.085,.09),'t'),([(-2.90,139.0),(-3.05,138.0),(-3.15,137.0)],(.0,.05,.06),.95),([(-1.95,143.3),(-2.5,141.2),(-2.9,139),(-2.95,138.7)],(.0,.0,.0),'s'),([(-1.0,141.8),(-1.75,140.2),(-2.6,138.3)],(.0,.05,.0),.8),([(-.95,140.1),(-1.65,139.0),(-2.55,137.4)],(.02,.065,.03),.9),([(-.85,137.9),(-1.15,137.2)],(.03,.05),.9)]
if HEM=='B': EA_L=EA_L+[([(-4.4,140.5),(-4.75,137),(-5.05,134),(-5.7,130.2),(-6.9,127),(-7.75,125),(-8.9,122),(-9.5,119.7),(-9.8,118.1)],(.0,.045,.06,.075,.08,.075,.08,.07,.03),.95),([(-4.3,130.9),(-4.45,128.9),(-4.8,126.8),(-5.35,124.7)],(.0,.045,.05,.0),.9),([(-3.45,129.0),(-3.7,127.6),(-4.1,126.2),(-4.6,125.0)],(.0,.04,.045,.0),.9)]
FH=tb([(136,8.2),(134.5,8.7),(133.6,9.15),(132.6,9.7),(131.6,10.15),(130,10.65),(128.5,11.02),(127,11.36),(125.5,11.6),(124,11.70),(122.5,11.62),(121.5,11.42),(119,10.6)])
FI=tb([(136,9.0),(134,9.3),(131.5,9.62),(129,9.82),(127,9.82),(125.5,9.62),(124.6,9.36),(123.9,9.0)]); FJ=tb([(136,7.2),(134,7.7),(131.5,8.3),(129,8.75),(127,9.0),(125.5,9.12),(124.6,9.14),(123.9,9.1)])  # 正面では横髪に隠れる所の、明るい束(斜め前と真横から見える)
FZ=tb([(134,-5.05),(131,-5.0),(128.5,-5.15),(127,-5.3),(125.5,-5.65),(124,-6.15),(122.5,-6.8),(121,-7.6)])      # ここより前(z)が、正面を向いた面
FXL=[]
UB=tb([(134.8,8.9),(133.6,9.1),(132.6,9.32),(130.6,9.95),(128,10.6),(125.5,11.12),(123,11.4),(120,11.35),(116,11)])      # 斜め前から見た影の外の縁
FQL=[([(10.1,128.2),(10.35,126),(10.3,122.8)],(.0,.07,.07,.02)),([(10.9,132.0),(11.7,129.6),(12.5,127),(12.75,124.5),(12.6,122.2)],(.0,.06,.09,.09,.03))]
SIDE=[ (1,[(.35,146.2,1),(-.1,144.5),(-.6,142.9),(-1.05,141.6),(-1.8,140.1),(-2.5,138.7,1),(-2.75,137.2),(-3.1,135.7,1),(1.6,135.7,1),(2,141),(1.6,144),(.35,146.2,1)]),
 (1,[(-1.95,143.0,1),(-2.6,140.8),(-2.92,138.5),(-3.3,134.2,1),(-3.2,138.0),(-2.75,141),(-1.95,143.0,1)]),
 (1,[(-4.35,140.2,1),(-4.62,138),(-4.92,135),(-5.42,133),(-5.9,131.0,1),(-5.65,133.2),(-5.1,135.2),(-4.72,138),(-4.35,140.2,1)]),
 (1,_sp([(150,180,1),(163,225),(172,262,1),(192,190),(215,122,1),(205,215),(178,310),(130,440,1),(143,330),(150,180,1)])),
 (1,_sp([(175,460,1),(138,555),(126,650),(133,740),(147,798,1),(158,735),(178,660),(200,590),(230,512,1),(215,620),(208,725,1),(228,610),(262,440),(286,268,1),(282,400),(260,540),(242,640),(236,730,1),(254,640),(275,590,1),(268,690),(255,790),(240,900),(232,1000,1),(150,1000,1),(105,830),(93,740),(100,660),(128,560),(175,460,1)]))]
_top=[([(479,67),(530,125),(572,195),(596,265)],(.0,.06,.05,.0)),([(765,50),(712,120),(665,200),(628,305)],(.0,.06,.05,.0))]
TL=[(_t(p),w) for p,w in _top]
STAR=[[(540,250,1),(585,290),(622,350,1),(620,400),(608,443,1),(570,450,1),(502,425,1),(540,410),(580,408,1),(535,368,1),(560,368),(587,362,1),(575,310),(540,250,1)],[(710,268,1),(650,305),(625,350,1),(628,375),(650,398,1),(685,395,1),(690,375),(700,345,1),(655,355,1),(680,310),(710,268,1)],[(655,430,1),(670,400),(700,390),(752,408,1),(700,422),(655,430,1)]]
FLK=[(-7.0,145.6,143.5,.36),(-6.45,145.9,143.9,.32),(-5.95,145.3,144.2,.25),(-5.5,145.1,143.8,.2),(-3.05,145.4,143.4,.32),(-2.25,144.9,143.7,.22),(-1.65,144.7,144.0,.15),(1.9,144.8,143.9,.18),(2.45,145.2,143.7,.3),(2.95,145.5,143.2,.36),(3.42,145.0,143.9,.22),(5.7,145.1,144.1,.2),(6.2,145.7,144.0,.32),(6.75,145.9,143.7,.38),(7.25,145.5,144.3,.25)]
def flecks(x,y):
    m=np.zeros(x.shape)
    for c,a,b,w in FLK:
        s=np.clip((a/100-y)/((a-b)/100),0,1); wd=w/200*np.sin(np.pi*np.clip(s,0,1)**.7); m=np.maximum(m,sm(-.00012,.00012,wd-np.abs(x-c/100-.0015*(s-.5)))*((s>0)&(s<1)))
    return m
def pmask_(X,Y,pg,q=.00016):
    m=np.zeros(len(X)); bb=(X>pg[:,0].min()-.001)&(X<pg[:,0].max()+.001)&(Y>pg[:,1].min()-.001)&(Y<pg[:,1].max()+.001)
    if bb.any():
        c=np.r_[pg,pg[:1]]; n=np.maximum((np.linalg.norm(np.diff(c,axis=0),axis=1)/1.2e-4).astype(int),1); d=np.concatenate([c[i]+(c[i+1]-c[i])*np.linspace(0,1,k,endpoint=False)[:,None] for i,k in enumerate(n)]); r=cKDTree(d).query(np.stack([X[bb],Y[bb]],1))[0]; m[bb]=sm(-q,q,np.where(pip(X[bb],Y[bb],pg),r,-r))
    return m
def poly(L): return np.concatenate([spl(np.array(c,float),24)[:-1] if len(c)>2 else np.linspace(c[0],c[1],6)[:-1] for c in cut(L)])
# ---- 前の面の絵。正面の絵(x,y)と横の絵(z,y)から読んだ線と影。影は「片側がくっきり、反対側がぼける」帯で描く ----
def band(X,Y,p,wd,side,soft=.5,n=1200):
    """折れ線 p の片側(side=+1: 進む向きの左)に幅 wd(cm) の影。線の側はくっきり、外側は幅の soft 割合でぼける"""
    q=spl(cm(p),n) if len(p)>2 else np.linspace(cm(p)[0],cm(p)[1],n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(wd)),wd)/100; t=nz(np.gradient(q,axis=0)); o=np.zeros(len(X)); m=(X>q[:,0].min()-.012)&(X<q[:,0].max()+.012)&(Y>q[:,1].min()-.012)&(Y<q[:,1].max()+.012)
    if m.any():
        c=np.stack([X[m],Y[m]],1); d,k=cKDTree(q).query(c); v=c-q[k]; s=side*(t[k,0]*v[:,1]-t[k,1]*v[:,0]); al=np.abs((v*t[k]).sum(1)); wk=np.maximum(w[k],1e-6); o[m]=sm(-.0007,-.0004,s)*(1-sm(wk*(1-soft)-.0001,wk+.0001,d))*(al<.0006)
    return o
def soft_poly(X,Y,L,q=.00016): return pmask_(X,Y,poly(L)/100,q)
AL=[(-1.55,149.95),(-2.8,149.55),(-4.2,148.4),(-5.3,146.95),(-6.0,145.95),(-6.55,144.9),(-6.95,143.85),(-7.25,142.6),(-7.45,141),(-7.58,139.5),(-7.63,138),(-7.6,136.9),(-7.52,136.3)]
AR=[(1.55,149.95),(2.75,149.55),(4.1,148.45),(5.1,146.95),(5.75,145.9),(6.25,144.85),(6.65,143.8),(6.98,142.6),(7.25,141),(7.4,139.5),(7.48,138),(7.47,136.9),(7.44,136.3)]
# 面の中の線は絵から読んだもの(hairlines.L)。名前 -> 使う高さの下限
FLN={'AL':0,'AR':0,'OL':136.6,'OR':136.6,'EL':0,'ML':0,'BR':0,'CR':0,'DL':0,'SL':0,'MR':0,'BM':0,'MS':0,'2Rt':0,'2Lt':0,'4Rt':0}
# 境の線の内側の影の幅(mm): 上の筋 (y,幅)、下の2本目の筋 (y,外の縁)(y,内の縁)
BST=([137.4,138.6,140,142,143.8,145.4,146.8,148.4],[3.0,3.4,3.4,3.0,3.2,3.6,2.8,.0],[139.0,140.4,142.4,144.0,144.7],[7.,6.6,8.2,9.6,9.9],[139.0,140.4,142.4,144.0,144.7],[.0,3.4,5.6,8.4,9.8])
FB=[([(-1.6,149.8),(-2.4,149.67),(-3.3,149.2),(-4.2,148.35),(-4.8,147.6)],(.0,.24,.34,.18,.0),1,.45),([(1.4,149.8),(2.3,149.7),(3.2,149.2),(4.1,148.45),(4.7,147.62)],(.0,.24,.34,.20,.0),-1,.45)]
# 毛束の重なりの影: (多角形, 濃さ 0..1, 縁のぼけ cm)。絵の正面から読んだ形
FP=[([(.66,142.1,1),(.62,141.2),(.66,140.2),(.78,139.2),(.95,138.2,1),(1.02,139),(.92,139.8),(.8,141),(.66,142.1,1)],.8,.05),
 ([(1.45,143.3,1),(1.78,142.1),(2.0,141),(2.12,139.9),(2.0,138.9),(1.85,138.2,1),(1.6,139.4,1),(1.45,143.3,1)],.45,.07),
 ([(1.02,140.7,1),(1.24,139.4),(1.31,138.2),(1.3,137.4,1),(1.1,138.2),(1.0,139.5),(1.02,140.7,1)],.42,.06),
 ([(1.42,143.5,1),(1.33,142),(1.25,140.5),(1.24,139.2),(1.28,138.4,1),(1.45,138.6),(1.57,139.4,1),(1.68,139.0),(1.76,138.4,1),(1.92,139),(1.93,140),(1.8,141.3),(1.6,142.6),(1.42,143.5,1)],.85,.05),
 ([(2.45,144,1),(2.42,142.5),(2.32,141),(2.2,140,1),(2.42,140.5),(2.58,142),(2.62,143.5,1),(2.55,144.2),(2.45,144,1)],.35,.08),
 ([(2.62,144.3,1),(3.02,143.2),(3.4,142.05),(3.78,141.0,1),(3.4,141.6),(3.0,142.6),(2.66,143.4,1),(2.62,144.3,1)],.5,.07),
 ([(4.22,143,1),(4.36,141.6),(4.48,140.4),(4.7,139.3),(5.0,138.3,1),(4.85,139.3),(4.68,140.5),(4.52,141.6,1),(4.4,142.2),(4.22,143,1)],.5,.06),
 ([(4.26,143.4,1),(4.62,142.3),(5.12,141.25),(5.75,140.3),(6.35,139.55),(6.9,139.1,1),(6.82,139.9),(6.6,141.0),(6.32,142.05,1),(6.78,141.1),(7.15,140.0),(7.42,138.8,1),(7.5,136.3,1),(7.1,136.7),(6.5,137.8),(5.6,139.3),(4.5,141.6,1),(4.26,143.4,1)],1.,.045),
 ([(-5.38,143.9,1),(-5.75,142.9),(-6.2,141.7),(-6.75,140.4),(-7.15,139.5),(-7.45,138.85,1),(-7.68,138.6,1),(-7.62,136.3,1),(-7.2,136.9),(-6.4,139.4),(-5.75,141.5,1),(-5.6,142.6),(-5.38,143.9,1)],1.,.045),
 ([(-3.18,145.5,1),(-3.7,144.5),(-4.25,143.4),(-4.75,142.2),(-5.05,141.1),(-5.2,140,1),(-5.05,139.3),(-4.8,140.5),(-4.35,142),(-3.38,144.1,1),(-3.22,145),(-3.18,145.5,1)],.85,.05),
 ([(-4.9,141.5,1),(-5.25,140.2),(-5.38,138.9),(-5.33,137.9,1),(-5.05,139.3),(-4.8,140.5),(-4.9,141.5,1)],.45,.05),
 ([(-2.5,142,1),(-2.55,141),(-2.4,139.9),(-2.1,138.8,1),(-2.15,140.3),(-2.35,141.2),(-2.5,142,1)],.5,.05),
 ([(-2.32,141.7,1),(-1.85,140.5),(-1.3,139.45),(-.7,138.45),(-.1,137.78),(.45,137.2),(1.05,136.5,1),(.4,136.85),(-.25,137.3),(-.75,137.7),(-1.5,138.7),(-2.2,140.2,1),(-2.32,141.7,1)],.85,.06),
 ([(8.5,134.9,1),(8.35,133.4),(8.27,132),(8.13,130.6),(8.0,129.3),(7.86,127.9,1),(7.86,129.5),(7.93,131),(8.0,132.2),(8.02,133.95,1),(8.5,134.9,1)],.95,.03),([(8.0,133.9,1),(7.32,132.6,1),(7.42,132.0),(7.72,132.6),(8.0,133.3,1),(8.0,133.9,1)],.5,.09),
 ([(-8.55,134.9,1),(-8.48,133.5),(-8.42,132),(-8.3,130.5),(-8.15,129.2),(-7.98,127.9,1),(-8.07,129.4),(-8.13,131),(-8.15,132.5),(-8.1,133.95,1),(-8.55,134.9,1)],.95,.03),([(-8.1,133.95,1),(-7.42,132.6,1),(-7.5,132.0),(-7.75,132.5),(-8.1,133.3,1),(-8.1,133.95,1)],.5,.09),
 ([(9.24,127.1,1),(9.1,125.8),(8.85,124.5),(8.45,123.1),(7.95,121.9),(7.4,120.8,1),(8.1,121.6),(8.6,122.7),(8.92,123.8,1),(9.12,125.3),(9.24,127.1,1)],.75,.05),
 ([(-9.32,127.2,1),(-9.2,126),(-8.9,124.7),(-8.5,123.3),(-8.05,122),(-7.6,121,1),(-8.2,121.7),(-8.7,122.8),(-9.06,123.95,1),(-9.2,124.5),(-9.3,125.6),(-9.32,127.2,1)],.85,.05)]
# 天使の輪(正面)。細い紡錘形の光を1本ずつ置く: (上端x, 上端y, 長さ, 太さ)
# 光の輪: (x, 上の端, 長さ, 太さ, 濃さ)。外側の横髪に細い筋が密に、前髪には短く淡く
FHL=[(-9.75,145.1,1.3,.13,.7),(-9.5,145.9,2.0,.20,.9),(-9.22,145.5,1.4,.22,1),(-8.98,146.4,2.4,.18,1),(-8.72,145.7,1.5,.26,1),(-8.48,146.6,2.6,.17,1),(-8.22,145.9,1.7,.26,1),(-7.98,146.3,2.1,.16,.9),(-7.72,145.6,1.3,.22,.9),(-7.48,145.9,1.6,.14,.8),(-7.2,145.3,.9,.13,.6),
 (-5.65,145.3,1.0,.12,.5),(-5.35,145.6,1.5,.16,.95),(-5.02,145.2,.9,.14,.55),(-4.72,145.5,1.4,.13,.95),(-4.42,145.1,.8,.12,.5),(-4.1,145.2,1.0,.10,.45),(-2.42,144.9,.9,.15,.55),(-2.1,144.6,.5,.09,.4),(-.12,144.75,.7,.11,.5),(.22,144.6,.45,.08,.4),(.62,144.7,.65,.10,.5),
 (3.45,145.0,.8,.11,.5),(3.8,145.5,1.3,.13,.95),(4.12,145.2,.9,.15,.6),(4.45,145.7,1.6,.15,.95),(4.78,145.3,1.0,.17,.65),(5.1,145.6,1.5,.13,.95),(5.45,145.1,.8,.13,.5),(5.8,145.3,1.0,.10,.45),
 (6.95,145.3,.9,.13,.6),(7.22,145.8,1.5,.15,.8),(7.48,145.5,1.2,.22,.9),(7.75,146.3,2.2,.17,1),(8.0,145.7,1.5,.26,1),(8.27,146.5,2.5,.17,1),(8.53,145.7,1.4,.26,1),(8.8,146.2,2.2,.19,1),(9.08,145.5,1.4,.22,1),(9.36,145.8,1.9,.17,.9),(9.65,145.1,1.2,.13,.7)]
def halo(x,y):
    o=np.zeros(len(x)); X=x*100; Y=y*100
    for xt,yt,ln,w,k in FHL:
        t=(yt-Y)/ln; m=(t>0)&(t<1)&(np.abs(X-xt)<2)
        if m.any(): u=t[m]; hw=w*.55*np.sin(np.pi*u**.75)**.8; o[m]=np.maximum(o[m],k*(1-sm(-.045,.045,np.abs(X[m]-xt-xt*.045*u*ln)-hw))*np.minimum(1,hw/.03))
    for pg in FHP: o=np.maximum(o,.95*pmask_(x,y,np.array(pg,float)/100,.00025))
    return o
def _jag(xs,sg,yt,yb,seed):
    '''筋がつながった光のかたまり。上と下のふちを細かいとがりにする(正面の絵の、外側の束)'''
    r=np.random.RandomState(seed); n=len(xs)-1; sl=.33; top=[]; bot=[]
    for i,xv in enumerate(xs):
        e=np.sin(np.pi*(i+.35)/(n+.7))**.7; h=yt*e*(1. if i%2 else .34)*(.45+.85*r.rand()); l=yb*e*(1. if (i+1)%2 else .30)*(.4+.9*r.rand()); top.append((sg*(xv-sl*h),145.22-.10*(xv-7.7)+h)); bot.append((sg*(xv+sl*l),145.22-.10*(xv-7.7)-l))
    return top+bot[::-1]
FHP=[_jag([6.70,6.90,7.02,7.22,7.30,7.42,7.62,7.72,7.80,8.02,8.10,8.24,8.44,8.52,8.62,8.74],1,1.15,1.05,11),_jag([6.82,7.0,7.08,7.28,7.38,7.46,7.68,7.76,7.92,8.0,8.16,8.24,8.40,8.50,8.62],-1,1.2,1.0,12),_jag([9.05,9.22,9.3,9.5,9.58,9.72,9.82],1,.8,.9,5),_jag([9.0,9.16,9.24,9.42,9.5,9.64,9.74],-1,.8,.9,6),
 _jag([4.30,4.42,4.50,4.66,4.74,4.86,4.98,5.06],1,.6,.62,7)]
def stroke_a(D,p,w,x):
    """面に沿った幅が太くなりすぎないように、広げた面の上でも測る(横や斜めから見て太い棒にならない)"""
    fx=sheet_()[1]; q=spl(np.array(p,float),32) if len(p)>2 else np.linspace(p[0],p[1],6); A=np.array([(fx(u,v)/100,float(sY(v/100))) for u,v in q]); c=np.interp(np.linspace(0,1,400),np.linspace(0,1,len(A)),np.arange(len(A))); j=np.clip(c.astype(int),0,len(A)-2); t=(c-j)[:,None]; Q=A[j]*(1-t)+A[j+1]*t
    u=D[:,0]/100; o=np.full(len(u),9.); m=(u>Q[:,0].min()-.004)&(u<Q[:,0].max()+.004)&(D[:,1]>Q[:,1].min()-.004)&(D[:,1]<Q[:,1].max()+.004); wq=np.interp(np.linspace(0,1,400),np.linspace(0,1,len(w)),w)/100*5.0
    if m.any(): d,k=cKDTree(Q).query(np.stack([u[m],D[m,1]],1)); o[m]=d-wq[k]/2-.00006
    return np.where((p[0][1]>150),-9,o)
MID=np.array([.866,.866,.885])
FM=[([(9.15,125.4),(8.75,123.4),(8.05,121.5),(6.9,120.0),(5.6,118.95)],(.0,.55,.62,.5,.0),-1,.95),([(-9.15,125.4),(-8.75,123.4),(-8.05,121.5),(-6.9,120.0),(-5.6,118.95)],(.0,.55,.62,.5,.0),1,.95),
 ([(7.8,127.0),(7.32,125.5),(6.82,123.9),(6.25,122.3),(5.5,121.0)],(.0,.4,.45,.3,.0),-1,.95),([(-7.8,127.0),(-7.32,125.5),(-6.82,123.9),(-6.25,122.3),(-5.5,121.0)],(.0,.4,.45,.3,.0),1,.95),
 ([(-3.4,143.6),(-4.2,142.2),(-4.75,141),(-5.2,139.1),(-5.4,137.4)],(.0,.35,.5,.35,.0),1,.95),([(2.75,143.4),(3.2,142),(3.95,140.1),(4.65,138.55),(5.3,137.4)],(.0,.35,.5,.3,.0),1,.95),([(-2.3,142.0),(-2.3,140.8),(-1.85,139.4),(-1.05,138.1),(0,137.05),(1.3,136.2)],(.0,.8,1.0,.9,.7,.0),1,.95)]
def rimdist(s,D):
    """面の縁(線を絵で描く所だけ)までの、広げた面の上の距離"""
    if not hasattr(s,'_rq'):
        q=[]; w=1-keepol(s.D)
        for i,j in s.rimE:
            if (s.un[i] or s.un[j]) and max(s.Po[i,1],s.Po[j,1])>1.329 and abs(s.Po[i,0])<.0885: continue      # 頬の毛の下にもぐる縁
            if min(w[i],w[j])>.3: n=max(2,int(np.linalg.norm(s.Q[i]-s.Q[j])/1.2e-4)); q.append(s.Q[i]+(s.Q[j]-s.Q[i])*np.linspace(0,1,n)[:,None])
        s._rq=cKDTree(np.concatenate(q))
    return s._rq.query(s.q(D),distance_upper_bound=.004)[0]
def paint_front(D,x,y,z,C,s):
    a=np.abs(D[:,0]); fr=(a<13.6)*1.; S_=np.zeros(len(x)); up=lambda A,B:np.maximum(A,B)
    for p,w,sd,so in FB: S_=up(S_,band(x,y,p,w,sd,so)*fr)
    for L,k,q in FP: S_=up(S_,k*pmask_(x,y,poly(L)/100,q/100)*fr)
    for sh in LSS:      # 横から見た横髪の影
        for sd,dz in((-1,.05),(1,2.1)): pg=np.array(poly(sh))/100+[dz/100,0]; S_=up(S_,pmask_(z,y,pg)*ss(13.4,14.2,a)*(np.sign(x)==sd))
    for sh in ():S_=up(S_,.12*pmask_(z,y,poly(sh)/100,.0003)*(x<-.075))
    for k in 'LR':      # 頬の毛の上には、横髪の影をのせない
        S_=S_ if CT or getattr(s,'lk',False) else S_*(1-pmask_(x,y,np.concatenate([spl(HLN.E['t%s_o'%k][0],32),spl(HLN.E['t%s_i'%k][0],20)[::-1],[[(-7.7 if k=='L' else 7.6),138.]]])/100,.0002))
    C=mix(C,np.broadcast_to(SHD,C.shape),S_)
    yr=Ys(D[:,1]); wl=.0013*np.where(x>0,ss(1.458,1.420,yr),ss(1.488,1.445,yr))*ss(1.366,1.380,yr); wl=wl*np.where(x>0,1.3,1.); e=(aR_-a)*.01-wl; K_=(1-sm(-.0002,.0002,e))*(wl>.0001)
    for k,(p,w) in [(k,HLN.L[k]) for k in FLN]+list(HLN.E.items()):
        lo=FLN.get(k,0); w=[max(min(v,.16)-.004,0) for v in w]
        if k in('AL','AR'): w=[(v*(k_1:=1-float(ss(135.4,136.4,q[1])))-.06*(1-k_1))*(1-.62*float(ss(139.0,136.6,q[1]))) for v,q in zip(w,p)]      # 面が急に後ろへ回る所は、横から見て太くなりすぎないように細く
        if k in FLN: d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.array(p),axis=0),axis=1))]; w=[v*float(np.clip((t+.05)/.7,0,1))*(float(np.clip((d[-1]-t+.05)/.7,0,1)) if k=='ML' else 1) for v,t in zip(w,d)]
        if k in('OL','OR'): w=[-.06 for v in w]      # 25周目: 真横の絵にはない線なので、上は frontlines() の帯だけにする
        if k in('tL_o','tR_o'): w=[v*.62 for v in w]
        if lo: n=len(p); w=[v*float(ss(lo,lo+1.6,q[1])) for v,q in zip(w,p)]
        if 0: pass      # 束の下にかくれる所には描かない(横から二重に見える)
        if (CT or getattr(s,'lk',False)) and k[0]=='t': continue
        if s.name=='sheet' and k in('2L_i','2R_i') and getattr(s,'lk',False): p=[(q[0]*(-1 if k=='2L_i' else 1),q[1]) for q in UNDER_[-1 if k=='2L_i' else 1]]+list(p); w=[.12]*len(UNDER)+list(w)
        if s.name=='sheet' and k in('2L_i','2R_i'): w=[v*(1-.35*float(ss(130.2,131.4,q[1])))*(k_1:=float(ss(134.6,133.8,q[1]) if getattr(s,'lk',False) else ss(131.9,131.0,q[1])))-.06*(1-k_1) for v,q in zip(w,p)]      # 頬の毛の下にかくれる所
        if k in('S_r','MS'): w=[v*.55 for v in w]
        if k in('4L_o','4R_o'): i_=[i for i,q in enumerate(p) if q[1]<122.5]; p=[p[i] for i in i_]; w=[w[i]*float(ss(122.35,121.9,p_[1])) for i,p_ in zip(i_,p)]
        # 頬の毛の縁は面が急なので、正面の幅のまま描くと横から太い線になる。面の傾きの分だけ細くする
        if k in('tL_i','tL_o','tR_i','tR_o'): w=[v*((.66 if k[1]=='R' else .55) if k[3]=='i' else (.72 if k[1]=='R' else .60)) for v in w]
        if k in('tL_o','tR_o') and not getattr(s,'lk',False): w=[v*(k_1:=float(ss(135.0,135.8,q[1])))-.06*(1-k_1) for v,q in zip(w,p)]      # 24周目: 縁そのものに線が出る所では、内側に2本目を描かない
        K_=up(K_,1-sm(-.00015,.00015,np.where(fr>0,stroke(x,y,p,w) if k in('tRt','tLt') else np.maximum(stroke(x,y,p,w),stroke_a(D,p,w,x)),9)))
    V_=np.array([HLN.E[k][0][0] for k in HLN.E],float)/100; dv=cKDTree(V_).query(np.stack([x,y],1))[0]; fv=ss(.0005,.004,dv)*(1-.999*(np.abs(np.abs(x)-.0732)<.006)*ss(1.243,1.257,y)*(y<1.31)); r=(.0004+.0002*(y>1.318)*(y<1.368)*(np.abs(x)>.058)*(np.abs(x)<.0785)*(D[:,0]<0)+.0001*(LTE_(D) if s.name=='sheet' else 0))*fv; r=r-.0008*(1 if getattr(s,'lk',False) else 0)*ss(1.3235,1.3275,y)*(np.abs(x)<.092)*(y<1.37); K_=up(K_,(1-sm(r-.0001,r+.0001,rimdist(s,D)))*(fv>.05))
    if s.name=='sheet' and not getattr(s,'lk',False) and s.tu.any():
        q_=np.concatenate([np.array(spl(np.array(HLN.E[k_][0],float),200))/100 for k_ in('tL_o','tR_o')]); de=cKDTree(q_).query(np.stack([x,y],1))[0]; rd=rimdist(s,D); K_=up(K_,(1-sm(.0008,.0010,rd))*(fv>.8)*(de<.0016)*(y<1.357)*(a<13.6))
    return C,K_
XI=tb([(134,7.7),(132,7.5),(129,7.35),(126,7.0),(123,6.6),(120,6.2)]); XO=tb([(134,10.35),(130,10.2),(126,10.0),(123.5,9.6),(122,9.3),(118,9)]); XB=tb([(134.5,7.8),(133,8.0),(131.8,8.2),(130,8.6),(128,9.9),(126,10.6),(124,11.0),(122,11.2),(120,11.0),(118,10)]); XC=tb([(132.3,9.95),(131,10.4),(129.5,10.86),(128,11.22),(126,11.6),(124,11.68),(122,11.5),(120,11.0),(118,10)])   # 後ろ髪の前を向いた所: ここより内側は影
def painter(dr,HL):
    def f(s,D,l,w):
        P=np.nan_to_num(s.PM,nan=1.3); x,y,z=P.T; ax=np.abs(x); C=np.tile(BASE,(len(P),1)); zs=z-.016*ss(-.05,.0,z)*ss(1.33,1.36,y)
        if s.name=='shell':
            az=np.pi-np.abs(np.arctan2(x,z+.015)); g_=np.nan_to_num(P).reshape(l,w,3); n_=np.cross(np.gradient(g_,axis=0),np.gradient(g_,axis=1)); NZ=nd.gaussian_filter(np.abs(n_[...,2])/np.maximum(np.linalg.norm(n_,axis=-1),1e-12),14*KPX).ravel(); SW=1-ss(.70,.71,NZ)*ss(-.066,-.078,z)
            ku=ss(1.345,1.375,y); k=ku*ss(.76,.92,az)+(1-ku)*SW; L=art('b',-x,y); L=np.where(k<=0,L,np.where(L<227,L+(238-L)*k,L)); L=np.where(y>1.40,L*(1-k)+art('s',zs,y)*k,L); L=np.where((y>1.40)&(az>.76)&(L<238),L+(238-L)*k,L); L=np.where(y>1.497,240,L); L=np.where((y<1.375)&(z>-.075)|(y>1.40)&(z>-.012),238.,L)
        elif s.name=='sheet':
            L=np.full(len(P),238.)
        elif s.name=='tuft':
            L=np.full(len(P),238.); m=np.maximum(pmask_(z,y,poly(BSS[0])/100),pmask_(z,y,poly(BSS[1])/100)); m=np.maximum(m,0)*ss(1.474,1.462,y); C=mix(C,np.broadcast_to(SHD,C.shape),m*(1-ss(.35,.5,D[:,0]))); bq=np.linspace(0,1,600); de=np.where(D[:,0]>.5,cKDTree(s.E1(bq)*[-1,1,1]).query(P)[0],cKDTree(s.E0(bq)*[-1,1,1]).query(P)[0]); C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.0001,.0001,de-s.ink(D)/100))*(s.ink(D)>.004))
        elif s.name=='fill': L=np.full(len(P),238.); C=mix(np.broadcast_to(SHD,C.shape),np.broadcast_to(LN,C.shape),(0 if getattr(s,'flat',False) else .8)*(1-sm(.008,.02,np.abs(D[:,0]-.5+.1*D[:,1])))*ss(.25,.45,D[:,1])*ss(.95,.8,D[:,1]))
        elif s.name=='lockr': L=np.full(len(P),238.); C=mix(C,np.broadcast_to(SHD,C.shape),.9*sm(.40,.52,D[:,0]-.25*(D[:,1]-.6)))
        elif s.name=='cheek': L=np.full(len(P),238.); C=s.paint(P,D,C,LN,SHD,mix,sm)
        elif s.name=='shin': L=np.full(len(P),238.); C=np.tile(SHD,(len(P),1))
        elif s.name=='wisp': L=np.full(len(P),238.); C=mix(C,np.broadcast_to(SHD,C.shape),.42*sm(.42,.72,D[:,0])*ss(1.335,1.315,y)*(1-.6*ss(1.29,1.255,y)))
        else: L=np.full(len(P),238.)
        C=mix(C,np.broadcast_to(SHD,C.shape),1-sm(209.5,215.5,L)); az0=np.abs(np.arctan2(x,z)); wf_,wb_=1-ss(1.00,1.06,az0),ss(2.36,2.44,az0); hl=(halo(x,y)*wf_+art("hs",z,y)*(ss(.003,.009,z) if s.name=="sheet" else 1)*(1-wf_)*(1-wb_)+art('hb',-x,y)*wb_)*(y>1.41)*(y<1.475)*(s.name in('shell','sheet'))
        C=mix(C,np.ones_like(C),hl)
        if s.name in('shell','sheet'):
            up=(y>1.485)&(s.name=='shell')&~((z>-.02)&(y<1.5108))
            for q in STAR:
                pp=np.array(_t(poly(q)))/100; pp=pp.mean(0)*0+np.array([0.,.012])+(pp-[0.,.012])*.6; m=(pip(x,-z,pp)&up).astype(np.float32).reshape(l,w); C=mix(C,np.broadcast_to(SHD,C.shape),cv2.GaussianBlur(m,(0,0),.7*KPX).ravel()*.45)
            for n_,(p,wd) in enumerate(TL[2:],2): e=np.where((y>(1.485 if n_<2 else 1.495))&(s.name=='shell')&((n_>1)|(z<-.02)),stroke(x,-z,p,wd),9); C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,e))*.9)
            for k_ in('TL','TR'):      # つむじの前の短い線(正面から見た形)
                p,wd=HLN.L[k_]; q3=spl(np.array(p,float),160)/100; q3=np.array([env(az_x(a_,b_),sY(b_)) for a_,b_ in q3]); u3=np.linspace(0,1,160); d3,i3=cKDTree(q3).query(P); e=np.where((z>-.02)&(y>1.5),d3-np.interp(u3[i3],[0,.35,.7,1],[.0,.0007,.0006,.0])/2,9); C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,e))*.85)
        gq=lambda A:np.stack([A[:,0]*np.interp(A[:,1],s.yy,s.g(s.yy)),s.ar(A[:,1])],1)
        if s.name=='shell':
            az_=np.abs(np.arctan2(x,z+.0)); yb=np.linspace(1.15,1.50,71); zm=np.array([(lambda q:z[q][np.argmax(ax[q])] if q.any() else -.05)(np.abs(y-v)<.003) for v in yb]); zm=nd.gaussian_filter1d(nd.median_filter(zm,7),2.); FV=1-ss(-.010,-.003,z-np.interp(y,yb,zm))*ss(.099,.103,ax)      # 正面から見える所には、横の絵の影と線を描かない
            hi_=tb([(134.3,8.9),(133,9.3),(131,10.3),(129.5,10.86),(128,11.22),(126,11.6),(124,11.68),(122,11.5),(120,11.0),(118,10)]); lo_=tb([(134.3,8.92),(132,9.4),(130,9.85),(128,10.08),(126,10.1),(123,9.85),(120,9.1),(117,8.2)]); fw=z>np.interp(y,yb,zm); XP=np.where(HB,ax,x); FL_=(XP>0)*sm(.795,.812,np.abs(D[:,0])); FV=np.where(XP>0,1-FL_,FV); fw=np.where(XP>0,0,fw)      # 左は、いちばん広い所より前を、斜め前の絵の座標で描く
            S0=(1-sm(-.00015,.00015,ax-hi_(y)))*sm(-.00015,.00015,ax-lo_(y)+.0015)*fw*ss(1.346,1.342,y); S0=np.maximum(S0,(1-sm(-.00015,.00015,ax-XI(y)))*(y<1.345)*ss(.815,.825,np.abs(D[:,0]))*(XP<0)); pass
            C=mix(C,np.broadcast_to(SHD,C.shape),.28*ss(1.245,1.165,y)*ss(1.75,2.1,az_)*(np.abs(D[:,0])<.95))
            ks=ku*(1-ss(2.32,2.42,az_))+(1-ku)*SW; FVu=np.maximum(FV,.7*ss(1.352,1.366,y)*(XP<0))
            FE=np.where(XP>0,1-ss(-.016,-.009,z-np.interp(y*100,YB[::-1],np.array(BLT[4])[::-1,1]/100)),1)      # 左の、いちばん広い所のすぐ後ろには、線を描かない(斜め前からふちに見えて、とぎれる)
            SA,SI=sideart(z,y); WS=np.where(y<1.41,SW,ss(.80,.95,az_)*(1-ss(2.3,2.35,az_)))*ss(1.452,1.440,y)*(1-ss(1.41,1.44,y)*(z>.0)); KS=np.where(XP>0,1-FL_,1.); SI=SI*(1-ss(.66,.685,np.abs(D[:,0]))*ss(1.412,1.405,y)) if HEM=='B' else SI; C=mix(C,mix(np.broadcast_to(BASE,C.shape),np.broadcast_to(SHD,C.shape),SA),WS*KS); C=mix(C,np.broadcast_to(LN,C.shape),SI*WS*KS*.95*(1-ss(1.268,1.252,y)*(1-ss(.685,.715,np.abs(D[:,0])))))      # すその線は、横の房の外では描かない(真後ろから切れ端に見える)
            u_=.8704*XP-.4924*z; C=C*(1-FL_[:,None])+FL_[:,None]*BASE; C=mix(C,np.broadcast_to(SHD,C.shape),(1-sm(-.0002,.0002,u_-UB(y)))*ss(1.350,1.346,y)*FL_)
            for col,sh in FQ2: C=mix(C,np.broadcast_to(SHD if col else BASE,C.shape),pmask_(u_,y,poly(sh)/100,.0003)*FL_)
            for p_,w_ in FQL: C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,stroke(u_,y,p_,w_)))*.85*FL_)
            for sh in FQS: C=mix(C,np.broadcast_to(SHD,C.shape),pmask_(u_,y,poly(sh)/100)*FL_)
        if s.name=='shell':      # 24周目: 耳の上。横の絵のとおり、束の線、影、影の中の細い線を描く
            zg=s.PM[:,2].reshape(l,w).astype(float); ok_=np.isfinite(zg)&(zg!=0); db_=abs(np.nanmedian(np.diff(np.where(ok_,s.PM[:,1].reshape(l,w),np.nan),axis=0))); sg_=(min(.002/max(db_,1e-5),60*KPX),4*KPX); zs_=nd.gaussian_filter(np.where(ok_,zg,0),sg_)/np.maximum(nd.gaussian_filter(ok_*1.,sg_),1e-6); z0_=z; z=zs_.ravel()      # 面の細かな凹凸で線が波打たないように、奥行きをならして使う
            r_=(np.abs(D[:,0])>.6)*(1-ss(1.452,1.458,y))*ss(-.040,-.036,z)*(y>1.345); C=mix(C,np.broadcast_to(BASE,C.shape),r_)
            for sh in EA_S: C=mix(C,np.broadcast_to(SHD,C.shape),pmask_(z,y,poly(sh)/100)*r_)
            for p_,w_,o_ in (): C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,stroke(z,y,p_,w_)))*o_*r_)
            z=z0_
        if s.name=='sheet': C,K_=paint_front(D,x,y,z,C,s); C=mix(C,np.broadcast_to(LN,C.shape),K_)
        nb=np.abs(np.arctan2(x,-(z+.015))); g_=np.nan_to_num(P).reshape(l,w,3); n_=np.cross(np.gradient(g_,axis=0),np.gradient(g_,axis=1)); nzn=nd.gaussian_filter(np.abs(n_[...,2])/np.maximum(np.linalg.norm(n_,axis=-1),1e-12),3*KPX).ravel()
        if s.name=='shell' and HEM!='B':
            for k in([q_ for q_ in('GL','GR') if HLN.L[q_][0][0][0]<0]):      # 正面から見た外の線。面の端にあるので、面の上の距離で幅を測る(横から太くならない)
                p,w=HLN.L[k]; q=spl(np.array(p,float),200)/100; m_=(np.abs(D[:,0])>.74)&(np.sign(x)==np.sign(q[:,0].mean())); d,i_=cKDTree(np.stack([x[m_],y[m_]],1)).query(q,k=30); zz=nd.gaussian_filter1d(np.sort(z[m_][i_],1)[:,-6:].mean(1),8); wq=np.interp(np.linspace(0,1,200),np.linspace(0,1,len(w)),[0]+[min(v,.085) for v in w[1:]])/100; d3,i3=cKDTree(np.c_[q,zz]).query(P); C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,np.where(m_,d3-wq[i3]/2,9)))*.85)
        if s.name=='shell' and HEM!='B':      # 後ろのすその房の縁。殻の線は細いので、絵で描く
            if not hasattr(s,'_rb'):
                q=[]
                for i,j in s.rimE:
                    if max(Ys(s.D[i,1]),Ys(s.D[j,1]))<1.243 and max(abs(s.D[i,0]),abs(s.D[j,0]))<.70: n=max(2,int(np.linalg.norm(s.Q[i]-s.Q[j])/1.2e-4)); q.append(s.Q[i]+(s.Q[j]-s.Q[i])*np.linspace(0,1,n)[:,None])
                s._rb=cKDTree(np.concatenate(q))
            m_=(y<1.246)&(np.abs(D[:,0])<.72); e=np.full(len(y),9.); e[m_]=s._rb.query(s.q(D[m_]),distance_upper_bound=.012)[0]; hb=.0036*ss(1.243,1.215,y)*(1-ss(.60,.68,np.abs(D[:,0]))); C=mix(C,np.broadcast_to(SHD,C.shape),(1-sm(-.0002,.0002,e-hb))*(hb>.0002)); C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,e-.0008*ss(1.238,1.215,y)*ss(.70,.62,np.abs(D[:,0]))-.0002))*.92*(ss(1.243,1.236,y))*(1-ss(.50,.60,np.abs(D[:,0]))))
        for v,p,wd in LINES.get(s.name,()):
            if v=='s' and s.name=='shell' : continue      # 23周目: 横の線は sideart
            if v=='f': e=stroke(x,y,p,wd)
            elif v=='c': e=np.where(z>.02,stroke(x,y,p,wd),9)
            elif v=='F': e=np.where(np.abs(D[:,0])>.82,stroke(ax,y,p,wd),9)
            elif v=='m': e=np.where(D[:,0]<.66,stroke(ax,y,p,wd),9)
            elif v=='r': e=np.where(x<-.075,stroke(z,y,p,wd),9)
            elif v=='w': e=np.where(np.abs(D[:,0])>.6,stroke(z,y,p,wd),9)
            elif v=='z': e=np.where(D[:,0]>.5,stroke(z,y,p,wd),9)
            elif v=='b': e=np.where((nb<1.45)&(np.abs(D[:,0])<.8),stroke(-x,y,p,wd),9)/np.maximum(nzn,.25)+np.interp(nzn,[.25,.8],[.00022,0])     # 面が横を向く所では、面の上の幅が同じになるように細くする
            else:
                e=np.where((nb>.7),stroke(z,y,p,wd),9)
            C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,e))*((FV if p[0][0]>-4 else np.maximum(FV,.4*(XP<0)))*np.where(y<1.37,SW,1)*.92*FE if v=='s' and s.name=='shell' else .5 if v=='r' else .92))
        if hasattr(s,'cut'):
            if not hasattr(s,'_ct'):
                dq=lambda q:np.concatenate([q[i]+(q[i+1]-q[i])*np.linspace(0,1,max(2,int(np.linalg.norm(q[i+1]-q[i])/8e-5)),endpoint=False)[:,None] for i in range(len(q)-1)]); s._ct=cKDTree(np.concatenate([dq(s.q(e_)) for e_ in[s.cut]+[np.vstack([h,h[:1]]) for h in s.hole]]))
            Q_=s.q(D); m_=y<1.279; in_=np.ones(len(y),bool); d_=np.full(len(y),.05); in_[m_]=s.inn(D[m_]); d_[m_]=s._ct.query(Q_[m_])[0]; sd=np.where(in_,d_,-d_)
            px=np.abs(np.median(np.diff(Q_[::w,1]))); g3=np.nan_to_num(P).reshape(l,w,3); ku=np.clip(nd.uniform_filter(np.linalg.norm(np.gradient(g3,axis=1),axis=2)/px,(25,5)),.15,3); kv=np.clip(nd.uniform_filter(np.linalg.norm(np.gradient(g3,axis=0),axis=2)/px,(5,25)),.15,3); sm2=nd.gaussian_filter(sd.reshape(l,w),1.); gu=np.gradient(sm2,axis=1)/px; gv=np.gradient(sm2,axis=0)/px; gn=np.maximum(np.hypot(gu,gv),.3); g_3=np.clip(np.hypot(gu/ku,gv/kv)/gn,.4,6); s3=sd/nd.gaussian_filter(g_3,2.).ravel()      # 面の上の実寸の距離
            if s.name=='shell':      # 横の前の縁の線。輪郭の殻は面の折れで黒いかけらになるので、絵で描く
                ap_=np.abs(D[:,0]); f_=ss(1.263,1.256,y)*ss(.88,.90,ap_)
                yy_=np.linspace(1.175,1.335,33); hT=PC([1.175,1.231,1.251,1.271,1.291,1.311,1.335],[.1180,.1168,.1136,.1102,.1062,.1024,.0975])(yy_); th=np.full(33,np.nan)
                if not hasattr(s,'_th'):      # 帯の境は、絵の点でなく形から一度だけ求める(絵を横の帯に分けて描いても変わらない)
                    if _os.environ.get('CMPTH'):
                        for k_ in range(33):
                            m_=(np.abs(y-yy_[k_])<.0012)&(np.abs(ax-hT[k_])<.0006)&(ap_>.82)
                            if m_.sum()>5: th[k_]=np.median(ap_[m_])
                        g_=np.isfinite(th); t0_=np.polyval(np.polyfit((yy_[g_]-1.25)*10,th[g_],4),(yy_-1.25)*10); print('帯(前)',np.round(t0_,3).tolist(),int(g_.sum())); th[:]=np.nan
                    pg_=np.linspace(.82,1.,1500)
                    for k_ in range(33):
                        q_=np.concatenate([pg_[np.abs(np.abs(s.pos0(sg_*pg_,np.full(1500,float(sY(yy_[k_]))))[:,0])-hT[k_])<.0006] for sg_ in(-1,1)])
                        if len(q_)>5: th[k_]=np.median(q_)
                    g_=np.isfinite(th); s._th=np.polyval(np.polyfit((yy_[g_]-1.25)*10,th[g_],4),(yy_-1.25)*10); print('帯',np.round(s._th,3).tolist(),int(g_.sum()))
                th=s._th
                tt_=np.linspace(1.17,1.36,200); tv=np.maximum(np.interp(tt_,yy_,th),np.interp(tt_,[1.255,1.262,1.280,1.296,1.312,1.328,1.342],[.0,.868,.880,.898,.927,.966,1.004])); tv=nd.gaussian_filter1d(tv,6)
                bd=sm(-.0018,.0018,ap_-np.interp(y,tt_,tv))
                for u0_,u1_,yt_,yb__,w_ in((.952,.913,1.333,1.240,.0115),(.985,.962,1.318,1.281,.006)):      # 上から下りる明るい束
                    k_=np.clip((yt_-y)/(yt_-yb__),0,1); bd=bd*(1-sm(-.0015,.0015,w_*(1-k_)**.8-np.abs(ap_-(u0_+(u1_-u0_)*k_)))*(y>yb__))      # 帯の境は、面に沿った滑らかな曲線で決める
                fa_=sm(-.0006,.0006,z-FZ(y))*(ap_>.8); bd=bd*(1-fa_)+fa_*(1-sm(-.0002,.0002,ax-FH(y)))*(1-sm(-.0002,.0002,ax-FJ(y))*(1-sm(-.0002,.0002,ax-FI(y)))*(y>1.239))      # 26周目: 正面を向いた面だけは、正面の絵の三日月の影にする
                tn=mix(np.broadcast_to(BASE,C.shape).copy(),np.broadcast_to(SHD,C.shape),bd); C=mix(C,tn,f_); cl_=sm(.832,.838,ap_)*ss(1.342,1.330,y); C=mix(C,mix(np.broadcast_to(BASE,C.shape).copy(),np.broadcast_to(SHD,C.shape),bd),cl_)      # えりのすぐ上は細かい筋を描かない(面が正面へ回り、絵の点が足りない)
                for p_,w_ in FXL: C=mix(C,np.broadcast_to(LN,C.shape),(1-sm(-.00015,.00015,stroke(ax,y,p_,w_)))*.8*fa_)
                yc_=np.clip(y*100,134,148); zr_=PC([134,136,137.3,138.4,140.5,143,145.5,146.3,147.4,148],[-3.25,-3.3,-3.23,-2.62,-1.68,-.60,.32,.80,1.7,2.4])(yc_)/100; zo_=np.interp(yc_,[136.9,138.4,139.7,141.5,143.3],[-3.3,-3.0,-2.75,-2.4,-2.06])/100; gw_=np.interp(yc_,[137.0,137.8,138.9],[.6,.42,.0])/100; ok_=ss(1.345,1.352,y)*ss(1.465,1.455,y)*(z<.022)*(z>-.036)*(ap_>.5)*ss(.60,.72,C.mean(1))
                C=mix(C,mix(np.broadcast_to(BASE,C.shape).copy(),np.broadcast_to(SHD,C.shape),np.maximum(sm(-.0003,.0003,z-zr_),sm(-.0003,.0003,z-zo_)*(1-sm(-.0003,.0003,z-zo_-gw_))*(y<1.389))),ok_)      # 耳の上は、線の内側をひと色の影にする
                for sd_,E_ in s.edg: q_=(D[:,0]*sd_>.8)&(y<1.315); C[q_]=mix(C[q_],np.broadcast_to(LN,C[q_].shape),(1-sm(-.00015,.00015,stroke(z[q_],y[q_],E_,[.0,.10,.16]+[.17,.15,.13]+[.12]*(len(E_)-6))))*.97*(1-ss(1.244,1.252,y[q_]))*(1-(fa_*ss(1.264,1.256,y))[q_]))      # 26周目: 下の方は、斜め前から斜めの線に見えるので、真横だけで見える帯(EDG)に替える
            s.AA=np.where(sd>-.0025,np.clip(.5+sd/(2.2*px),0,1),0); s.AA[y>1.2785]=1; dv_=cKDTree(s.vt if hasattr(s,'vt') else s.sv.vt).query(Q_)[0]; lw_=.00165*(.18+.82*ss(.0,.013,dv_))*(-1. if s.name=="shin" else 1.)-(.0005 if s.name=="shin" else 0); sd=s3
            C=mix(C,np.broadcast_to(LN,C.shape),1-sm(-.00015,.00015,sd-lw_))
        return C,hl
    return f
SLH=.0021; SLW=.0016      # 線の帯の半分の幅(m)と、絵の中で表す線の半分の幅の上限
def softtex():
    """31周目: 線の帯の絵。横=帯の幅、縦=線の太さ(下ほど太い)。左半分は線の色、右半分は影の色。縁を透明にぼかすので、輪郭のぎざぎざや点線にならない"""
    w,h=128,512; u=((np.arange(w)%(w//2))+.5)/(w//2)*2-1; v=(np.arange(h)+.5)/h; H_,A_=np.meshgrid(np.abs(u)*SLH*1000*(1/.94),v*SLW*1000); H_=np.abs(H_); s_=.14; a=np.clip((A_-H_)/s_+.5,0,1)*np.clip(A_/.14,0,1); a[:,[0,1,w//2-2,w//2-1,w//2,w//2+1,w-2,w-1]]=0; c=np.where((np.arange(w)<w//2)[None,:,None],LN,SHD); return Image.fromarray((np.dstack([np.broadcast_to(c,(h,w,3)),a])*255+.5).astype(np.uint8),'RGBA')
def softline(L):
    """2点ずつ並んだ線の帯(U=.25 線の色 / .75 影の色)を、幅を一定にした透明な縁の帯に作り替える"""
    P,N,U,T,W=np.array(L[0]),np.array(L[1]),np.array(L[2]),np.array(L[3]),L[4]; n=len(P)//2; Q=P.reshape(-1,2,3); c=Q.mean(1); d=Q[:,1]-Q[:,0]; w=np.linalg.norm(d,axis=1)
    nx=np.zeros(n,bool); nx[np.unique(T.min(1)//2)]=True; g=np.concatenate([[0],np.cumsum(~nx[:-1])]); dd=np.zeros_like(d)
    for k in range(g[-1]+1):
        i=np.flatnonzero(g==k); ok=i[w[i]>1.2e-4]
        if len(ok)==0: ok=i[w[i]>0]
        u=d[ok]/w[ok][:,None]; v=np.stack([np.interp(i,ok,u[:,a]) for a in range(3)],1); v=nd.gaussian_filter1d(v,1.,axis=0,mode='nearest'); dd[i]=v/np.linalg.norm(v,axis=1,keepdims=True)
    hw=(SLH*np.maximum(w/2/SLW,1))[:,None]; P2=np.stack([c-dd*hw,c+dd*hw],1).reshape(-1,3); vv=np.clip(w/2/SLW,.5/512,1-.5/512); ub=(U.reshape(-1,2,2)[:,0,0]>.5)*.5; U2=np.stack([np.stack([ub+.25-.235,vv],1),np.stack([ub+.25+.235,vv],1)],1).reshape(-1,2)
    print('線の帯',g[-1]+1,'本 太さ mm',(np.percentile(w,[50,90,100])*1e3).round(2)); return P2,N,U2,T,W,softtex()
BL=[[] for _ in range(5)]
def necklines(m,t,ol,s,size):
    """首の横に見える後ろ髪の内側の、縦の細い線。内側の面の 1.5mm 手前に細い帯を置く"""
    a=np.asarray(t).copy(); a[-26:,-12:,:3]=(mix(LN[None],SHD[None],np.array([.12]))[0]*255+.5).astype(np.uint8); a[-26:,-28:-12,:3]=(SHD*255+.5).astype(np.uint8); o=np.asarray(ol).copy(); o[-16:,-28:]=0; bv=bvh(s.Pi,s.T); P,N,U,T,W=BL
    for k in('nR1','nR2','nL1','nL2'):
        q,w=HLN.L[k]; q=np.array(q,float); q=np.vstack([q,q[-1]+(q[-1]-q[-2])/np.linalg.norm(q[-1]-q[-2])*.6]); q=spl(q,7); w=np.clip(np.interp(np.linspace(0,1,7),np.linspace(0,1,len(w)),w),.05,.095)*[.1,.8,1,1,1,1,.8]; o_=len(P)
        for (x,y),v in zip(q,w):
            for e in(-1,1): x_=(x+e*v/2)/100; h=bv.ray_cast(Vector((x_,y/100,-.02)),Vector((0,0,-1)),.3); p=np.array([x_,y/100,h[0][2]+.004]); P.append(p); N.append(np.array([0,0,1.])); U.append(np.array([.25,.5])); W.append(s.wf(p))
        for j in range(6): a_=o_+2*j; T+=[(a_,a_+2,a_+1),(a_+1,a_+2,a_+3)]
    if 0:      # (不採用: 輪郭線の面が裏から黒く見える) すその房のすき間を、内側からだけ見える影色の面でふさぐ(斜め上の前から見た時のしま模様を消す)
        pg=np.linspace(-.80,.80,19); o_=len(P)
        for y in(1.232,1.186):
            for q in pg:
                v=np.asarray(s.pos0(np.array([q]),np.array([float(sY(y))])))[0].copy(); d_=np.array([v[0],0,v[2]+.02]); d_/=np.linalg.norm(d_); v=v-d_*.0030; P.append(v); N.append(-d_); U.append(np.array([(size-5)/size,(size-13)/size])); W.append(s.wf(v))
        P_=np.array(P)
        for j in range(18):
            for t in((o_+j,o_+j+1,o_+19+j),(o_+j+1,o_+20+j,o_+19+j)):
                n_=np.cross(P_[t[1]]-P_[t[0]],P_[t[2]]-P_[t[0]]); T.append(t if n_@np.array(N[t[0]])>0 else (t[0],t[2],t[1]))
    return m,Image.fromarray(a),Image.fromarray(o)
KPX=int(_os.environ.get('KPX','2'))      # 絵の細かさ(2048の何倍か)
FWK=float(_os.environ.get('FWK','0')); _FY=[112,122,127,131,134,136.5,138,140,142,144,146,148,150,151.5]
def frontwarp(m):
    """25周目: 前髪と横髪の境から後ろを、奥行き(z)だけ後ろへ寄せる。正面の見え方は変わらない。真横の絵では境が z=3.6-5、斜め前の絵では 5.8-7.7 と食い違うので、間を取る(FWK: 1=真横どおり, 0=斜め前どおり)。
    頭の面より内側へは入れない(同じ x,y の頭の面からの浮きを、押しつぶして残す)"""
    sys.path[:0]=['/home/user/w/s']; import glb as _g
    j,bn=_g.load('/home/user/w/tmp/base.glb'); V=[];F=[];o=0
    def acc(i,dt,k): a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; return np.frombuffer(bytes(bn),dt,a['count']*k,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,k)
    for me in j['meshes']:
        for q in me['primitives']:
            x=acc(q['attributes']['POSITION'],'<f4',3).astype(float); ia=j['accessors'][q['indices']]; t=acc(q['indices'],{5125:'<u4',5123:'<u2'}[ia['componentType']],1).reshape(-1,3).astype(int)
            if x[:,1].max()<1.3: continue
            V.append(x); F.append(t+o); o+=len(x)
    V=np.vstack(V); F=np.vstack(F); F=F[V[F][:,:,1].max(1)>1.15]; bv=bvh(V,F); P=np.asarray(m.P,float).copy(); x,y,z=np.abs(P[:,0])*100,P[:,1]*100,P[:,2]*100
    # 寄せる量の場 A(|x|,y): 髪の外の面と頭の面のすき間から 3mm 残した分まで。なめらかにしてから使う(点ごとに切ると、しわになる)
    gx=np.arange(3.5,12.01,.15); gy=np.arange(112,152.1,.3); fm=bvh(P,np.asarray(m.T)); A=np.zeros((len(gy),len(gx)))
    for r,yy in enumerate(gy):
        q=float(nd_i(yy))*FWK
        for c,xx in enumerate(gx):
            v=q
            for sg in(-1,1):
                o_=Vector((sg*xx/100,yy/100,.3)); hh=bv.ray_cast(o_,Vector((0,0,-1)),.6)[0]; hf=fm.ray_cast(o_,Vector((0,0,-1)),.6)[0]
                if hh is not None and hf is not None: v=min(v,max((hf[2]-hh[2])*100-.42,0.))
            A[r,c]=v
    A=nd.gaussian_filter(nd.minimum_filter(A,(7,3)),(3.5,2.4),mode='nearest'); d=RG((gy,gx),A,bounds_error=False,fill_value=None)(np.stack([np.clip(y,112,152),np.clip(x,3.5,12)],1))
    al=np.interp(y,_FY,[7.2,6,5.0,7.0,6.0,5.1,5.35,5.8,6.35,6.9,7.6,7.75,8,8]); d=d*np.clip((z+.6)/(al+.6),0,1)*ss(2.8,6.8,x)
    P[:,2]=(z-d)/100; m.P=P; print('前の横を後ろへ', 'max %.2f cm'%d.max(),[round(float(v),2) for v in A[[66,80,90,100,112]].max(1)]); return m
nd_i=lambda y:np.interp(y,_FY,[0,0,.6,1.7,1.8,1.6,1.85,2.15,2.35,2.5,2.6,2.0,.8,0])
def earlines(m,size):
    """耳の上の線を、面から0.3mm浮かせた細い帯で置く。絵のように描くと、面の折れ目ごとに斜め前で波打つため"""
    A_=[list(v) for v in(m.P,m.N,m.U,m.T,m.W)]; B_=[[] for _ in range(5)]; bv=bvh(np.asarray(m.P),np.asarray(m.T)); n=40      # B_: 後ろへ向けた帯。輪郭線のある面に置くと、裏返しの輪郭線が斜め前から見えるので、輪郭線のない面へ入れる
    for sg in(-1,1):
        for q,w,o_ in EA_L+[([(z_-.04,y_) for z_,y_ in spl(np.array(dict(EDG)[sg]),60) if 121.7<y_<128.8],(.0,.13,.16,.15,.14,.13),'t')]:
            til=isinstance(o_,str); o0=o_; P,N,U,T,W=BL
            c=np.asarray(spl(np.array(q,float),n) if len(q)>2 else np.linspace(q[0],q[1],n))/100; wd=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(w)),w)*LK/100; X=np.array([(lambda h:abs(h[0][0]) if h[0] is not None else np.nan)(bv.ray_cast(Vector((sg*.2,y_,z_)),Vector((-sg,0,0)),.2)) for z_,y_ in c]); k_=np.isfinite(X)
            if k_.mean()<.5: continue
            X=np.where(k_,X,np.interp(np.arange(n),np.flatnonzero(k_),X[k_])); X=nd.gaussian_filter1d(nd.maximum_filter1d(X,3),2.2,mode='nearest'); q3=np.stack([sg*X,c[:,1],c[:,0]],1); t=np.gradient(q3,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True)
            hz=np.array([(lambda a,b:(abs(a[0][0])-abs(b[0][0]))/.004 if a[0] is not None and b[0] is not None else 0)(bv.ray_cast(Vector((sg*.2,y_,z_-.002)),Vector((-sg,0,0)),.2),bv.ray_cast(Vector((sg*.2,y_,z_+.002)),Vector((-sg,0,0)),.2)) for z_,y_ in c]); hz=nd.gaussian_filter1d(hz,3.,mode='nearest'); nn=np.stack([sg*np.ones(n),0*hz,hz],1); nn-=(nn*t).sum(1,keepdims=True)*t; nn/=np.linalg.norm(nn,axis=1,keepdims=True); sd=np.cross(t,nn); o=len(P)
            if til:      # 後ろへ35度向けた片面の帯: 真横と斜め後ろだけで見え、斜め前では裏になって消える
                nn=np.tile([sg*.819,0,-.574],(n,1)); sd=np.tile([sg*.574,0,.819],(n,1)); wd=wd if o0=='t' else np.interp(c[:,1]*100,[138.7,138.9,140,141.5,143.3],[.46,.42,.27,.13,.0])/100; wd=wd/.819
            for i in range(n):
                for e in(-1,1): p=q3[i]+nn[i]*(.0008 if o0!='s' else .0004)+sd[i]*(e*wd[i]/2 if not til else (e+1)*wd[i]/2); P.append(p); N.append(nn[i] if not til else nz(np.array([sg*.5,.8,.35]))); U.append(np.array([.25 if o0!='s' else .75,.5])); W.append(m.W[int(np.argmin(((np.asarray(m.P)-p)**2).sum(1)))])
            for i in range(n-1):
                a_=o+2*i; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])@nn[i]>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+2,a_+1),(a_+1,a_+2,a_+3))]
    r=M(*[np.array(v) for v in A_[:4]],A_[4]); r.til=B_; return r

FR_L=(('OL',136.6,147.2),('OR',136.6,147.4),('AL',136.7,149.85),('AR',136.7,149.85))
def frontlines(m,L):
    """正面の絵の線を、左右(X)に平らな細い帯で置く。正面と斜め前では元の太さで見え、真横からは厚みがないので消える。向きごとに要る線が違う所のため"""
    P,N,U,T,W=L; bv=bvh(np.asarray(m.P),np.asarray(m.T)); n=60; PA=np.asarray(m.P); hz=lambda x,y:(lambda h:h[0][2] if h[0] is not None else np.nan)(bv.ray_cast(Vector((x,y,.3)),Vector((0,0,-1)),.6))
    for k,y0,y1 in FR_L:
        p,w=HLN.L[k]; c=np.asarray(spl(np.array(p,float),200)); w_=np.interp(np.linspace(0,1,200),np.linspace(0,1,len(w)),np.minimum(w,.16)); i_=np.where((c[:,1]>y0)&(c[:,1]<y1))[0]; i_=i_[np.linspace(0,len(i_)-1,n).round().astype(int)]; c=c[i_]/100; wd=np.maximum(w_[i_]*1.25-.004,0)*ss(y1+.05,y1-(.5 if k[0]=='A' else 1.6),c[:,1]*100)*ss(y0,y0+.6,c[:,1]*100)/100
        Z=np.array([[hz(x+e*w/2,y) for e in(-1,0,1)] for (x,y),w in zip(c,np.maximum(wd,2e-4))]); z=np.nanmax(Z,1); ok=np.isfinite(z); z=np.interp(np.arange(n),np.flatnonzero(ok),z[ok]); z=nd.gaussian_filter1d(nd.maximum_filter1d(z,3),2.,mode='nearest')+.0003; print('正面の線',k,'面との段差 mm',np.nanmax(np.abs(Z.max(1)-Z.min(1))*1e3).round(2))
        if k[0]=='O':      # 26周目: 線の下の端を、横髪の輪郭の線へつなぐ(正面で、2本の線が食い違って見えていた)
            sg=1 if k=='OR' else -1; xs_=np.array([max([x for x in np.arange(.085,.112,.0002) if np.isfinite(hz(sg*x,y))] or [0]) for _,y in c]); xs_=nd.gaussian_filter1d(xs_,1.5,mode='nearest'); c=c.copy(); k_=ss(1.445,1.374,c[:,1]); c[:,0]=sg*(np.abs(c[:,0])*(1-k_)+(xs_+.0002)*k_); z2=np.array([np.nanmax([hz(sg*(abs(x)-e),y) for e in(.0004,.0010,.0016)]+[-1.]) for x,y in c]); g_=z2>-.5; z2=np.interp(np.arange(n),np.flatnonzero(g_),z2[g_]); z2=nd.gaussian_filter1d(nd.maximum_filter1d(z2,3),2.,mode='nearest')+.0003; print('外の線の奥行きの直し mm',np.round((z2-z)[::6]*1e3,1)); z=z*(1-k_)+np.minimum(z,z2)*k_

        o=len(P)
        for i in range(n):
            for e in(-1,1): q=np.array([c[i,0]+e*wd[i]/2,c[i,1],z[i]]); P.append(q); N.append(np.array([0,0,1.])); U.append(np.array([.25,.5])); W.append(m.W[int(np.argmin(((PA-q)**2).sum(1)))])
        for i in range(n-1):
            a_=o+2*i; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])[2]>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+2,a_+1),(a_+1,a_+2,a_+3))]
PLY=(1.3600,1.3440,1.3230)      # 板の上端、板がまるごと埋める下の端、横髪の縁へ細くなって終わる高さ
def rootplate(m,L):
    """29周目: 頬の毛束の付け根と横髪の前の縁の間を、真横から見た時だけ見える片面の薄い面でふさぐ。絵では、毛束は横髪から枝分かれして、付け根に肌のすき間がない。正面からは裏になって見えない"""
    P,N,U,T,W=L; bv=bvh(np.asarray(m.P),np.asarray(m.T)); PA=np.asarray(m.P); n=36; ys_=np.linspace(PLY[0],PLY[2],n); fb_=facebvh()
    for sg in(1,-1):
        a_l=[];b_l=[]
        for y in ys_:
            h_=[(z,(lambda h:abs(h[0]) if h is not None else 0.)(bv.ray_cast(Vector((sg*.2,y,z)),Vector((-sg,0,0)),.16)[0])) for z in np.arange(.068,.030,-.00025)]
            i0=next((i for i,(z,x) in enumerate(h_) if x>.0885),None); b_l.append((h_[i0][0],h_[min(i0+4,len(h_)-1)][1]) if i0 is not None else (np.nan,np.nan))
            j=next((i for i,(z,x) in enumerate(h_) if x>.05),None); k=None if j is None else next((i for i in range(j,len(h_)) if h_[i][1]<.05 or h_[i][1]>.0885),None); a_l.append(h_[k-1][0] if k else np.nan)
        F_=lambda v:nd.gaussian_filter1d(np.interp(np.arange(n),np.flatnonzero(np.isfinite(v)),np.array(v)[np.isfinite(v)]),2.,mode='nearest')
        zb=F_(np.array([q[0] for q in b_l])); xb=F_(np.array([q[1] for q in b_l])); za=F_(np.array(a_l)); print('付け根の面',sg,(zb[::7]*100).round(2),(xb[::7]*100).round(2),(za[::7]*100).round(2))
        k_=np.clip((ys_-PLY[2])/(PLY[1]-PLY[2]),0,1); k_=np.where(k_<1,k_**1.7*(1-ss(.8,1,k_))+ss(.8,1,k_)*k_,1.); ze=zb; z0=zb-.0022; z1=ze+np.maximum(za+.0006-ze,0)*k_; z1=nd.gaussian_filter1d(z1,1.2,mode='nearest'); t_=np.radians(PLA); d=np.array([sg*np.sin(t_),0,np.cos(t_)]); nn=np.array([sg*np.cos(t_),0,-np.sin(t_)]); M_=6; o=len(P); lw=.0013*ss(PLY[1]+.004,PLY[1]-.003,ys_)*(.35+.65*ss(PLY[2],PLY[2]+.004,ys_))
        for i in range(n):
            b0=np.array([sg*(xb[i]+.0016),ys_[i],zb[i]])
            for j in range(M_):
                p_=b0+d*((z0[i]+(z1[i]-z0[i])*j/(M_-1)-zb[i])/np.cos(t_)); h_=fb_.ray_cast(Vector((sg*.2,p_[1],p_[2])),Vector((-sg,0,0)),.2)[0]
                if h_ is not None: p_[0]=sg*min(abs(p_[0]),max(abs(h_[0])+PLH,.05))      # 肌のすぐ上に置く: 斜め後ろから見て顔の外へとがって出ない
                P.append(p_); N.append(nn); U.append(np.array([.94,.5])); W.append(m.W[int(np.argmin(((PA-b0)**2).sum(1)))])
        for i in range(n-1):
            for j in range(M_-1):
                a_=o+i*M_+j; T+=[t if np.cross(P[t[1]]-P[t[0]],P[t[2]]-P[t[0]])@nn>0 else (t[0],t[2],t[1]) for t in((a_,a_+M_,a_+1),(a_+1,a_+M_,a_+M_+1))]
        e_=np.array([P[o+i*M_+M_-1] for i in range(n)]); tg=np.gradient(e_,axis=0); tg/=np.linalg.norm(tg,axis=1)[:,None]; sd=np.cross(tg,nn); sd*=np.sign(sd[:,2])[:,None]; o=len(P)
        for i in range(n):
            for e in(-.6,.4): P.append(e_[i]+nn*.0003+sd[i]*lw[i]*e); N.append(nn); U.append(np.array([.25,.5])); W.append(W[o-1])
        for i in range(n-1):
            a_=o+2*i; T+=[t if np.cross(P[t[1]]-P[t[0]],P[t[2]]-P[t[0]])@nn>0 else (t[0],t[2],t[1]) for t in((a_,a_+2,a_+1),(a_+1,a_+2,a_+3))]
PLA=10.; PLH=.0014
def strandline(m,L):
    """27周目: 頬の毛束の後ろの縁の線。面に描いた線は斜めや横から見ると細く切れるので、斜めへ向けた細い帯を縁の上に置く。正面では描いた線に重なる"""
    P,N,U,T,W=L; bv=bvh(np.asarray(m.P),np.asarray(m.T)); PA=np.asarray(m.P); n=60
    for k,sg,ph in(('tL_o',-1,62.),('tR_o',1,36.)):
        p,w=HLN.E[k]; c=np.asarray(spl(np.array(p,float),400)); c=c[(c[:,1]<136.0)&(c[:,1]>131.15)]; c=c[np.linspace(0,len(c)-1,n).round().astype(int)]/100; c=TT.wxy(sg,c) if _os.environ.get('TW','1')=='1' else c
        Z=np.array([max([h[0][2] for e in(.0004,.0010,.0016) if (h:=bv.ray_cast(Vector((x-sg*e,y,.3)),Vector((0,0,-1)),.6))[0] is not None],default=np.nan) for x,y in c]); ok=np.isfinite(Z); Z=np.interp(np.arange(n),np.flatnonzero(ok),Z[ok]); print('頬の毛の後ろの線',k,(Z[::8]*100).round(2)); Z=nd.gaussian_filter1d(Z,2.5,mode='nearest')
        ph=np.radians(ph); nn=np.array([sg*np.sin(ph),0,np.cos(ph)]); d=np.array([sg*np.cos(ph),0,-np.sin(ph)]); t=np.linspace(0,1,n); wd=(.00118 if sg<0 else .00125)*ss(0,.45,t)*ss(1.02,.8,t)+.00004; Z=Z-(0 if sg<0 else .0004)*ss(0,.3,t)*ss(1.,.9,t); o=len(P)
        if sg<0:      # 真横から見た時の、毛束の本当の後ろの端を、横から光線を当てて探す
            pi_=np.array(HLN.E['tL_i'][0],float); pi_=TT.wxy(sg,pi_/100)*100 if _os.environ.get('TW','1')=='1' else pi_; zf=[]
            for i in range(n):
                y=c[i,1]; xi_=abs(np.interp(y*100,pi_[::-1,1],pi_[::-1,0]))/100; h=bv.ray_cast(Vector((sg*(xi_*.7+abs(c[i,0])*.3),y,.3)),Vector((0,0,-1)),.6)[0]; z=h[2]-.0004; pv=None
                while z>.02:
                    h=bv.ray_cast(Vector((sg*.2,y,z)),Vector((-sg,0,0)),.2)[0]
                    if h is None or abs(h[0])<xi_-.004 or (pv is not None and abs(abs(h[0])-pv)>.0022): break
                    pv=abs(h[0]); z-=.0001
                zf.append((z,pv if pv is not None else np.nan))
            zf=np.array(zf); print('横から見た後ろの端',(zf[::6]*100).round(2).tolist()); k_=np.isfinite(zf[:,1])&(c[:,1]<.0+1.352); Zs=np.where(k_,zf[:,0],np.nan); g_=np.flatnonzero(k_); Zs=np.interp(np.arange(n),g_,Zs[g_]); Zs=nd.gaussian_filter1d(nd.median_filter(Zs,5,mode='nearest'),1.6,mode='nearest'); Z=np.where(np.arange(n)>=g_[0],np.minimum(Z,Zs-.0002),Z)
        for i in range(n):
            for e in(-1,1): q=np.array([c[i,0],c[i,1],Z[i]])+nn*.0005+d*(e*wd[i]/2); P.append(q); N.append(nn); U.append(np.array([.25,.5])); W.append(m.W[int(np.argmin(((PA-q)**2).sum(1)))])
        for i in range(n-1):
            a_=o+2*i; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])@nn>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+2,a_+1),(a_+1,a_+2,a_+3))]
def rearline(m,L):
    """26周目: 横髪の後ろの縁の線の、耳より下の続き。内側の髪(fill)が輪郭線をかくすので、斜め前(30度)へ向けた片面の細い帯を縁のすぐ外に置く。正面では横髪のかげ、真横では輪郭線に重なる。27周目: 面の向きを正面側へ(RT_)、真横からは裏になって消える"""
    P,N,U,T,W=L; PA=np.asarray(m.P); a=np.radians(30)
    for sg,q in REDGE.items():
        q=nd.gaussian_filter1d(q,2.5,axis=0,mode='nearest'); n=len(q); nn=np.array([sg*np.sin(a),0,np.cos(a)]); RT_=-.54; nv=np.array([sg*np.sin(a+RT_),0,np.cos(a+RT_)]); d=np.array([sg*np.cos(a),0,-np.sin(a)]); y=q[:,1]; fd=np.interp(y*100,[127,129,131.6,134.5],[4.9,4.93,5.02,5.6])/100; lf=np.where(y>1.27,np.clip(fd-q@[sg*.5,0,.866],.0006,.02),.0006); w=.0021*ss(1.356,1.347,y)*ss(1.236,1.262,y)+.00005; o=len(P); print('後ろの縁',sg,(q[::8]*100).round(1).tolist())
        for i in range(n):
            for e in(-.25,1): p=q[i]+nn*lf[i]+(d*np.cos(RT_)-nn*np.sin(RT_))*w[i]*e/np.cos(RT_); P.append(p); N.append(nv); U.append(np.array([.25,.5])); W.append(m.W[int(np.argmin(((PA-p)**2).sum(1)))])
        for i in range(n-1):
            a_=o+2*i; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])@nv>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+2,a_+1),(a_+1,a_+2,a_+3))]
SD_L=[(sg,[(7.0,148.7),(6.35,146.3),(5.8,144),(5.45,142),(5.28,140),(5.32,138.4),(5.5,136.9)],(.0,.07,.10,.115,.115,.11,.09),40.) for sg in(-1,1)]
LVN=[int(v) for v in _os.environ.get('LVN','1,1').split(',')]      # 32周目: よろい戸を1枚ずつの帯に替えた(細い板を並べると、60度前後から見た時に縞になる)
SPH=[[58.,61.],[58.,61.]]      # 32周目: 40,52 から。60度前後で細くつぶれて波打って見えるので、その前に裏にする
GRC=[130.,137.,145.,152.]; GRF=.3; SNK=0.
def sidelines(m,L):
    """真横の絵の、前髪と横髪の境の線。後ろへ40度向けた片面の細い帯なので、正面と斜め前(40度まで)からは裏になって消える"""
    P,N,U,T,W=L; bv=bvh(np.asarray(m.P),np.asarray(m.T)); PA=np.asarray(m.P); n=50
    JB=[]
    # 31周目: 境の線のすぐ前の細い影(真横の絵)。正面から見えないよう、線と同じ向きの細い帯をよろい戸のように並べる(1枚の帯だと、ふちが面から浮く)
    for sg in(-1,1):
        qs=np.array(SD_L[0][1],float); ys=np.linspace(148.2,137.7,14); zs=np.interp(ys,qs[::-1,1],qs[::-1,0])
        for y_,a_,b_,ns in((BST[0],None,BST[1],LVN[0]),(BST[2],BST[5],BST[3],LVN[1])):
            i0=np.interp(ys,y_,a_,left=0) if a_ else 0*ys+.3; i1=np.interp(ys,y_,b_,right=0); wt=np.maximum(i1-i0,0)/10
            if a_: ok_=wt>0; k0=max(np.flatnonzero(ok_)[0]-1,0); r_=slice(k0,None)
            else: r_=slice(None)
            for j in range(ns): JB.append((sg,[(float(zs[i]+i0[i]/10+wt[i]*(j+.5)/ns),float(ys[i])) for i in range(len(ys))][r_],tuple((wt*(1.5 if ns>1 else 1.05)/ns/LK)[r_]),40.,.75,None))
    JB=[(sg,q,w,ph,.25,None) for sg,q,w,ph in SD_L]+JB; EDG={}
    for sg,q,w,ph,uc,of in JB:
        ph=SPH[int(sg<0)][int(uc>.5)]
        if 1:
            if uc<.5: q=q[:-1]+[(5.42,136.95),(5.22,136.5)]; w=tuple(w[:-1])+(.09,.07)
        c=np.asarray(spl(np.array(q,float),n))/100; c=c-np.stack([(BKZ if sg<0 else BKL)*ss(1.306,1.352,c[:,1])*ss(BKT0,BKT1,c[:,1])+.0022*ss(1.43,1.47,c[:,1])*(sg<0),0*c[:,0]],1); ph=np.radians(ph); wd=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(w)),w)*LK/100/np.cos(ph)
        hx=lambda z,y:(lambda h:abs(h[0][0]) if h[0] is not None else np.nan)(bv.ray_cast(Vector((sg*.2,y,z)),Vector((-sg,0,0)),.2))
        X=np.nanmax([[hx(z+e*v*np.cos(ph)/2,y) for z,y in c for v in [.0015]] for e in(-1,0,1)],0); ok=np.isfinite(X); X=np.interp(np.arange(n),np.flatnonzero(ok),X[ok]); X=nd.gaussian_filter1d(nd.maximum_filter1d(X,3),2.,mode='nearest')+.0003+(of or 0); nn=np.array([sg*np.cos(ph),0,-np.sin(ph)]); d=np.array([sg*np.sin(ph),0,np.cos(ph)]); o=len(P)
        q0=np.c_[X-(SNK if uc<.5 else 0),c[:,1],c[:,0]-wd*np.cos(ph)/2]; em=np.ones(n)
        if uc<.5: EDG[sg]=q0+np.abs(d)*wd[:,None]*GRF
        elif GRC:      # 33周目: 斜め後ろ(130〜150度)で、影の帯が線の帯の外へはみ出さない長さにとどめる
            for A_ in np.radians(GRC):
                rr=lambda v:v[:,2]*np.sin(A_)-v[:,0]*np.cos(A_); E_=EDG[sg]; j=np.argsort(E_[:,1]); lim=np.interp(c[:,1],E_[j,1],rr(E_)[j])-.0003; em=np.minimum(em,(lim-rr(q0))/np.maximum(wd*(d[2]*np.sin(A_)-abs(d[0])*np.cos(A_)),1e-7))
            em=nd.gaussian_filter1d(np.clip(em,.0,1),1.5,mode='nearest'); print('影の帯の長さ',sg,em[::6].round(2).tolist())
        for i in range(n):
            for e in(0,1): p=np.array([sg*q0[i,0],q0[i,1],q0[i,2]])+d*wd[i]*e*em[i]; P.append(p); N.append(nn if uc<.5 else np.array([sg*.95,0,.31])); U.append(np.array([uc,.5])); W.append(m.W[int(np.argmin(((PA-p)**2).sum(1)))])
        for i in range(n-1):
            a_=o+2*i; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])@nn>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+2,a_+1),(a_+1,a_+2,a_+3))]
FXI=None; FPH=54.; FLAP=0      # 32周目: 奥の毛束は、真横だけなら絵に近いが、75〜125度で平らな灰色の板に見えたので外した
FLP=(((4.75,130),(4.8,124),(4.95,121.5),(5.55,119.6)),((7.6,130),(7.5,125),(7.2,122.5),(6.65,121),(5.55,119.6))),(((7.3,130),(7.3,125),(7.38,123.2),(7.3,120.7)),((7.8,130),(7.85,126),(7.8,124),(7.65,122.2),(7.3,120.7)))      # 真横の絵の、あごの下に見える奥の毛束。左右の縁 (z,y) cm
def innerflap(m,L,ph=None,lw=.0008):
    """32周目: 奥の横髪の内側の毛束。内側へ向けた片面の帯なので、手前の側と正面からは裏になって消え、反対側の横から見た時だけあごの下に見える"""
    ph=ph or FPH; P,N,U,T,W=L; PA=np.asarray(m.P); t=np.tan(np.radians(ph)); n=26
    for sg in(-1,1):
        k=np.flatnonzero((PA[:,0]*sg>.04)&(PA[:,1]>1.17)&(PA[:,1]<1.31)&(PA[:,2]>.03)); xi=np.percentile(PA[k,0]*sg,4); nn=np.array([-sg*np.cos(np.radians(ph)),0,-np.sin(np.radians(ph))]); print('奥の毛束',sg,round(float(xi),4)); xi=xi if FXI is None else FXI
        for j,(l,r) in enumerate(FLP):
            l,r=np.array(l,float)/100,np.array(r,float)/100; ys=1.30-(1.30-l[-1,1])*np.linspace(0,1,n)**.8; cu=lambda q:np.interp(ys,np.asarray(spl(q,200))[::-1,1],np.asarray(spl(q,200))[::-1,0]); zl,zr=cu(l),cu(r); w_=np.minimum(lw,np.maximum(zr-zl,0)/2); wr=w_*(np.clip((1.4245-ys)/.018,0,1)**.8 if x0<2 else 1); o=len(P)      # 33周目: 線の上の端を0から太らせる(四角い端が黒い棒に見えた)
            for i in range(n):
                le=.1 if ys[i]<1.235 and j==0 else .57
                for z,uc in((zl[i],le),(zl[i]+w_[i],le),(zl[i]+w_[i],.57),(zr[i]-w_[i],.57),(zr[i]-w_[i],.1),(zr[i],.1)):
                    p=np.array([sg*(xi-(z-.047)*t),ys[i],z])+nn*(.0004*(j%2)); P.append(p); N.append(np.array([0,.3,.954])); U.append(np.array([uc,.5])); W.append(m.W[k[int(np.argmin(((PA[k]-[sg*xi,ys[i],.05])**2).sum(1)))]])
            for i in range(n-1):
                for c in(0,2,4):
                    a_=o+6*i+c; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])@nn>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+6,a_+1),(a_+1,a_+6,a_+7))]
FIB=(((8.0,144.2),(8.35,143.2),(8.66,142.36),(9.2,140.4),(9.3,138.8),(9.05,137.0)),((9.75,144.2),(9.75,142),(9.7,140),(9.5,138.6),(9.05,137.0)),2.3,.9),(((9.5,143.5),(9.66,140.2),(9.8,138.4),(10.05,136.9)),((10.9,143.5),(10.9,140.),(10.65,138.2),(10.05,136.9)),1.2,.57)      # 真横の絵の、額にかかる内側の束。左右の縁 (z,y) cm、横の位置 x cm、色
def innerbang(m,L,ph=float(_os.environ.get('PI','72')),lw=.0008):
    """32周目: 前髪と額のすき間をうめる内側の束。外側と少し後ろへ向けた片面の帯で、正面からは裏になって消え、真横で額の線を隠す。
    前の端を、外側の髪のすぐ内側に置き、そこから奥へのばす(後ろの端を決めると、斜め後ろから見て外へ突き抜ける)"""
    P,N,U,T,W=L; PA=np.asarray(m.P); t=np.tan(np.radians(ph)); n=26; bv=bvh(PA,np.asarray(m.T))
    def hull(sg,y,z):      # この高さか、すぐ上の髪の面の |x|
        for d in np.arange(0,.05,.002):
            h=bv.ray_cast(Vector((sg*.2,y+d,z)),Vector((-sg,0,0)),.2)
            if h[0] is not None: return abs(h[0][0])
        return .01
    for sg in(-1,1):
        nn=np.array([sg*np.cos(np.radians(ph)),0,-np.sin(np.radians(ph))]); k=np.flatnonzero((PA[:,0]*sg>0)&(PA[:,1]>1.34)&(PA[:,1]<1.47)&(PA[:,2]>.06))
        for l,r,x0,uf in FIB:
            l,r=np.array(l,float)/100,np.array(r,float)/100; ys=l[0,1]-(l[0,1]-l[-1,1])*np.linspace(0,1,n)**.8; cu=lambda q:np.interp(ys,np.asarray(spl(q,200))[::-1,1],np.asarray(spl(q,200))[::-1,0]); zl,zr=cu(l),cu(r); w_=np.minimum(lw,np.maximum(zr-zl,0)/2); wr=w_*(np.clip((1.4245-ys)/.018,0,1)**.8 if x0<2 else 1); o=len(P)      # 33周目: 線の上の端を0から太らせる(四角い端が黒い棒に見えた)
            hx=np.array([hull(sg,y,z) for y,z in zip(ys,zr)]); hx=np.minimum(np.minimum.accumulate(nd.gaussian_filter1d(hx,2,mode='nearest')[::-1])[::-1] if 0 else nd.minimum_filter1d(hx,5),x0/100+(zr-l[0,0])*t+.012)-.004; hx=nd.gaussian_filter1d(hx,2,mode='nearest')
            for i in range(n):
                for z,uc in((zl[i],uf),(zl[i]+w_[i],uf),(zl[i]+w_[i],uf),(zr[i]-wr[i],uf),(zr[i]-wr[i],.1 if x0<2 else uf),(zr[i],.1 if x0<2 else uf)):
                    p=np.array([sg*(hx[i]-(zr[i]-z)*t),ys[i],z]); uc=uf if (uc<.5 and ys[i]>1.424) else uc; P.append(p); N.append(np.array([0,.3,.954])); U.append(np.array([uc,.5])); W.append(m.W[k[int(np.argmin(((PA[k]-p)**2).sum(1)))]])
            for i in range(n-1):
                for c in(0,2,4):
                    a_=o+6*i+c; T+=[t_ if np.cross(P[t_[1]]-P[t_[0]],P[t_[2]]-P[t_[0]])@nn>0 else (t_[0],t_[2],t_[1]) for t_ in((a_,a_+6,a_+1),(a_+1,a_+6,a_+7))]
def make(which,size=2048*KPX):
    S,dr,HL,ch=(front if which=='front' else back)()
    if which=='front':      # 31周目: 正面の線 AL/AR の折れ目(y1.450〜1.482)で、輪郭線用の面が真横から黒い点になってのぞくのを止める
        of_=S[0].olf; ps_=S[0].pos0; lA=[np.array(HLN.L[k][0],float) for k in('AL','AR')]
        def olA(D):
            o=np.array(of_(D),float); Y=Ys(D[:,1]); i=np.nonzero((Y>1.446)&(Y<1.486)&(np.abs(D[:,0])<aR_+1))[0]
            if len(i):
                q=ps_(D[i,0],D[i,1]); dx=np.minimum(*[np.abs(q[:,0]*100-np.interp(q[:,1]*100,l[::-1,1],l[::-1,0])) for l in lA]); o[i]=o[i]*(1-(1-ss(.25,.6,dx))*ss(1.448,1.453,q[:,1])*ss(1.484,1.478,q[:,1]))
            return o
        S[0].olf=olA
    m,t,ol,mask=assemble(S,size,painter(dr,HL)); ex={}
    if which=='back': rg_=m.rng; hc_=S[0]
    if which=='front' and FWK>0: m=frontwarp(m)
    if which=='front' and _os.environ.get('TW','1')=='1' and not CT: m.P=type(m.P)(TT.warp(np.asarray(m.P))) if isinstance(m.P,list) else TT.warp(np.asarray(m.P))      # 32周目: 真横で頬へ突き出していた毛束を、横髪に沿わせる
    if which=='front':      # 線の帯は、輪郭線のない別のメッシュにする
        L=[[] for _ in range(5)]; frontlines(m,L); sidelines(m,L); rearline(m,L); strandline(m,L) if not CT else 0; rootplate(m,L) if _os.environ.get('PL','1')=='1' and not CT else 0; (innerflap(m,L) if FLAP else None) if _os.environ.get('FL','1')=='1' else 0; innerbang(m,L) if _os.environ.get('FI','1')=='1' else 0; q_=np.zeros((16,32,3)); q_[:,:16]=LN; q_[:,16:27]=SHD; q_[:,16:21]=np.array(SHD)*.65+np.array(BASE)*.35; q_[:,27:]=BASE; L=[list(v) for v in L]; U_=np.array(L[2]); T_=np.array(L[3]); lk=np.abs(U_[:,0]-.25)<1e-6; sp=lambda k:(lambda ix:[np.array(L[0])[ix],np.array(L[1])[ix],U_[ix],(np.cumsum(k)-1)[T_[k[T_].all(1)]],[L[4][i] for i in ix]])(np.flatnonzero(k)); m.line=softline(sp(lk)); m.plate=(*sp(~lk),Image.fromarray((np.clip(q_,0,1)*255+.5).astype(np.uint8))) if (~lk).any() else None
    if which=='back': sT_=m.shT; m,t,ol=necklines(m,t,ol,S[0],size); m=earlines(m,size); til_=m.til; m.shT=(sT_[0],.75)
    for b,q in ch.items():
        for i,p in enumerate(q): ex[f'{b}_{i}']=(p,'head' if i==0 else f'{b}_{i-1}')
    if which=='back' and HEM=='B':      # 裏の面だけを、輪郭線のない別のメッシュにする
        a,b=[(p,q) for n_,p,q in rg_ if n_=='shin'][0]; k=((m.T>=a)&(m.T<b)).all(1); T_=m.T[k]; P_=m.P; T_=T_[(T_<a+(b-a)//2).all(1)]; g=np.cross(P_[T_[:,1]]-P_[T_[:,0]],P_[T_[:,2]]-P_[T_[:,0]]); c=P_[T_].mean(1)-[0,1.2,-.02]; T_=np.where(((g*c).sum(1)>0)[:,None],T_[:,::-1],T_); ix,iv=np.unique(T_,return_inverse=True)
        sub=(P_[ix],-m.N[ix],m.U[ix],iv.reshape(-1,3),[m.W[i] for i in ix]); Tm=m.T[~k]; ix,iv=np.unique(Tm,return_inverse=True); m2=M(m.P[ix],m.N[ix],m.U[ix],iv.reshape(-1,3),[m.W[i] for i in ix]); m2.shT=m.shT
        P0,N0,U0,T0,W0=[list(v) for v in sub]
        o_=len(P0); P0+=til_[0]; N0+=til_[1]; U0+=til_[2]; T0+=[tuple(o_+k for k in t_) for t_ in til_[3]]; W0+=til_[4]
        for sx,rw in hc_.wl:
            o_=len(P0); r_,c_=rw.shape[:2]
            for i in range(r_):
                for j in range(c_): P0.append(rw[i,j]); N0.append(np.array([sx,0,0.])); U0.append(np.array([.5,(size-13)/size])); W0.append(hc_.wf(rw[i,j]))
            for i in range(r_-1):
                for j in range(c_-1):
                    a_=o_+i*c_+j
                    for t_ in((a_,a_+1,a_+c_+1),(a_,a_+c_+1,a_+c_)): T0.append(t_ if np.cross(P0[t_[1]]-P0[t_[0]],P0[t_[2]]-P0[t_[0]])[0]*sx>0 else (t_[0],t_[2],t_[1]))
        # 25周目: 横髪の裏から頭までをふさぐ、後ろ向きの片面の幕。斜め後ろ(140〜155度)で、束のすき間にこめかみの肌が見えないように。正面と横からは裏になって見えない
        for sg,xo in((-1,[9.75,9.90,10.05,10.25,10.52,10.67,10.53,10.27]),(1,[8.70,8.70,8.80,9.05,9.55,10.13,10.38,10.29])):
            yq=np.array([138.8,139.4,140.2,141,142,143,144,145.]); xi=np.array([7.8,7.9,7.95,7.98,7.92,7.77,7.57,7.32]); ys_=np.linspace(yq[0],yq[-1],13); o_=len(P0)
            for y_ in ys_:
                for k_ in(0,.5,1): P0.append(np.array([sg*(np.interp(y_,yq,xi)*(1-k_)+np.interp(y_,yq,xo)*k_),y_,1.2])/100); N0.append(np.array([sg*.35,0,-.94])); U0.append(np.array([.5,(size-13)/size])); W0.append({'head':1.})
            for i in range(12):
                for j in range(2):
                    a_=o_+i*3+j
                    for t_ in((a_,a_+1,a_+4),(a_,a_+4,a_+3)): T0.append(t_ if np.cross(P0[t_[1]]-P0[t_[0]],P0[t_[2]]-P0[t_[0]])[2]<0 else (t_[0],t_[2],t_[1]))
        # 26周目: 後ろ髪の前の縁の下から、えりまでをうめる前向きの片面の幕(影の色)。正面と斜め前で、すその縁の線が斜めに横切って見えないように。真横と後ろからは見えない
        for sg in(-1,1):
            ys_=np.linspace(124.2,121.0,9); xo=np.interp(ys_,[121,122.5,124.2],[11.0,11.35,11.2]); o_=len(P0)
            for y_,x1_ in zip(ys_,xo):
                for k_ in(0,.5,1): P0.append(np.array([sg*(8.4*(1-k_)+x1_*k_),y_,np.interp(y_,[121,122.5,124.2],[-4.9,-4.7,-4.2])-.35*k_])/100); N0.append(np.array([sg*.35,0,.94])); U0.append(np.array([.5,(size-13)/size])); W0.append(hc_.wf(np.array([sg*.105,y_/100,-.05])))
            for i in range(8):
                for j in range(2):
                    a_=o_+i*3+j
                    for t_ in((a_,a_+1,a_+4),(a_,a_+4,a_+3)): T0.append(t_ if np.cross(P0[t_[1]]-P0[t_[0]],P0[t_[2]]-P0[t_[0]])[2]>0 else (t_[0],t_[2],t_[1]))
        sub=(np.array(P0),np.array(N0),np.array(U0),np.array(T0),W0); m2.sub=sub; m2.line=softline(BL); q_=hc_.cut; m2.cutp=hc_.pos0(q_[:,0],q_[:,1]); m=m2; print('裏の面',len(T_))
    def lown(P,N):      # 32周目: 肩の上のふくらみで法線が上を向き、アプリの光だと後ろ髪に丸い明るい斑点が出るので、下半分の上向きの分を消す
        P,N=np.asarray(P,float),np.array(N,float); t=ss(1.40,1.34,P[:,1]); N[:,1]=np.where(N[:,1]>0,N[:,1]*(1-t),N[:,1]); return N/np.linalg.norm(N,axis=1)[:,None]
    if _os.environ.get('LOWN','1')=='1':
        m.N=lown(m.P,m.N)
        if which=='back': u_=list(m.sub); u_[1]=lown(u_[0],u_[1]); m.sub=tuple(u_)
    return m,t,ol,mask,ex
