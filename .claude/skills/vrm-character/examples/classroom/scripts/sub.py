"""体の面を、頂点は動かさずに細かくする。面の角ばりで外側の線がカクカクして見える所だけ、
辺のまん中に点を足し、両端の法線から求めたなめらかな曲線(PN三角形)の上へ置く。"""
import numpy as np
from scipy.spatial import cKDTree
def weldn(P,N,r=2e-5):
    """同じ位置の点の法線をそろえる(切れ目を作らないため)"""
    k=np.round(P/r).astype(np.int64); _,i=np.unique(k,axis=0,return_inverse=True); i=i.ravel(); S=np.zeros((i.max()+1,3)); np.add.at(S,i,N); S=S[i]; n=np.linalg.norm(S,axis=1,keepdims=True); return np.where(n>1e-6,S/np.maximum(n,1e-9),N),i
def refine(A,T,part,fixed=None,tol=6e-5,mn=.0022,cap=.10):
    """A=[P3,U2,N3,W...]。fixed(P)->bool の点どうしの辺は動かさない(顔との境目)。戻り: A,T,part"""
    P,N=A[:,:3],A[:,5:8]; Nw,g=weldn(P,N); E=np.sort(np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],axis=1); E=np.unique(E,axis=0); a,b=E.T; d=P[b]-P[a]; L=np.linalg.norm(d,axis=1)
    off=-.125*((d*Nw[a]).sum(1)[:,None]*Nw[a]-(d*Nw[b]).sum(1)[:,None]*Nw[b]); m=np.linalg.norm(off,axis=1); off*=np.minimum(1,cap*L/np.maximum(m,1e-12))[:,None]; m=np.minimum(m,cap*L)
    f=np.zeros(len(E),bool) if fixed is None else (fixed(P[a])&fixed(P[b])); sharp=(Nw[a]*Nw[b]).sum(1)<.25; off[f|sharp]=0; mark=(m>tol)&(L>mn)&~f&~sharp
    # 同じ場所の辺は同じ判断にする(部品の境目と、絵の継ぎ目)
    ge=np.sort(np.c_[g[a],g[b]],axis=1); u,ix=np.unique(ge,axis=0,return_inverse=True); ix=ix.ravel(); mk=np.zeros(len(u),bool); np.logical_or.at(mk,ix,mark); mark=mk[ix]&~f
    s=mark; M=(A[a[s]]+A[b[s]])/2; M[:,:3]+=off[s]; n=N[a[s]]+N[b[s]]; M[:,5:8]=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
    ky=lambda i,j:np.minimum(i,j).astype(np.int64)*len(A)+np.maximum(i,j); K=ky(a[s],b[s]); o=np.argsort(K); K=K[o]; new=len(A)+o
    def mid(i,j): q=ky(i,j); p=np.clip(np.searchsorted(K,q),0,max(len(K)-1,0)); return np.where(K[p]==q,new[p],-1)
    m01,m12,m20=mid(T[:,0],T[:,1]),mid(T[:,1],T[:,2]),mid(T[:,2],T[:,0]); B=np.r_[A,M]; R=[]; pt=[]
    for t,x,y,z,k in zip(T,m01,m12,m20,part):
        i,j,l=t; c=int(x>=0)+int(y>=0)+int(z>=0)
        if c==0: r=[(i,j,l)]
        elif c==3: r=[(i,x,z),(x,j,y),(z,y,l),(x,y,z)]
        elif c==1: r=[(i,x,l),(x,j,l)] if x>=0 else [(j,y,i),(y,l,i)] if y>=0 else [(l,z,j),(z,i,j)]
        else:
            if x<0: i,j,l,x,y,z=j,l,i,y,z,x      # まん中が無い辺を (l,i) 側へ回す
            elif y<0: i,j,l,x,y,z=l,i,j,z,x,y
            r=[(x,j,y)]+([(i,x,y),(i,y,l)] if np.linalg.norm(B[i,:3]-B[y,:3])<np.linalg.norm(B[x,:3]-B[l,:3]) else [(i,x,l),(x,y,l)])
        R+=r; pt+=[k]*len(r)
    return B,np.array(R),np.array(pt),float(np.linalg.norm(off[s],axis=1).max()) if s.any() else 0.

def smooth(out,Sp,tol=1.2e-4,mn=.004,cap=.05):
    """部品の辞書をまとめて細かくする。開いた縁(顔との境目など)は動かさない"""
    ks=list(out); of=np.cumsum([0]+[len(q.A) for q in out.values()]); A=np.concatenate([q.A for q in out.values()]); T=np.concatenate([q.T+k for q,k in zip(out.values(),of)]); pt=np.concatenate([np.full(len(q.T),i) for i,q in enumerate(out.values())])
    _,g=weldn(A[:,:3],A[:,5:8]); t=g[T]; t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0])]; E=np.sort(np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]],axis=1); u,c=np.unique(E,axis=0,return_counts=True); bd=np.zeros(g.max()+1,bool); bd[u[c!=2].ravel()]=True; bv=bd[g]
    ix=cKDTree(A[:,:3]); fx=lambda P:bv[ix.query(P)[1]]; n0=len(T); A,T,pt,m=refine(A,T,pt,fx,tol,mn,cap); print('体の面',n0,'→',len(T),'足した点の動き 最大mm',round(m*1000,2)); r={}
    for i,k in enumerate(ks): q=T[pt==i]; w,j=np.unique(q,return_inverse=True); r[k]=Sp(A[w],j.reshape(-1,3))
    return r
def mesh(m,tol=1.0e-4,mn=.003,cap=.045,keep=None,rim=.77):
    """部品の辞書(P,N,U,T,W)を1つ細かくする。keep(P)->bool の所は動かさない。重みは4つまで"""
    nm=sorted({k for w in m['W'] for k in w}); ix={k:i for i,k in enumerate(nm)}; D=np.zeros((len(m['P']),len(nm)))
    for i,w in enumerate(m['W']):
        for k,v in w.items(): D[i,ix[k]]=v
    T=np.asarray(m['T']); A=np.concatenate([m['P'],m['U'],m['N'],D],1).astype(float); _,g=weldn(A[:,:3],A[:,5:8]); t=g[T]; ok=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0]); E=np.sort(np.r_[t[ok][:,[0,1]],t[ok][:,[1,2]],t[ok][:,[2,0]]],axis=1); u,c=np.unique(E,axis=0,return_counts=True); bd=np.zeros(g.max()+1,bool); bd[u[c==1].ravel()]=True; bv=bd[g]
    tt=t[ok]; pp=np.zeros((g.max()+1,3)); pp[g]=A[:,:3]; fn=np.cross(pp[tt[:,1]]-pp[tt[:,0]],pp[tt[:,2]]-pp[tt[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-15); ee=np.sort(np.r_[tt[:,[0,1]],tt[:,[1,2]],tt[:,[2,0]]],axis=1); ff=np.tile(np.arange(len(tt)),3); o=np.lexsort((ee[:,1],ee[:,0])); ee,ff=ee[o],ff[o]; s2=(ee[1:]==ee[:-1]).all(1)&((fn[ff[1:]]*fn[ff[:-1]]).sum(1)<rim)
    fe=np.zeros(g.max()+1,bool); fe[ee[1:][s2].ravel()]=True; bv=bv|fe[g]; print('折り返しの縁の点',int(fe.sum()))  # そで口、すそ、えりの端は動かさない
    tr=cKDTree(A[:,:3]); fx=lambda P:bv[tr.query(P)[1]]|(keep(P) if keep else False); n0=len(T); A,T,_,q=refine(A,T,np.zeros(n0),fx,tol,mn,cap); print(m['name'],'の面',n0,'→',len(T),'足した点の動き 最大mm',round(q*1000,2))
    import soup; r=dict(m); r.update(P=A[:,:3],U=A[:,3:5],N=A[:,5:8],T=T,W=soup.sparse(A[:,8:],nm)); return r
