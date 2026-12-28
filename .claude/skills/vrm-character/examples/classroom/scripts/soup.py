"""切り抜き・細分・縁・閉じた帯など、服づくりの共通部品"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
from body import *; from paint import *
from scipy.spatial import cKDTree
import bpy
from mathutils.bvhtree import BVHTree
from mathutils import Vector
BONES=list(J); BI={b:i for i,b in enumerate(BONES)}
def dense(W):
    D=np.zeros((len(W),len(BONES)))
    for i,w in enumerate(W):
        for k,v in w.items(): D[i,BI[k]]+=v
    return D/D.sum(1,keepdims=True)
def sparse(D,names=None):
    names=names or BONES; ix=np.argsort(-D,1)[:,:4]; out=[]
    for r,i in zip(D,ix): v=r[i]; v=np.where(v>.004,v,0); v=v/v.sum(); out.append({names[a]:float(b) for a,b in zip(i,v) if b>0})
    return out
class Sp:
    """A: 頂点属性 [位置3, UV2, 重み...]"""
    def __init__(s,A,T): s.A=np.asarray(A,float); s.T=np.asarray(T,int)
    P=property(lambda s:s.A[:,:3],lambda s,v:s.A.__setitem__((slice(None),slice(0,3)),v)); U=property(lambda s:s.A[:,3:5],lambda s,v:s.A.__setitem__((slice(None),slice(3,5)),v)); W=property(lambda s:s.A[:,5:])
    def pick(s,q): v,i=np.unique(s.T[q],return_inverse=True); return Sp(s.A[v],i.reshape(-1,3))
    def key(s,e=2e-5): return np.unique(np.round(s.P/e).astype(np.int64),axis=0,return_inverse=True)[1].ravel()
    def clip(s,f):
        """f<=0 の側を残す"""
        A=list(s.A); f=np.where(np.abs(f)<1e-6,-1e-6,f); c={}; T=[]
        def mid(i,j):
            k=(min(i,j),max(i,j))
            if k not in c: a,b=k; t=f[a]/(f[a]-f[b]); c[k]=len(A); A.append(s.A[a]*(1-t)+s.A[b]*t)
            return c[k]
        for t in s.T:
            q=[]
            for a in range(3):
                i,j=t[a],t[(a+1)%3]
                if f[i]<=0: q.append(i)
                if f[i]*f[j]<0: q.append(mid(i,j))
            for a in range(1,len(q)-1): T.append((q[0],q[a],q[a+1]))
        r=Sp(np.array(A),np.array(T)); return r.pick(np.ones(len(T),bool))
    def subdiv(s,q=None):
        q=np.ones(len(s.T),bool) if q is None else q; A=list(s.A); c={}; T=[]; ke=s.key(); mark=set()
        for t in s.T[q]: 
            for a in range(3): i,j=t[a],t[(a+1)%3]; mark.add((min(ke[i],ke[j]),max(ke[i],ke[j])))
        def m(i,j):
            k=(min(i,j),max(i,j))
            if k not in c: c[k]=len(A); A.append((s.A[i]+s.A[j])/2)
            return c[k]
        for t in s.T:
            e=[(min(ke[t[a]],ke[t[(a+1)%3]]),max(ke[t[a]],ke[t[(a+1)%3]])) in mark for a in range(3)]; n=sum(e); a,b,d=t
            if n==0: T.append((a,b,d)); continue
            if n==3: x,y,z=m(a,b),m(b,d),m(d,a); T+=[(a,x,z),(x,b,y),(z,y,d),(x,y,z)]; continue
            while not(e[0] and (n==1 or e[1])): a,b,d=b,d,a; e=e[1:]+e[:1]
            x=m(a,b)
            if n==1: T+=[(a,x,d),(x,b,d)]
            else: y=m(b,d); T+=[(a,x,d),(x,b,y),(x,y,d)]
        return Sp(np.array(A),np.array(T))
    def smooth(s,w,it): Q,_=lap(s.P,s.T,np.broadcast_to(np.asarray(w,float),(len(s.A),)),it); s.P=Q
    def nrm(s): return vn(s.P,s.T,s.key())
    def rim(s):
        """縁の辺 (向き付き)"""
        k=s.key(); E={}
        for t in s.T:
            for a in range(3): i,j=t[a],t[(a+1)%3]; E.setdefault((min(k[i],k[j]),max(k[i],k[j])),[]).append((i,j))
        return [v[0] for v in E.values() if len(v)==1]
def bvh(P,T): return BVHTree.FromPolygons(np.asarray(P).tolist(),np.asarray(T).tolist())
def push(P,bs,m,w=1.):
    """面 bs から m 以上離す(内側なら外へ)"""
    P=P.copy(); m=np.broadcast_to(m,(len(P),)); w=np.broadcast_to(w,(len(P),))
    for b in bs:
        for i,p in enumerate(P):
            c,n,_,d=b.find_nearest(Vector(p),.08)
            if c is None: continue
            c,n=np.array(c),np.array(n); h=(p-c)@n
            if h<m[i]: P[i]=p+n*(m[i]-h)*w[i]
    return P
def cast(b,x,y,sg=1):
    """正面(sg=1)/背面から見た面の奥行き"""
    r=[]
    for a,c in zip(x,y): h=b.ray_cast(Vector((a,c,sg*1.)),Vector((0,0,-sg)),2.); r.append(h[0][2] if h[0] is not None else np.nan)
    return np.array(r)
def grid_tris(n,m,closed=False,flip=False):
    T=[]
    for j in range(n-1):
        for i in range(m if closed else m-1): a=j*m+i; b=j*m+(i+1)%m; T+=[(a,a+m,b),(b,a+m,b+m)]
    T=np.array(T); return T[:,::-1] if flip else T
def orient(P,T,out):
    """面が out(点)->外向き と逆なら裏返す"""
    f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); return T if (f*out).sum()>0 else T[:,::-1]
class Parts:
    """P,N,U,T,W(dense) をまとめる"""
    def __init__(s): s.L=[]
    def add(s,P,N,U,T,W): s.L.append((np.asarray(P,float),np.asarray(N,float),np.asarray(U,float),np.asarray(T,int),np.asarray(W,float)))
    def out(s):
        o=0;T=[]
        for l in s.L: T.append(l[3]+o); o+=len(l[0])
        return [np.concatenate([l[k] for l in s.L]) for k in(0,1,2)]+[np.concatenate(T),np.concatenate([l[4] for l in s.L])]
class Near:
    def __init__(s,P,W): s.t=cKDTree(P); s.W=W
    def __call__(s,P,k=6): d,i=s.t.query(P,k=k); w=1/(d+.002)**2; w/=w.sum(1,keepdims=True); return (s.W[i]*w[...,None]).sum(1)
def pmask(X,Y,polys,soft=.0004):
    """X,Y(m) の画素が多角形の中か"""
    m=np.zeros(X.shape,np.float32)
    for p in polys: m=np.maximum(m,pip(X,Y,p))
    return m
def pip(x,y,P):
    r=np.zeros(x.shape,bool); n=len(P)
    for i in range(n):
        (a,b),(c,d)=P[i],P[(i+1)%n]; k=((b>y)!=(d>y))&(x<(c-a)*(y-b)/(d-b+1e-12)+a); r^=k
    return r
def dline(X,Y,p,wd,sel,n=60):
    """折れ線までの距離 - 太さ/2"""
    q=spl(np.array(p,float),n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(wd)),wd)*1.25; D=np.full(X.shape,9.,np.float32); s=sel&(X>q[:,0].min()-.01)&(X<q[:,0].max()+.01)&(Y>q[:,1].min()-.01)&(Y<q[:,1].max()+.01)
    if s.any():
        a=np.stack([X[s],Y[s]],1); o=np.empty(len(a))
        for i in range(0,len(a),20000): o[i:i+20000]=(np.linalg.norm(a[i:i+20000,None]-q[None],axis=2)-w[None]/2).min(1)
        D[s]=o
    return D
F=lambda L:[((a-426)*S,(1068-b)*S) for a,b in L]; SD=lambda L:[((a-990)*S,(1068-b)*S) for a,b in L]; BK=lambda L:[(-(a-1574)*S,(1068-b)*S) for a,b in L]
