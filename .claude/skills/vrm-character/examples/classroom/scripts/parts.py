import sys; sys.path.insert(0,'/home/user/w/s')
from gx import *
class M:
    """triangle soup with joint names"""
    def __init__(s,P,N,U,T,W,morph=None): # W: list of dict name->weight
        s.P=np.asarray(P,float); s.N=np.asarray(N,float); s.U=np.asarray(U,float); s.T=np.asarray(T,int); s.W=W; s.D=morph
    def compact(s):
        v,inv=np.unique(s.T,return_inverse=True); 
        return M(s.P[v],s.N[v],s.U[v],inv.reshape(-1,3),[s.W[i] for i in v],None if s.D is None else [d[v] for d in s.D])
def wd(m): 
    out=[]
    for jn,w in zip(m['JN'],m['WEIGHTS_0']):
        d={}
        for n,x in zip(jn,w):
            if x>1e-4: d[str(n)]=d.get(str(n),0)+float(x)
        t=sum(d.values()); out.append({k:v/t for k,v in d.items()})
    return out
def sub(m,mats=None,prims=None,W=None):
    ix=np.concatenate([t for k,(mt,t) in enumerate(m['prims']) if (mats is not None and mt in mats) or (prims is not None and k in prims)])
    return M(m['POSITION'],m['NORMAL'],m['TEXCOORD_0'],ix,W,m['morph'] or None).compact()
def cat(ms):
    P=np.concatenate([m.P for m in ms]);N=np.concatenate([m.N for m in ms]);U=np.concatenate([m.U for m in ms]);o=0;T=[];W=[]
    for m in ms: T.append(m.T+o); o+=len(m.P); W+=m.W
    D=None
    if ms[0].D is not None: D=[np.concatenate([m.D[k] for m in ms]) for k in range(len(ms[0].D))]
    return M(P,N,U,np.concatenate(T),W,D)
def normals(P,T):
    n=np.zeros_like(P); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    for k in range(3): np.add.at(n,T[:,k],f)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
