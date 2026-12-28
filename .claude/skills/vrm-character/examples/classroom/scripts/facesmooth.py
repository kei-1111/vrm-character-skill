"""頬・口のまわり・こめかみを1つのゆるい面にならす (奥行き z だけを動かすので、正面の輪郭は変わらない)。
曲がりの少ない面(薄い板)を、目のまわり・あごの線・横顔の真ん中・斜め前の輪郭の線を通るように解き、鼻と唇だけ細い山として足す。"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.interpolate import PchipInterpolator as PI
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def smp(L): a=np.array(sorted(L),float); return PI(a[:,0],a[:,1])
# 斜め前(29.5度)の絵の、奥の頬の線の真ん中: 高さ -> h=.870|x|+.492z  (元の絵と髪なしの絵の平均)
FARL=smp([(1.2560,.0412),(1.2585,.0446),(1.261,.0479),(1.2635,.0509),(1.266,.0539),(1.2685,.0576),(1.271,.0604),(1.2735,.0640),(1.276,.0666),(1.2785,.0696),(1.281,.0723),(1.2835,.0749),(1.286,.0773),(1.2885,.0794),(1.291,.0812),(1.2935,.0831),(1.296,.0845),(1.2985,.0856),(1.301,.0866),(1.3035,.0876),(1.306,.0880),(1.3085,.0886),(1.311,.0892),(1.3135,.0896),(1.321,.0908),(1.3235,.0914),(1.326,.0918),(1.331,.0929),(1.336,.0939)])
_F0=FARL; FARL=lambda y:_F0(y)-.0009*ss(1.2575,1.2640,y)*(1-.45*ss(1.291,1.297,y))*ss(1.336,1.329,y)-(.0011*ss(1.268,1.276,y)+.0004*ss(1.274,1.281,y)*ss(1.294,1.286,y))*ss(1.336,1.329,y)      # 輪郭線の太さの分だけ内へ
# 鼻と唇を除いた、顔の真ん中の線(ゆるい面の側)
MIDB=smp([(1.256,.0790),(1.262,.0845),(1.269,.0872),(1.276,.0888),(1.284,.0908),(1.292,.0928),(1.300,.0955),(1.308,.0978),(1.316,.0991),(1.324,.0988),(1.332,.0979),(1.342,.0966),(1.352,.0962),(1.36,.0966),(1.366,.0971),(1.372,.0976)])
WD=smp([(1.25,.013),(1.270,.0135),(1.278,.0105),(1.284,.0082),(1.291,.0070),(1.298,.0075),(1.303,.0085),(1.308,.0085),(1.318,.0085),(1.326,.0085),(1.336,.0100),(1.345,.011),(1.36,.011)])
def cotL(P,T):
    n=len(P); I=[];J=[];V=[]; A=np.zeros(n)
    for k in range(3):
        i,j,l=T[:,k],T[:,(k+1)%3],T[:,(k+2)%3]; u,v=P[i]-P[l],P[j]-P[l]; c=(u*v).sum(1)/np.maximum(np.linalg.norm(np.cross(u,v),axis=1),1e-10); c=np.clip(c,.02,8)*.5; I+=[i,j];J+=[j,i];V+=[c,c]
    ar=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)/6
    for k in range(3): np.add.at(A,T[:,k],ar)
    W=sp.csr_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),shape=(n,n)); return sp.diags(np.asarray(W.sum(1)).ravel())-W,A
def cut(P,E,y):
    a,b=P[E[:,0],1]-y,P[E[:,1],1]-y; q=a*b<0; i,j=E[q].T; t=a[q]/(a[q]-b[q]); return i,j,t,P[i]*(1-t)[:,None]+P[j]*t[:,None]
def solve(P,T,wf=6.,wm=2.,it=6,verbose=1):
    """戻り: 新しい P (z だけ変わる)"""
    n=len(P); E=np.unique(np.sort(np.r_[T[:,:2],T[:,1:],T[:,[2,0]]],1),axis=0); e,c=np.unique(np.sort(np.r_[T[:,:2],T[:,1:],T[:,[2,0]]],1),axis=0,return_counts=True); bd=np.unique(e[c==1]); eye=bd[P[bd,2]>.05]
    from scipy.spatial import cKDTree
    x,y,z=P.T; a=np.abs(x); nr=np.zeros_like(P); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    for k in range(3): np.add.at(nr,T[:,k],f)
    nr/=np.maximum(np.linalg.norm(nr,axis=1,keepdims=True),1e-14)
    de=cKDTree(P[eye][:,:2]).query(P[:,:2])[0]
    ys=np.arange(1.2555,1.372,.0015); pm=np.array([(lambda Q:Q[(np.abs(Q[:,0])<.004)&(Q[:,2]>.05),2].max())(cut(P,E,v)[3]) for v in ys]); prof=PI(ys,pm)      # いまの横顔(変えない)
    yc=np.clip(y,1.2555,1.3705); bump=np.maximum(prof(yc)-MIDB(np.clip(yc,1.256,1.372)),-.004)*np.exp(-(a/WD(np.clip(y,1.25,1.36)))**2)*(z>.05)*ss(1.366,1.355,y)*ss(1.2555,1.262,y)
    free=(z>.004)&(y>1.2560)&(y<1.385)&(nr[:,1]>-.62)&(de>.0045)&~np.isin(np.arange(n),bd); free&=~((y<1.300)&(nr[:,1]<-.45)&(z<.055))
    L,A=cotL(P,T); m=np.sqrt(np.maximum(A,1e-9)); LM=sp.diags(1/m)@L; F=np.where(free)[0]; R=np.where(~free)[0]; near=np.unique(np.r_[F,e[free[e].any(1)].ravel()]); LM=LM[near]
    B=P.copy(); B[free,2]-=bump[free]; sc=.004**2/1e-3      # なめらかさの重み(長さの単位をそろえる)
    for k in range(it):
        rows=[];d=[]
        def row(i,j,t,cz,val,w): r=sp.csr_matrix(([cz*(1-t)*w,cz*t*w],([0,0],[i,j])),shape=(1,n)); rows.append(r); d.append(val*w)
        err=[]
        for v in np.arange(1.262,1.3375,.0025):
            i,j,t,Q=cut(B,E,v)
            for s in(1,-1):
                q=(Q[:,0]*s>0)&(Q[:,2]>.02); h=.870*np.abs(Q[:,0])+.492*(Q[:,2]); h[~q]=-9; o=np.argmax(h); err.append(h[o]-FARL(v)); 
                row(i[o],j[o],t[o],.492,FARL(v)-.870*abs(Q[o,0]),wf*(1 if v<1.325 else .5))
        for v in np.arange(1.262,1.3715,.0025):
            i,j,t,Q=cut(B,E,v); q=np.where((np.abs(Q[:,0])<.012)&(Q[:,2]>.05))[0]
            for o in q[np.argsort(np.abs(Q[q,0]))][:4]: row(i[o],j[o],t[o],1.,float(MIDB(v)),wm)
        if verbose and k==it-1: print(np.round(np.array(err)[::2]*1e3,1)); print('斜め前の線の差 mm 平均',np.round(np.mean(np.abs(err))*1e3,2),'最大',np.round(np.max(np.abs(err))*1e3,2))
        C=sp.vstack(rows).tocsr(); d=np.array(d); M=sp.vstack([LM*sc,C,sp.identity(n)*.02]).tocsr(); rhs=np.r_[np.zeros(LM.shape[0]),d,B[:,2]*.02]-M[:,R]@B[R,2]; MF=M[:,F]; zf=sl.spsolve((MF.T@MF).tocsc(),MF.T@rhs); B[F,2]+=.8*(zf-B[F,2])
    # 鼻と唇の山は、できた面の真ん中の線と、もとの横顔の差から作り直す(横顔は変わらない)
    bm=np.array([(lambda Q:Q[(np.abs(Q[:,0])<.004)&(Q[:,2]>.05),2].max())(cut(B,E,v)[3]) for v in ys]); from scipy.ndimage import gaussian_filter1d as g1; hb=PI(ys,g1(pm-bm,.8)); bump=hb(yc)*np.exp(-(a/WD(np.clip(y,1.25,1.36)))**2)*(z>.05)*ss(1.3705,1.364,y)*ss(1.2555,1.2585,y); N=B.copy(); N[free,2]+=bump[free]; return N,free
FRONT=smp([(1.2545,.0020),(1.2561,.0056),(1.2596,.0134),(1.263,.0202),(1.2665,.0266),(1.27,.0320),(1.2735,.0373),(1.277,.0422),(1.2804,.0465),(1.2839,.0504),(1.2874,.0537),(1.2909,.0564),(1.2943,.0585),(1.2978,.0605),(1.3013,.0623),(1.3048,.0639),(1.3083,.0652),(1.3118,.0663),(1.3153,.0673),(1.3200,.0684)])
def jawup(P,T,up=.0075):
    """あごの線を、耳に近い側ほど上げる(斜め前と髪なしの絵: 耳の下で丸く上がる)。正面の輪郭になる z>4cm は動かさない"""
    E=np.unique(np.sort(np.r_[T[:,:2],T[:,1:],T[:,[2,0]]],1),axis=0,return_counts=True); bd=np.unique(E[0][E[1]==1]); bd=bd[P[bd,2]<.05]
    from scipy.spatial import cKDTree
    x,y,z=P.T; jl=np.interp(z,[-.02,-.006,.007,.015,.025,.036,.045],[1.309,1.3035,1.2915,1.284,1.2744,1.2645,1.2600]); k=smp([(-.03,0),(-.014,.45),(-.004,1),(.006,1),(.016,.62),(.026,.24),(.036,.04),(.043,0),(.12,0)])(np.clip(z,-.03,.12)); w=np.exp(-(np.clip((y-jl)/np.where(y>jl,.020,.013),-4,4))**2)*ss(.012,.034,np.abs(x))*ss(0,.012,cKDTree(P[bd]).query(P)[0]); Q=P.copy(); Q[:,1]+=up*k*w; return Q
def sidex(P,T):
    """耳の前から頬の横の面の折れ目をならす(x だけ)。正面の輪郭の線より外へは出さない"""
    n=len(P); e,c=np.unique(np.sort(np.r_[T[:,:2],T[:,1:],T[:,[2,0]]],1),axis=0,return_counts=True); bd=np.zeros(n,bool); bd[e[c==1]]=1; x,y,z=P.T; a=np.abs(x); L,A=cotL(P,T); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); nr=np.zeros_like(P)
    for k in range(3): np.add.at(nr,T[:,k],f)
    nr/=np.maximum(np.linalg.norm(nr,axis=1,keepdims=True),1e-14); free=(z>-.014)&(z<.052)&(y>1.279)&(y<1.352)&(a>.040)&(nr[:,1]>-.55)&~bd; F=np.where(free)[0]; R=np.where(~free)[0]; near=np.unique(e[free[e].any(1)].ravel()); LM=(sp.diags(1/np.sqrt(np.maximum(A,1e-9)))@L)[near]*.016; M=sp.vstack([LM,sp.identity(n)*.05]).tocsr(); rhs=np.r_[np.zeros(len(near)),x*.05]-M[:,R]@x[R]; MF=M[:,F]; Q=P.copy(); Q[F,0]=sl.spsolve((MF.T@MF).tocsc(),MF.T@rhs); lim=FRONT(np.clip(Q[:,1],1.2545,1.32))+np.clip(Q[:,1]-1.32,0,1)*.45-.0010*ss(.045,.025,z); Q[F,0]=np.sign(x[F])*np.minimum(np.abs(Q[F,0]),np.maximum(lim[F],0)); return Q
def smooth(P,T): return solve(sidex(jawup(P,T),T),T,verbose=1)[0]
if __name__=='__main__':
    import sys; D=np.load('/tmp/dump.npz'); P,T=D['P'],D['T']; N=smooth(P,T); d=(N[:,2]-P[:,2])*1e3; print('動いた量 mm',d.min().round(1),d.max().round(1)); np.savez('/tmp/dump2.npz',P=N,T=T)
