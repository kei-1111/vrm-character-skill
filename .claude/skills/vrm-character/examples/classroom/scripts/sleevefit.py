"""上着の肩とそでの骨の重みを決める。
姿勢ごとに、布を体の外へ押し出しながら伸びないように動かした「なってほしい形」を作り、それにいちばん近くなる重み(胴・肩・上腕の割合)を、となりどうしなめらかになる条件で解く。
体の形は動かさない。左だけ解いて、右は左右をひっくり返す"""
import numpy as np,os
from soup import *
import scipy.sparse as ss_
PW=dict(down=4,sh10=2,sh20=2,shF=1.5,side45=1.5,up=1.0,up25=1.4,yawn=.7,bowarm=2,elbow=1.6,cross=1.4,fwdup=1.6,bowup=1.6,back=.8)
Z_=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'poses.npz')); NAMES=list(Z_['names'])
def mats(k,J):
    """BONES の順の 3x4 行列(初めの位置 -> 姿勢)"""
    M=Z_['M'][NAMES.index(k)].copy(); h=np.array([J[b] for b in BONES]); A=M[:,:3,:3]; return A,M[:,:3,3]-np.einsum('bij,bj->bi',A,h)
def lbs(X,W,m): return np.einsum('nb,bij,nj->ni',W,m[0],X)+W@m[1]
def sd(b,P,r=.09):
    d=np.full(len(P),.05); n=np.zeros((len(P),3))
    for i,p in enumerate(P):
        c,q,_,l=b.find_nearest(Vector(p),r)
        if c is not None: q=np.array(q); d[i]=(p-np.array(c))@q; n[i]=q
    return d,n
def fit(X,D,E,J,sk,sleeve,cuff,mir,side,TB0,lam=.045,verbose=True,only=None,Wb=None):
    """X 点, D 今の重み, E 辺(どちらの側も), sleeve そでの点か, cuff 縫い目 0 -> そで口 1, side 左の点か"""
    n=len(X); ax=X[:,0]; free=side&((X[:,1]>1.045)&(ax>.030)|sleeve); iu,is_=BI['leftUpperArm'],BI['leftShoulder']
    # はじめの重み: 胴の分は体から写した物、腕の分はそでに沿ってなめらかに 1 へ
    tor=D.copy(); tor[:,[i for i,b in enumerate(BONES) if b.startswith(('left','right'))]]=0; tor[:,BI['upperChest']]+=1e-6; tor/=tor.sum(1,keepdims=True)
    BP=np.asarray(sk.P); BT=np.asarray(sk.T); BW=dense(sk.W); rest_d,_=sd(bvh(BP,BT),X); mg=np.clip(rest_d+.0012,.0050,.0085)
    e=E[(free[E]).any(1)]; L0=np.linalg.norm(X[e[:,0]]-X[e[:,1]],axis=1); deg=np.bincount(e.ravel(),minlength=n).astype(float); tg={}
    A=ss_.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); Dg=np.maximum(np.asarray(A.sum(1)).ravel(),1); lap=ss_.diags(1/Dg)@A
    R0=X-lap@X; ua=np.zeros((n,len(BONES))); ua[:,iu]=1; W0=D.copy(); k=np.where(sleeve,np.clip(.55+1.2*cuff,0,1),0)[:,None]; W0=W0*(1-k)+ua*k
    bs=np.clip((ax-.060)/.05,0,1)[:,None]*.35; Wb=D.copy() if Wb is None else Wb
    ks=[k for k in PW if only is None or k in only]
    for k in ks:
        m=mats(k,J); B=bvh(lbs(BP,BW,m),BT); TB=bvh(lbs(X,Wb,m),TB0); Y=lbs(X,W0,m); Yr=Y.copy(); fr=np.where(free)[0]; se=np.where(free&sleeve)[0]; Rm=np.einsum('nb,bij->nij',W0,m[0])
        for it in range(110):
            d=Y[e[:,0]]-Y[e[:,1]]; l=np.linalg.norm(d,axis=1); q=(l-L0)/np.maximum(l,1e-9); q=np.where(q>0,.5*q,.18*q)[:,None]*d; g=np.zeros_like(Y); np.add.at(g,e[:,0],-q); np.add.at(g,e[:,1],q); Y=Y+1.6*(g/np.maximum(deg,1)[:,None])*free[:,None]
            b=np.einsum('nij,nj->ni',Rm,R0)-(Y-lap@Y); Y=Y+.25*b*free[:,None]; Y=Y+.025*(Yr-Y)*free[:,None]
            if it>20: Y[se,1]-=.00025*cuff[se]
            if it%4==3 or it>100:
                h,nn=sd(B,Y[fr]); p=np.clip(mg[fr]-h,0,.02); Y[fr]+=nn*(p*(np.linalg.norm(nn,axis=1)>.5))[:,None]
                h,nn=sd(TB,Y[se]); p=np.clip(.0030-h,0,.02)*(h>-.05); Y[se]+=nn*(p*(np.linalg.norm(nn,axis=1)>.5)*np.clip(cuff[se]*6,0,1))[:,None]
        tg[k]=Y
    # 合わせる: 位置 = 胴 + s(肩-胴) + u(上腕-胴)
    f=np.where(free)[0]; nf=len(f); H=np.zeros((2*nf,2*nf)); g=np.zeros(2*nf); I=np.arange(nf)
    for k in ks:
        m=mats(k,J); xc=lbs(X[f],tor[f],m); a=np.einsum('ij,nj->ni',m[0][is_],X[f])+m[1][is_]-xc; b=np.einsum('ij,nj->ni',m[0][iu],X[f])+m[1][iu]-xc; t=tg[k][f]-xc; w=PW[k]/sum(PW.values())
        for p,(u,ou) in enumerate(((a,0),(b,nf))):
            g[ou+I]+=w*(u*t).sum(1)
            for v,ov in((a,0),(b,nf)): H[ou+I,ov+I]+=w*(u*v).sum(1)
    Lf=(ss_.eye(n)-lap).tocsr()[f]; Lx=Lf[:,f].toarray(); fix=np.setdiff1d(np.arange(n),f)
    for o,b in((0,is_),(nf,iu)):
        c=np.asarray(Lf[:,fix]@D[fix,b]).ravel(); H[o:o+nf,o:o+nf]+=lam**2*Lx.T@Lx+1e-7*np.eye(nf); g[o:o+nf]-=lam**2*Lx.T@c
    rho=np.trace(H)/len(H); from scipy.linalg import cho_factor,cho_solve; cf=cho_factor(H+rho*np.eye(2*nf)); z=np.r_[D[f,is_],D[f,iu]]; u=np.zeros_like(z)
    def proj(v):
        s,q=np.maximum(v[:nf],0),np.maximum(v[nf:],0); o=np.maximum(s+q-1,0); 
        for _ in range(3): c=(s>0).astype(float)+(q>0); r=o/np.maximum(c,1); s=np.maximum(s-r*(s>0),0); q=np.maximum(q-r*(q>0),0); o=np.maximum(s+q-1,0)
        return np.r_[s,q]
    for _ in range(600): x=cho_solve(cf,g+rho*(z-u)); z=proj(x+u); u=u+x-z
    W=D.copy(); s,q=z[:nf],z[nf:]; 
    # 腕を下ろした時に肩の先とえりの角が下がりすぎないよう、肩の上だけ腕と肩の骨の分を引く(その分は胴)。ここの肌はそでの下で消してあるので、腕を上げても抜けない
    KU,KS=[float(v) for v in os.environ.get('SHK','.65,.65').split(',')]; t_=lambda a,b,v:(lambda x:x*x*(3-2*x))(np.clip((v-a)/(b-a),0,1)); g_=t_(*[float(v) for v in os.environ.get("SHW",".142,.108").split(",")],ax[f])*t_(*[float(v) for v in os.environ.get("SHY","1.170,1.205").split(",")],X[f,1]); s=s*(1-KS*g_); q=q*(1-KU*g_)
    W[f]=tor[f]*(1-s-q)[:,None]; W[f,is_]+=s; W[f,iu]+=q
    if verbose:
        for k in ks: r=np.linalg.norm(lbs(X[f],W[f],mats(k,J))-tg[k][f],axis=1)*1e3; print('そで合わせ',k,'平均 %.1f 最大 %.1f mm'%(r.mean(),r.max()))
    sw=np.array([BI[b.replace('left','right') if b.startswith('left') else b.replace('right','left')] for b in BONES]); W[mir[f]]=W[f][:,sw]; c=np.abs(X[:,0])<1e-9; W[c]=(W[c]+W[c][:,sw])/2; return W,tg
