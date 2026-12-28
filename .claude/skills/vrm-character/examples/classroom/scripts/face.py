import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
from body import *; from paint import *
from scipy.interpolate import LinearNDInterpolator as LI
import bpy
f0=g.mesh(0); TN=[t.split('Fcl_')[-1] for t in f0['tn']]
WANT={'aa':(),'ih':(),'ou':(),'ee':(),'oh':(),'blinkLeft':('EYE_Close_L',),'blinkRight':('EYE_Close_R',),'happy':('EYE_Close',),'angry':('EYE_Angry',),'sad':('EYE_Sorrow',),'relaxed':(),'surprised':('EYE_Surprised',)}
EXTRA=('wink','jitome','emptyEyes','shocked','starEyes','tearful','shy','scheming'); WANT.update({k:() for k in EXTRA})      # 27周目: 追加の表情8つ
G3=None; MK=list(WANT); FW=ren(wd(f0)); S5=.266/271
EC=np.array([.0435,1.3536])
def px(X,Y): return np.array([(150+X/7.728-240)*S5,1.52-((410+Y/7.728)-291)*S5])   # 絵の拡大図 -> m
def warp(P):
    P=P.copy(); x,y,z=P.T; s=np.where(x>=0,1.,-1.); ax=np.abs(x)
    fr=ss(.03,.055,z)
    r=np.sqrt(((ax-.0445)/.036)**2+((y-1.3485)/.027)**2); w=(1-ss(.85,1.7,r))*fr
    P[:,1]+=w*(.0048+(y-1.3485)*.03); P[:,0]+=s*w*(-.0006)
    lo=np.exp(-((ax-.0440)/.020)**4)*ss(1.3480,1.3400,y)*ss(1.3270,1.3340,y)*fr; P[:,1]-=lo*.0016
    # 鼻先を上げる
    n=np.exp(-(x/.012)**2-((y-1.309)/.013)**2)*fr; P[:,1]+=n*.0105; P[:,2]+=n*.0022
    m=np.exp(-(x/.022)**2-((y-1.287)/.012)**2)*fr; P[:,2]+=m*.0022
    c=np.exp(-(x/.030)**2-((y-1.262)/.016)**2)*ss(.02,.05,z); P[:,2]+=c*.0065; P[:,1]+=c*.0015
    # 頬から顎の線
    j=np.exp(-((y-1.281)/.016)**2)*ss(.02,.05,ax)*ss(.0,.03,z); P[:,0]+=s*j*.0022
    return P
XF=lambda P:narrow(warp(head0(P)))
def raw(mats=None,prims=None,X=XF):
    m=sub(f0,mats=mats,prims=prims,W=FW); b=m.P*R; m.P=X(b); m.D={k:(X(b+sum(m.D[TN.index(t)] for t in v)*R)-m.P if v else np.zeros_like(m.P)) for k,v in WANT.items()}; m.N=m.N*R; m.Pb=b
    for k,v in dict(angry=1.5).items(): m.D[k]=m.D[k]*v
    if G3 is not None: m.P=carry(m.P)
    return m
OLF=1.2/2.1
FACE=dict(shift=.75,toony=.97,ol=((.17,.12,.15),2.85))    # 輪郭線は体と同じ太さを上限にし、絵(olw)で顔は 1.2mm にする
if 0: FACE_=dict(shift=.62)                          # 顔には光の向きによる影を出さず、あごの下の影は絵で塗る
def mk(name,P,N,U,T,W,D=None,**k):
    if name=='face': k.update(FACE)
    return dict(name=name,P=P,N=N,U=U,T=T,W=W,D=D,**k)
def join(ms):
    o=0;T=[]
    for m in ms: T.append(m.T+o); o+=len(m.P)
    r=M(np.concatenate([m.P for m in ms]),np.concatenate([m.N for m in ms]),np.concatenate([m.U for m in ms]),np.concatenate(T),sum([list(m.W) for m in ms],[])); r.D={k:np.concatenate([m.D[k] if m.D else np.zeros((len(m.P),3)) for m in ms]) for k in MK}; return r
# ---------------- 顔の面
fi=[i for i,(a,t) in enumerate(f0['prims']) if a==7]
skinf=raw(prims=[fi[0]]); ea=[]
def closemouth(m):
    """口の切れ目を閉じ(口は別の部品で描く)、唇のふくらみをならす"""
    P=m.P; q=(P[:,2]>.06)&(np.abs(P[:,1]-1.2880)<.0006)&(np.abs(P[:,0])<.0136); lo=np.where(q&(P[:,1]<1.28805))[0]; up=np.where(q&(P[:,1]>=1.28805))[0]
    for i in lo: j=up[np.argmin(np.abs(P[up,0]-P[i,0]))]; P[i]=P[j]
    w=np.exp(-(np.abs(P[:,0])/.030)**4-((P[:,1]-1.287)/.016)**4)*(P[:,2]>.05); m.P,_=lap(P,m.T,w,25); m.N=vn(m.P,m.T,np.unique(np.round(m.P/2e-5).astype(np.int64),axis=0,return_inverse=True)[1].ravel())
closemouth(skinf)

def scalp(sk):
    c=sk.U[sk.T].mean(1); return (c[:,0]>.37)&(c[:,0]<.63)&(c[:,1]>.78)&(sk.Pb[sk.T].mean(1)[:,1]>1.40)
def weld(P,e=1e-4): return np.unique(np.round(P/e).astype(np.int64),axis=0,return_inverse=True)[1].ravel()
def edges(T): 
    E=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); return np.unique(E,axis=0,return_counts=True)
def loopsub(T,P,L=0.,fixed=None,sel=None):
    """Loop の細分(長さ L 以上の辺だけ割る)。戻り: 新しい点=S@元の点, 三角形, 元の三角形の番号。fixed: 縁のうち動かさない点"""
    n=len(P); E,c=edges(T); nb=[[] for _ in range(n)]; bd=[[] for _ in range(n)]; op={}
    for (i,j),k in zip(E,c):
        nb[i].append(j); nb[j].append(i)
        if k==1: bd[i].append(j); bd[j].append(i)
    for t in T:
        for a in range(3): i,j,o=t[a],t[(a+1)%3],t[(a+2)%3]; op.setdefault((min(i,j),max(i,j)),[]).append(o)
    R=[]
    for v in range(n):
        if fixed is not None and fixed[v]: R.append({v:1.}); continue
        if bd[v]: R.append({v:.75,bd[v][0]:.125,bd[v][1]:.125} if len(bd[v])==2 else {v:1.}); continue
        k=len(nb[v]); be=(5/8-(3/8+np.cos(2*np.pi/k)/4)**2)/k; d={o:be for o in nb[v]}; d[v]=1-k*be; R.append(d)
    id_={}
    for (i,j),k in zip(E,c):
        if np.linalg.norm(P[i]-P[j])<L or (sel is not None and not(sel[i] and sel[j])): continue
        id_[(i,j)]=len(R); R.append({i:.5,j:.5} if k==1 else {i:.375,j:.375,op[(i,j)][0]:.125,op[(i,j)][1]:.125})
    O=[];src=[]
    for k,t in enumerate(T):
        a,b,d=t; m=[id_.get((min(x,y),max(x,y))) for x,y in((a,b),(b,d),(d,a))]; q=sum(x is not None for x in m)
        if q==0: r=[(a,b,d)]
        elif q==3: r=[(a,m[0],m[2]),(m[0],b,m[1]),(m[2],m[1],d),(m[0],m[1],m[2])]
        else:
            while not(m[0] is not None and (q==1 or m[1] is not None)): a,b,d=b,d,a; m=m[1:]+m[:1]
            r=[(a,m[0],d),(m[0],b,d)] if q==1 else [(a,m[0],d),(m[0],b,m[1]),(m[0],m[1],d)]
        O+=r; src+=[k]*len(r)
    S=np.zeros((len(R),n)); 
    for i,d in enumerate(R):
        for j,w in d.items(): S[i,j]+=w
    return S,np.array(O),np.array(src)
def loops(T):
    """縁の輪(点の並び)"""
    E,c=edges(T); nx={}
    k={tuple(e) for e in E[c==1]}
    for t in T:
        for a in range(3):
            i,j=t[a],t[(a+1)%3]
            if (min(i,j),max(i,j)) in k: nx.setdefault(i,[]).append(j)
    out=[]
    while nx:
        L=[next(iter(nx))]
        while L:
            q=nx[L[-1]]; n=q.pop()
            if not q: del nx[L[-1]]
            if n in L: i=L.index(n); out.append(L[i:]); L=L[:i+1] if n in nx else []
            else: L.append(n)
    return out
# ---- 絵から読んだ線(m)。横顔は絵が正面より約5mm上にずれているので下げて使う
def smp(L): a=np.array(sorted(L),float); return PI(a[:,0],a[:,1])
FRONT=smp([(1.2545,.0020),(1.2561,.0056),(1.2596,.0134),(1.263,.0202),(1.2665,.0266),(1.27,.0320),(1.2735,.0373),(1.277,.0422),(1.2804,.0465),(1.2839,.0504),(1.2874,.0537),(1.2909,.0564),(1.2943,.0585),(1.2978,.0605),(1.3013,.0623),(1.3048,.0639),(1.3083,.0652),(1.3118,.0663),(1.3153,.0673),(1.3200,.0684)])
FAR=smp([(1.2539,.0372),(1.2574,.0452),(1.2609,.0508),(1.2643,.0556),(1.2678,.0600),(1.2713,.0650),(1.2748,.0695),(1.2783,.0739),(1.2817,.0776),(1.2852,.0811),(1.2887,.0841),(1.2922,.0867),(1.2957,.0888),(1.2991,.0904),(1.3026,.0916),(1.3096,.0933),(1.3165,.0946),(1.3235,.0958),(1.3304,.0969),(1.3374,.0980),(1.3443,.0986),(1.352,.0986),(1.360,.0975)])
MID=smp([(1.2545,.0700),(1.2560,.0738),(1.2580,.0768),(1.261,.0798),(1.265,.0830),(1.270,.0866),(1.276,.0896),(1.282,.0922),(1.288,.0948),(1.294,.0966),(1.302,.0978),(1.312,.0980),(1.322,.0974),(1.332,.0966),(1.342,.0960),(1.352,.0958),(1.362,.0963),(1.372,.0972)])
# 鼻と唇を足した横顔 (元の絵の y-.005)
PROF=smp([(1.2560,.0770),(1.2578,.0808),(1.2595,.0828),(1.262,.0849),(1.265,.0862),(1.269,.0873),(1.2735,.0887),(1.2765,.0893),(1.2788,.0912),(1.2812,.0928),(1.2835,.0940),(1.2862,.0946),(1.2885,.0952),(1.2908,.0970),(1.2932,.0995),(1.2955,.1013),(1.2985,.1023),(1.3020,.1033),(1.3055,.1050),(1.3100,.1076),(1.3150,.1103),(1.3195,.1128),(1.3225,.1137),(1.3245,.1124),(1.3280,.1080),(1.3315,.1040),(1.3350,.1008),(1.3395,.0982),(1.3450,.0968),(1.352,.0962),(1.360,.0966),(1.372,.0976)])
EC_={}; face_dbg={}
def cut(P,T,y):
    """高さ y の断面の点(メッシュの辺との交点)と、その重み"""
    k=(id(T),len(T))
    if k not in EC_: EC_[k]=edges(T)[0]
    E=EC_[k]; a,b=P[E[:,0],1]-y,P[E[:,1],1]-y; q=(a*b<0); i,j=E[q].T; t=a[q]/(a[q]-b[q]); return i,j,t,P[i]*(1-t)[:,None]+P[j]*t[:,None]
def fit(P,T,free,it=14):
    """正面・斜め前・横の輪郭を絵に合わせる、なめらかな変形 (角度と高さの格子に dx,dz)"""
    th=np.linspace(0,1.75,14); yy=np.linspace(1.245,1.40,17); nt,ny=len(th),len(yy); n=nt*ny; P=P.copy(); c,s=np.cos(np.radians(35)),np.sin(np.radians(35))
    def basis(Q):
        """3次の B スプライン(なめらか)"""
        a=np.clip(np.arctan2(np.abs(Q[:,0]),Q[:,2]+.02),0,1.7499)/(th[1]-th[0]); b=np.clip((Q[:,1]-yy[0])/(yy[1]-yy[0]),0,ny-1.0001); i,j=a.astype(int),b.astype(int); u,v=a-i,b-j; B=np.zeros((len(Q),n)); r=np.arange(len(Q)); w=lambda t:((1-t)**3/6,(3*t**3-6*t*t+4)/6,(-3*t**3+3*t*t+3*t+1)/6,t**3/6)
        for di,wu in zip((-1,0,1,2),w(u)):
            for dj,wv in zip((-1,0,1,2),w(v)): np.add.at(B,(r,np.abs(np.clip(i+di,-1,nt-1))*ny+np.clip(j+dj,0,ny-1)),wu*wv)
        return B
    fx_=lambda x:1-np.exp(-(np.abs(x)/.016)**1.5)
    L=[]                                       # なめらかさ
    for i in range(nt):
        for j in range(ny):
            for a,b in((1,0),(0,1)):
                if 0<i*a+j*b and i+a<nt and j+b<ny and i-a>=0 and j-b>=0: r=np.zeros(n); r[i*ny+j]=2; r[(i+a)*ny+j+b]=-1; r[(i-a)*ny+j-b]=-1; L.append(r)
    L=np.array(L); I=np.eye(n)
    for k in range(it):
        A=[];d=[]
        def row(Q,ax,az,t,w): B=basis(Q[None])[0]; sg=1 if Q[0]>=0 else -1; A.append(np.r_[B*ax*sg*fx_(Q[0]),B*az]*w); d.append((t-(Q[0]*ax+Q[2]*az))*w)
        for y in np.arange(1.2560,1.305,.003): *_,Q=cut(P,T,y); q=Q[np.argmax(Q[:,0])]; row(q,1,0,float(FRONT(y)),1.)
        for y in np.arange(1.2575,1.360,.0035): *_,Q=cut(P,T,y); h=-c*Q[:,0]+s*Q[:,2]; q=Q[np.argmax(h)]; row(q,-c,s,float(FAR(y)),1. if y<1.345 else .4)
        for y in np.arange(1.2565,1.370,.004): *_,Q=cut(P,T,y); Q=Q[(np.abs(Q[:,0])<.006)&(Q[:,2]>.05)]; q=Q[np.argmax(Q[:,2])]; row(q*[0,1,1],0,1,float(MID(y)),1.2 if y<1.292 else .0 if y<1.345 else .6)
        A=np.array(A);d=np.array(d); Z=np.zeros_like(L); M_=np.concatenate([A,np.c_[L,Z]*.055,np.c_[Z,L]*.055,np.c_[I,I*0]*.03,np.c_[I*0,I]*.02]); x=np.linalg.lstsq(M_,np.r_[d,np.zeros(len(M_)-len(d))],rcond=None)[0]
        B=basis(P); m=np.c_[np.sign(P[:,0])*(B@x[:n])*fx_(P[:,0]),np.zeros(len(P)),B@x[n:]]*free[:,None]; P+=m*.7
    return P
# G3: 目の部品にも同じ変形をかける
def carry(P,k=8):
    """顔の変形を、近くの肌の点の動きから引き継ぐ"""
    from scipy.spatial import cKDTree
    A,B=G3; d,i=cKDTree(A).query(P,k=k); w=1/(d+.003)**2; w/=w.sum(1,keepdims=True); return P+((B-A)[i]*w[...,None]).sum(1)
hp=lambda p:np.array([-.0465+(np.asarray(p,float)[:,0]-1496)/14000,1.354-(np.asarray(p,float)[:,1]-378)/14000]).T     # 頭の絵(正面)を 14000px/m に拡大した画素 -> m
HI=float(__import__('os').environ.get('HI','12')); HOLE=[(1020+.7*a,42+.7*b) for a,b in [(288+HI*.6,426),(300,374),(340,300),(411,229),(543,149),(686,121),(829,127),(943,169),(1011,237),(1053,317),(1088,380),(1088,440),(1085,500),(1080,560),(1070,612),(1055,665),(1031,710),(996,749),(942,784),(880,800),(750,805),(615,804),(525,786),(450,753),(385,712),(338+HI,655),(310+HI,585),(294+HI,508)]]      # 目の開き: 上は上まつ毛の真ん中, 下と内側は白目の縁より 1mm 外(縁のぼけは白目の絵が持つ)。中は 20px/mm の枠の座標
PULL=smp([(-.001,0),(.019,.0002),(.025,.0024),(.030,.0018),(.040,.0010),(.050,.0014),(.0563,.0020),(.062,.0040),(.067,.0060),(.0705,.0077),(.0727,.0081),(.080,.0081)])      # 目の高さの断面を後ろへ引く量
def pullback(P,T):
    """目じり・こめかみの面を後ろへ流し, 頬の横の面を内へ入れる(正面と斜め前の輪郭は残す)"""
    P=P.copy(); ys=np.arange(1.29,1.43,.004); w=[]
    for v in ys: *_,Q=cut(P,T,v); Q=Q[Q[:,2]>-.035]; w.append(np.abs(Q[:,0]).max())
    w=np.interp(P[:,1],ys,nd.gaussian_filter1d(np.array(w),1.)); x,y,z=P.T; B=ss(1.324,1.354,y)*ss(1.428,1.395,y)*ss(.020,.045,z); P[:,2]-=np.minimum(PULL(np.clip(np.abs(x)/w*.0746,0,.0746)),np.clip(z-.048,0,1)*.46)*B
    z=P[:,2]; P[:,2]-=float(__import__('os').environ.get('EX','.2'))*smp([(-.001,0),(.052,0),(.058,.0006),(.063,.0024),(.067,.0046),(.0705,.0066),(.0727,.0072),(.080,.0072)])(np.clip(np.abs(x)/w*.0746,0,.0746))*ss(.010,.055,z)*B      # 27周目: 目じりをさらに奥へ
    z=P[:,2]; bz=smp([(-.03,0),(-.010,.02),(.006,.30),(.022,.75),(.036,1),(.048,.96),(.056,.66),(.064,.26),(.072,.05),(.078,0),(.12,0)])(np.clip(z,-.03,.12)); by=smp([(1.24,0),(1.296,0),(1.306,.30),(1.315,.90),(1.322,1),(1.332,.84),(1.342,.52),(1.352,.22),(1.364,.03),(1.372,0),(1.5,0)])(np.clip(y,1.24,1.5)); P[:,0]-=np.sign(x)*.0060*bz*by; Q,_=lap(P,T,ss(.052,.064,np.abs(x))*ss(.030,.045,P[:,2])*ss(1.308,1.322,y)*ss(1.420,1.395,y)*.6,8); P[:,[0,2]]=Q[:,[0,2]]; P[:,1]=Q[:,1]; return P
def lowlid(P):
    """瞳がまっすぐ立つように、下まぶたと頬の上を奥へ(斜め前と横の絵)。目頭も少し奥へ, 口の線のまわりも奥へ"""
    P=P.copy(); x,y,z=P.T; a=np.abs(x); f=ss(.045,.060,z)
    P[:,2]-=f*smp([(1.2,0),(1.300,0),(1.312,.0006),(1.320,.0022),(1.327,.0046),(1.333,.0062),(1.338,.0062),(1.343,.0044),(1.350,.0018),(1.358,0),(1.6,0)])(y)*smp([(-.001,0),(.010,0),(.018,.08),(.026,.42),(.033,.92),(.038,1),(.046,1),(.054,.72),(.062,.25),(.070,0),(.12,0)])(a)
    P[:,2]-=f*.0026*np.exp(-((a-.0355)/.0070)**2-((y-1.3365)/.0065)**2)
    P[:,2]-=f*.0004*np.exp(-((a-.0265)/.0045)**2-((y-1.358)/.014)**4)
    P[:,2]-=f*smp([(-.001,.0006),(.0002,.0006),(.0035,.0004),(.007,.0007),(.0125,.0026),(.020,.0046),(.026,.0051),(.032,.0051),(.038,.0046),(.044,.0023),(.050,.0005),(.056,0),(.12,0)])(a)*(lambda c,e,w:c+(e-c)*w)(smp([(1.2,0),(1.270,0),(1.278,.35),(1.285,.9),(1.2905,1),(1.2950,.75),(1.300,.30),(1.306,.06),(1.311,0),(1.6,0)])(y),smp([(1.2,0),(1.270,0),(1.278,.35),(1.285,.9),(1.2905,1),(1.296,.78),(1.302,.36),(1.309,.08),(1.318,0),(1.6,0)])(y),ss(.007,.018,a))
    return P
def eyehole(P,T,D):
    """目の穴を絵の開きに合わせる。閉じた時の形(元の形)は変えない"""
    P=P.copy(); Nz=vn(P,T,np.arange(len(P)))[:,2]; D={k:v.copy() for k,v in D.items()}; H=spl(hp(HOLE+HOLE[:1]),400); q=(P[:,2]>.03)&(P[:,1]>1.30)&(P[:,1]<1.41); f=LI(P[q][:,:2],P[q][:,2])
    for L in loops(T):
        s=np.sign(P[L,0].mean()); 
        if P[L,2].mean()<.05: continue
        c=np.array([-.0452,1.3535]); m=np.array([-s,1.]); A=P[L][:,:2]*m; ang=lambda a:np.arctan2(a[:,1]-c[1],a[:,0]-c[0]); rad=lambda a:np.linalg.norm(a-c,axis=1)
        def pol(a): t=ang(a); o=np.argsort(t); t,r=t[o],rad(a)[o]; return lambda x:np.interp(x,np.r_[t-2*np.pi,t,t+2*np.pi],np.r_[r,r,r])
        rb,rt=pol(spl(np.r_[A,A[:1]],400) if 0 else A),pol(H); I=np.where((P[:,0]*s>0)&(P[:,2]>.02)&(np.abs(P[:,1]-c[1])<.05))[0]; a=P[I][:,:2]*m; t=ang(a); r=rad(a); rB,rT=rb(t),rt(t); k=r-rB; w=np.exp(-(np.clip(k,0,1)/.008)**1.6)*(1-ss(.0675,.073,np.abs(P[I,0])))*np.maximum(ss(.30,.62,Nz[I]),ss(.0030,.0005,k)); w=np.where(np.abs(P[I,0])>.055,w,np.exp(-(np.clip(k,0,1)/.008)**1.6)); r2=r+(rT-rB)*w; b=c+(a-c)*(r2/np.maximum(r,1e-6))[:,None]; nz=f(b*m); z0=f(a*m); nz=np.where(np.isnan(nz)|np.isnan(z0),P[I,2],P[I,2]+np.clip(nz-z0,-.004,.004)); N=np.c_[b*m,nz]; d=N-P[I]; P[I]=N
        for k_ in('blinkLeft','blinkRight','happy'):
            if k_=='happy' or (k_=='blinkLeft')==(s>0): D[k_][I]-=d
    return P,D
def thin(P,T,ks,can,n):
    """髪で隠れる所の点を n 個へらす(面の向きの変化が小さい点から、となりの点へまとめる)。点の番号は変えない"""
    T=[tuple(int(a) for a in t) for t in T]; ks=list(ks); of={}
    for k,t in enumerate(T):
        for a in t: of.setdefault(a,set()).add(k)
    nr=lambda t:np.cross(P[t[1]]-P[t[0]],P[t[2]]-P[t[0]]); import heapq
    def best(v):
        F=[T[k] for k in of[v]]; N0=[nr(t) for t in F]; r=(9.,None)
        for u in {a for t in F for a in t}-{v}:
            if len({a for k in of[v] for a in T[k]}&{a for k in of[u] for a in T[k]}-{u,v})!=2: continue
            e=0.
            for t,m in zip(F,N0):
                if u in t: continue
                q=nr(tuple(u if a==v else a for a in t)); l=np.linalg.norm(q); h=np.linalg.norm(m); d=(q@m)/max(l*h,1e-14); ed=max(np.linalg.norm(P[t[a]]-P[t[a-1]]) for a in range(3)); e=max(e,(1-d)*1. + (9 if d<.5 or l<ed*ed*.12 else 0)); e=max(e,abs((P[v]-P[u])@q/max(l,1e-14))*120)
            if e<r[0]: r=(e,u)
        return r
    H=[(best(v)[0],v) for v in can if v in of]; heapq.heapify(H); ver={}; c=0
    while H and c<n:
        e,v=heapq.heappop(H)
        if v not in of: continue
        b,u=best(v)
        if u is None: continue
        if b>e+1e-9: heapq.heappush(H,(b,v)); continue
        for k in list(of[v]):
            t=T[k]
            if u in t:
                for a in t: of[a].discard(k)
                T[k]=None
            else: T[k]=tuple(u if a==v else a for a in t); of[u].add(k)
        del of[v]; c+=1
    i=[k for k,t in enumerate(T) if t is not None]; print('頭をまびく',c,'点 ->',len(i)); return np.array([T[k] for k in i]),np.array(ks)[i]
def mixw(dw,r):
    d={}
    for j in np.nonzero(r)[0]:
        for b_,w in dw[j].items(): d[b_]=d.get(b_,0)+w*r[j]
    t=sorted(d.items(),key=lambda a:-a[1])[:4]; u=sum(w for _,w in t); return {a:w/u for a,w in t}
def mouthfit(P):
    """口のまわりの凹凸をならした面 z(x,y): 開いた口を置く"""
    ba=lambda x,y:np.stack([x*0+1,x*x,x**4*1e3,y-1.29,(y-1.29)*x*x*30,(y-1.29)**2*30],1); q=(P[:,2]>.05)&(np.abs(P[:,0])<.030)&(np.abs(P[:,0])>.004)&(P[:,1]>1.270)&(P[:,1]<1.309); co=np.linalg.lstsq(ba(P[q,0],P[q,1]),P[q,2],rcond=None)[0]; return lambda x,y:ba(x,y)@co
OPEN=('aa','ih','ou','ee','oh','happy','surprised','shocked','starEyes','scheming')
NTHIN=360; NTRI=4950
HPL=[(.0235,1.3478),(.0270,1.3501),(.0300,1.3516),(.0360,1.3532),(.0425,1.3537),(.0480,1.3531),(.0540,1.3517),(.0600,1.3491),(.0665,1.3452)]; BLL=[(.0235,1.3478),(.0296,1.3471),(.036,1.3457),(.0425,1.34465),(.0486,1.34465),(.055,1.3453),(.0613,1.3472),(.0670,1.3480)]; ARCH=lambda x:.0006-.0012*((np.abs(x)-.0445)/.0215)**2; HPL=[(a,b+float(ARCH(a))) for a,b in HPL]      # 笑顔・まばたきの線 (中心からの距離, 高さ)
def angry_dy(x):
    """怒り: 上まぶたを目頭側ほど下げる量"""
    return -PI([.018,.022,.029,.038,.048,.058,.068,.080],[.0070,.0078,.0084,.0078,.0060,.0035,.0012,0])(np.clip(np.abs(x),.018,.080))
def sad_dy(x):
    """悲しみ: 上まぶたを少し下げ、目尻側ほど重く"""
    return -PI([.018,.030,.042,.054,.064,.076],[.0018,.0036,.0046,.0044,.0028,.0006])(np.clip(np.abs(x),.018,.076))
_jt=PI([.0180,.0216,.0252,.0288,.0324,.0360,.0397,.0433,.0469,.0505,.0541,.0578,.0614,.0650,.0686,.0800],[0,-.0008,-.0030,-.0058,-.0084,-.0108,-.0122,-.0127,-.0127,-.0124,-.0113,-.0096,-.0072,-.0036,-.0009,0])
def lid_dy(k,x):
    """追加の表情: 上まぶたの上下の動き(m)"""
    a=np.clip(np.abs(x),.018,.080)
    if k in('starEyes','shocked'): return (.0045 if k=='starEyes' else .0036)*ss(.021,.034,a)*ss(.073,.056,a)
    return _jt(a)*dict(jitome=1.,shy=.69,scheming=.68,tearful=.04)[k]-(.0010*ss(.034,.024,a)*ss(.019,.023,a) if k=='scheming' else 0)
LIDX=('jitome','shy','scheming','tearful','starEyes','shocked')
def lids(P,T,D):
    """まぶたの縁の動きを、まつ毛の曲線にそろえる(途中まで動かしてもすき間が出ない)"""
    D={k:v.copy() for k,v in D.items()}; from scipy.spatial import cKDTree; qf=(P[:,2]>.03)&(P[:,1]>1.30)&(P[:,1]<1.41); fz=LI(P[qf][:,:2],P[qf][:,2])
    for L in loops(T):
        L=np.array(L); q=P[L]
        if q[:,2].mean()<.05: continue
        s_=q[:,0].mean()>0; lx=np.interp(q[:,0],[q[:,0].min(),q[:,0].max()],[q[np.argmin(q[:,0]),1],q[np.argmax(q[:,0]),1]]); up=q[:,1]>=lx; tr=cKDTree(q[:,:2]); side=np.where((P[:,0]>0)==s_)[0]; d,i=tr.query(P[side][:,:2],k=5); w=1/(d+.0008)**2; w/=w.sum(1,keepdims=True); lim=(P[side,2]>.03)*ss(.010,.024,np.abs(P[side,0]))*ss(1.302,1.324,P[side,1])
        for k,C in((('blinkLeft' if s_ else 'blinkRight'),BLL),('happy',HPL),('angry',None),('sad',None),*((k_,None) for k_ in LIDX)):
            if C is None: dl=np.where(up,(angry_dy(q[:,0]) if k=='angry' else sad_dy(q[:,0]) if k=='sad' else lid_dy(k,q[:,0]))*ss(.0255,.033,np.abs(q[:,0])),0.)
            else: c=q+D[k][L]; a=np.array(C); y=PI(a[:,0],a[:,1])(np.clip(np.abs(c[:,0]),a[0,0],a[-1,0])); dl=y+np.where(up,-.0003,.0003)-c[:,1]; print('まぶたの線',k,'直し',dl.min().round(4),dl.max().round(4))
            m=(dl[i]*w).sum(1); fade=np.exp(-(d[:,0]/(.0075+.75*np.abs(m)))**2)*lim; D[k][side,1]+=m*fade; h=np.searchsorted(side,L); D[k][L,1]+=dl-m[h]*fade[h]
            if k=='angry': dq=np.where(up,0.,.0035)*ss(.029,.036,np.abs(q[:,0]))*ss(.058,.051,np.abs(q[:,0])); D['sad'][side,2]+=(dq[i]*w).sum(1)*np.exp(-(d[:,0]/.0075)**2)*lim      # 悲しみ: 上がる下まぶたを瞳より手前へ
            if C is not None:      # 閉じた線の奥行きは、まわりの肌の面の上に
                zt=fz(c[:,0],y); dzl=np.where(np.isnan(zt),0,zt-c[:,2]); m=(dzl[i]*w).sum(1); fd=np.exp(-(d[:,0]/.0075)**2)*lim; D[k][side,2]+=m*fd; D[k][L,2]+=dzl-m[h]*fd[h]
    return D
def jawkeep(P,T):
    """正面から見たあごの線になっている点は動かさない(後ろだけ上げる)。戻り: 0=動かさない .. 1"""
    rg=np.random.default_rng(0); q=P[T]; c=q.mean(1); t=(c[:,1]<1.31)&(c[:,2]>.0)&(np.abs(c[:,0])<.07); q=q[t]; r=rg.random((len(q),60,2)); k=r.sum(2)>1; r[k]=1-r[k]; S=(q[:,None,0]+(q[:,1]-q[:,0])[:,None]*r[...,:1]+(q[:,2]-q[:,0])[:,None]*r[...,1:]).reshape(-1,3)
    gx=np.linspace(-.06,.06,61); z_=[]
    for x in gx: m=S[np.abs(S[:,0]-x)<.0015]; m=m[m[:,2]>.018]; z_.append(m[m[:,1]<m[:,1].min()+.0006][:,2].max() if len(m) else .06)
    z_=nd.gaussian_filter1d(np.minimum(np.array(z_),np.array(z_)[::-1]),1.5); print('あごの線の奥行き',np.round(z_[::6]*100,1)); ze=np.interp(P[:,0],gx,z_); return ss(.001,.020,ze-P[:,2])
def headmesh(sk):
    """顔+頭を1枚につなぎ、細分し、絵の線に合わせる。戻り: P,N,T,W,D, 頭側(髪色)の三角形の印"""
    global G3
    q=scalp(sk); sc=M(sk.P,sk.N,sk.U,sk.T[q],sk.W).compact(); P=np.concatenate([S0.P,sc.P]); T=np.concatenate([S0.T,sc.T+len(S0.P)]); W=list(S0.W)+list(sc.W); key=weld(P); n=key.max()+1; rep=np.zeros(n,int); rep[key[::-1]]=np.arange(len(P))[::-1]
    P=P[rep]; W=[W[i] for i in rep]; D={k:np.concatenate([S0.D[k],np.zeros((len(sc.P),3))])[rep] for k in MK}; T=key[T]; ks=np.r_[np.zeros(len(S0.T),int),np.ones(len(sc.T),int)]; ok=(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,2]!=T[:,0]); T=T[ok]; ks=ks[ok]
    # 耳の穴をふさぐ
    for L in loops(T):
        c=P[L].mean(0)
        if c[2]>.05: continue
        # 首の輪と耳の穴は1点でつながることがある -> 耳の側だけ
        for s in(-1,1):
            e=[i for i in L if P[i,0]*s>.055 and P[i,1]>1.300 and P[i,2]>-.026 and P[i,2]<.012]
            if len(L)>14 or P[L[0],0]*s<0: continue
            m=len(P); P=np.r_[P,[P[L].mean(0)]]; W.append(W[L[0]]); D={k:np.r_[v,[[0,0,0]]] for k,v in D.items()}; T=np.r_[T,[(L[(i+1)%len(L)],L[i],m) for i in range(len(L))]]; ks=np.r_[ks,[0]*len(L)]
    E,c=edges(T); fx=np.zeros(len(P),bool); b=E[c==1].ravel(); fx[b]=P[b,2]<.055
    S_,T2,src=loopsub(T,P,.0052,fx); P1=S_@P; D1={k:S_@v for k,v in D.items()}; ks=ks[src]; dw=[{} for _ in S_]
    for i,r in enumerate(S_):
        for j in np.nonzero(r)[0]:
            for b_,w in W[j].items(): dw[i][b_]=dw[i].get(b_,0)+w*r[j]
        t=sorted(dw[i].items(),key=lambda a:-a[1])[:4]; u=sum(w for _,w in t); dw[i]={a:w/u for a,w in t}
    # 首と頭の後ろは動かさない
    from scipy.spatial import cKDTree
    E,c=edges(T2); b=np.unique(E[c==1]); nk=b[P1[b,2]<.055]; dn=cKDTree(P1[nk]).query(P1)[0]; free=ss(.0,.012,dn)*ss(-.012,.02,P1[:,2])*ss(1.41,1.375,P1[:,1])
    # 元の鼻をならす
    x,y,z=P1.T; X0=.027; ys=np.linspace(1.285,1.350,27); z0=[]
    for v in ys: *_,Q=cut(P1,T2,v); Q=Q[(Q[:,2]>.05)&(Q[:,0]>0)]; Q=Q[np.argsort(Q[:,0])]; z0.append(np.interp(X0,Q[:,0],Q[:,2]))
    z0=np.interp(y,ys,nd.gaussian_filter1d(z0,1.5)); w=ss(1.291,1.303,y)*ss(1.350,1.338,y)*(z>.05); t_=np.clip(np.abs(x)/X0,0,1); P2=P1.copy(); P2[:,2]=z*(1-w)+w*np.where(np.abs(x)<X0,z0+.0062*(1-t_**2)*(1-.15*t_**2),z)
    P3=fit(P2,T2,free)
    # 横顔の線とあごの線が角ばらないように、真ん中の細い帯と、正面の輪郭の帯だけもう一度細かくする
    q=((np.abs(P3[:,0])>FRONT(np.clip(P3[:,1],1.2545,1.3120))-.0024)&(P3[:,1]>1.2560)&(P3[:,1]<1.312)&(P3[:,2]>.030))|(np.abs(P3[:,0])<.0105)&(P3[:,1]>1.2535)&(P3[:,1]<1.333)&(P3[:,2]>.06); S_,T2,src=loopsub(T2,P3,.0030,np.ones(len(P3),bool),q); P1,P2,P3=S_@P1,S_@P2,S_@P3; D1={k:S_@v for k,v in D1.items()}; ks=ks[src]; dw=[mixw(dw,r) for r in S_]
    # 鼻と唇: 横顔の線との差を、中心から横へなめらかに弱めて足す
    x,y,z=P3.T; yc=np.clip(y,1.2560,1.371); sel=(z>.05)
    ys=np.arange(1.2565,1.371,.0015); mz=[]
    for v in ys: *_,Q=cut(P3,T2,v); Q=Q[(np.abs(Q[:,0])<.0045)&(Q[:,2]>.05)]; mz.append(Q[:,2].max())
    base=nd.gaussian_filter1d(np.array(mz),1.0); dz=np.interp(yc,ys,PROF(np.clip(ys,1.2560,1.372))-base)*ss(1.2538,1.2575,y)*ss(1.371,1.362,y); wd=np.interp(y,[1.256,1.262,1.269,1.276,1.284,1.291,1.300,1.308,1.318,1.326,1.336,1.35],[.0135,.0145,.0160,.0165,.015,.013,.0118,.0116,.0102,.0102,.0123,.013]); P4=P3.copy(); P4[:,2]+=dz*np.exp(-np.abs(x/wd)**(2.0-.45*np.exp(-((y-1.323)/.008)**2)))*sel
    P4[:,2]-=smp([(-1e-3,0),(.010,0),(.028,.0055),(.050,.0058),(.066,.0036),(.075,.0018),(.086,0)])(np.clip(np.abs(P4[:,0]),0,.086))*np.exp(-((P4[:,1]-1.354)/.026)**4)*(P4[:,2]>.03)      # 目のまわりを少し奥へ(横と斜め前の絵の目の位置)
    b0_=(lambda E,c:np.unique(E[c==1]))(*edges(T2)); face_dbg["Pp"]=P4; P4=pullback(P4,T2); face_dbg["Pq"]=P4
    # 鼻先の三角形が斜め前(35度)で裏を向かないように、横への傾きを抑える
    q=np.where((P4[:,2]>.08)&(np.abs(P4[:,0])<.026)&(np.abs(P4[:,1]-1.324)<.022))[0]; Z_=P4[q].copy(); w0=ss(.018,.013,np.abs(Z_[:,0]))*ss(.016,.011,np.abs(Z_[:,1]-1.324))
    for i_,k in enumerate(q):          # 近くの点の高さを、なめらかな面でならす
        if w0[i_]>0: d=Z_[:,:2]-Z_[i_,:2]; w=np.exp(-(d**2).sum(1)/.0021**2); A_=np.c_[np.ones(len(d)),d,d**2]*w[:,None]**.5; P4[k,2]+=w0[i_]*(np.linalg.solve(A_.T@A_+1e-12*np.eye(5),A_.T@(Z_[:,2]*w**.5))[0]-P4[k,2])
    x,y,z=P4.T; P4[:,2]-=smp([(-.001,0),(.0002,0),(.0035,.0026),(.0070,.0043),(.0125,.0046),(.020,.0036),(.030,.0015),(.040,0),(.09,0)])(np.clip(np.abs(x),0,.09))*smp([(1.2,0),(1.273,0),(1.279,.5),(1.285,1),(1.2935,1),(1.301,.5),(1.310,0),(1.6,0)])(y)*sel      # 口の線は唇の先より奥(絵の横と斜め前)
    x,y,z=P4.T; P4[:,2]+=.0020*np.exp(-(x/.014)**2)*ss(1.2660,1.2555,y)*ss(.050,.060,z)      # あごの先の下: いちばん低い所を前へ
    # 耳たぶの下: 頭の横の面を頬の線より内へ入れ(正面で線が二重にならない), 頬の線は絵の位置まで外へ
    x,y,z=P4.T; a=np.abs(x); lim=np.interp(y,[1.292,1.296,1.302,1.308,1.314,1.320,1.326,1.332,1.338],[.0600,.0598,.0608,.0624,.0645,.0664,.0684,.0706,.0735]); w=ss(1.294,1.300,y)*ss(1.338,1.322,y)*ss(-.040,-.018,z)*ss(.050,.035,z); w[np.r_[b0_]]=0; P4[:,0]=np.sign(x)*(a-np.maximum(a-lim,0)*w); a=np.abs(P4[:,0]); w=ss(1.274,1.284,y)*ss(1.312,1.302,y)*ss(-.030,-.010,z); w[b0_]=0; P4[:,0]=np.sign(x)*(a-np.maximum(a-(FRONT(np.clip(y,1.2545,1.3200))-.0016*ss(.052,.026,z)),0)*w)      # 頬の線は z=5cm あたりの1か所だけで決まるように、後ろへ向けて少し細らせる

    for _ in range(3):      # 正面の輪郭を、絵から読んだなめらかな線に1点ずつそろえる
        ys=np.arange(1.2562,1.3190,.0004); xs_=np.array([(lambda Q:np.abs(Q[Q[:,2]>(.012 if v<1.274 else .040),0]).max())(cut(P4,T2,v)[3]) for v in ys]); x,y,z=P4.T; a=np.abs(x); sil=np.interp(y,ys,xs_); w=np.exp(-((sil-a)/.0050)**2)*np.where(y<1.274,ss(.012,.022,z),ss(.034,.044,z))*ss(1.2560,1.2590,y)*ss(1.3145,1.3090,y); P4[:,0]+=np.sign(x)*(FRONT(np.clip(y,1.2545,1.3200))-sil)*w
    # あごの裏: 髪なしの横の絵のように、あごの先から のどへ向けて上がる
    nn_=vn(P4,T2,np.arange(len(P4)))[:,1]; x,y,z=P4.T; dy=np.interp(z,[.018,.028,.036,.043,.050,.060,.068,.075,.080,.085],[0,.0030,.0050,.0056,.0052,.0038,.0020,.0002,-.0008,0])*ss(.0,.016,cKDTree(P4[b0_[P4[b0_,2]<.055]]).query(P4)[0])*ss(.036,.008,np.abs(x))*ss(-.10,-.55,nn_)*ss(1.290,1.282,y); dy[b0_]=0; dy*=jawkeep(P4,T2); P4[:,1]+=dy
    P4=lowlid(P4); np.savez('/tmp/dump.npz',P=P4,T=T2); P4=__import__('facesmooth').smooth(P4,T2); G3=(P1,P4); P4,D1=eyehole(P4,T2,D1)
    w=.6*ss(.046,.034,np.abs(x))*ss(.003,.009,np.abs(x))*ss(1.2790,1.2700,y)*ss(.040,.050,z); Z_,_=lap(P4,T2,w,16); P4[:,2]=Z_[:,2]      # あごの角をなめらかに(先は残す)
    x,y,z=P4.T; E_,c_=edges(T2); w=ss(.054,.060,np.abs(x))*ss(.036,.044,z)*ss(1.312,1.320,y)*ss(1.346,1.340,y)*.6; w[E_[c_==1].ravel()]=0; P4,_=lap(P4,T2,w,10)
    D1=lids(P4,T2,D1)
    # 閉じた時に上下のまぶたの縁がすき間なく重なるように、下の縁を上の縁へ寄せる
    for L in loops(T2):
        L=np.array(L); q=P4[L]
        if q[:,2].mean()<.05: continue
        lx=np.interp(q[:,0],[q[:,0].min(),q[:,0].max()],[q[np.argmin(q[:,0]),1],q[np.argmax(q[:,0]),1]]); u_=q[:,1]>=lx; s_=q[:,0].mean()>0
        for k in(('blinkLeft' if s_ else 'blinkRight'),'happy'):
            C_=q+D1[k][L]; U_=C_[u_]; U_=U_[np.argsort(U_[:,0])]; l_=~u_; yu=np.interp(C_[l_,0],U_[:,0],U_[:,1]); zu=np.interp(C_[l_,0],U_[:,0],U_[:,2]); g=yu+.0006-C_[l_,1]; print('まぶた',k,'すき間 最大',round(float(g.max()-.0006),4),'最小',round(float(g.min()-.0006),4)); m=g>0; J=L[l_][m]; D1[k][J,1]+=g[m]; D1[k][J,2]=np.minimum(D1[k][J,2],zu[m]-.0003-P4[J,2])
    mf=mouthfit(P4); x,y,z=P4.T; w=ss(.034,.024,np.abs(x))*ss(1.262,1.272,y)*ss(1.318,1.306,y)*(z>.05); dz=-np.maximum(z-mf(x,y)-.0002,0)*w*1.25      # 口を開いた時は唇の凹凸をならす
    D1['wink']=D1['happy']*(ss(-.004,.010,x)*ss(1.316,1.328,y))[:,None]      # ウインク: 笑い目を、キャラクターの左目だけに
    for k in OPEN: D1[k]=D1[k]+np.c_[x*0,x*0,dz]
    face_dbg.update(P2=P2,P3=P3,P4=P4,T=T2)
    D1={k:v for k,v in D1.items()}
    N0=vn(P4,T2,np.arange(len(P4))); x,y,z=P4.T; mx_=np.zeros(len(P4),bool); mn_=np.zeros(len(P4),bool); mx_[T2[ks==1]]=1; mn_[T2[ks==0]]=1; E_,c_=edges(T2); bd=np.zeros(len(P4),bool); bd[E_[c_==1]]=1
    can=np.where(~bd&~(mx_&mn_)&(mx_|(y>1.405)|(z<-.03)|(z<-.02)&(y>1.34))&~((np.abs(x)>.055)&(z>-.052)&(z<.012)&(y>1.295)&(y<1.386)))[0]; T2,ks=thin(P4,T2,ks,can,NTHIN); T2,ks=thin(P4,T2,ks,np.intersect1d(can,T2),max(0,(len(T2)-NTRI)//2))      # 2回目: 三角形の上限まで
    N=vn(P4,T2,np.arange(len(P4))); Ps,_=lap(P4,T2,np.full(len(P4),.6),3); N2=vn(Ps,T2,np.arange(len(P4))); N=N+N2; N/=np.linalg.norm(N,axis=1,keepdims=True)
    return P4,N,T2,dw,D1,ks
S0=skinf; b_=S0.P.copy(); E_,c_=edges(weld(S0.P)[S0.T]); rep_=weld(S0.P); q_=np.isin(rep_,E_[c_==1])&(S0.P[:,2]<.055); S0.P[q_]=narrow(head0(S0.Pb[q_]))      # 首との継ぎ目は体の点にそろえる
# ---------------- 耳
def edsp(L,k=1.305): return np.array([(((a-414)*k)/9000-.047,1.392-b*k/9000) for a,b in L])      # 拡大した絵の画素 -> (z,y)
_ea=lambda L:np.array([(-.042+a/9000,1.390-b/9000) for a,b in L])      # 24周目: 横の絵の拡大から取り直した、実際の高さの耳
EO=_ea([(318,212),(290,175),(255,157),(205,145),(157,160),(113,208),(88,277),(77,350),(84,408),(109,463),(153,535),(203,600),(250,646),(290,676),(318,722),(348,762),(382,752),(392,700)])
EH=[_ea([(133,305),(150,265),(170,222),(205,207),(240,225),(265,262),(290,300)]),_ea([(180,298),(205,306),(230,300),(253,280)]),_ea([(305,370),(260,353),(225,380),(198,430),(205,470),(235,515),(265,545),(295,560)])]
NE=53      # 27周目: 27->53。耳たぶの輪郭が角ばって見えたため、同じ曲線を細かく刻む(形は変えない)
def ears(hp,ht):
    """耳の殻: 縁の輪 -> 内側 -> 中心, 裏は頭へ。戻り: 右耳(x<0)の P,N,T,U(z,y), 線の太さ"""
    Wy=lambda y:np.asarray(y)      # 上端を絵(横・斜め前)の137.5へ。下端は正面の絵のまま
    b=bvh_(hp,ht); hx_=lambda z,y:np.array([(lambda r:r[0][0] if r[0] is not None else -.066)(b.ray_cast(Vector((-.2,float(Wy(v)),u)),Vector((1,0,0)),.3)) for u,v in zip(z,y)])
    o=spl(EO,NE); f=np.stack([np.full(7,EO[-1][0]+.0045)+.0045*np.sin(np.linspace(0,np.pi,7)),np.linspace(EO[-1][1]+.0006,EO[0][1]-.0010,7)],1)[1:-1]; R_=np.r_[o,f]; n=len(R_); c=np.array([-.0140,1.345]); on=np.r_[np.ones(NE),np.zeros(5)]; on[:NE]=np.clip(np.minimum(np.arange(NE)/2*.7,np.arange(NE)[::-1]/4),0,1)
    g_=np.array([hx_(np.full(13,z_),np.linspace(1.300,1.380,13)) for z_ in np.linspace(-.040,.008,10)]); g_=nd.gaussian_filter(g_,1.2); from scipy.interpolate import RegularGridInterpolator as RG; hs=RG((np.linspace(-.040,.008,10),np.linspace(1.300,1.380,13)),g_,bounds_error=False,fill_value=None)
    X=lambda q:hs(q)-.0016-.38*np.clip(-.010-q[:,0],0,1)-.0060*sm(1.324,1.309,q[:,1])*sm(-.022,-.008,q[:,0])                              # 耳の面: 後ろほど外へ開く
    rows=[]; mk_=lambda t,h:np.c_[X(R_*(1-t)+c*t)-h,(R_*(1-t)+c*t)[:,1],(R_*(1-t)+c*t)[:,0]]
    for t,h in((.0,.0),(.05,.0013),(.15,.0012),(.30,.0000),(.60,-.0010)): rows.append(mk_(t,h*1.))
    bk=[mk_(0,0),mk_(.015,-.0022),mk_(.16,-.0065),mk_(.42,-.022)]                                                          # 裏
    for r,t in zip(rows+bk,(0,.05,.15,.30,.60,0,.015,.16,.42)):                                          # 前の付け根は頭の面に沈める
        i=np.r_[np.arange(0,1),np.arange(NE-1,n)]; k=np.clip(1-t/.2,0,1) if r is not bk[2] and r is not bk[3] else 1.; v=np.maximum(r[i,0],hx_(r[i,2],r[i,1])+.0008); r[i,0]=r[i,0]*(1-k)+v*k
    for r in rows[2:]: i=np.arange(1,NE-1) if r is rows[2] else np.arange(n); r[i,0]=np.minimum(r[i,0],hx_(r[i,2],r[i,1])-.0011)      # 頭の肌が耳の内側へ突き出ないように
    A=np.concatenate([*bk[::-1],*rows,[[min(X(c[None])[0]+.0010,hx_([c[0]],[c[1]])[0]-.0011),c[1],c[0]]]]); m=len(bk)+len(rows); T=[]
    for j in range(m-1):
        if j==len(bk)-1: continue
        for i in range(n): a,b_,e,g_=j*n+i,j*n+(i+1)%n,(j+1)*n+i,(j+1)*n+(i+1)%n; T+=[(a,b_,e),(b_,g_,e)]
    for i in range(n): T.append(((m-1)*n+i,(m-1)*n+(i+1)%n,m*n))
    T=np.array(T); q=T[-n:]; N0=np.cross(A[q[:,1]]-A[q[:,0]],A[q[:,2]]-A[q[:,0]]).sum(0); T=T if N0[0]<0 else T[:,::-1]
    kb=len(bk)*n; same=np.arange(len(A)); same[(len(bk)-1)*n:kb]=np.arange(kb,kb+n); N=vn(A,T,same); w=np.ones(len(A)); lw=np.concatenate([np.tile(on,m),[0]]); 
    Aq=A[:,[2,1]].copy(); Aq[:kb]=[-.076,1.341]; Aq[(len(bk)-1)*n:kb]=[-.082,1.341]; rt=np.r_[0,1,2,np.arange(NE-3,n)]; Aq[(len(bk)-1)*n+rt]=[-.0135,1.3275]; [Aq.__setitem__(q_*n+np.arange(NE-1,n),[-.0135,1.3275]) for q_ in range(len(bk)-1)]; [Aq.__setitem__(q_*n+np.arange(NE-6,NE+3),[-.056,1.341]) for q_ in range(len(bk))];      # 付け根は肌の色
    lw[(len(bk)+2)*n:]=0; lw[:2*n]=0; A[:,1]=Wy(A[:,1]); return A,N,T,Aq,lw
def bvh_(P,T):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(P.tolist(),T.tolist())
from mathutils import Vector
UJA=[0,.2,.4,.6,.8,1.0,1.2,1.5,1.9]; UJR=[.0635,.0580,.0545,.0520,.0505,.0508,.0522,.0580,.0700]   # 真下から見たあごの裏の影の半径(角度ごと)
YT,YB=1.505,1.245; EU=lambda q:np.stack([.80+(q[:,0]+.016)/.040*.16,.75+(1.341-q[:,1])/.068*.42],1)      # 耳の絵の場所
TM=2.4
def build(sk,HAIR='#f7f7fa'):
    global skinf
    P,N,T,W,D,ks=headmesh(sk); N=__import__('facenormal').normals(P,N,.88*ss(1.262,1.274,P[:,1])*ss(-.75,-.45,N[:,1])*np.where(P[:,2]<.045,ss(1.290,1.315,P[:,1]),1)); skinf=M(P,N,np.zeros((len(P),2)),T[ks==0],W); skinf.D=D
    # UV: 顔は前から、頭は後ろから筒に写す(継ぎ目は髪の下)
    th=np.arctan2(P[:,0],P[:,2]+.012); u1=np.stack([.25+.245*np.clip(th/TM,-1,1),(YT-P[:,1])/(YT-YB)],1); tb=np.arctan2(P[:,0],-(P[:,2]-.02)); u2=np.stack([.80+.19*np.clip(tb/2.3,-1,1),((YT-P[:,1])/(YT-YB))*.46+.01],1)
    E0,c0=edges(T); b0=np.unique(E0[c0==1]); b0=b0[P[b0,2]<.004]; from scipy.spatial import cKDTree; d0,i0=cKDTree(sk.P).query(P[b0]); b0=b0[d0<2e-4]; i0=i0[d0<2e-4]; print('首の継ぎ目',len(b0)); bz=E0[c0==1]; bz=bz[(P[bz,2]<.02).all(1)]; mid=np.setdiff1d(np.unique(bz),b0); N=N.copy(); N[b0]=sk.N[i0]
    for _ in range(4):
        a_=np.zeros((len(P),3)); np.add.at(a_,bz[:,0],N[bz[:,1]]); np.add.at(a_,bz[:,1],N[bz[:,0]]); l_=np.linalg.norm(a_,axis=1); m_=mid[l_[mid]>1e-6]; N[m_]=a_[m_]/l_[m_][:,None]
    N=N      # 後ろの継ぎ目は首と同じ法線(輪郭線をつなぐ)
    def pick(q,U): v,i=np.unique(T[q],return_inverse=True); m=M(P[v],N[v],U[v],i.reshape(-1,3),[W[a] for a in v]); m.D={k:d[v] for k,d in D.items()}; return m
    A,An,At,Aq,lw=ears(P,T); ea=[]
    for s in(-1,1):
        f_=np.array([-s,1,1.]); m=M(A*f_,An*f_,EU(Aq)+[0,0],At if s==-1 else At[:,::-1],[{'head':1.}]*len(A)); m.D=None; ea.append(m)
    fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-12); un=(ks==0)&(P[T].mean(1)[:,1]<1.31)&(P[T].min(1)[:,1]<1.305)&(P[T].mean(1)[:,1]<1.262+.75*np.abs(P[T].mean(1)[:,0])); gz=np.maximum(N[:,2]+.10,N[:,1]+.84-.30*ss(.040,.055,np.abs(P[:,0]))*ss(.050,.030,P[:,2]))+.7*ss(.022,.052,P[:,2])*(1-.6*ss(.040,.055,np.abs(P[:,0]))); E,c_=edges(T); b_=np.unique(E[c_==1]); b_=b_[P[b_,2]<.055]; from scipy.spatial import cKDTree; dn=cKDTree(P[b_]).query(P)[0]
    for _ in range(9): gz=(np.bincount(E[:,0],gz[E[:,1]],len(P))+np.bincount(E[:,1],gz[E[:,0]],len(P)))/np.maximum(np.bincount(E.ravel(),minlength=len(P)),1)*.6+gz*.4
    us=np.stack([.505+.012*np.clip(np.maximum(dn/.004,ss(.004,-.012,P[:,2])),0,1)+.0040*ss(.002,-.008,P[:,2])*np.clip(1-dn/.006,0,1),.225+.020*np.clip((np.interp(np.arctan2(np.abs(P[:,0]),P[:,2]-.01),UJA,UJR)-np.hypot(P[:,0],P[:,2]-.01))/.006,-1,1)],1); us[:,1]=np.where(np.abs(P[:,0])<.004,np.minimum(us[:,1],.2285),us[:,1])      # v=あごの裏の影のふちからの距離(中央 .225 がふち)
    f=join([pick((ks==0)&~un,u1),pick(un,us),pick(ks==1,u2),*ea]); H=2048; WW=2048; W_,H_=WW,H//2
    H=H_; W=W_
    v,uu=np.mgrid[0:H,0:W]; v=(v+.5)/H; uu=(uu+.5)/W; isf=uu<.5; isb=(uu>=.5)&(v<.473); isj=(uu>.5)&(uu<.5235)&(v>.145)&(v<.3); er=(uu>=.5)&(v>=.473); C=np.broadcast_to(hx(SKC),(H,W,3)).copy()
    y=np.where(isf,YT-v*(YT-YB),YT-(v-.01)/.46*(YT-YB)); t=np.where(isf,np.abs((uu-.25)/.245*TM),np.abs((uu-.80)/.19*2.3))
    # 頬の、ごくごく薄い赤み
    d=((t-.52)/.20)**2+((y-1.3205)/.0105)**2; C=mix(C,np.broadcast_to(hx('#f9cfc0'),C.shape),np.exp(-d)*.13*isf)
    # 前髪が落とす淡い影: 生え際がいちばん濃く、眉へ向かって消える。こめかみでは目じりの高さまで下がる。房の形は描かない(前髪は替わるので)
    t3=np.where(isf,t,np.arctan2(.078*np.sin(t),.032-.078*np.cos(t))); lo_=np.interp(t3,[0,.55,.80,.98,1.15,1.30,1.5],[1.3895,1.3890,1.3800,1.3620,1.3500,1.3450,1.3450]); hi_=np.interp(t3,[0,.55,.80,.98,1.15,1.30,1.5],[1.4300,1.4280,1.4170,1.3960,1.3820,1.3740,1.3710]); lo_,hi_=[nd.gaussian_filter1d(a_,24,axis=1) for a_ in(lo_,hi_)]; q_=np.clip((y-lo_)/(hi_-lo_),0,1); q_=1-(1-q_**1.25)**1.45; HS='#e6c8bb'; C=mix(C,np.broadcast_to(hx(HS),C.shape),np.clip(q_,0,1)*.0*~er*(1-sm(1.32,1.58,t3)))
    # 横髪のきわの頬
    C=mix(C,np.broadcast_to(hx(HS),C.shape),sm(1.00,1.42,t3)*(1-sm(1.42,1.64,t3))*sm(1.306,1.324,y)*(1-sm(1.326,1.356,y))*.46*~er*HSH)
    # 生え際から上は髪の影の色
    tq=np.where(isf,t,np.arctan2(.078*np.sin(t),.032-.078*np.cos(t))); hl=PI([0,.35,.62,.80,.95,1.10,1.25,1.42,1.60,1.72,1.80,1.86,1.92,2.02,2.25,2.5,2.9,3.2],[1.456,1.453,1.443,1.429,1.4125,1.398,1.3860,1.3745,1.3715,1.3690,1.3590,1.3470,1.3270,1.3085,1.299,1.295,1.290,1.288])(np.clip(tq,0,3.2)); hr=np.maximum(sm(-.0004,.0004,y-hl),sm(-.012,.012,tq-np.interp(y,[1.300,1.3080,1.3130,1.3200,1.342,1.356],[1.86,1.80,1.70,1.62,1.62,1.70]))*(y>1.298)*(y<1.360))*(~er)
    C=mix(C,np.broadcast_to(hx('#d0d0da'),C.shape),hr)
    bh_=sm(1.70,1.76,tq)*(1-sm(1.372,1.384,y))*sm(1.334,1.346,y); C=mix(C,np.broadcast_to(hx('#f1f1f4'),C.shape),hr*bh_*HSH); C=mix(C,np.broadcast_to(hx('#c3bfcd'),C.shape),hr*HSH*sm(1.348,1.338,y)*sm(1.298,1.300,y))      # 耳のすぐ後ろは、髪が耳まで続いて見える明るい色
    C=mix(C,np.broadcast_to(hx('#e0b5a9'),C.shape),sm(1.46,1.50,tq)*sm(1.3290,1.3270,y)*(1-hr)*~er*~isj)      # 耳の下、あごの後ろは影
    hr[isj]=0; C[isj]=hx(SKC); C=mix(C,np.broadcast_to(hx('#dfb7ab'),C.shape),isj*sm(.2495,.2505,v))
    # 耳
    ez=(uu-.80)/.16*.040-.016; ey=1.341-(v-.75)/.42*.068
    def eline(p,wd):
        q=spl(p,400); ww=np.interp(np.linspace(0,1,400),np.linspace(0,1,len(wd)),wd); D_=np.full((H,W),9.); s_=er&(uu>.62); a=np.stack([ez[s_],ey[s_]],1); o=np.full(len(a),9.)
        for i in range(0,len(a),8000): o[i:i+8000]=(np.linalg.norm(a[i:i+8000,None]-q[None],axis=2)-ww[None]/2).min(1)
        D_[s_]=o; return 1-sm(-.00018,.00018,D_)
    def efill(p,soft=.00015): 
        K_=np.zeros((H,W),np.uint8); q=np.stack([(.80+(p[:,0]+.016)/.040*.16)*W,(.75+(1.341-p[:,1])/.068*.42)*H],1); cv2.fillPoly(K_,[np.round(q*16).astype(np.int32)],255,cv2.LINE_AA,4); return K_/255.
    h=spl(EH[0],60); up=efill(np.r_[h,_ea([(292,305),(270,330),(230,345),(180,345),(140,350),(130,320)])]); up=nd.gaussian_filter(up,2.)*sm(1.3480,1.3570,ey)
    C=mix(C,np.broadcast_to(hx('#ebc3b6'),C.shape),er*(uu>.62)*np.exp(-((ez+.0165)/.0066)**2-((ey-1.3470)/.0090)**2)*.80); C=mix(C,np.broadcast_to(hx('#e6b9ab'),C.shape),er*(uu>.62)*sm(-.0150,-.0085,ez)*sm(1.324,1.331,ey)*sm(1.366,1.358,ey)*.95*HSH); C=mix(C,np.broadcast_to(hx('#e9bdaf'),C.shape),er*(uu>.62)*sm(-.0095,-.0045,ez)*sm(1.331,1.324,ey)*.9*HSH); C=mix(C,np.broadcast_to(hx('#ebc0b3'),C.shape),er*(np.abs(uu-.64)<.014)*(np.abs(v-.75)<.03)*HSH); C=mix(C,np.broadcast_to(hx('#dcb4a9'),C.shape),up*.95); C=mix(C,np.broadcast_to(hx('#d8b1a8'),C.shape),efill(np.r_[spl(EH[2],60),spl(_ea([(295,560),(312,545),(318,480),(314,400),(305,370)]),30)]))
    el=np.maximum.reduce([eline(EH[0],[.0004,.0010,.0011,.0010,.0004]),eline(EH[1],[.0003,.0009,.0003]),eline(EH[2],[.0004,.0010,.0011,.0010,.0004])]); C=mix(C,np.broadcast_to(hx('#54393a'),C.shape),el)
    C[er&(uu<.60)]=hx('#e3b5a9'); C[er&(uu<.5385)]=hx("#3a2a30")
    mask=np.zeros((H,W,3)); mask[...,2]=hr; mask[...,0]=1-hr
    # 輪郭線の太さ: 目の穴の縁と、首との継ぎ目と、耳の付け根は出さない
    olw=np.ones((H,W)); 
    x_=(uu-.25)/.245*TM; tx_=np.abs(x_)-.50; ex=np.minimum((tx_/np.where(tx_>0,.255,.36))**2,9)**2+((y-1.3545)/.0235)**4; olw=np.where(isf,sm(1.0,1.22,ex),1.); nb=sm(.0,.15,np.abs(x_))*(1-sm(.17,.38,np.abs(x_)))*sm(1.309,1.317,y)*(1-sm(1.337,1.350,y)); olw=np.where(isf,olw*(1-nb),olw); olw=np.where(er,sm(-.0025,-.0055,ez),olw); ei=Image.new('L',(W,H)); __import__('PIL.ImageDraw').ImageDraw.Draw(ei).polygon([((.80+(q[0]+.016)/.040*.16)*W,(.75+(1.341-q[1])/.068*.42)*H) for q in spl(EO,NE)],fill=255); ei=nd.distance_transform_edt(np.asarray(ei)>0,sampling=(.068/.42/H,.040/.16/W)); olw=np.where(er,olw*sm(.0032,.0018,ei),olw)      # 耳の内側の面には輪郭線を出さない
    olw=np.where(isf,olw*(1-sm(1.08,1.16,t)*(1-sm(1.95,2.05,t))*sm(1.316,1.321,y)*(1-sm(1.378,1.388,y))),olw)      # 耳の付け根の前
    olw=np.where(isf,olw*(1-sm(.70,.76,t)*(1-sm(.82,.87,t))*sm(1.338,1.343,y)*(1-sm(1.364,1.369,y))),olw)      # 目じりの穴の縁
    olw=np.where(isf,olw*(1-.0*(1-sm(1.330,1.345,y))),olw); olw=np.where(isj,1.0*sm(.508,.513,uu),olw)*OLF; olw=np.where(isj,olw+(1-OLF)*sm(.5175,.5200,uu),olw); olw=np.minimum(olw,1.); olw=np.where(isb,olw+(1-OLF)*(1-sm(1.3010,1.3060,y)),olw); olw=np.where(isj&(uu<.5172),olw*(1-sm(.229,.238,v)),olw)      # あごの裏の奥には線を出さない(16周目).  後ろ首の継ぎ目では体の線と同じ太さ
    sk0=hx(SKC); tx=C/np.where(hr[...,None]>.5,1,sk0); return f,to(tx),to(mask),to(olw[...,None]*np.ones(3)).resize((1024,512),Image.BOX)
SKC='#fde7d9'
import os as _o; HSH=float(_o.environ.get('HAIRSH','0'))      # 1 の時だけ、今の髪型が落とす影も描く。体の部品には描かず、髪の部品(hairskin.py)が差の部分だけを持つ
# ---------------- 目
def surf():
    q=skinf.P; s=(q[:,2]>.03)&(np.abs(q[:,0])<.09)&(q[:,1]>1.30)&(q[:,1]<1.44); return LI(q[s][:,:2],q[s][:,2])
def grid(x0,x1,y0,y1,nx,ny):
    X,Y=np.meshgrid(np.linspace(x0,x1,nx),np.linspace(y1,y0,ny)); U=np.stack(np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny)),-1).reshape(-1,2); T=[]
    for j in range(ny-1):
        for i in range(nx-1): a=j*nx+i; T+=[(a,a+nx,a+1),(a+1,a+nx,a+nx+1)]
    return np.stack([X.ravel(),Y.ravel()],1),U,np.array(T)
def fromnear(P,src,Q=None,k=6):
    """元の部品の表情の動きを、近い頂点から引き継ぐ"""
    d=np.linalg.norm(P[:,None]-src.P[None],axis=2); ix=np.argsort(d,1)[:,:k]; w=1/(np.take_along_axis(d,ix,1)+.0012)**2; w/=w.sum(1,keepdims=True); return {n:(src.D[n][ix]*w[...,None]).sum(1) for n in MK}
def eyes():
    out=[]; sf=surf(); white=raw(mats=[1]); iris0=raw(mats=[5]); lash0=raw(mats=[3]); line0=raw(mats=[2]); brow0=raw(mats=[4])
    # 白目
    P,U,T=white.P,white.U,white.T; h=128; t=np.mgrid[0:h,0:h][0]/h; c=mix(np.ones((h,h,3)),np.broadcast_to(hx('#b9bccd'),(h,h,3)),1-sm(.30,.36,t)); lo,hi=P[:,1].min(),P[:,1].max(); U=np.stack([(P[:,0]/.09+1)/2,(1.3735-P[:,1])/.040],1)
    out.append(mk('eye_white',P,np.tile([0,0,1.],(len(P),1)),U,T,white.W,white.D,tex=to(c),shade=(1,1,1)))
    zi=LI(iris0.P[:,:2],iris0.P[:,2])
    from scipy.interpolate import NearestNDInterpolator as NI
    zn=NI(iris0.P[:,:2],iris0.P[:,2])
    # 瞳: 絵の色と形
    n=512; hw,hh=.0131,.0160; v=Vec(n,n,2); c0=n/2; rx=ry=n*.47; X=lambda a:c0+a*rx; Y=lambda b:c0+b*ry
    v.ell(c0,c0,rx,ry,hx('#28324f')); v.ell(c0,c0,rx*.93,ry*.945,hx('#3f5c96'))
    a=v.done(); yy,xx=(np.mgrid[0:n,0:n]+.5-c0)/rx; r=np.hypot(xx/.93,yy/.945); ins=1-sm(.985,1.005,r); g_=np.ones((n,n,3))*hx('#3f5c96'); g_=mix(g_,np.broadcast_to(hx('#2f4478'),g_.shape),1-sm(-.95,-.25,yy))
    low=sm(-.02,.06,yy-.10+.16*np.abs(xx)**1.5-.10*np.cos(xx*6)*.3); g_=mix(g_,np.broadcast_to(hx('#6f9cc9'),g_.shape),low); low2=sm(-.04,.04,yy-.42+.10*np.abs(xx)); g_=mix(g_,np.broadcast_to(hx('#a5cbe2'),g_.shape),low2)
    rim=sm(.80,.92,r)*(yy>-.2); g_=mix(g_,np.broadcast_to(hx('#4a74ab'),g_.shape),rim*.55); pu=np.hypot(xx/.33,(yy-.02)/.34); g_=mix(g_,np.broadcast_to(hx('#222c4b'),g_.shape),1-sm(.94,1.04,pu))
    a[...,:3]=mix(a[...,:3],g_,ins); a[...,:3]=np.where(a[...,3:]>.02,a[...,:3],hx('#28324f'))
    itex=to(a[...,:3],a[...,3]); Ps=[];Us=[];Ts=[];Ws=[];o=0; Hp=[];Hu=[];Ht=[];Hw=[]
    for s,b in((1,'leftEye'),(-1,'rightEye')):
        q,u,t=grid(s*EC[0]-hw/.94,s*EC[0]+hw/.94,EC[1]-hh/.94,EC[1]+hh/.94,9,9); z=zi(q); z=np.where(np.isnan(z),zn(q),z); 
        A=np.stack([q[:,0]**0,q[:,0],q[:,1],q[:,0]**2,q[:,1]**2],1); co,_,_,_=np.linalg.lstsq(A,z,rcond=None); z=A@co+.0004
        Ps.append(np.c_[q,z]); Us.append(u); Ts.append(t+o); Ws+=[{b:1.}]*len(q); 
        # 光: 両目とも画面の左上
        cx,cy=-s*0+s*EC[0]-.0083,EC[1]+.0058; q2,u2,t2=grid(cx-.0036,cx+.0036,cy-.0036,cy+.0036,3,3); A=np.stack([q2[:,0]**0,q2[:,0],q2[:,1],q2[:,0]**2,q2[:,1]**2],1); Hp.append(np.c_[q2,A@co+.0008]); Hu.append(u2); Ht.append(t2+len(Hp[0])*(len(Hp)-1)); Hw+=[{b:1.}]*len(q2); o+=len(q)
    P=np.concatenate(Ps); out.append(mk('eye_iris',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Us),np.concatenate(Ts),Ws,fromnear(P,iris0),tex=itex,alpha='MASK',shade=(1,1,1)))
    P=np.concatenate(Hp); v=Vec(64,64,8); v.ell(32,32,26,26,(1,1,1)); a=v.done(); a[...,:3]=1; out.append(mk('eye_highlight',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Hu),np.concatenate(Ht),Hw,fromnear(P,iris0),tex=to(a[...,:3],a[...,3]),alpha='BLEND',shade=(1,1,1)))
    # まつ毛: 絵の線をそのまま図形で描く(拡大図の座標, 向かって左の目)
    x0,x1,y0,y1=100,535,195,470; w_,h_=1024,int(1024*(y1-y0)/(x1-x0)); h2=512; v=Vec(w_,h2,3); sx,sy=w_/(x1-x0),h2/(y1-y0); K=hx('#232634'); f=lambda L:[((a-x0)*sx,(b-y0)*sy) for a,b in L]
    up=[(118,362),(150,325),(180,296),(215,268),(262,245),(320,235),(375,236),(425,250),(470,280),(516,345)]; dn=[(478,302),(445,282),(405,270),(360,266),(310,268),(262,277),(222,296),(190,325),(172,358),(176,392),(203,452),(160,402),(142,376)]
    v.poly(np.concatenate([spl(f(up),160),spl(f(dn[:10]),120),spl(f(dn[9:]),60)]),K)
    for L in([(146,290),(172,290),(215,274),(196,300),(168,304)],[(470,262),(490,275),(507,293),(480,290),(455,275)]): v.poly(spl(f(L+[L[0]]),60),K)
    a=v.done(); a[...,:3]=K; lt=to(a[...,:3],a[...,3])
    Ps=[];Us=[];Ts=[];Ws=[]
    src=join([lash0,line0]); up_=src.P[:,1]>1.352
    top=M(src.P[up_],src.N[up_],src.U[up_],np.zeros((0,3),int),[src.W[i] for i in np.where(up_)[0]]); top.D={k:d[up_] for k,d in src.D.items()}
    for s in(-1,1):
        c=np.array([px(x0,y1),px(x1,y0)]); q,u,t=grid(c[0,0],c[1,0],c[0,1],c[1,1],17,11); 
        if s==1: q=q*[-1,1]; t=t[:,::-1]
        z=sf(q); z=np.where(np.isnan(z),np.nanmin(z),z)+.0016
        Ps.append(np.c_[q,z]); Us.append(u); Ts.append(t+len(q)*(0 if s==-1 else 1)); Ws+=[{'head':1.}]*len(q)
    P=np.concatenate(Ps); out.append(mk('eyelash',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Us),np.concatenate(Ts),Ws,fromnear(P,top),tex=lt,alpha='BLEND',shade=(1,1,1)))
    # 眉
    x0,x1,y0,y1=100,490,60,135; v=Vec(512,128,4); f=lambda L:[((a-x0)*512/(x1-x0),(b-y0)*128/(y1-y0)) for a,b in L]; v.stroke(f([(114,122),(180,98),(270,79),(370,74),(478,92)]),[2,7,9.5,9.5,4],hx('#6b6a74')); a=v.done(); a[...,:3]=hx('#6b6a74'); Ps=[];Us=[];Ts=[];Ws=[]
    for s in(-1,1):
        c=np.array([px(x0,y1),px(x1,y0)]); q,u,t=grid(c[0,0],c[1,0],c[0,1],c[1,1],13,5)
        if s==1: q=q*[-1,1]; t=t[:,::-1]
        z=sf(q); Ps.append(np.c_[q,np.where(np.isnan(z),np.nanmin(z),z)+.0012]); Us.append(u); Ts.append(t+(len(q) if s==1 else 0)); Ws+=[{'head':1.}]*len(q)
    P=np.concatenate(Ps); out.append(mk('eyebrow',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Us),np.concatenate(Ts),Ws,fromnear(P,brow0),tex=to(a[...,:3],a[...,3]),alpha='BLEND',shade=(1,1,1)))
    mo=raw(mats=[0]); from PIL import Image
    im=Image.open('/home/user/w/tex_HairSample_Female/00.png').convert('RGB').resize((256,256)); out.append(mk('mouth',mo.P,mo.N,mo.U,mo.T,mo.W,mo.D,tex=im,shade=(1,1,1)))
    return out
