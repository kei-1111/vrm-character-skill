"""セーラー服の上。身ごろ・そでを格子で作って縫い合わせ、えり・スカーフは縁の線に沿った帯で作る。長さの表は cm(絵から読み取り)"""
from soup import *
import face
import scipy.sparse as ss_, scipy.sparse.linalg as sl_, os
C_=lambda L:np.array(L,float)/100
def tab(L): L=np.array(sorted(L),float); f=PI(L[:,0],L[:,1:]); return lambda y:f(np.clip(y,L[0,0],L[-1,0]))
def rs(P,n,w=None):
    """折れ線を長さで等分"""
    P=np.asarray(P,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=np.linspace(0,1,n) if w is None else w; return np.stack([np.interp(t*d[-1],d,P[:,k]) for k in range(P.shape[1])],1)
unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
#        高さ  半幅 横の縫い目z  後ろz  前z
TOR=tab([(.880,.1312,-.012,-.0870,.1260),(.907,.1302,-.012,-.0862,.1250),(.94,.1254,-.012,-.0790,.1215),(.965,.1217,-.012,-.0735,.1195),(.985,.1192,-.012,-.0715,.1182),(1.01,.1172,-.012,-.0710,.1175),(1.03,.1167,-.013,-.0740,.1182),(1.05,.1187,-.015,-.0785,.1180),(1.07,.1225,-.018,-.0835,.1155),(1.0865,.1245,-.020,-.0862,.1135),(1.12,.1245,-.02,-.0885,.1045),(1.16,.1245,-.02,-.0860,.0905),(1.19,.12,-.02,-.078,.0745),(1.24,.12,-.02,-.055,.05)])
NI,NL,NU,NS,NNK=15,11,12,9,10          # 横, 脇より下, 脇より上, そで, えりぐりの列
def lift(P,bs,m,dr=None):
    """面 bs の表から m 以上離す。面の縁より外の点(縁へ引かれて乱れる)は動かさない"""
    P=P.copy()
    for b in bs:
        for i,p in enumerate(P):
            c,n,_,d=b.find_nearest(Vector(p),.05)
            if c is None: continue
            c,n=np.array(c),np.array(n); h=(p-c)@n
            if h<m and (d<1e-4 or abs(h)>.75*d): P[i]=p+(n*(m-h) if dr is None or np.isnan(dr[i,0]) else dr[i]*min((m-h)/max(n@dr[i],.35),.02))
    return P
_hm=PI([0,.03,.06,.09,.11,.12,.1295,.14],[.8834,.8843,.8868,.8900,.8933,.8955,.8981,.8987])
def hid(X):
    """胸の前の、服の下でいつも隠れる所(body_chest)。ここは布が体に近づいてよい"""
    a=np.abs(X[:,0]); return ss(.040,.058,a)*ss(.116,.102,a)*ss(1.09,1.105,X[:,1])*ss(1.182,1.166,X[:,1])*(X[:,2]>0)
def hemy(x,z=None): return _hm(np.clip(np.abs(x),0,.14))
LOCK=.3
SMT=float(os.environ.get('SMT','5'))
FLR=int(os.environ.get('FLR','1'))      # 33周目: 腕を下ろした絵に合わせ、そでの裾を広げる
def sty(x): return .0226-.0022*sm(.02,.12,np.abs(x))      # すその縫い線の、すそからの高さ
def mtris(n,m):
    """前半と後半の行で斜めの辺が左右対称になる格子(左右で同じ絵を使うため)"""
    T=grid_tris(n,m); a=T[::2,0]; h=a//m>=(n-1)//2; T[::2][h]=np.c_[a,a+m,a+m+1][h]; T[1::2][h]=np.c_[a,a+m+1,a+1][h]; return T
def quart(w,zs,ze,n,e=2.1):
    a=np.linspace(0,np.pi/2,60); return rs(np.stack([w*np.sin(a)**(2/e),zs+(ze-zs)*np.cos(a)**(2/e)],1),n)   # 中央 -> 横
def blouse():
    sk=load(); k_=.145*ss(1.196,1.226,sk.P[:,1])*(1-ss(1.262,1.282,sk.P[:,1]))*(np.abs(sk.P[:,0])<.062); sk.P=sk.P*np.c_[1-k_,np.ones((len(k_),2))]      # 首の幅は base.py の NECKX と同じ
    body=bvh(sk.P,sk.T); V=[]; pin=[]
    def add(p,w): V.append(p); pin.append(w); return len(V)-1
    ARM={1:[(.1245,1.0865,-.020),(.1250,1.103,.006),(.1264,1.125,.0235),(.1293,1.155,.029),(.1318,1.185,.019),(.1322,1.207,-.002),(.1312,1.2170,-.024)],-1:[(.1245,1.0865,-.020),(.1255,1.103,-.050),(.1275,1.125,-.0665),(.130,1.155,-.0735),(.132,1.185,-.065),(.1322,1.207,-.045),(.1312,1.2170,-.024)]}
    NKP={1:[(0,1.1879,.0735),(.010,1.1873,.0726),(.020,1.1854,.0695),(.030,1.1820,.0645),(.045,1.1805,.0520),(.0585,1.1940,.0335),(.0665,1.2095,.007),(.070,1.2185,-.022)],-1:[(0,1.2260,-.0560),(.022,1.2265,-.0545),(.048,1.2250,-.044),(.070,1.2185,-.022)]}
    R=unit(np.array([[1,0,0]]))
    yl=np.r_[0,.010,.0195,np.linspace(.0195,1,NL-1)[1:]*1.]; G={}
    for g_ in(1,-1):
        arm=rs(spl(np.array(ARM[g_]),200),NU+1); nk=rs(spl(np.array(NKP[g_]),200),NNK+1,np.array([0,.068,.136,.205,.28,.365,.46,.57,.70,.85,1.]) if g_>0 and NNK==10 else None); tip=arm[-1]; sh=np.stack([nk[-1]*(1-t)+tip*t+[0,.0003*np.sin(np.pi*t),0] for t in np.linspace(0,1,NI-NNK+1)]); top_=np.r_[nk,sh[1:]]
        P=np.zeros((NL+NU+1,NI+1,3)); W=np.zeros((NL+NU+1,NI+1))
        for j in range(NL+NU+1):
            low=j<=NL
            if low:
                q=quart(.13,-.012,.12,NI+1); th_=TOR(hemy(q[:,0])); q=np.array([quart(th_[i,0],th_[i,1],th_[i,3] if g_>0 else th_[i,2],NI+1)[i] for i in range(NI+1)]); y0=hemy(q[:,0]); st_=sty(q[:,0]); y=y0+st_*j/2 if j<3 else (y0+st_)*(1-(j-2)/(NL-2))+1.0865*(j-2)/(NL-2)
            else: y=np.full(NI+1,1.0865+(1.189-1.0865)*(j-NL)/NU if g_>0 else 1.0865+(1.234-1.0865)*(j-NL)/NU)
            t=TOR(y); 
            if low:
                q=np.array([quart(t[i,0],t[i,1],t[i,3] if g_>0 else t[i,2],NI+1)[i] for i in range(NI+1)]); P[j]=np.c_[q[:,0],y,q[:,1]]; W[j]=.35
                W[j,0]=W[j,-1]=6
            else:
                A=arm[j-NL]; zc=t[0,3] if g_>0 else t[0,2]; q=quart(A[0],A[2],zc,NI+1,2.15 if g_<0 else 2.1-.62*ss(0,4,j-NL)); s=q[:,0]/A[0]; P[j]=np.c_[q[:,0],y[0]*(1-s**1.5)+A[1]*s**1.5,q[:,1]]; W[j]=.12; W[j,0]=4; W[j,-1]=3
        P[:3]=P[:3]; W[0]=20; W[2]=1.5; d=top_-P[-1]
        for j in range(NL+1,NL+NU+1): P[j]+=d*((j-NL)/NU)**1.6
        P[-1]=top_; W[-1]=20; G[g_]=(P,W)
    I={}
    for g_ in(1,-1):
        P,W=G[g_]; ix=np.zeros(P.shape[:2],int)
        for j in range(P.shape[0]):
            for i in range(NI+1):
                if g_<0 and i==NI and j<=NL: ix[j,i]=I[1][j,i]
                elif g_<0 and j==NL+NU and i>=NNK: ix[j,i]=I[1][j,i]
                else: ix[j,i]=add(P[j,i],W[j,i])
        I[g_]=ix
    # そで: 輪は 脇(0) -> 前 -> 肩(NU) -> 後ろ -> 脇
    A=np.r_[I[1][NL:,NI],I[-1][NL:,NI][-2::-1]]; A0=np.array([V[i] for i in A]); M=2*NU
    cb,ct,cz=(1.0955,1.2175,(-.0850,.0250)) if FLR else (1.0885,1.1990,(-.0800,.0200)); hq=[(0,0),(.035,.20),(.12,.47),(.25,.75),(.40,.93),(.55,1.),(.70,.97),(.83,.83),(.93,.58),(.985,.28),(1,0)]; hq=np.array(hq); zc=np.mean(cz)-.002; hz=(cz[1]-cz[0])/2
    hqF,hqB=(np.array([(0,0),(.035,.12),(.12,.27),(.25,.50),(.40,.77),(.55,.935),(.70,.965),(.83,.83),(.93,.58),(.985,.28),(1,0)]),np.array([(0,0),(.035,.34),(.12,.66),(.25,.88),(.40,.985),(.55,1.),(.70,.97),(.83,.83),(.93,.58),(.985,.28),(1,0)])) if FLR else (hq,hq)
    side=lambda sg:(lambda hq:rs(np.c_[hq[:,0]*(ct-cb)+cb,zc+sg*hz*hq[:,1]],NU+1))(hqF if sg>0 else hqB); cu=np.r_[side(1),side(-1)[-2::-1]]; xc=tab([(1.090,.2580),(1.115,.2600),(1.145,.2620),(1.17,.2632),(1.2175,.2625)]) if FLR else tab([(1.090,.2180),(1.115,.2280),(1.145,.2365),(1.17,.2395),(1.2000,.2380)]); cuff=np.c_[xc(cu[:,0]),cu[:,0],cu[:,1]]
    tb_=tab([(.1312,1.2170),(.145,1.2168),(.160,1.2160),(.180,1.2157),(.205,1.2160),(.262,1.2175)]) if FLR else tab([(.1312,1.2170),(.155,1.2122),(.166,1.2085),(.174,1.2055),(.184,1.2086),(.195,1.2036),(.238,1.1990)]); bb=tab([(.1245,1.0865),(.133,1.0925),(.145,1.0960),(.165,1.0965),(.200,1.0960),(.259,1.0955)]) if FLR else tab([(.1245,1.0865),(.133,1.0935),(.142,1.0970),(.155,1.0975),(.18,1.0940),(.218,1.0885)])
    q=np.r_[np.linspace(0,1,NU+1),np.linspace(1,0,NU+1)[1:]]; tk=np.array([0,.10,.21,.33,.44,.54,.65,.80,1.]) if NS==9 else np.linspace(0,1,NS); S_=np.zeros((NS,M+1),int); S_[0]=A
    for k in range(1,NS):
        r=A0*(1-tk[k])+cuff*tk[k]; r[:,1]+=(tb_(r[NU,0])[0]-r[NU,1])*ss(.55,1,q)+(bb(r[0,0])[0]-r[0,1])*ss(.40,0,q)
        for m in range(M): S_[k,m]=add(r[m],20 if k==NS-1 else (6 if m in(0,NU) else .25))
        S_[k,M]=S_[k,0]
    V=np.array(V); pin=np.array(pin); n=len(V); cen=np.abs(V[:,0])<1e-9; mir=np.where(cen,np.arange(n),n+np.cumsum(~cen)-1); X0=np.r_[V,V[~cen]*[-1,1,1]]; pw=np.r_[pin,pin[~cen]]
    quads=lambda ix:np.stack([ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1]],-1).reshape(-1,4); Q=np.r_[quads(I[1]),quads(I[-1]),quads(S_)]; Q=np.r_[Q,mir[Q]]
    E=np.concatenate([Q[:,[a,(a+1)%4]] for a in range(4)]); E=np.sort(E,1); E,c=np.unique(E,axis=0,return_counts=True); E=E[E[:,0]!=E[:,1]]; rim=np.zeros(len(X0),bool)
    Ec=np.sort(np.concatenate([Q[:,[a,(a+1)%4]] for a in range(4)]),1); eu,ec=np.unique(Ec,axis=0,return_counts=True); rim[eu[ec==1].ravel()]=True
    n=len(X0); Adj=ss_.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)).tocsr(); dg=np.asarray(Adj.sum(1)).ravel(); L=ss_.diags(1./dg)@Adj-ss_.eye(n); L=ss_.diags((~rim).astype(float)*2.)@L
    def solve(T,w): D=ss_.diags(w**2); K=(L.T@L+D).tocsc(); f=sl_.splu(K); return np.stack([f.solve(w**2*T[:,k]) for k in range(3)],1)
    X=solve(X0,pw)
    mg_=lambda X,a,b:a+(b-a)*ss(.142,.160,np.abs(X[:,0]))-.0085*hid(X)
    for it in range(3): Y=push(X,[body],mg_(X,.0042,.0036)); mv=np.linalg.norm(Y-X,axis=1)>1e-5; X=solve(np.where(mv[:,None],Y,X0),np.where(mv,np.maximum(pw,.5),pw))
    ax_=np.abs(X[:,0]); X=push(X,[body],mg_(X,.0036,.0034)+.0045*ss(.10,.118,ax_)*ss(.185,.155,ax_)*ss(1.155,1.175,X[:,1])); X=np.where((np.r_[cen,np.zeros(n-len(cen),bool)])[:,None],X*[0,1,1],X)
    if FLR:      # 33周目: 前から見て、腕を下ろした時に身ごろの脇の外形の線がそでの前に出るよう、脇の前寄りを少し張らせる(正面の外形は変わらない)
        ax_=np.abs(X[:,0]); q_=np.ones(n,bool); q_[np.r_[S_[1:].ravel(),mir[S_[1:].ravel()]]]=False; X[:,0]+=np.sign(X[:,0])*q_*.0065*np.exp(-((X[:,2]-.018)/.014)**2)*ss(1.020,1.042,X[:,1])*ss(1.120,1.102,X[:,1])*ss(.085,.100,ax_)
        X[:,2]+=q_*.0088*ss(-.030,-.050,X[:,2])*ss(1.020,1.045,X[:,1])*ss(1.125,1.100,X[:,1])*ss(.082,.096,ax_)      # 後ろから見て、そでの縁の線が身ごろの前に出るよう、脇の後ろ寄りを少し引く
    # 骨の重み: 近い体から写してなじませる
    D=Near(sk.P,dense(sk.W))(X); 
    for _ in range(10): D=.5*D+.5*(ss_.diags(1./dg)@Adj@D)
    ax_=np.abs(X[:,0]); k=np.maximum((1-ss(.104,.148,ax_))*ss(1.15,1.20,X[:,1])*.85,(1-ss(.112,.146,ax_))*ss(1.07,1.11,X[:,1])*(1-ss(1.150,1.180,X[:,1])*ss(.085,.105,ax_))*.92*(X[:,2]>0)); k=k[:,None]; tk_=np.zeros(len(BONES)); tk_[BI['upperChest']]=1; D=D*(1-k)+tk_*k
    for _ in range(3): D=.5*D+.5*(ss_.diags(1./dg)@Adj@D)
    y_=X[:,1]; k=.055*sm(1.005,1.055,y_)*sm(1.135,1.095,y_)*sm(.080,.112,np.abs(X[:,0]))*(np.abs(X[:,0])<.1262); arm=np.zeros((len(X),len(BONES))); arm[X[:,0]>0,BI['leftUpperArm']]=1; arm[X[:,0]<=0,BI['rightUpperArm']]=1; D=D*(1-k[:,None])+arm*k[:,None]   # 腕を下ろすと脇の布が少し内へ入る
    # 腕を下ろしてもそでの付け根(前)が内へ寄りすぎないよう、縫い目の近くは胸に付ける
    ax_=np.abs(X[:,0]); k=(LOCK*ss(.150,.134,ax_)*ss(.108,.118,ax_)*ss(1.095,1.125,X[:,1])*ss(1.200,1.178,X[:,1])*ss(-.004,.014,X[:,2]))[:,None]; D=D*(1-k)+tk_*k
    ns_,M_=S_.shape[0],S_.shape[1]-1; cu_=np.zeros(len(X)); sl_v=np.zeros(len(X),bool); sl_v[S_[:,:M_].ravel()]=True; cu_[S_[:,:M_]]=np.linspace(0,1,ns_)[:,None]; side_=np.arange(len(X))<len(V)
    import sleevefit; TB0=bodice_tris(I,S_,mir); TB0=TB0[(X[TB0][:,:,1]<1.17).all(1)]; D0=D; D,_=sleevefit.fit(X,D0,E,J,sk,sl_v,cu_,mir,side_,TB0,verbose=False); D,_=sleevefit.fit(X,D0,E,J,sk,sl_v,cu_,mir,side_,TB0,Wb=D); D=D if os.environ.get('NOUN') else under(X,D,S_,mir,TB0,sk); p=down(X[S_[:,:M_]].reshape(-1,3),D[S_[:,:M_]].reshape(-1,len(BONES))).reshape(ns_,M_,3); FOLD.clear(); FOLD.update(p=p)
    nh=len(V); return dict(X=X,W=D,I=I,S=S_,mir=mir,body=body,nh=nh,sk=sk)
def rotz(d): a=np.radians(d); return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
def rotx(d): a=np.radians(d); return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
def down(X,W,d=72,fx=0):
    """腕を下ろした時の位置(左だけ正しい)"""
    up=lambda b:[b]+([q for c in BONES if PAR.get(c)==b for q in up(c)]); A={b:(np.eye(3),np.zeros(3)) for b in BONES}
    for b,g in(('leftShoulder',-6),('leftUpperArm',-(d-6))):
        R,t=A[b]; h=R@J[b]+t; Q=rotz(g)
        if fx and b=='leftUpperArm': Q=rotx(-fx)@Q      # 前へ上げる
        for c in up(b): Rc,tc=A[c]; A[c]=(Q@Rc,Q@(tc-h)+h)
    return np.einsum('nb,bij,nj->ni',W,np.stack([A[b][0] for b in BONES]),X)+W@np.stack([A[b][1] for b in BONES])
FWD=((72,40),(72,80),(-60,0))
SMW=16
FOLD={}
def bodice_tris(I,S_,mir):
    """前身ごろと後ろ身ごろだけの三角形(そでを除く)。向きは top() と同じ"""
    def gt(ix,flip): a,b_,c,d=[q.ravel() for q in(ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1])]; T=np.r_[np.c_[a,b_,c],np.c_[a,c,d]]; return T[:,::-1] if flip else T
    full=lambda ix:np.c_[mir[ix][:,:0:-1],ix]; T=np.r_[gt(full(I[1]),0),gt(full(I[-1]),1)]; return T[(T[:,0]!=T[:,1])&(T[:,1]!=T[:,2])&(T[:,0]!=T[:,2])]
def torsow(P,W):
    """31周目: 身ごろの脇の下(高さ1.085mより下)は、腕についていく割合をなめらかに0へ減らし、上胸の骨へ移す。腕を下ろした時に面が傾いて、影の境目がしま模様になるのを防ぐ"""
    W=np.array(W,float); ai=[i for i,q in enumerate(BONES) if 'Arm' in q or 'houlder' in q]; u=np.clip((P[:,1]-1.03)/(1.104-1.03),0,1); k=np.where(P[:,1]<1.104,u*u*(3-2*u),1.); d=W[:,ai].sum(1)*(1-k); W[:,ai]*=k[:,None]; W[:,BI['upperChest']]+=d; print('脇の下の割合を胸へ',(d>.005).sum(),d.max().round(3)); return W
def under(X,D,S_,mir,TB0,sk,d=74,gap=.0035,mx=.45):
    """腕を下ろした時に、そでの内側(脇の下側)が身ごろへ沈まないよう、沈む所だけ腕についていく割合を減らす(胸の骨へ移す)。脇の線が輪郭線として出る"""
    ns,M=S_.shape[0],S_.shape[1]-1; q=S_[:,:M]; W0=D[q].copy(); uc=np.zeros(len(BONES)); uc[BI['upperChest']]=1; a=np.arange(M); b=np.minimum(a,M-a)/(M/2)
    ramp=np.interp(np.arange(ns)/(ns-1),[0,.2,.4,1],[0,.3,1,1])[:,None]*np.interp(b,[0,.55,.72],[1,1,0])[None]; P=down(X,D,d); T=TB0[(X[TB0][:,:,0]>.0).all(1)]; bd=bvh(P,T); g=np.zeros((ns,M))
    def sm_(g):
        for _ in range(6): h=g.copy(); h[1:-1]=.5*g[1:-1]+.25*(g[2:]+g[:-2]); h[-1]=.5*g[-1]+.5*g[-2]; h=.5*h+.25*(np.roll(h,1,1)+np.roll(h,-1,1)); g=h; g[0]=0
        return g
    def dist(g):
        W=W0*(1-g[...,None])+uc*g[...,None]; p=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES)),d); h=[]
        for v in p: c=bd.find_nearest(Vector(v),.09); h.append(1 if c[0] is None else (v-np.array(c[0]))@np.array(c[1]))
        return np.array(h).reshape(ns,M),W
    for it in range(60):
        h,W=dist(sm_(g)); bad=(h<gap)&(h>-.07)&(ramp>.3)&(g<mx*ramp)
        if it in(0,59): print('そでの内側',it,bad.sum(),h[2:].min().round(4))
        if not bad.any(): break
        g=np.minimum(np.where(bad,g+.012,g),mx*ramp)
    # 腕の肌がそでから出る所は、腕についていく割合を戻す(出ない所だけ外へ残す)
    BP=np.asarray(sk.P); BT=np.asarray(sk.T); WB=dense(sk.W); bT=BT[(BP[BT][:,:,0]>.15).all(1)]; g=sm_(g); AR=[(dd,bvh(down(BP,WB,dd),bT)) for dd in(56,64,70,76)]
    for it2 in range(80):
        W=W0*(1-g[...,None])+uc*g[...,None]; bad=np.zeros((ns,M),bool)
        for dd,ba in AR:
            p=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES)),dd); p0=down(X[q].reshape(-1,3),W0.reshape(-1,len(BONES)),dd)
            f=lambda v:(lambda c:1 if c[0] is None else (v-np.array(c[0]))@np.array(c[1]))(ba.find_nearest(Vector(v),.03)); h=np.array([f(v) for v in p]).reshape(ns,M); h0=np.array([f(v) for v in p0]).reshape(ns,M); bad|=(h<np.minimum(.0026,h0-.0002))&(g>.003)
        if not bad.any(): break
        b_=np.maximum(np.maximum(np.roll(bad,1,1),np.roll(bad,-1,1)),np.maximum(np.r_[bad[1:],bad[-1:]],np.r_[bad[:1],bad[:-1]])); g=np.where(bad,g*.88,np.where(b_,g*.95,g))
    print('腕の肌',it2,bad.sum(),'割合(前)',g[:,1:11:2].round(2).tolist(),'(後ろ)',g[:,23:13:-2].round(2).tolist()); sm_=lambda g:g
    h,W=dist(sm_(g)); print('そでの内側 終わり',it,'割合',sm_(g).max(1).round(2),'深さ',h.min(1).round(4)); D=D.copy(); D[q]=W; sw=np.array([BI[n.replace('left','right') if n.startswith('left') else n.replace('right','left')] for n in BONES]); D[mir[q]]=W[...,sw]; return D
def sleeve_w(X,D,S_,mir,sk):
    ns,M=S_.shape[0],S_.shape[1]-1; q=S_[:,:M]; W=D[q].copy(); uc=np.zeros(len(BONES)); uc[BI['upperChest']]=1; P1=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES))).reshape(ns,M,3); P0=X[q]
    a=np.arange(M); b=np.minimum(a,M-a)/(M/2); fr=a<M/2                      # 0=脇の下, 1=肩
    tx=np.where(fr,np.interp(b,[0,.25,.5,.8,1],[.0910,.1090,.1220,.1325,0]),np.interp(b,[0,.25,.5,.8,1],[.0930,.1035,.1160,.1300,0]))
    k=np.linspace(0,1,ns)[:,None]; tx=tx[None]+(.0065*LOCK/.5*(fr&(b>.12)&(b<.75))-.004)*(1-k)+.0065*np.sin(np.pi*k)*np.where(b<.7,1,0); g=np.clip((tx-P1[...,0])/np.maximum(P0[...,0]-P1[...,0],1e-4),0,.55); g[0]=0
    for _ in range(14): h=g.copy(); h[1:-1]=.5*g[1:-1]+.25*(g[2:]+g[:-2]); h[-1]=.5*g[-1]+.5*g[-2]; g=.5*h+.25*(np.roll(h,1,1)+np.roll(h,-1,1)); g[0]=0
    # 腕を下ろした時に腕の肌がそでから出る所は、腕についていく割合を戻す
    BP=np.asarray(sk.P); BT=np.asarray(sk.T); bd=bvh(down(BP,dense(sk.W)),BT[(BP[BT][:,:,0]>.15).all(1)]); W0=W; b0=b
    for it in range(14):
        W=W0*(1-g[...,None])+uc*g[...,None]; p=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES))); h=np.array([(lambda c:(a-np.array(c[0]))@np.array(c[1]))(bd.find_nearest(Vector(a))) for a in p]).reshape(ns,M); bad=(h<.0024)&(h>-.012)&(g>.005)&fr&(b0>.05)&(b0<.45); bad[:ns//2+1]=False
        if not bad.any(): break
        b_=bad|np.roll(bad,1,1)|np.roll(bad,-1,1); b_[1:-1]|=bad[2:]|bad[:-2]; g=np.where(bad,g*.88,np.where(b_,g*.96,g))
    # 腕を前へ上げた時に、そでの前から腕が出ないよう、出る所だけ腕についていく割合を戻す
    for dd,fx in FWD:
        vis=(np.abs(BP[BT][:,:,0])>.174).all(1)&(BP[BT][:,:,0]>0).all(1); bf=bvh(down(BP,dense(sk.W),dd,fx=fx),BT[vis])
        for it in range(60):
            p=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES)),dd,fx=fx); h=np.array([(lambda c:(a-np.array(c[0]))@np.array(c[1]) if c[0] is not None else 1)(bf.find_nearest(Vector(a),.05)) for a in p]).reshape(ns,M); bad=(h<.0030)&(h>-.05)&fr; bad[0]=False
            if it in(0,59): print('fwd',dd,fx,it,bad.sum(),h.min().round(4))
            if not bad.any(): break
            a_=np.where(bad,.10,0.); a_=np.maximum(a_,.6*np.maximum(np.roll(a_,1,1),np.roll(a_,-1,1))); a_[1:]=np.maximum(a_[1:],.6*a_[:-1]); a_[:-1]=np.maximum(a_[:-1],.6*a_[1:]); a_[0]=0; ua=np.zeros(len(BONES)); ua[BI['leftUpperArm']]=1; W=W*(1-a_[...,None])+ua*a_[...,None]
    # そでの付け根の折り返しが、わきより上で裏返って黒いすき間に見えないようにする
    for it in range(40):
        p=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES))).reshape(ns,M,3); lo=np.zeros((ns,M),bool)
        for k_ in(1,2): lo[k_]=(p[k_,:,0]<np.maximum.accumulate(p[:k_,:,0],0)[-1]+.0005)&(b0>np.where(fr,.30,.22))&(b0<.85)
        if not lo.any(): break
        a_=np.where(lo,.05,0.); a_=np.maximum(a_,.5*np.maximum(np.roll(a_,1,1),np.roll(a_,-1,1))); a_[3:]=np.maximum(a_[3:],a_[2]*np.array([.6,.3,.12,0,0,0])[:ns-3,None]); W=W*(1-a_[...,None])+uc*a_[...,None]
    # そで口の輪で、腕についていく割合をなめらかにする(腕を下ろした時に、ふちに段が出ない)
    h=W.copy()
    for _ in range(40): h=.5*h+.25*(np.roll(h,1,1)+np.roll(h,-1,1))
    kc=np.interp(np.arange(ns),[ns-5,ns-2],[0,1])[:,None,None]; W=W*(1-kc)+h*kc
    # 腕を下ろした時に、そでが身ごろと重なる境目(前と後ろ)。線を描く場所に使う
    p=down(X[q].reshape(-1,3),W.reshape(-1,len(BONES))).reshape(ns,M,3); FOLD.clear(); FOLD.update(p=p)
    D=D.copy(); D[q]=W; sw=np.array([BI[n.replace('left','right') if n.startswith('left') else n.replace('right','left')] for n in BONES]); D[mir[q]]=W[...,sw]; return D
def shift3(P,N,U,T,SB,VS,b,ppm,H=1024,g=9.,mx=.35,out=.004,KO=None,WA=None):
    """shade.py の shift と同じ絵に、見る向きで変わる影を足す。VS=[(所, 影になる光の向き°, 明るくなる光の向き°)]: 設定画の光(見る向きで変わる)のうち、片方の時だけ影になる"""
    from shade import dref,Ldir,SC; from paint import posmap,bleed; from PIL import Image
    H0=SB.shape[0]; k=H0//H; ppm=ppm*H0/1024; A,M=posmap(U,T,np.c_[N],H0,H0); n=bleed(A,M); n=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9); n0=dref(n)+b; w=1.3/ppm*k; na=np.stack([np.abs(n[...,0]),n[...,1],n[...,2]],-1)
    def sdist(S): S=bleed(S[...,None].astype(float),M)[...,0]; on=S>.5; q=np.where(on,nd.distance_transform_edt(on)-.5,-(nd.distance_transform_edt(~on)-.5)); return np.where(np.abs(q)<1,S-.5,q)/ppm
    q=sdist(SB); v=np.where(q>0,np.minimum(n0,-(.05*np.minimum(q/w,1)+np.minimum(q*g,mx))),np.minimum(n0,np.minimum(-q/w*.05,1)+np.maximum(-q-w,0)/out*np.maximum(n0,.02))); t=n0-v; ph=np.degrees(np.arctan2(na[...,0],n[...,2])); t=np.where((q>0)&(ph>92),np.maximum(t,na@Ldir(167)+b+.05*np.minimum(q/w,1)+np.minimum(q*g,.12)),t)      # 後ろの絵は左右とも影 (光は左へ約12度ずれる)
    zz=posmap(U,T,np.c_[P[:,2]],H0,H0)[0][...,0]
    qa=sdist(np.maximum.reduce([S for S,_,_ in VS]+[SB]))      # 隣り合う影の境目に白いすき間を出さない
    for S,ad,al in VS:
        in_=(S>.5)&M; z0,z1=np.percentile(zz[in_],[3,97]) if in_.any() else(0,1); u_=np.clip((zz-z0)/(z1-z0),0,1); u_=u_ if al>90 else 1-u_      # 向きを変えると影が一度に消えず、縁が後ろ(前)へ動いて消える
        lo_=al<90; GP=.05 if lo_ else -.2; q=sdist(S); dd,dl=na@Ldir(ad)+b,na@Ldir(al)+b; gap=dl-dd; ins=np.minimum(.05*np.minimum(q/w,1)+np.minimum(q*g,mx),np.maximum(.5*gap,.0 if lo_ else .02)); o_=np.minimum(-q/w*.05,1)+np.maximum(-q-w,0)/out*np.maximum(dd,.05); ins=np.where(gap>.08,np.maximum(np.minimum(np.maximum(q,qa)/w,1),0)*np.maximum(gap*((.48+.44*u_) if lo_ else (.35+.55*u_)),.05),ins); t=np.where((q>0)&(gap>GP),np.maximum(t,dd+ins),np.where((q<=0)&(q>-.006)&(gap>GP)&(dd>o_),np.maximum(t,np.maximum(dd-o_,0)),t))
    # 決まった向きの光で、影と明るい所の差が小さすぎる所(しま模様になる)に余裕を持たせる。どちらになるかは今のままで、境目だけをはっきりさせる
    if FLR:      # 33周目: そでの内側の影は、腕をどう動かしても影のまま(光で縁がぎざぎざに揺れないように)
        ax_=posmap(U,T,np.c_[np.abs(P[:,0]),P[:,1]],H0,H0)[0]; qs=sdist(SB); t=np.where((qs>0)&M&(ax_[...,0]>.134)&(ax_[...,1]<1.21),np.maximum(t,1.06+b),t)
    rg=nd.binary_dilation(VS[0][0]>.02,iterations=8)&M; lo,hi=np.full((H0,H0),-9.),np.full((H0,H0),9.); mm=1000/ppm
    nb=na
    if WA is not None:      # 腕を下ろした時(72度)は、腕についていく割合のぶん身ごろの面も傾く。その時も影の境目がしま模様にならないようにする
        sg=np.sign(P[:,0]); sg[sg==0]=1; x_,y_=N[:,0]*sg,N[:,1]; r_=np.radians(72); wa=WA[:,None]; Nb=np.c_[x_,y_,N[:,2]]*(1-wa)+np.c_[x_*np.cos(r_)+y_*np.sin(r_),-x_*np.sin(r_)+y_*np.cos(r_),N[:,2]]*wa; nb=bleed(posmap(U,T,Nb,H0,H0)[0],M); nb=nb/np.maximum(np.linalg.norm(nb,axis=-1,keepdims=True),1e-9); nb[...,0]=np.abs(nb[...,0]); wa=bleed(posmap(U,T,wa,H0,H0)[0],M)[...,0]; rg|=(wa>.01)&(wa<.3)&M&(posmap(U,T,np.c_[P[:,1]],H0,H0)[0][...,0]<1.10)
    for az in(-57,-22,-13,13,22,57,68,112,158,167,193,202):
        f=na@Ldir(az)+b; e=nd.gaussian_filter(np.clip((f-t)/.04,-1,1),4)/np.maximum(nd.gaussian_filter(M.astype(float),4),.2); lt=e>0; dq=np.where(lt,nd.distance_transform_edt(lt),nd.distance_transform_edt(~lt))*mm; mg=np.minimum(.09,.02*dq); fb=nb@Ldir(az)+b if WA is not None else f; lo=np.where(~lt,np.maximum(lo,np.maximum(f,np.minimum(fb,f+.12))+mg),lo); hi=np.where(lt,np.minimum(hi,np.minimum(f,np.maximum(fb,f-.12))-mg),hi)
    t2=np.where(lo>hi,(lo+hi)/2,np.clip(t,lo,hi)); w_=nd.gaussian_filter(rg.astype(float),3); t=np.where(M,t+(t2-t)*w_,t)
    # 33周目: 背中側のわきの下に残った、影の絵の小さな穴をふさぐ(前からの光の時に、影になった背中に白い点が出る)
    xy_=posmap(U,T,np.c_[np.abs(P[:,0]),P[:,1]],H0,H0)[0]; bx_=M&(zz<-.012)&(xy_[...,0]>.075)&(xy_[...,0]<.124)&(xy_[...,1]>.955)&(xy_[...,1]<1.085); q_=8; r_=int(round(.017*ppm/q_)); Y_,X_=np.ogrid[-r_:r_+1,-r_:r_+1]; D_=X_**2+Y_**2<=r_*r_
    ys_,xs_=np.nonzero(bx_); y0_,y1_,x0_,x1_=[int(v) for v in(max(ys_.min()-200,0)//q_*q_,min(ys_.max()+200,H0)//q_*q_,max(xs_.min()-200,0)//q_*q_,min(xs_.max()+200,H0)//q_*q_)]; tb_=bleed(t[...,None],M)[...,0][y0_:y1_,x0_:x1_]; cl_=nd.zoom(nd.grey_closing(tb_.reshape(tb_.shape[0]//q_,q_,-1,q_).mean((1,3)),footprint=D_),q_,order=1)
    wb_=nd.gaussian_filter(nd.binary_erosion(bx_,iterations=6).astype(float),4)[y0_:y1_,x0_:x1_]; up_=np.maximum(cl_-t[y0_:y1_,x0_:x1_],0)*wb_; print('わきの下の影の穴',(up_>.1).sum(),round(float(up_.max()),2)); t=t.copy(); t[y0_:y1_,x0_:x1_]+=up_
    if SMT>0:      # 33周目: 身ごろの脇の前側の影の縁が、とげや白い欠けのある形になっていた。影になる強さの絵をこの所だけならして、なめらかな縁にする
        q_=4; y_=bleed(xy_[...,1:2],M)[...,0]; xa=bleed(xy_[...,0:1],M)[...,0]; zb=bleed(zz[...,None],M)[...,0]; rs=lambda a:a[:H0//q_*q_,:H0//q_*q_].reshape(H0//q_,q_,-1,q_).mean((1,3)); bod=rs((M&(xa<.1262)&(y_<1.108)&(y_>.86)&(zb>-.062)).astype(float)); tt=rs(bleed(t[...,None],M)[...,0]); s_=SMT/1000*ppm/q_
        g_=nd.gaussian_filter(tt*bod,s_)/np.maximum(nd.gaussian_filter(bod,s_),1e-4); X1,Y1,Z1=rs(xa),rs(y_),rs(zb); sm_=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); k_=(bod>.5)*sm_(-.058,-.040,Z1)*sm_(.062,.076,X1)*sm_(.875,.890,Y1)*sm_(1.108,1.098,Y1); print('脇の前の影をならした所',(k_>.5).sum()); dl_=nd.zoom((g_-tt)*k_,q_,order=1); t=t+dl_*M
    ARC=float(__import__('os').environ.get('ARC','5.5'))
    if ARC>0 and FLR:      # 34周目: 前と後ろの身ごろは絵の別の場所にあるので、脇の縫い目で影の縁がぎざぎざになっていた。体を一周する角度と高さの表に写し、縫い目をまたいでならす
        xa=xy_[...,0]; y_=xy_[...,1]; bd=M&(xa<.1262)&(y_<1.092)&(y_>.89); st=.0008; R_=.10; ph=np.arctan2(zz+.012,np.maximum(xa,1e-6))*R_; i_=(y_-.89)/st; j_=(ph+.16)/st; h_,w__=int(.202/st)+2,int(.32/st)+2; I_=np.clip(i_[bd].round().astype(int),0,h_-1); J_=np.clip(j_[bd].round().astype(int),0,w__-1)
        s0=np.zeros((h_,w__)); s1=np.zeros((h_,w__)); np.add.at(s0,(I_,J_),t[bd]); np.add.at(s1,(I_,J_),1.); g0=np.where(s1>0,s0/np.maximum(s1,1),0); w1=(s1>0).astype(float); sg=ARC/1000/st; gs=nd.gaussian_filter(g0*w1,sg)/np.maximum(nd.gaussian_filter(w1,sg),1e-3); v_=nd.map_coordinates(gs,[i_[bd],j_[bd]],order=1,mode='nearest')
        sm_=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); k_=sm_(1.090,1.072,y_[bd])*sm_(.892,.905,y_[bd])*sm_(.055,.070,xa[bd]); t=t.copy(); t[bd]+=(v_-t[bd])*k_; print('脇の縫い目をならした所',int((k_>.5).sum()))
    BX,SC=.65,SC+.65; t=t+BX*(1-KO); t=np.clip(t/SC,0,1).reshape(H,k,H,k).mean((1,3)); return Image.fromarray((t*255+.5).astype(np.uint8),'L'),-SC      # えりの後ろの下のふちだけ、下向きの法線で暗くならないよう明るくする
PX=1750.; TX=1024.                      # 絵の細かさ: 1m = PX 画素
def armshadow():
    """そで口が腕に落とす影: 体には描かず、上着の部品の薄い半透明の面で持つ(上着を替えると一緒に消える)。肌の色を替えても合うよう、暗い赤みを重ねるだけにする"""
    import base; q=base.body()[0]['body_lowerArm']; q=q.clip(np.abs(q.P[:,0])-.313); q=q.clip(.176-np.abs(q.P[:,0])); P,N=q.P,unit(q.A[:,5:8]); ax=np.abs(P[:,0])
    X0,X1,Y0,Y1=.17,.32,1.12,1.23; h,w=512,512; yy=Y1-(np.arange(h)+.5)/h*(Y1-Y0); xx=X0+(np.arange(w)+.5)/w*(X1-X0)
    # 33周目: 腕の下側へ長くのびる弧をやめ、そで口に沿って腕をひと回りする帯にする(腕を下ろした時に、体の側に明るい帯がV字に残っていた)
    q_=spl(np.array([[.2650,1.205],[.2658,1.190],[.2676,1.177],[.2712,1.166],[.2760,1.157],[.2800,1.1490],[.2822,1.1410],[.2828,1.1300]]),300); bx=np.interp(yy,q_[::-1,1],q_[::-1,0])[:,None]
    a=np.clip((bx-xx[None])/.0014+.5,0,1)
    U=np.stack([(ax-X0)/(X1-X0),(Y1-P[:,1])/(Y1-Y0)],-1); bc=np.array([(i,j,1-i-j) for i in np.linspace(0,1,9) for j in np.linspace(0,1-i,9)]); uv=np.einsum('kb,tbd->tkd',bc,U[q.T]); use=a[np.clip((uv[...,1]*h).astype(int),0,h-1),np.clip((uv[...,0]*w).astype(int),0,w-1)].max(1)>.02
    ix,inv=np.unique(q.T[use].ravel(),return_inverse=True); import armw; from soup import BI as BI_; W=armw.fix(P[ix],q.A[ix,8:],BI_); print('腕の影',use.sum())
    return dict(name='top_sailor_shadow',P=P[ix]+N[ix]*.0007,N=N[ix],U=U[ix],T=inv.reshape(-1,3),W=sparse(W),tex=to(np.ones((h,w,3))*np.array([203,128,112])/255,a*.5),mask=to(np.zeros((16,16,3))),shade=(1,1,1),shift=1.,alpha='BLEND',cols=[None,None,None])
ARMY=1.1428
KY,KH=1.0986,.0112      # 結び目の中心の高さと、高さの半分
def top():
    b=blouse(); X,W,I,S_,mir,body,sk=[b[k] for k in('X','W','I','S','mir','body','sk')]; pp=Parts(); jobs=[]
    LIPD=(.985,.68); LIPS=(.985,.56); LINA,LINB,WHT=(.985,.985),(.985,.94),(.985,.90)
    # ---- 面(溶接)と法線
    def gt(ix,flip): a,b_,c,d=[q.ravel() for q in(ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1])]; T=np.r_[np.c_[a,b_,c],np.c_[a,c,d]]; return T[:,::-1] if flip else T
    full=lambda ix:np.c_[mir[ix][:,:0:-1],ix]
    F_,B_=full(I[1]),full(I[-1]); T0=np.r_[gt(F_,0),gt(B_,1),gt(S_,1),gt(mir[S_],0)]; T0=T0[(T0[:,0]!=T0[:,1])&(T0[:,1]!=T0[:,2])&(T0[:,0]!=T0[:,2])]; N=vn(X,T0,np.arange(len(X)))
    if N[I[1][3,0],2]<0: raise SystemExit('面の向き')
    # 縁: 外へ向く方向
    out=np.zeros_like(X)
    def rimdir(e,inn): out[e]=unit(X[e]-X[inn])
    rimdir(F_[0],F_[1]); rimdir(B_[0],B_[1]); rimdir(F_[-1],F_[-2]); rimdir(B_[-1],B_[-2]); rimdir(S_[-1],S_[-2]); rimdir(mir[S_[-1]],mir[S_[-2]]); shs=np.r_[I[1][-1,NNK+1:],mir[I[1][-1,NNK+1:]]]; out[shs]=0
    isr=np.linalg.norm(out,axis=1)>.5; out=unit(out-N*(out*N).sum(1,keepdims=True)); ko_=np.full(len(X),.9); ko_[np.r_[S_[-1],mir[S_[-1]]]]=.45 if FLR else .9; NO=unit(np.where(isr[:,None],N+out*ko_[:,None],N)); NI_=unit(np.where(isr[:,None],-N*.15+out*.9,-N)); TH=.0022; Xi=X-N*TH
    s_=np.linspace(0,1,NI+1); arc=.195
    lj=lambda ix:np.r_[0,np.cumsum(np.linalg.norm(np.diff(X[ix],axis=0),axis=2).mean(1))]
    def panel(ix,u,v,flip,box):
        UV=np.stack([(box[0]+u)*PX/TX,(box[1]+v)*PX/TX],-1).reshape(-1,2); T=grid_tris(*ix.shape); q=ix.ravel(); t=q[T]; T=T[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]; f=np.cross(X[q[T[:,1]]]-X[q[T[:,0]]],X[q[T[:,2]]]-X[q[T[:,0]]]); T=T[:,::-1] if (f*N[q[T[:,0]]]).sum()<0 else T; pp.add(X[q],NO[q],UV,T,W[q]); return UV,T,q
    mg=.004; hF=lj(I[1])[-1]; uF=np.r_[-s_[:0:-1],s_]*arc; vF=hF-lj(I[1]); jF=panel(F_,np.broadcast_to(uF,F_.shape),np.broadcast_to(vF[:,None],F_.shape),0,(arc+mg,mg))
    jB=[]; vB=(1-lj(I[-1])/lj(I[-1])[-1])*hF; x0=2*arc+3*mg; aB=.165
    for ix in(I[-1],mir[I[-1]]): jB.append(panel(ix,np.broadcast_to(s_*aB,ix.shape),np.broadcast_to(vB[:,None],ix.shape),1,(x0,mg)))
    ring=np.linspace(0,.355,2*NU+1); lS=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X[S_],axis=0),axis=2).mean(1))]; y1=hF+3*mg; jS=[panel(ix,np.broadcast_to(ring,ix.shape),np.broadcast_to(lS[:,None]*min(1.,.1215/lS[-1]),ix.shape),0,(mg,y1)) for ix in(S_,mir[S_])]
    # 縁の厚みと裏地
    def lip(e,cu=False):
        n=len(e); uv_=np.tile(WHT,(2*n,1)) if not cu else np.stack([WHT[0]+.011*(2*np.tile(np.linspace(0,1,n),2)-1),WHT[1]+.011*(1-2*np.repeat([0.,1.],n))],-1); P=np.r_[X[e],Xi[e]]; T=grid_tris(2,n); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); T=T[:,::-1] if (f*out[e][T[:,0]%n]).sum()<0 else T; pp.add(P,np.r_[NO[e],NI_[e]],uv_,T,W[np.r_[e,e]])
    def lining(ix):
        q=ix.ravel(); T=grid_tris(*ix.shape); f=np.cross(X[q[T[:,1]]]-X[q[T[:,0]]],X[q[T[:,2]]]-X[q[T[:,0]]]); T=T[:,::-1] if (f*N[q[T[:,0]]]).sum()>0 else T; UV=np.where(isr[q][:,None],LINA,LINB); pp.add(Xi[q],NI_[q],UV,T,W[q])
    for ix in(F_,B_): lip(ix[0]); lining(ix[:4])
    lip(F_[-1,NI-4:NI+5]); lining(F_[-4:,NI-NNK:NI+NNK+1]); lining(B_[-4:])
    for ix in(S_,mir[S_]): lip(ix[-1],True); lining(ix[3:])
    for ix,g_ in((S_,1),(mir[S_],-1)):
        r=ix[3][:-1]; q=Xi[r]*.8+Xi[r].mean(0)*.2+[-.004*g_,0,0]; c=Xi[r].mean(0)+[-.004*g_,0,0]; PP=np.r_[Xi[r],c[None]]; k=len(r); T=np.array([(a,(a+1)%k,k) for a in range(k)]); f=np.cross(PP[T[:,1]]-PP[T[:,0]],PP[T[:,2]]-PP[T[:,0]]); T=T if (f[:,0]*g_).sum()>0 else T[:,::-1]; pp.add(PP,np.tile([g_,0,.6],(k+1,1)),np.tile(LINB,(k+1,1)),T,np.r_[W[r],W[r].mean(0)[None]])
    nbl=len(pp.L); near=Near(X,W); bl=bvh(X,T0); UC=np.zeros(len(BONES)); UC[BI['upperChest']]=1
    # ---- 帯状の部品: 表の格子 P(n,m) と縁
    def shell(P,uv,edges,th,W_,dk,Nn=None,sy=False):
        """edges: 'l0','l1'(列の最初/最後の縁), 'e0','e1'(行の最初/最後)"""
        n,m=P.shape[:2]; p=P.reshape(-1,3); T=mtris(n,m) if sy else grid_tris(n,m); key=np.unique(np.round(p/1e-6).astype(np.int64),axis=0,return_inverse=True)[1].ravel(); N=vn(p,T,key); c=unit(np.array([0,0,0.])+N)
        f=np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]]); ok=np.linalg.norm(f,axis=1)>2e-9
        if (N*Nn(p)).sum()<0: T=T[:,::-1]; N=-N
        o=np.zeros_like(P); ii=np.arange(n*m).reshape(n,m); g=[]
        pr=(lambda v,L:unit(v-(t_:=unit(np.gradient(L,axis=0)))*(v*t_).sum(1,keepdims=True))) if sy else (lambda v,L:unit(v))      # えり: 縁の線の太さをそろえるため、縁に直角な向きだけ使う
        if 'l0' in edges: o[:,0]+=pr(P[:,0]-P[:,min(2,m-1)],P[:,0]); g.append(ii[:,0])
        if 'l1' in edges: o[:,-1]+=pr(P[:,-1]-P[:,-min(3,m)],P[:,-1]); g.append(ii[:,-1])
        if 'e0' in edges: o[0]+=pr(P[0]-P[1],P[0]); g.append(ii[0])
        if 'e1' in edges: o[-1]+=unit(P[-1]-P[-2]); g.append(ii[-1])
        if sy: o[0,-1]=unit(o[0,-3])+unit(o[2,-1]); o[-1,-1]=unit(o[-1,-3])+unit(o[-3,-1])
        if 'tip' in edges: o[-1]=unit((P[-1]-P[-5]).mean(0))
        o=o.reshape(-1,3); 
        for k in range(3): v=np.zeros(key.max()+1); np.add.at(v,key,o[:,k]); o[:,k]=v[key]
        e=np.linalg.norm(o,axis=1)>1e-6; o=np.where(e[:,None],unit(o-N*(o*N).sum(1,keepdims=True)),0); no,ni=unit(N*np.where(e,.38,1)[:,None]+o),unit(-N*np.where(e,.12,1)[:,None]+o); D=p-N*th
        pp.add(p,no,uv.reshape(-1,2),T[ok],W_); pp.add(D,ni,np.where(e[:,None],dk,DKI[dk]),T[ok][:,::-1],W_)
        for q in g: 
            Q=np.r_[p[q],D[q]]; t=grid_tris(2,len(q)); f=np.cross(Q[t[:,1]]-Q[t[:,0]],Q[t[:,2]]-Q[t[:,0]]); t=t[:,::-1] if (f*o[q][t[:,0]%len(q)]).sum()<0 else t; f=np.linalg.norm(f,axis=1)>1e-10; pp.add(Q,np.r_[no[q],ni[q]],np.tile(LIPS if dk==DKS else LIPD,(2*len(q),1)),t[f],W_[np.r_[q,q]])
        return uv.reshape(-1,2),T[ok],p
    fz=lambda q,o:np.c_[q,cast(bl,q[:,0],q[:,1])+o]
    DKC,DKS=(.985,.80),(.985,.76); DKI={DKC:(.985,.64),DKS:(.985,.60)}; y2=y1+.115+3*mg*0+.012
    # ---- スカーフの帯(えりの下)
    bo=C_([(10.1,118.6),(9.65,116.5),(8.75,114.6),(7.85,113.0),(6.85,111.65),(5.7,110.9),(4,110.6),(2.2,110.5),(.3,110.4)]); bi=C_([(9.9,119.4),(9.1,118.2),(8.0,116.3),(6.9,115.4),(5.6,114.6),(4.3,113.9),(3.0,113.3),(1.8,112.6),(.25,111.6)])
    nb,mb=20,6; O2,I2=spl(bo,nb),spl(bi,nb); u=np.linspace(0,1,mb); Q=O2[:,None]*(1-u[None,:,None])+I2[:,None]*u[None,:,None]; bz=fz(Q.reshape(-1,2),0).reshape(nb,mb,3); bulge=np.sin(np.pi*np.clip(u,0,1)*.62)[None]*(ss(0,.25,np.linspace(0,1,nb))*ss(1,.70,np.linspace(0,1,nb)))[:,None]; bz[...,2]+=.0024+.0030*bulge-.0010*u[None]; bandB=(.44,y1); uvb=np.stack(np.broadcast_arrays((bandB[0]+np.linspace(0,.125,nb)[:,None])*PX/TX,(bandB[1]+u[None]*.045)*PX/TX),-1); jb=[]; bvs=[]
    for g_ in(1,-1): Pb=bz*[g_,1,1]; Pb=push(Pb.reshape(-1,3),[bl],np.tile(.0036-.0020*np.clip((u-.4)/.6,0,1),nb)).reshape(Pb.shape); Pb[...,2]-=(.0028*ss(.20,.04,np.linspace(0,1,nb)))[:,None]; Wb=np.tile(UC,(nb*mb,1)); Wb=near(Pb.reshape(-1,3),14).reshape(nb,mb,-1); Wb=nd.gaussian_filter(Wb,(1.2,1.2,0),mode='nearest').reshape(nb*mb,-1); jb.append(shell(Pb,uvb,('l0',),.0012,Wb,DKS,lambda p:np.array([0,.2,1.]))); TB_=grid_tris(nb,mb); qb=Pb.reshape(-1,3); fb=np.cross(qb[TB_[:,1]]-qb[TB_[:,0]],qb[TB_[:,2]]-qb[TB_[:,0]]); bvs.append(bvh(qb,TB_ if fb[:,2].sum()>0 else TB_[:,::-1]))
    # ---- えり: 縁に沿った列 × 縁からの距離の行。前の先は内側の縁(V)が切り口になる
    OA=C_([(.12,111.18),(1.0,111.8),(2.0,112.25),(4,113.05),(6,114.2),(8,115.65),(9.9,117.55),(11.2,119.6),(12.4,122.05)]); of=fz(OA[:-1],.0038); kO=np.r_[of,[(.1247,1.2215,-.031),(.1235,1.2070,-.062),(.1225,1.180,-.0785),(.1200,1.140,-.090),(.1168,1.1035,-.0985)]]; d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(kO,axis=0),axis=1))]; fO=PI(d,kO); q=np.linspace(0,d[-1],600); v=fO(q); LF_=d[8]; w_=np.clip(np.minimum(q,d[-1]-q)/.02,0,1)[:,None]; g_s=nd.gaussian_filter1d(v,.009/(q[1]-q[0]),axis=0,mode='nearest'); v=v*(1-w_)+g_s*w_; fO=PI(q,v); q=q[q<=LF_+.03]; v=lift(fO(q),[bl],.0056)-fO(q); v=nd.maximum_filter1d(np.linalg.norm(v,axis=1),41); v=nd.gaussian_filter1d(v,14)*ss(d[7]-.012,d[7]+.008,q); sF0,fO0=q,fO; fO=lambda t:fO0(t)+np.interp(t,sF0,v,right=0)[...,None]*np.array([.0,.30,1.])
    # 内側の縁: 前の合わせ -> 折り返しの角(7) -> 首に沿って後ろへ。RK: 折り返しの山
    IK=np.array([(.0002,1.1108,.1165),(.0079,1.1255,.100),(.0158,1.1400,.088),(.0258,1.1640,.070),(.0344,1.1860,.0618),(.0396,1.2010,.0445),(.0431,1.2155,.0260),(.0441,1.2258,.0095),(.0396,1.2298,-.0050),(.0350,1.2338,-.0140),(.0322,1.2382,-.0195),(.0310,1.2413,-.0275),(.0290,1.2410,-.0400),(.0280,1.2404,-.0500)])
    RK=np.array([(.0445,1.2262,.0125),(.0444,1.2315,.0025),(.0432,1.2362,-.0085),(.0414,1.2402,-.0190),(.0406,1.2428,-.0310),(.0385,1.2430,-.0430),(.0340,1.2428,-.0535)]); zi=cast(bl,IK[:5,0],IK[:5,1]); IK[:5,2]=np.maximum(IK[:5,2],np.where(np.isfinite(zi),zi,-9)+.0070); Is=spl(IK,400); dI=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Is,axis=0),axis=1))]; aI=lambda t:np.stack([np.interp(t,dI,Is[:,k]) for k in range(3)],-1); sI=lambda i:dI[np.argmin(np.linalg.norm(Is-IK[i],axis=1))]
    nF=21; nB=12; LF=d[8]; t=np.linspace(0,1,nF); sF=LF*(t*1.25-.25*t**2.5); t=np.linspace(0,1,nB+1)[1:]; sB=LF+(d[-1]-LF)*(t*.7+.3*t**2); sa=np.r_[sF,sB]; OO=fO(sa); topI=np.r_[sI(4)+(sI(11)-sI(4))*sF/LF,sI(11)+(dI[-1]-sI(11))*(sB-LF)/(d[-1]-LF)]; II=aI(topI); tg=unit(fO(np.clip(sa+1e-4,0,d[-1]))-fO(np.clip(sa-1e-4,0,d[-1])))
    cor=kO[-1]; nc=8; tc=np.linspace(0,1,nc)[1:]; bot=lambda t:np.stack([cor[0]*(1-t),cor[1]+(1.0965-cor[1])*(1-(1-t)**2),cor[2]+(-.1175-cor[2])*(1-(1-t)**2.2)],-1); OC=bot(tc); IC=np.stack([.028*(1-tc),1.2404+(1.2400-1.2404)*tc,-.0500-(.058-.0500)*(1-(1-tc)**2)],1); dC=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[cor[None],OC],axis=0),axis=1))][1:]
    rows_=np.array([0,.0054,.0108,.0205,.0290]); fr=np.array([.2,.42,.64,.84,1.]); j0=len(rows_)-1; a_=unit(fO(d[-1]-.01)-cor); b_=unit(bot(np.array([.1]))[0]-cor); mit=(a_+b_)/np.linalg.norm(np.cross(a_,b_))
    AO=np.r_[OO,OC]; AI=np.r_[II,IC]; dv=AI-AO; n1=len(OO); n=len(AO); m=j0+1+len(fr); e_=unit(dv[:n1]-tg*(dv[:n1]*tg).sum(1,keepdims=True)); up=np.array([0,.985,.12]); sa2=np.r_[sa,d[-1]+dC]; P=np.zeros((n,m,3)); dd=np.zeros((n,m)); us=np.repeat(sa2[:,None],m,1)
    # V の縁の上で、外の縁から直角に d だけ離れた点
    so=np.linspace(0,.08,400); o2=fO(so)[:,:2]; dV,iq=cKDTree(o2).query(Is[:,:2]); iv=np.argmax(dI>=sI(4)); mo=np.maximum.accumulate(dV[:iv+1]); K2=.93; tV=np.interp(rows_*K2,mo,dI[:iv+1]); tV[0]=0; tau=np.interp(tV,dI,so[iq]); tau[0]=0; tV=np.r_[tV,tV[-1]+(topI[0]-tV[-1])*fr]
    def of2(a,r): t=fO(a+2e-4)-fO(np.maximum(a-2e-4,0)); t=unit(t[:,:2]); q=fO(a); return np.c_[q[:,:2]+np.c_[-t[:,1],t[:,0]]*r*K2,q[:,2]]
    for j,r in enumerate(rows_):
        P[:n1,j]=OO+e_*r; g=np.clip(1-sF/.085,0,1)**1.6; f2=of2(sF+tau[j]*g,r); g3=ss(LF*.98,LF*.55,sF)[:,None]; P[:nF,j]=P[:nF,j]*(1-g3)+f2*g3; P[0,j,:2]=aI(tV[j])[:2]; us[:nF,j]+=tau[j]*g
        g=ss(d[-1]-.075,d[-1],sa)[:,None]; P[:n1,j]+=(cor+mit*r-P[n1-1,j])*g; P[n1:,j]=OC+up*r+(cor+mit*r-(cor+up*r))*(1-tc)[:,None]; dd[:,j]=r
    for k,f in enumerate(fr):
        P[:,j0+1+k]=P[:,j0]*(1-f)+AI*f; P[0,j0+1+k]=aI(tV[j0+1+k]); us[:nF,j0+1+k]+=tau[j0]*np.clip(1-sF/.085,0,1)**1.6; dd[:,j0+1+k]=.029+np.maximum(np.linalg.norm(AI-P[:,j0],axis=1),.02)*f
    gy=np.clip((P[...,1]-1.0965)/(1.246-1.0965),0,1); bk=ss(-.045,-.075,P[...,2]); BL=(.010*np.sin(np.pi*gy**1.35)*bk*ss(.125,.085,np.abs(P[...,0]))); P[...,2]-=BL
    qr=spl(RK,200); kr=np.interp(np.linspace(0,1,200),np.linspace(0,1,7),[sI(i) for i in range(7,14)]); RG=np.stack([np.interp(topI,kr,qr[:,k]) for k in range(3)],1); RG=np.r_[RG,np.stack([.0340*(1-tc),1.2428+.0002*tc,-.0535-(.0660-.0535)*(1-(1-tc)**2)],1)]; wr=np.r_[ss(sI(5)-.004,sI(7)-.004,topI),np.ones(nc-1)]; g_=ss(sI(7)-.006,sI(7)+.004,topI)[:,None]; RG[:n1]=(II+unit(P[:n1,j0]-II)*.0030)*(1-g_)+RG[:n1]*g_
    wd_s=np.r_[ss(sI(7)-.002,sI(8)+.006,topI),np.ones(nc-1)]; B0=P[:,j0].copy(); NR=[B0+(RG-B0)*f-np.outer(sg,[0,1.,0]) for f,sg in((.40,.0060*wd_s),(.75,.0072*wd_s))]+[RG,(RG+AI)/2+np.outer(wd_s,[0,.0020,0]),AI]
    for k in range(5): P[:,j0+1+k]=P[:,j0+1+k]*(1-wr[:,None])+NR[k]*wr[:,None]
    sg_=np.r_[ss(LF*.62,LF*.92,sF),ss(LF+.045,LF+.012,sB),np.zeros(nc-1)]
    for j in range(1,j0+3): P[:,j,1]-=.0045*sg_*np.array([.12,.35,.8,1,.7,.3])[j-1]
    P[-1,:,0]=0; sym=lambda P:np.concatenate([P,(P[:-1]*[-1,1,1])[::-1]]); full2=sym(P); nn=len(full2)
    P[-1,:,0]=0; k=nF-2; q=P[:k].reshape(-1,3); c1=cast(bl,q[:,0],q[:,1])+.0034+.0012*ss(.052,.036,np.abs(q[:,0])); tb=bvs[0]; c2=cast(tb,q[:,0],q[:,1])+.0034; need=np.nanmax(np.stack([np.where(np.isfinite(c1),c1,-9),np.where(np.isfinite(c2),c2,-9)]),0).reshape(k,m)
    vz=np.where(need>0,need,P[:k,:,2])[:,:j0+1]; g3=ss(LF*.98,LF*.70,sF)[:k,None]; P[:k,:j0+1,2]=P[:k,:j0+1,2]*(1-g3)+vz*g3
    for it in range(30): # 前: 布とスカーフの上に、縁に沿ってなめらかに乗せる
        z=np.maximum(P[:k,:j0+1,2],need[:,:j0+1]); zz=z.copy(); zz[1:-1]=z[1:-1]*.5+(z[:-2]+z[2:])*.25; P[:k,:j0+1,2]=zz if it<29 else np.maximum(zz,need[:,:j0+1]-.0008)
    P[0,j0+1:,2]=np.maximum(P[0,j0+1:,2],need[0,j0+1:]); X0=sym(P); nn=len(X0); w=np.zeros((n,m)); w[:]=.12; w[BL>.0025]=6; w[:,1:4]=6; w[:,4]=1.2; w[:,0]=w[:,-1]=20; w[0]=20; w[wr>.02,j0+3]=20; w[wr>.9,j0+1]=w[wr>.9,j0+2]=4.5; w[wr>.02,j0+4]=6; w=np.concatenate([w,w[:-1][::-1]]).ravel()
    ii=np.arange(nn*m).reshape(nn,m); E=np.r_[np.c_[ii[:-1].ravel(),ii[1:].ravel()],np.c_[ii[:,:-1].ravel(),ii[:,1:].ravel()]]; A_=ss_.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(nn*m,nn*m)).tocsr(); dg=np.asarray(A_.sum(1)).ravel(); fre=np.zeros((nn,m)); fre[1:-1,1:-1]=1.5; Lc=ss_.diags(fre.ravel())@(ss_.diags(1/dg)@A_-ss_.eye(nn*m))
    def solveC(T,w): f=sl_.splu((Lc.T@Lc+ss_.diags(w**2)).tocsc()); return np.stack([f.solve(w**2*T[:,k]) for k in range(3)],1)
    X_=solveC(X0.reshape(-1,3),w); fx=w>5
    for it in range(8):
        Y=X_.reshape(nn,m,3)[:n].reshape(-1,3); Yb=lift(Y,[body],.0036); Y=Y+(Yb-Y)*(1-hid(Y))[:,None]; Y=sym(lift(lift(Y,[bl],.0036),bvs[:1],.0030).reshape(n,m,3)).reshape(-1,3); mv=(np.linalg.norm(Y-X_,axis=1)>1e-5)&~fx; X_=solveC(np.where(mv[:,None],Y+(Y-X_)*.3,np.where(fx[:,None],X0.reshape(-1,3),X_)),np.where(mv,.8,np.where(fx,w,.12)))
    full2=X_.reshape(nn,m,3)
    P=full2; yc=y2; vv=np.where(dd<.029,dd,.029+(dd-.029)*.45); Pq=P[:n]; tl=np.c_[np.zeros(n),np.cumsum(np.linalg.norm(np.diff(Pq,axis=1),axis=2),1)]; ve=vv[:,-1:]; Lq=tl[:,-1:]; ok=(Lq>.040)&(ve>.034); wb=np.clip((-.030-Pq[:,:1,2])/.020,0,1)*ok; vnw=np.where(tl<.031,tl,.031+(tl-.031)*(ve-.031)/np.maximum(Lq-.031,1e-6)); print('えりの後ろの絵の密度',np.round(tl[-1]*1e3,1),np.round(vv[-1]*1e3,1),np.round(vnw[-1]*1e3,1)); vv=vv*(1-wb)+vnw*wb; uvh=np.stack([(mg+us)*PX/TX,(yc+vv)*PX/TX],-1); uvc=np.concatenate([uvh,uvh[:-1][::-1]]); p=P.reshape(-1,3); aw=np.abs(p[:,0]); kk=ss(.060,.135,aw)*ss(1.09,1.19,p[:,1]); Wc=np.zeros((len(p),len(BONES))); Wc[:]=UC; wa,wsh=.06*kk,.55*kk; Wc*=(1-wa-wsh)[:,None]; lf_=ss(-.02,.02,p[:,0]); [Wc.__setitem__((slice(None),BI[b_]),Wc[:,BI[b_]]+w_) for b_,w_ in(('leftUpperArm',wa*lf_),('rightUpperArm',wa*(1-lf_)),('leftShoulder',wsh*lf_),('rightShoulder',wsh*(1-lf_)))]
    dI_=np.minimum(cKDTree(rs(np.r_[P[0],P[1:n,-1]],3000)).query(p*[1,1,1])[0],cKDTree(rs(np.r_[P[-1],P[n-1:-1,-1][::-1]],3000)).query(p)[0])
    # えりの重み: 真下の布(首のまわりは肌)から写して、えりの格子の上でなめらかにする。布どうしが同じように動くので、肩を上げても下の布や肌がえりを突き抜けない
    skP,skW=np.asarray(sk.P),dense(sk.W); i_=np.where((np.abs(skP[:,0])<.066)&(skP[:,1]>1.14)&(skP[:,1]<1.27))[0]; ov=(np.abs(X[:,0])>.050)|((X[:,2]<-.03)&(X[:,1]<1.17)); Wc=Near(np.r_[X[ov],skP[i_]],np.r_[W[ov],skW[i_]])(p,8).reshape(nn,m,-1)
    W0c=Wc.copy(); kb__=ss(-.02,-.05,P[...,2])[...,None]; hx_=np.abs(P[...,0]); Wc=Wc.copy()
    for _ in range(260): Wc=Wc+(W0c-Wc)*(.05*(1-kb__)+.004*kb__); h=np.pad(Wc,((1,1),(1,1),(0,0)),mode='edge'); Wc=.5*Wc+.125*(h[2:,1:-1]+h[:-2,1:-1]+h[1:-1,2:]+h[1:-1,:-2])
    Wc=Wc.reshape(-1,len(BONES)); UCi=BI['upperChest']; h=np.abs(p[:,0]); ka=ss(.004,.115,h)*(1-.65*ss(1.18,1.115,p[:,1])*ss(-.02,-.05,p[:,2]))      # 1点に付けられる骨は4本まで。まん中で骨の組が入れ替わって段にならないよう、胴と両肩だけにする
    for b_ in('leftUpperArm','rightUpperArm'): Wc[:,UCi]+=Wc[:,BI[b_]]*(1-ka); Wc[:,BI[b_]]*=ka
    for b_ in range(len(BONES)):
        if BONES[b_] not in('upperChest','leftShoulder','rightShoulder','leftUpperArm','rightUpperArm'): Wc[:,UCi]+=Wc[:,b_]*(1-ka*0); Wc[:,b_]=0
    a,b_=BI['leftShoulder'],BI['rightShoulder']; k_=ss(.045,.020,h); m_=(Wc[:,a]+Wc[:,b_])/2; [Wc.__setitem__((slice(None),i),Wc[:,i]*(1-k_)+m_*k_) for i in(a,b_)]
    for o_,sg_ in((a,1),(BI['leftUpperArm'],1),(b_,-1),(BI['rightUpperArm'],-1)): q_=ss(-.045,-.020,p[:,0]*sg_); Wc[:,UCi]+=Wc[:,o_]*(1-q_); Wc[:,o_]*=q_
    jc=shell(P,uvc,('l0','l1','e0','e1'),.0014,Wc,DKC,lambda p:unit(p-[0,1.05,-.02]),True); 
    # 首の内側: 縁の下から肌までをふさぐ面。前は後ろ下へ、首の横から後ろは首の中へ
    IN_=P[:,-1]; e=np.where((IN_[:,2]<.080)&(IN_[:,1]>1.186))[0]; q=IN_[e]; sg=np.sign(q[:,0]+1e-9); q0=q+unit(P[e,-2]-q)*.0032-np.array([0,.0014,.0006]); z_=q[:,2]; tb2=ss(.036,.026,z_)[:,None]; tp=ss(-.014,-.022,z_)[:,None]
    ds=unit(np.c_[sg*.42,np.full(len(q),-.27),np.full(len(q),-.90)]); hit=np.array([(lambda h:np.linalg.norm(np.array(h[0])-a) if h[0] is not None else .034)(body.ray_cast(Vector(a),Vector(r))) for a,r in zip(q0,ds)]); hit=nd.gaussian_filter1d(np.clip(hit,.002,.034),1.0)+.001; hit=.0025*(1-tb2)+hit[:,None]*tb2
    inn=unit((q-[0,0,-.018])*[1,0,1]); en=(q0+ds*hit)*(1-tp)+(q0-inn*.0090-[0,.012,0])*tp; R_=[q0+(en-q0)*f_ for f_ in(0,.34,.67,1.)]
    Q=np.concatenate(R_); T2=grid_tris(4,len(e)); f=np.cross(Q[T2[:,1]]-Q[T2[:,0]],Q[T2[:,2]]-Q[T2[:,0]]); T2=T2 if (f*-inn[T2[:,0]%len(e)]).sum()>0 else T2[:,::-1]; ne=len(e); STB=(10/1024,962/1024,420/1024,56/1024); u_=np.tile(np.linspace(0,1,ne),4); v_=np.repeat(np.linspace(0,1,4),ne); pp.add(Q,-np.tile(inn,(4,1)),np.stack([STB[0]+(u_*.98+.01)*STB[2],STB[1]+(v_*.90+.05)*STB[3]],1),T2,np.tile(UC,(len(Q),1)))
    fg=nd.map_coordinates; G4=Q.reshape(4,ne,3); yy_,xx_=np.meshgrid(np.linspace(0,3,37),np.linspace(0,ne-1,(ne-1)*6+1),indexing='ij'); G5=np.stack([fg(G4[...,k],[yy_,xx_],order=1) for k in range(3)],-1); hk=[body.find_nearest(Vector(a),.05) for a in G5.reshape(-1,3)]; STH=np.array([.03 if h[0] is None else (a-np.array(h[0]))@np.array(h[1]) for a,h in zip(G5.reshape(-1,3),hk)]).reshape(yy_.shape)      # 肌からの高さ
    # ---- スカーフのたれ
    ct=near(np.array([[0,1.10,.11]]))[0]*.5+UC*.5; to_=C_([(.95,110.35),(2.9,108.65),(4.4,107.1),(5.45,105.75),(5.88,104.4),(6.02,102.0),(5.97,99.6),(5.8,97.75)]); ti=C_([(.62,109.3),(1.05,107.0),(1.36,104.8),(2.0,102.95),(3.45,101.2),(4.8,99.55),(5.5,98.4),(5.8,97.75)])
    nt_,mt=20,7; To,Ti=[np.c_[PI(np.linspace(0,1,8),q)(np.linspace(0,1,nt_))] for q in(to_,ti)]; u=np.linspace(0,1,mt); TBX=(.44,y1+.052); jt=[]; v_=np.linspace(0,1,nt_)
    uvt=np.stack(np.broadcast_arrays((TBX[0]+v_[:,None]*.125)*PX/TX,(TBX[1]+u[None]*.058)*PX/TX),-1)
    for g_ in(1,-1):
        fwd=.0 if g_<0 else .012; zo=tab([(.978,.1385+fwd*1.45),(1.0,.1310+fwd*1.0),(1.03,.1240+fwd*.4),(1.06,.1185),(1.08,.1165),(1.09,.1140),(1.10,.1130)]); zi=tab([(.978,.1385+fwd*1.45),(1.0,.1465+fwd*1.0),(1.03,.1515+fwd*.35),(1.055,.1480+fwd*.05),(1.076,.1285),(1.086,.1165),(1.10,.1130)])
        a=np.c_[To,zo(To[:,1])[:,0]]; b2=np.c_[Ti,zi(Ti[:,1])[:,0]]; Pt=a[:,None]*(1-u[None,:,None])+b2[:,None]*u[None,:,None]; wdt=np.linalg.norm(a-b2,axis=1); Pt[...,2]+=(.0035*np.sin(np.pi*u)[None]*np.clip(wdt/.03,0,1)[:,None])*ss(1.090,1.076,Pt[...,1]); Pt=Pt*[g_,1,1]; Pt=push(Pt.reshape(-1,3),[bl],(.0020+.0022*ss(1.090,1.076,Pt[...,1])).ravel()).reshape(Pt.shape); jt.append(shell(Pt,uvt,('l0','l1','tip'),.0012,np.tile(ct,(nt_*mt,1)),DKS,lambda p:np.array([0,0,1.])))
    # 結び目
    # 上が広く下が細い、角の丸い台形。輪(中心 -> 前の面 -> ふち -> 裏へすぼむ)で作り、ふちを周りの布より前に出して輪郭線を全周に見せる
    KB=(.5125,y2+.004); hc=C_([(0,1.0),(.55,1.0),(.93,.985),(1.0,.90),(1.0,.60),(.965,.08),(.885,-.42),(.80,-.78),(.70,-.96),(.35,-1.02),(0,-1.03)]); hc=np.r_[hc,(hc[1:-1]*[-1,1])[::-1]]*100; nk_=len(hc); r_=np.arange(nk_); r2=(r_+1)%nk_
    rg=[(.42,.0040),(.80,.0036),(.94,.0024),(1.0,0),(.90,-.0022),(.78,-.0120)]; K=[[0,KY,.1198+.0040]]
    for f_,dz_ in rg: q=hc*f_; K+=np.c_[q[:,0]*.0136,KY+q[:,1]*KH,.1198-.0028*q[:,1]-.0010*np.clip(q[:,1],0,1)**4+dz_-.0012*q[:,0]**2].tolist()
    K=np.array(K); T=[(0,1+a_,1+b_) for a_,b_ in zip(r_,r2)]; [T.extend([(1+m_*nk_+a_,1+(m_+1)*nk_+a_,1+(m_+1)*nk_+b_),(1+m_*nk_+a_,1+(m_+1)*nk_+b_,1+m_*nk_+b_)]) for m_ in range(len(rg)-1) for a_,b_ in zip(r_,r2)]; T=np.array(T); fn_=np.cross(K[T[:,1]]-K[T[:,0]],K[T[:,2]]-K[T[:,0]]); T=T if fn_[:nk_,2].sum()>0 else T[:,::-1]
    eo=unit(np.roll(hc,-1,0)*[1.2,1]-np.roll(hc,1,0)*[1.2,1]); eo=np.c_[eo[:,1],-eo[:,0]]; eo*=np.sign((eo*hc).sum(1).sum()); kn=np.concatenate([[[0,0,1.]]]+[unit(np.c_[eo*a_,np.full(nk_,b_)]) for a_,b_ in((.05,1),(.2,1),(.7,.7),(1,.12),(1,-.35),(1,-.2))])
    uvk=np.stack([(KB[0]+.0265+K[:,0]*1.30)*PX/TX,(KB[1]+.019-(K[:,1]-KY)*1.10)*PX/TX],1); print('結び目',len(T)); pp.add(K,kn,uvk,T,np.tile(ct,(len(K),1)))
    # えりの下になる布は、えりの面の内側へ沈める
    TC=mtris(*P.shape[:2]); q=P.reshape(-1,3); f=np.cross(q[TC[:,1]]-q[TC[:,0]],q[TC[:,2]]-q[TC[:,0]]); TC=TC if (f*(q[TC[:,0]]-[0,1.05,-.02])).sum()>0 else TC[:,::-1]; cb=bvh(q,TC)
    for l in pp.L[:nbl]:
        for i in np.where((l[0][:,1]>1.10)&(np.abs(l[0][:,0])<.14))[0]:
            c,n_,_,d_=cb.find_nearest(Vector(l[0][i]),.03)
            if c is None: continue
            h=(l[0][i]-np.array(c))@np.array(n_)
            if h>-.0055 and abs(h)>(.93 if abs(l[0][i][0])<.108 else .72)*d_: l[0][i]-=np.array(n_)*(h+.0055)
    P_c=P; P,Nn,U,T,Wt=pp.out(); Wt=torsow(P,Wt); a=[]
    return [paint_(P,Nn,U,T,Wt,X,N,jF,jB,jS,jb,jt,jc,dict(dd=np.concatenate([dd,dd[:-1][::-1]]).ravel(),wd=dI_,lS=lS,eo=cKDTree(rs(P_c[:n,0],2500)),ei=cKDTree(rs(P_c[0],1500)),rg=cKDTree(rs(P_c[:n][wr>.02,j0+3],2000)),vi=cKDTree(rs(np.r_[P_c[0],P_c[1:n,-1]],4000))),dict(STB=STB,STH=STH,LINA=LINA,LINB=LINB,WHT=WHT,DKC=DKC,DKS=DKS,ST=(.985,.72),LIPD=LIPD,LIPS=LIPS,DKC0=(.985,.64),DKS0=(.985,.60),K=KB,mg=mg,y1=y1,yc=yc)),armshadow()]
def paint_(P,N,U,T,Wt,X,XN,jF,jB,jS,jb,jt,jc,ca,B):
    LK=1.3; H=2048; K=H/1024; WH=hx('#f3f4f6'); SH_=hx('#bdc3d1'); LN=hx('#474c64'); DK=hx('#1c2238'); BLUE=hx('#7ba9d3'); BASE=hx('#77a5cf')/BLUE; BSH=hx('#5879a2'); BDK=hx('#446488'); STR=hx('#e8f3f9'); C=np.ones((H,H,3)); M=np.zeros((H,H),bool); mk=np.zeros((H,H,3)); mk[...,0]=1; OLX=np.ones((H,H)); SB=np.zeros((H,H)); VF,VS_,VB_=[np.zeros((H,H)) for _ in range(3)]      # OLX: 腕を下ろすと谷になる、そでの付け根の輪郭線を消す
    aa=lambda D,w=.0004:np.clip(.5-D/w,0,1)      # 距離(m) -> なめらかな縁
    def sd(x,y,poly):
        """多角形(cm, 角をなめらかにした曲線)までの符号つき距離"""
        p=np.asarray(poly,float)/100; D=np.full(x.shape,9.); s=(x>p[:,0].min()-.004)&(x<p[:,0].max()+.004)&(y>p[:,1].min()-.004)&(y<p[:,1].max()+.004)
        if s.any():
            q=np.concatenate([p[i]+(p[(i+1)%len(p)]-p[i])*np.linspace(0,1,40,endpoint=False)[:,None] for i in range(len(p))]); e=cKDTree(q).query(np.c_[x[s],y[s]])[0]; D[s]=np.where(pip(x[s],y[s],p),-e,e)
        return D
    def crv(*segs): return np.concatenate([spl(np.array(s,float),24)[:-1] for s in segs])
    def line(x,y,L,wd):
        q=spl(np.array(L,float)/100,160); w=np.interp(np.linspace(0,1,160),np.linspace(0,1,len(wd)),wd)/1000*LK; D=np.full(x.shape,9.); s=(x>q[:,0].min()-.004)&(x<q[:,0].max()+.004)&(y>q[:,1].min()-.004)&(y<q[:,1].max()+.004)
        if s.any(): d,i=cKDTree(q).query(np.c_[x[s],y[s]]); D[s]=d-w[i]/2
        return D
    def pos(j,A): Q,m=posmap(j[0],j[1],A,H,H); return np.moveaxis(Q,-1,0),m
    def put(c,m,g): C[m]=c[m]; mk[m]=g; M[m]=True
    sh=SH_/WH; ln=LN/WH; dk=DK/WH; base=lambda:np.ones((H,H,3)); lay=lambda c,col,m:mix(c,np.broadcast_to(col,c.shape),m)
    soft=lambda D,w:1-sm(0,w,D)                  # 縁の外へ w だけ淡くぼける
    # 横から見た形 (z,y): わきの下から後ろ寄りに落ちる影1つと、腰から前上へのしわ
    mn_=np.r_[crv([(2.7,111.2),(2.35,109.5),(1.5,107.8),(.0,106.1),(-1.4,104.9),(-3.0,104.25),(-4.4,104.6),(-5.4,105.4)],[(-5.4,105.4),(-5.2,103.5),(-4.6,101.3),(-3.8,99.3),(-3.2,98.0)],[(-3.2,98.0),(-1.5,98.75),(.2,99.85),(2.0,101.3),(4.3,103.5)],[(4.3,103.5),(2.6,101.2),(1.0,99.35),(-.8,97.75),(-2.5,96.65),(-4.1,95.75)],[(-4.1,95.75),(-4.5,93.5),(-4.8,91.0),(-5.1,87.2)]),[(-12,87.2),(-12,114),(2.7,114)]]
    bi_=PI([.874,.90,.935,.961,.988,1.012,1.034,1.056,1.075,1.10],[.1190,.1185,.1145,.1080,.1062,.1110,.1175,.1235,.125,.125])   # 後ろの絵で影の内側の縁
    def SIDE(z,y,ax): return aa(sd(z,y,mn_)),aa(bi_(np.clip(y,.874,1.10))-ax)      # 横の絵の影, 後ろの絵で影の側
    SL=lambda z,y,ax:np.maximum.reduce([.7*aa(line(z,y,L,w))*(ax>.09) for L,w in(([(-1.6,107),(-1.0,102.5),(-.55,99.3)],[.6,.9,.9,.5]),([(-.95,97.6),(-.55,95.6),(-.65,93),(-1.15,88)],[.5,.9,.9,.9]),([(-3.6,96.0),(-1.5,97.35),(.3,98.95),(2.0,100.7),(2.8,101.6)],[.3,.9,1.1,.8,.2]))])
    eo,ei=ca['eo'],ca['ei']
    def near_c(x,y,z,m,t,wd):
        """えりの縁のすぐ外に落ちる細い影"""
        D=np.full(x.shape,9.); q=np.c_[np.abs(x[m]),y[m],z[m]]; d,i=t.query(q,k=1); v=q-t.data[i]; D[m]=np.sqrt(v[:,0]**2+v[:,1]**2+np.maximum(np.abs(v[:,2])-.008-.020*sm(.0,.03,z[m]),0)**2)/wd; return 1-sm(.93,1.08,D)
    def under(x,y,z,m):
        """肩の上で、えりの下になる所。腕を下ろすとここが少し見えて、えりの影になる"""
        D=np.zeros(x.shape); q=np.c_[np.abs(x[m]),y[m],z[m]]; d,i=eo.query(q); D[m]=sm(.0110,.0125,eo.data[i][:,0]-q[:,0])*sm(1.192,1.196,q[:,1])*(d<.03); return D
    # ---- 前身ごろ
    (x,y,z),m=pos(jF,X[jF[2]]); ax=np.abs(x); c=base(); s=np.zeros((H,H))
    vsh=np.full((H,H),9.); vsh[m]=cKDTree(ei.data[:,:2]).query(np.c_[ax[m],y[m]])[0]; vsh=aa(vsh-np.interp(y,[1.110,1.130,1.148,1.165,1.180],[.0046,.0043,.0039,.0025,.0]))
    side=np.r_[crv([(12.62,109.6),(12.2,107.9),(11.62,106.2),(10.85,104.7),(10.0,103.0)],[(10.0,103.0),(10.22,101.5),(10.28,100),(10.2,98.3),(10.05,95.7)],[(10.05,95.7),(10.6,97.4),(11.12,98.8)],[(11.12,98.8),(11.5,96.6),(11.85,93.5),(12.15,90.3)]),[(12.3,87.5),(15,87.5),(15,109.6)]]; 
    B_=SIDE(z,y,ax)[0]; VF[m]=np.maximum(aa(sd(ax-.0040*sm(1.055,1.035,y),y,side)),B_*np.maximum(aa(np.interp(y,[1.038,1.049,1.064,1.078,1.112],[.1062,.1097,.1188,.1245,.1280])-ax,.0012),sm(1.045,1.040,y)))[m]; VF[m]=np.maximum(VF,sm(-.004,-.007,z)*(y<1.112))[m]
    s=np.maximum(s,aa(sd(x,y,crv([(0,102.9),(.25,100.5),(.55,98.8),(1.05,97),(1.7,95.4),(2.4,94),(3.05,92.7)],[(3.05,92.7),(2.1,95.7),(1.5,97.8),(.85,100),(0,102.9)]))))
    s=np.maximum(s,aa(sd(ax,y,[(5.9,110.9),(4.5,110.2),(2.4,109.25),(1.5,109.7),(1.5,111.2)]))*sm(.060,.038,ax)); tl=np.r_[[(0,109.2)],crv([(0,107.35),(.3,106),(.47,105),(.72,104),(1.2,102.9),(2.3,101.3),(3.7,99.6),(4.6,98.2),(5.05,96.95)]),crv([(5.05,96.95),(5.62,98.2),(5.35,99.6),(4.5,101.2),(3.2,103.0),(2.2,104.8),(1.6,107),(1.2,109.2)])]; s=np.maximum(s,aa(sd(ax,y,tl)))
    s=np.maximum(s,aa(np.maximum(sd(ax,y,[(11.65,115.8),(12.15,114.0),(12.5,112.5),(12.9,111),(12.35,110.9),(12.1,112.7),(11.9,114.2)]),-z-.004)))
    B_=B_*np.maximum(np.maximum(aa(np.interp(y,[1.038,1.049,1.064,1.078,1.112],[.1062,.1097,.1188,.1245,.1280])-ax,.0012),sm(1.045,1.040,y)),aa(z-np.interp(y,[1.050,1.060,1.0695,1.088,1.106],[-.010,-.0005,.0084,.0130,.0190]),.0008)*sm(1.106,1.100,y)); SB[m]=np.maximum(SB,B_)[m]; s=np.maximum(s,under(x,y,z,m)); s=np.maximum(s,np.maximum(near_c(x,y,z,m,eo,.0044)*sm(1.186,1.176,y),vsh)); c=lay(base(),sh,s)
    hy=y-hemy(x); l=aa(np.abs(hy-sty(x))-.00055)*.6*(1-aa(np.abs(x-.0045)-.0085,.006)); l=np.maximum(l,SL(z,y,ax)); l=np.maximum(l,aa(line(x,y,[(.1,102.6),(.85,100),(1.5,97.8),(2.1,95.7),(2.65,94),(3.05,92.7)],[.2,.8,1.1,.9,.2]))*.7); c=lay(c,ln,l)
    l=(.9*aa(line(ax,y,[(11.65,115.8),(11.93,114),(12.13,112.6),(12.38,110.8),(12.45,109.3)],[.2,.6,.85,.8,.5]))*(z>-.004)); c=lay(c,ln,l); put(c,m,[1,0,0])
    OLX[m]=(1-sm(.106,.111,ax)*(.55*sm(1.076,1.086,y)+.45*sm(1.104,1.110,y))*sm(1.196,1.186,y))[m]
    # ---- 後ろ身ごろ(左右同じ絵)
    X_n,_=pos(jB[0],XN[jB[0][2]])
    Q=0
    (x,y,z),m=pos(jB[0],X[jB[0][2]]); ax=np.abs(x); c=base(); s=np.zeros((H,H))
    yb=1.0965+.007*(ax/.1165)**2; st_=aa(np.maximum(yb-.0095*np.clip((.1165-ax)/.035,0,1)**.6-y,np.maximum(ax-.1165,y-yb-.004))); sS,sB=SIDE(z,y,ax); pB=aa(sd(ax,y,np.r_[crv([(11.95,109.5),(11.68,107.0),(11.52,104.8),(11.2,102.6),(10.7,100.3),(9.5,95.9)],[(9.5,95.9),(10.3,97.3),(10.8,98.3)],[(10.8,98.3),(11.15,99.3),(11.6,100.2),(12.6,101.4)]),[(14.5,101.4),(14.5,109.5)]])); sB=sS*np.maximum(pB,(lambda t_:sm(t_-.03,t_+.03,X_n[2]))(np.interp(y,[1.0,1.050,1.062,1.085],[-.44,-.36,-.42,-.45]))*np.maximum(sm(1.070,1.069,y)*0+(y>1.070),np.maximum(1-aa(ax-(.1212-(y-1.050)*.24)),y<1.03))); SB[m]=np.maximum(SB,sB)[m]; sS=sS*(1-st_); VS_[m]=sS[m]; bk_=aa(sd(ax,y,np.r_[crv([(11.95,109.5),(11.68,107.0),(11.52,104.8),(11.2,102.6),(10.7,100.3),(9.5,95.9)],[(9.5,95.9),(10.3,97.3),(10.8,98.3)],[(10.8,98.3),(11.2,98.7),(11.6,98.3),(12.3,96.6)]),[(15,96.4),(15,109.5)]]))*sm(-.004,-.010,z); VB_[m]=np.maximum(VB_,bk_)[m]; SB[m]=np.maximum(SB,bk_*np.maximum(sS,aa(z+np.interp(y,[.87,.93,.98,1.03,1.075,1.09],[.0415,.0385,.0365,.0365,.041,.045]))))[m]; VS_[m]=(VS_*(1-bk_))[m]; VF[m]=np.maximum(VF,sm(-.036-.012*sm(1.0,.90,y),-.033-.012*sm(1.0,.90,y),z)*(y<1.112))[m]; XB=X[jB[0][2]]; yk=np.linspace(max(.86,XB[:,1].min()),1.12,53); mxb=PI(yk,nd.gaussian_filter1d(np.array([np.abs(XB[np.argsort(np.abs(XB[:,1]-k))[:40]][:,0]).max() for k in yk]),1.5))(np.clip(y,yk[0],1.12)); SB[m]=np.maximum(SB,st_)[m]
    kz_=np.maximum(near_c(x,y,z,m,eo,.0044)*sm(1.202,1.190,y),under(x,y,z,m))*(y>1.115)*m; l_,n_=nd.label(kz_>.02); z_=nd.sum(kz_>.02,l_,np.arange(n_+1)); print('えりの影の切れ端',[int(q) for q in z_[1:]]); l_,n_=nd.label(kz_>.3); z_=nd.sum(kz_>.3,l_,np.arange(n_+1)); print('濃い所',[int(q) for q in z_[1:]],H); big=nd.binary_dilation((l_>0)&(z_[l_]>260*(H/1024)**2),iterations=int(4*H/1024)); kz_=kz_*big; s=np.maximum(s,kz_)
    s=np.maximum(s,aa(sd(ax,y,np.r_[crv([(0,96.75),(2.4,96.95),(4.6,98.1),(7.1,100.1)],[(7.1,100.1),(5.0,98.1),(2.7,95.95),(1.2,94.85),(.0,94.35)]),[(-1,94.35),(-1,96.75)]]))); s=s*(1-sS*sm(.098,.104,ax)*(y>1.06)); c=lay(c,sh,s)
    hy=y-hemy(x); l=aa(np.abs(hy-sty(x)+.0022*sm(.126,.095,ax))-.00055)*.6*(1-aa(ax-.006,.006)); l=np.maximum(l,SL(z,y,ax)*sm(-.30,-.18,X_n[2])); l=np.maximum(l,.8*aa(line(ax,y,[(.5,94.55),(1.2,94.85),(2.7,95.95),(5.0,98.1),(6.6,99.6)],[.2,.8,.8,.6,.2]))); c=lay(c,ln,l); c=lay(c,ln,.6*aa(line(ax,y,[(11.85,103.3),(11.3,101.4),(10.75,99.2)],[.1,.9,.2]))*sm(-.034,-.046,z)); put(c,m,[1,0,0])
    # 横の縫い目としわ(前後の境目)
    # ---- そで
    (x,y,z,r,v),m=pos(jS[0],np.c_[X[jS[0][2]],np.tile(np.linspace(0,1,2*NU+1),NS),np.repeat(ca['lS'],2*NU+1)]); c=base()
    band=np.r_[[(12,111.0)],crv([(12.6,111.05),(14.6,111.35),(17.0,112.2),(19.0,113.2),(20.1,114.4),(19.9,115.3),(19.3,116.0),(18.5,116.75)],[(18.5,116.75),(20.2,116.6),(22.4,116.25),(24.4,115.75),(27.5,115.1)]),[(27.5,106),(12,106)]] if FLR else np.r_[[(12,111.0)],crv([(12.6,111.05),(14.5,111.9),(16.5,112.9),(18.3,113.75),(19.6,114.45)],[(19.6,114.45),(17.8,112.95),(16.9,111.9),(16.4,111.42)],[(16.4,111.42),(18,111.15),(20,111.05),(22.4,111.1),(24.5,111.2)]),[(24.5,106),(12,106)]]; SB[m]=np.maximum(SB,aa(sd(x,y,band)))[m]; s=np.zeros((H,H)); s=np.maximum(s,aa(sd(x,y,crv([(13.9,114.15),(15.05,115.72),(16.2,117.36),(17.2,118.72),(17.9,119.5),(18.45,119.95),(18.85,119.95)],[(18.85,119.95),(17.6,118.45),(16.2,116.85),(15,115.4),(13.9,114.15)])))); c=lay(c,sh,s)
    cl=np.interp(y,np.array([109.2,111.5,113.5,115.5,118,119.9])/100,np.array([20.35,21.1,21.72,22.2,22.35,22.22])/100); l=aa(np.abs((ca['lS'][-1]-v-.0170) if FLR else (x-cl))-.0005)*.8; l=np.maximum(l,.75*aa(line(x,y,[(18.7,119.55),(17.4,118.2),(15.9,116.5),(14.7,115.05)],[.2,.9,.9,.1]))); rr=np.minimum(r,1-r)*2; l=np.maximum(l,.88*aa(v-.0006-.0007*sm(.95,.55,rr))*sm(.94,.80,rr)); c=lay(c,ln,l); c=lay(c,ln,aa(line(x,y,[(16.5,112.15),(15.7,111.6),(14.8,110.8),(13.9,109.75),(12.45,108.6)],[.1,.6,.9,1.0,.8]))); put(c,m,[1,0,0])
    OLX[m]=((1-sm(.10,.17,rr)*sm(.86,.74,rr)*sm(.020,.012,v))*(1-.55*sm(.30,.20,rr)*sm(.050,.040,v))*(1-sm(.10,.06,rr)*sm(.016,.010,v))*(1-np.maximum.reduce([.0*sm(.10,.16,rr)*sm(.56,.46,rr),.5*sm(.022,.014,v)*sm(.80,.7,rr)*sm(.035,.05,rr),.5*sm(.014,.009,v)*sm(.80,.7,rr)])*sm(ca['lS'][-1]-.004,ca['lS'][-1]-.010,v)))[m]
    # ---- えり
    (x,y,z,d,w),m=pos(jc,np.c_[jc[2],ca['dd'],ca['wd']]); KO_=bleed((sm(1.112,1.098,y)*sm(-.040,-.055,z))[...,None],m)[...,0]*(nd.binary_dilation(m,iterations=4)&~M); bz_=sm(-.030,-.075,z); de=np.full(x.shape,9.); de[m]=eo.query(np.c_[np.abs(x[m]),y[m],z[m]])[0]; d_=d*(1-bz_)+de*bz_; wh=np.maximum(aa(np.abs(d_-.0104-.0041*bz_)-.0020+.0003*bz_),aa(np.abs(d_-.0188-.0055*bz_)-.0020+.0003*bz_)); c=base()*BASE; c=lay(c,BASE*.93,.55*sm(1.150,1.205,y)*(1-bz_));  vw=np.full(x.shape,9.); vw[m]=ca['vi'].query(np.c_[np.abs(x[m]),y[m],z[m]])[0]; ax=np.abs(x)
    # 髪とえりの折り返しの影(縁はくっきり): 前は絵の線、後ろは髪の下
    lo=PI([.030,.0405,.0475,.0555,.066,.076,.088,.0935,.1025,.130],[1.2032,1.2050,1.2108,1.2185,1.2182,1.2150,1.2140,1.2150,1.2240,1.2330])(np.clip(ax,.030,.130)); lo=PI([.030,.0405,.0475,.0555,.066,.076,.084,.091,.098,.105,.130],[1.2032,1.2050,1.2108,1.2168,1.2172,1.2160,1.2172,1.2215,1.2275,1.2340,1.2420])(np.clip(ax,.030,.130)) if face.HSH else lo;      # 26周目: 髪の影の縁を、斜め前の絵のなだらかな弧に
    b_=sm(-.030,-.050,z); lo=lo*(1-b_)+(1.2205+.5*ax**2)*b_+.03*sm(-.030,-.014,z)*0; lo=lo if face.HSH else np.maximum(lo,PI([.030,.044,.081,.095,.130],[1.1990,1.2054,1.2223,1.2300,1.2500])(np.clip(ax,.030,.130))+.045*np.clip((-.012-z)/.034,0,1)**1.6); hs=np.where(b_<.5,aa(lo-y,.0011),soft(lo-y,.007)) if face.HSH else aa(lo-y,.0011); hs=np.where((b_>0)&(b_<1),1-sm(0,.0011+.006*b_,lo-y),hs) if face.HSH else hs; hs=hs*(1-.30*sm(.0056,.0042,vw)*sm(.014,.004,z)*sm(-.040,-.030,z)); hs=hs*(1-sm(-.044,-.058,z)); c=lay(c,BSH/BLUE,.95*hs)      # 24周目: 後ろ髪の下の影は、後ろ髪の部品の半透明の面(hair_back_shadow)で持つ
    c=lay(c,DK,aa(line(ax,y,[(4.36,122.45),(4.33,123.0),(4.23,123.45),(4.02,123.8)],[1.5,1.4,1.1,.1]),.0009)*(z>-.014)*(z<.022)); c=lay(c,STR,wh); C[m]=1; g=np.stack([0*wh,1-wh,0*wh],-1); 
    el=np.maximum(np.maximum(aa(d+.0002),aa(de-.0011*sm(.017,.010,ax))*(ax<.017)*(z>0)),aa(vw-.0005*sm(1.222,1.200,y),.0008)*(z>.018)*sm(1.223,1.219,y))
    c=lay(c,DK,el); g=g*(1-el[...,None]); C[m]=c[m]; mk[m]=g[m]; M[m]=True; OLX[m]=(1-.65*sm(-.040,-.050,z)*sm(.045,.055,ax)*sm(1.237,1.230,y)*sm(.004,.008,d_))[m]
    # ---- スカーフ
    Bs=BSH/BLUE; Ld=hx('#22335a')
    def scarf(j,shd,lns,edge,fn=None):
        (x,y,z),m=pos(j,j[2]); x=np.abs(x); c=base()*BASE; c=lay(c,BASE*.955,sm(1.02,1.06,y)); q_=np.zeros((H,H)); q_[m]=1
        s=np.zeros((H,H)); l=np.zeros((H,H))
        for p in shd: s=np.maximum(s,aa(sd(x,y,p)))
        for L,wd in lns: l=np.maximum(l,aa(line(x,y,L,wd)))
        s=s if fn is None else fn(x,y,z,m,s); c=lay(c,Bs,np.clip(s,0,1)); c=lay(c,BDK/BLUE,np.clip(s-1,0,1)); g=np.zeros((H,H,3)); g[...,2]=1; q=np.asarray(edge); e=np.full(x.shape,9.); e[m]=cKDTree(rs(q,1500)).query(np.c_[x[m],y[m]])[0]; l=np.maximum(l,aa(e+.0003)); yk_=(y-KY)/KH; wk_=np.interp(yk_,[-1,-.8,-.35,.25,.8,1],[.0103,.0110,.0124,.0134,.0139,.0140]); l=np.maximum(l,aa(np.maximum(x-wk_-.0016,np.abs(y-KY)-KH-.0012),.0004)*(z>.105)*0); c=lay(c,Ld,l); g*=(1-l)[...,None]; C[m]=c[m]; mk[m]=g[m]; M[m]=True
    nb,mb=20,6; ed=jb[0][2].reshape(nb,mb,3)[:,0,:2]*1.; scarf(jb[0],[np.r_[crv([(1.75,110.95),(3.1,111.5),(4.5,112.1),(5.5,112.7),(6.3,113.5),(7.3,114.6),(8.5,116.0),(9.4,116.9)]),[(9.6,118.5),(6,115.8),(2.75,113.4),(2.75,112.4)]]],[([(1.5,110.85),(3.2,111.6),(4.6,112.15),(5.5,112.7)],[1.0,.9,.6,.1]),([(1.5,110.9),(2.1,111.45),(2.75,112.4)],[1.0,.9,.8])],ed)
    def tail(x,y,z,m,s): return s
    q=jt[0][2].reshape(20,7,3)[...,:2]; ed=np.r_[q[:,0],q[::-1,-1]]; LFa,LFb=[(1.0,109.1),(2.0,108.3),(2.85,107.2),(3.4,105.9),(3.5,104.9)],[(3.5,104.9),(2.9,105.5),(2.2,106.5),(1.55,107.7),(1.15,108.8)]; lf=crv(LFa,LFb); scarf(jt[0],[lf],[(LFa,[.5,.8,.8,.7]),(LFb,[.7,.8,.8,.5])],ed,tail)
    PXH=PX*K; yy,xx=(np.mgrid[0:H,0:H]+.5)/PXH; kb=B['K']; r=(xx>kb[0]-.002)&(xx<kb[0]+.055)&(yy>kb[1])&(yy<kb[1]+.04); c=base()*BASE*.965; v=(yy-kb[1]-.004)/.030; bv=-np.arcsin(np.clip(np.sign(2*v-1)*np.abs(2*v-1)**(1/.55),-1,1)); Yk_=1-2*v; av=(xx-kb[0]-.004)/.045*2*np.pi; ca_=np.maximum(np.cos(bv),0)**.32; X_=ca_*np.sign(np.cos(av))*np.abs(np.cos(av))**.36; Z_=ca_*np.sign(np.sin(av))*np.abs(np.sin(av))**.42; kl=0*np.maximum(aa((.862-np.abs(X_))*.013,.0004)*sm(.76,.82,Z_)*(1-aa((np.abs(X_)-.80)*.013,.0004)*0),aa((Yk_+.86)*.0118,.0004)); c=lay(c,Ld,np.clip(kl,0,1)); C[r]=c[r]; mk[r]=np.stack([0*kl,0*kl,1-np.clip(kl,0,1)],-1)[r]; M[r]=True; OLX[r]=1.
    yy,xx=(np.mgrid[0:H,0:H]+.5)/H
    for k_,col,g in(('LINA',sh*.55+.45,[1,0,0]),('LINB',sh*.55+.45,[1,0,0]),('WHT',np.ones(3),[1,0,0]),('DKC',BDK/BLUE,[0,1,0]),('DKS',BSH/BLUE,[0,0,1]),('DKC0',BDK/BLUE,[0,1,0]),('DKS0',BDK/BLUE,[0,0,1]),('ST',BSH/BLUE,[0,1,0]),('LIPD',DK,[0,0,0]),('LIPS',np.ones(3),[0,0,1])): r=(np.abs(xx-B[k_][0])<.0145)&(np.abs(yy-B[k_][1])<.018); C[r]=col; mk[r]=g; M[r]=True
    # そで口の厚みの面: 真横から見た時、輪郭線がそでの陰に隠れる前と上の側に、縁の線を描く
    r_=(xx-B['WHT'][0]+.011)/.022; w_=(B['WHT'][1]+.011-yy)/.022; r=(np.abs(xx-B['WHT'][0])<.0145)&(np.abs(yy-B['WHT'][1])<.018); e_=aa((w_-.55*sm(.02,.10,r_)*sm(.70,.55,r_))*.0022,.0003)*(r_>.02)*(r_<.70); C[r]=(C*(1-e_[...,None])+DK*e_[...,None])[r]; mk[r]*=(1-e_)[r][:,None]
    x0_,y0_,w_,h_=[int(round(a*H)) for a in B['STB']]; hh=cv2.resize(cv2.copyMakeBorder(B['STH'].astype(np.float32),2,2,3,3,cv2.BORDER_REPLICATE),(w_,h_),interpolation=cv2.INTER_LINEAR); a_=0*hh[...,None]; C[y0_:y0_+h_,x0_:x0_+w_]=hx('#f4cab7'); mk[y0_:y0_+h_,x0_:x0_+w_]=0; M[y0_:y0_+h_,x0_:x0_+w_]=True; OLX[y0_:y0_+h_,x0_:x0_+w_]=0
    C=bleed(C,M); mk=bleed(mk,M); dn=lambda a:cv2.resize(a.astype(np.float32),(1024,1024),interpolation=cv2.INTER_AREA)
    ol=np.ones((H,H,3)); ol[int(B['yc']*PX*K)-6:,:int(880*K)]=.82; ol[int(B['y1']*PX*K)-4:int(B['yc']*PX*K),int(.437*PX*K):int(1000*K)]=.82
    for k_ in('DKC','DKS','LIPD','LIPS'): ol[(np.abs(xx-B[k_][0])<.0145)&(np.abs(yy-B[k_][1])<.018)]=.82
    for k_ in('LINB','ST','DKC0','DKS0'): ol[(np.abs(xx-B[k_][0])<.0145)&(np.abs(yy-B[k_][1])<.018)]=0
    C=(np.stack([1-.6*SB,1-.6*VF,1-.6*VB_],-1) if __import__('os').environ.get('DBGS') else C); OLX=np.where(M,OLX,OLX[tuple(nd.distance_transform_edt(~M,return_distances=False,return_indices=True))]); ol=ol*OLX[...,None]; print('三角形',len(T)); return dict(name='top_sailor',P=P,N=N,U=U,T=T,W=sparse(Wt),tex=to(dn(C)),mask=to(dn(mk)),shade=(.79,.80,.86),shift=.95,toony=.99,shT=shift3(P,N,U,T,SB,[(VF,12,45),(VS_,45,192),(VB_,192,45)],.30,PX,KO=KO_),olw=to(ol[::4,::4]),ol=((.10,.12,.20),2.35),cols=['#f3f4f6','#7ba9d3','#7ba9d3'])
_top0=top
def top():
    """27周目: 輪郭が角ばらないよう、点を動かさずに面だけ細かくする"""
    import sub; r=_top0(); r[0]=sub.mesh(r[0]); m=r[0]; U,P,T=(np.asarray(m[k]) for k in('U','P','T'))
    # 34周目: 腕を後ろへ引くと脇の布が重なって裏返り、裏地の輪郭線(太さ0)が表へ透けて黒い帯になる。そでの裏地だけ輪郭線なしの部品に分ける(点、重み、絵は同じ)
    # 35周目: 脇の下の側だけ残す幅をさらに半分にする(腕を引いた時に、裏返った1面の輪郭線がそで口の外へ黒い点で出ていた)
    # 裾の縁(幅2割)だけは、裾の輪郭線を出すために本体へ残す。境目は面を切って作る(形は変わらない)
    P,N,U,W=list(P),list(np.asarray(m['N'])),list(U),list(m['W']); Lf=lambda a:.976+.005*(abs(P[a][0])>.13 and P[a][1]>1.0)*float(ss(.45,.80,(1-np.cos(np.arctan2(P[a][2]+.022,P[a][1]-1.166)))/2)); se=lambda a:abs(U[a][0]-.985)<.0025 and .9375<U[a][1]<.9875 and abs(P[a][0])>.10; cut={}; o,l=[],[]
    def mid(a,b):
        a,b=min(a,b),max(a,b)
        if (a,b) not in cut:
            t=(Lf(a)-U[a][1])/((U[b][1]-Lf(b))-(U[a][1]-Lf(a))); w={q:W[a].get(q,0)*(1-t)+W[b].get(q,0)*t for q in{**W[a],**W[b]}}; w=dict(sorted(w.items(),key=lambda e:-e[1])[:4]); z=sum(w.values()); n=N[a]*(1-t)+N[b]*t
            P.append(P[a]*(1-t)+P[b]*t); N.append(n/np.linalg.norm(n)); U.append(U[a]*(1-t)+U[b]*t); W.append({q:e/z for q,e in w.items()}); cut[a,b]=len(P)-1
        return cut[a,b]
    for t in T.tolist():
        if not all(map(se,t)): o.append(t); continue
        h=[U[a][1]>Lf(a) for a in t]; hi,lo=[],[]
        for q in range(3):
            a,b=t[q],t[(q+1)%3]; (hi if h[q] else lo).append(a)
            if h[q]!=h[(q+1)%3]: c=mid(a,b); hi.append(c); lo.append(c)
        for g,r_ in((hi,o),(lo,l)): r_+=[[g[0],g[q],g[q+1]] for q in range(1,len(g)-1)]
    m={**m,'P':np.array(P,np.asarray(m['P']).dtype),'N':np.array(N,np.asarray(m['N']).dtype),'U':np.array(U,np.asarray(m['U']).dtype),'W':W}; o,l=np.array(o),np.array(l)
    def part(t): u,i=np.unique(t.ravel(),return_inverse=True); return {**{q:(np.asarray(v)[u] if q in('P','N','U') else v) for q,v in m.items()},'T':i.reshape(-1,3).astype(np.asarray(T).dtype),'W':[m['W'][j] for j in u]}
    print('そでの裏地',len(l),'面'); r[0]=part(o); r.insert(1,{**{q:v for q,v in part(l).items() if q not in('ol','olw')},'name':'top_sailor_in'}); return r
