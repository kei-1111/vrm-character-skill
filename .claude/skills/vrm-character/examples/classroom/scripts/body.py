"""素体(CC0)を体だけの三面図の比率に合わせて変形する。座標: +Z前, +X=キャラの左, 足裏y=0"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
from parts import *
from scipy.interpolate import PchipInterpolator as PI, CubicSpline as CS_
R=np.array([-1,1,-1.]); g=G(B+'HairSample_Female.vrm')
def pc(t): t=np.array(t,float); f=PI(t[:,0],t[:,1:]); lo,hi=t[0],t[-1]; return lambda x:f(np.clip(x,lo[0],hi[0]))
S=1.52/989                                    # 2000px換算の絵 1px = S m
HK=1.04                                       # 頭の倍率
YM=[(0,0),(.05,.041),(.16,.125),(.28,.215),(.42,.315),(.54,.415),(.86,.715),(.904,.755),(.94,.79),(1.10,.935),(1.19,1.055),(1.25,1.118),(1.3074,1.18),(1.34,1.212),(1.3497,1.2205),(1.389,1.254),(1.70,1.254+.311*HK)]
ym_=PI(*np.array(YM).T); 
def ymap(y): return ym_(np.clip(y,0,1.70))
SOLE=PI([-.09,-.065,-.02,.01,.025,.04,.055,.07,.10,.14],[.062,.060,.0595,.055,.048,.042,.039,.0365,.036,.037])
# 脚: 元(y,cx,hx,zc,hz) と 目標(新y,...)
LB=pc([(0,.048,.037,.02,.092),(.07,.048,.033,.0,.075),(.11,.047,.026,-.021,.045),(.16,.048,.022,-.031,.032),(.20,.050,.023,-.033,.033),(.28,.053,.029,-.039,.038),(.36,.056,.039,-.042,.047),(.42,.0585,.0425,-.041,.052),(.48,.060,.039,-.031,.049),(.54,.058,.036,-.013,.0465),(.60,.058,.040,-.002,.050),(.68,.068,.051,.001,.061),(.76,.076,.065,.002,.072),(.84,.079,.072,.005,.076),(.95,.067,.067,.004,.089)])
LT=pc([(0,.0725,.039,.02,.092),(.03,.071,.039,.02,.092),(.05,.067,.0335,.01,.08),(.074,.065,.0285,.0,.06),(.097,.065,.0285,-.012,.036),(.12,.0655,.026,-.0205,.030),(.166,.069,.027,-.0216,.0312),(.212,.0725,.032,-.0234,.0354),(.258,.075,.0378,-.025,.0408),(.304,.0756,.0432,-.0258,.0461),(.327,.0761,.0437,-.0246,.0473),(.35,.0755,.0431,-.022,.0473),(.3735,.0737,.0414,-.018,.0467),(.3965,.070,.0414,-.012,.0468),(.42,.066,.042,-.0037,.0479),(.4426,.065,.043,.0005,.0485),(.4887,.068,.046,.0022,.0515),(.535,.0714,.0521,.004,.059),(.558,.0732,.0551,.0047,.0635),(.65,.074,.0615,.002,.073),(.72,.068,.063,-.004,.081),(.80,.063,.063,-.008,.082)])
# 胴: 新y -> 半幅, 後ろz, 前z
TT=pc([(.70,.126,-.090,.074),(.775,.1265,-.092,.076),(.85,.112,-.072,.077),(.934,.0965,-.054,.072),(1.01,.101,-.064,.077),(1.065,.106,-.074,.087),(1.12,.110,-.078,.083),(1.16,.108,-.077,.068),(1.20,.100,-.070,.050)])
TB=pc([(.86,.132,-.073,.080),(.89,.139,-.083,.080),(.92,.139,-.088,.086),(.95,.134,-.086,.093),(.98,.126,-.076,.104),(1.01,.114,-.052,.109),(1.04,.103,-.036,.109),(1.10,.089,-.020,.114),(1.16,.100,-.037,.115),(1.19,.108,-.046,.124),(1.22,.114,-.056,.122),(1.25,.120,-.062,.098),(1.28,.124,-.063,.079),(1.33,.110,-.055,.045)])
# 腕: x の対応と 中心y,半高,中心z,半奥行
AX=PI([0,.06,.1083,.3273,.5409,.692],[0,.062,.113,.294,.470,.607])
AB=pc([(.09,1.297,.044,-.001,.050),(.13,1.297,.038,-.001,.044),(.17,1.295,.035,-.002,.036),(.21,1.295,.032,-.001,.034),(.25,1.296,.029,0,.030),(.29,1.297,.024,-.001,.028),(.33,1.296,.023,-.005,.029),(.37,1.297,.029,-.004,.030),(.41,1.297,.027,.001,.029),(.45,1.297,.021,.004,.026),(.49,1.298,.017,.007,.022),(.5409,1.297,.014,.0136,.024),(.70,1.297,.014,.0136,.024)])
AT=pc([(.10,1.176,.042,-.020,.044),(.13,1.175,.039,-.021,.041),(.16,1.173,.0365,-.022,.0375),(.20,1.169,.0315,-.022,.034),(.25,1.1675,.028,-.022,.031),(.294,1.1665,.0255,-.022,.0285),(.33,1.1665,.0265,-.020,.0285),(.38,1.166,.0255,-.018,.027),(.43,1.165,.0215,-.016,.024),(.47,1.1635,.0165,-.013,.0225),(.62,1.1635,.0165,-.013,.0225)])
def narrow(P,d=.014):
    """横から見て目と耳が見えるよう、目尻より外側(髪に隠れる所)だけ頭の幅を詰める。正面の顔の輪郭は変わらない"""
    P=np.asarray(P,float).copy(); t=np.abs(P[:,0])-.063; w=np.clip(t/.028,0,1); P[:,0]-=np.sign(P[:,0])*d*w*w*(3-2*w)*ss(1.20,1.27,P[:,1]); return P
def head(P): return narrow(head0(P))
def head0(P):
    q=np.asarray(P,float).copy(); q[:,1]=1.254+(q[:,1]-1.389)*HK; q[:,0]*=HK; q[:,2]=(q[:,2]+.012)*HK-.012; return q
def body(P):
    """P: 元の座標(+Z前)"""
    P=np.asarray(P,float); x,y,z=P.T; sx=np.where(x>=0,1.,-1.); ax=np.abs(x); y0=y; y=y-np.where(y<.2,SOLE(np.clip(z,-.09,.14))*ss(.19,.085,y),0); ny=ymap(y)
    b,t=LB(y),LT(ny); leg=np.stack([sx*(t[:,0]+(ax-b[:,0])*t[:,1]/b[:,1]),ny,t[:,2]+(z-b[:,2])*t[:,3]/b[:,3]],1)
    # 胴: 高さごとに楕円へ投影
    b,t=TB(y),TT(ny); zc=(b[:,1]+b[:,2])/2; dz=z-zc; u=x/b[:,0]; v=dz/((b[:,2]-b[:,1])/2)
    th=np.arctan2(v,u); c,s_=np.cos(th),np.sin(th); n=2.35; r=(np.abs(c)**n+np.abs(s_)**n)**(-1/n); zt=(t[:,1]+t[:,2])/2; hz=(t[:,2]-t[:,1])/2
    tr=np.stack([r*c*t[:,0],ny,zt+r*s_*hz],1)
    # 胴の後ろは軽く背すじ、胸元はごく控えめ
    k=np.interp(y,[1.10,1.19,1.25,1.30,1.34,1.45],[1,1,1,1,1,1]); sh=np.stack([x*np.interp(ax,[0,.06,.12],[1.0,1.03,1.045]),ny,z*.93-.006*ss(1.28,1.33,y)*(ax>.04)],1)
    # 腕
    b,t=AB(ax),AT(AX(np.clip(ax,0,.692))); a=np.stack([sx*AX(np.clip(ax,0,.692)),t[:,0]+(y-b[:,0])*t[:,1]/b[:,1],t[:,2]+(z-b[:,2])*t[:,3]/b[:,3]],1)
    hk=.92; h=np.stack([sx*AX(np.clip(ax,0,.692)),1.1635+(y-1.297)*1.02,-.013+(z-.0136)*hk],1); wh=ss(.50,.56,ax)[:,None]; a=a*(1-wh)+h*wh
    up=(y>1.2); wa=(ss(.095,.165,ax)*up)[:,None]
    wt=(ss(.865,.93,y)*np.where(y>1.2,ss(1.315,1.265,y)*(1-ss(.105,.128,ax)),1))[:,None]
    q=np.where((y<1.0)[:,None],leg,sh); q=q*(1-wt)+tr*wt; q=q*(1-wa)+a*wa
    wn=ss(1.345,1.389,y)[:,None]*(ax<.12)[:,None]; q=q*(1-wn)+head(P)*wn
    return q
def lap(P,T,w,it):
    """継ぎ目(同位置の頂点)をまとめてから重み付きで平滑化"""
    key=np.unique(np.round(P/2e-5).astype(np.int64),axis=0,return_inverse=True)[1].ravel(); n=key.max()+1; Q=np.zeros((n,3)); c=np.bincount(key,minlength=n)
    for k in range(3): Q[:,k]=np.bincount(key,P[:,k],n)/c
    W=np.bincount(key,w,n)/c; E=np.concatenate([key[T[:,[0,1]]],key[T[:,[1,2]]],key[T[:,[2,0]]]]); E=np.unique(np.sort(E,1),axis=0); E=E[E[:,0]!=E[:,1]]; d=np.bincount(E.ravel(),minlength=n)
    for i in range(it):
        for f in(.5,-.52):
            A=np.zeros((n,3)); 
            for k in range(3): A[:,k]=np.bincount(E[:,0],Q[E[:,1],k],n)+np.bincount(E[:,1],Q[E[:,0],k],n)
            Q=Q+f*W[:,None]*(A/np.maximum(d,1)[:,None]-Q)
    return Q[key],key
def vn(P,T,key):
    n=key.max()+1; N=np.zeros((n,3)); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    for k in range(3): np.add.at(N,key[T[:,k]],f)
    N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12); return N[key]
# ---- 骨 (VRM1.0 の名前)
BN={'Hips':'hips','Spine':'spine','Chest':'chest','UpperChest':'upperChest','Neck':'neck','Head':'head'}
LM={'Shoulder':'Shoulder','UpperArm':'UpperArm','LowerArm':'LowerArm','Hand':'Hand','UpperLeg':'UpperLeg','LowerLeg':'LowerLeg','Foot':'Foot','ToeBase':'Toes'}
nm={'J_Bip_C_'+k:v for k,v in BN.items()}
for a,s_ in(('L','left'),('R','right')):
    for k,v in LM.items(): nm[f'J_Bip_{a}_{k}']=s_+v
    for f in('Index','Middle','Ring','Little'):
        for i,p in enumerate(('Proximal','Intermediate','Distal')): nm[f'J_Bip_{a}_{f}{i+1}']=s_+f+p
    for i,p in enumerate(('Metacarpal','Proximal','Distal')): nm[f'J_Bip_{a}_Thumb{i+1}']=s_+'Thumb'+p
    nm[f'J_Adj_{a}_FaceEye']=s_+'Eye'
PAR={}
def anc(n):
    n=g.name[g.par[g.idx[n]]]
    while n not in nm: n=g.name[g.par[g.idx[n]]]
    return n
for k,v in nm.items():
    if v!='hips': PAR[v]=nm[anc(k)]
J={}
for k,v in nm.items():
    p=(g.w[g.idx[k]]*R)[None]
    if v in('leftEye','rightEye'): q=head(p)[0]
    else: q=body(p)[0]
    J[v]=q
# 正中と骨の位置の整え
for v in('hips','spine','chest','upperChest','neck','head'): J[v][0]=0
J['hips'][[1,2]]=[.800,-.004]; J['spine'][[1,2]]=[.868,.004]; J['chest'][[1,2]]=[.965,.004]; J['upperChest'][[1,2]]=[1.075,-.004]; J['neck'][[1,2]]=[1.212,-.024]; J['head'][[1,2]]=[1.283,-.014]
FAN=dict(Index=-6.,Middle=-2.8,Ring=0.,Little=2.)
def fan(p,c,d): t=np.radians(d); v=p-c; return c+np.array([v[0]*np.cos(t)-v[2]*np.sin(t),v[1],v[0]*np.sin(t)+v[2]*np.cos(t)])
for s_ in('left','right'):
    k=1 if s_=='left' else -1
    J[s_+'Shoulder']=np.array([k*.024,1.192,-.020]); J[s_+'UpperArm']=np.array([k*.108,1.180,-.021]); J[s_+'LowerArm']=np.array([k*.294,1.1665,-.022]); J[s_+'Hand']=np.array([k*.470,1.1635,-.013])
    J[s_+'UpperLeg']=np.array([k*.074,.755,-.004]); J[s_+'LowerLeg']=np.array([k*.0712,.418,-.004]); J[s_+'Foot']=np.array([k*.067,.098,-.021]); J[s_+'Toes']=np.array([k*.070,.030,.075])
    J[s_+'Eye']=np.array([k*.0435,1.3545,.045])
    # 親指: 絵のとおり手のひら側へななめに下げる
    J[s_+'ThumbMetacarpal']=np.array([k*.476,1.157,.000]); J[s_+'ThumbProximal']=np.array([k*.5095,1.1474,.0210]); J[s_+'ThumbDistal']=np.array([k*.5345,1.1394,.0291])      # 26周目: 外向き 42/31度→32/18度(参考にしたモデル 26/5度)。初期の形で開きすぎていて、相対の角度で動かすとずっと開いて見えた
    for f_,ys_ in(('Index',(1.1710,1.1700,1.1690)),('Middle',(1.1730,1.1725,1.1710)),('Ring',(1.1700,1.1685,1.1670)),('Little',(1.1650,1.1620,1.1595))):
        for p_,y_ in zip(('Proximal','Intermediate','Distal'),ys_): J[s_+f_+p_][1]=y_
    for f_,dg in FAN.items():                          # 26周目: 指の扇形の広がりを狭める(付け根を中心に水平に回す)
        for p_ in('Intermediate','Distal'): J[s_+f_+p_]=fan(J[s_+f_+p_],J[s_+f_+'Proximal'],dg*k)
for v in J:                                            # 左右を完全に対称に
    if v.startswith('left'): r='right'+v[4:]; m=(J[v]+J[r]*[-1,1,1])/2; J[v]=m; J[r]=m*[-1,1,1]
def ren(W):
    out=[]
    for w in W:
        d={}
        for n,x in w.items():
            while n not in nm: n=g.name[g.par[g.idx[n]]] if g.idx[n] in g.par and g.name[g.par[g.idx[n]]]!='Root' else 'J_Bip_C_Hips'
            d[nm[n]]=d.get(nm[n],0)+x
        out.append(d)
    return out
def load():
    m=g.mesh(1); sk=sub(m,mats=[9],W=ren(wd(m))); Pb=sk.P*R; P=body(Pb); x,y,z=Pb.T
    w=np.where((y>.88)&(y<1.36)&(np.abs(x)<.19),1,0)*1.; w=np.maximum(w,.35*((y>.55)&(y<=.88)))
    P,key=lap(P,sk.T,w,14); sk.P=P; sk.N=vn(P,sk.T,key); sk.Pb=Pb; sk.key=key; return sk
# ---- 腕・手・脚: 絵の輪郭から読んだ数値で、輪をつないで作り直す(左側を作り、右は鏡写し)
# 脚 y: 正面の外側, 内側, 横から見た後ろ, 前 (mm, 線の内側のふち)
LEGT=np.array([(700,136,12,-87,77),(660,135.5,12.5,-75,76),(640,135,13.5,-70.5,74.5),(620,133.5,15.5,-66.5,72.5),(600,131.5,18,-63,70),(580,129,19.7,-59.5,67.5),(560,125.5,21.2,-56,64.7),(540,121.3,22.7,-53.3,61),(520,117,23.8,-50.8,57),(500,113,24.4,-48.2,53),(480,109,25,-46,49),(460,106,25,-44.2,46.5),(440,105,25.3,-45.7,44.7),(420,105.7,28,-49.2,40),(400,108.5,32,-55.5,32.6),(380,112,34.6,-61.2,26.3),(360,115,35.6,-66,23),(340,116.6,35.5,-69,20.6),(320,117,35.7,-70,18.2),(300,116,36.8,-69,16),(280,113.6,38.5,-66.8,14),(260,110.5,40.4,-64,12),(240,107,42.2,-61,10),(220,103.3,44,-58,8.3),(200,99.6,45.3,-55,7),(180,96.2,46,-52.2,6),(160,93,46.2,-50.2,5.3),(140,91,45.3,-49.2,5.2),(120,90.6,42.8,-49,6.6),(110,91.2,41.2,-49.2,8),(100,91.6,40.4,-49.4,10.6),(90,90,41.8,-49.8,16),(80,88.3,43.2,-50.5,23.5),(70,87.3,44,-51,32),(60,87.3,44,-51.5,42),(50,88,43.6,-51.5,52),(45,88.5,43.2,-51.5,57)],float)[::-1]/1000
# 腕 x: 下, 上 (mm) / z の中心と半分の奥行き
ARMT=np.array([(122,1124,1213),(130,1131,1214),(145,1136,1211.4),(160,1137.2,1207),(175,1136.8,1201.7),(190,1136.4,1197.5),(205,1136.3,1195.2),(220,1136.5,1193.6),(235,1137,1192.2),(250,1137.6,1190.6),(265,1138.3,1189.5),(280,1138.2,1189.2),(295,1137,1189.8),(310,1135.6,1191.3),(325,1135.3,1192.4),(340,1136.3,1192),(355,1138.1,1190.8),(370,1140.2,1189),(385,1142.3,1187.1),(400,1144.4,1185.4),(415,1146.3,1183.8),(430,1148,1182.7),(445,1149.3,1182.2),(460,1150,1181.9),(472,1149.4,1181.3)],float)/1000
ARMZ=pc([(.122,-.0215,.0405),(.13,-.0220,.0385),(.16,-.0235,.0340),(.20,-.0235,.0312),(.25,-.0225,.0295),(.294,-.022,.0287),(.33,-.020,.0288),(.38,-.018,.0268),(.43,-.0155,.0235),(.472,-.0135,.0222)])
NL,NA=24,20
def smt(T):
    from scipy.interpolate import UnivariateSpline as US
    f=[US(T[:,0],T[:,k],s=len(T)*2e-7) for k in range(1,T.shape[1])]; return lambda x:np.stack([g_(x) for g_ in f],-1)
_lg=smt(LEGT); _kn=pc([(.340,0),(.364,.0005),(.382,-.0006),(.400,-.0021),(.4134,-.0019),(.4247,-.0002),(.436,.0011),(.4495,.0004),(.463,-.0016),(.4765,-.0022),(.490,-.0009),(.505,0)])      # 横から見たひざの張り(前だけ)
def legf(y): q=np.array(_lg(y)); q[...,3]+=_kn(np.clip(y,.340,.505)).reshape(q[...,3].shape); return q
armf=smt(ARMT)
def srnd(c,p): return np.sign(c)*np.abs(c)**(2/p)
def legring(y,n=NL,off=0.):
    """脚の輪: 角0=外側, 90=前, 180=内側, 270=後ろ"""
    o,i,b,f=legf(y); a=np.arange(n)*2*np.pi/n; c,s_=np.cos(a),np.sin(a); p=2.12; return np.stack([(o+i)/2+((o-i)/2+off)*srnd(c,p),np.full(n,y),(b+f)/2+((f-b)/2+off)*srnd(s_,p)],1)
def armring(x,n=NA):
    """腕の輪: 0..8=上(後ろ→前), 9=前, 10..18=下(前→後ろ), 19=後ろ"""
    lo,hi=armf(x); zc,hz=ARMZ(np.clip(x,.122,.472)); a=np.radians(162-18*np.arange(n)); return np.stack([np.full(n,x),(lo+hi)/2+(hi-lo)/2*np.sin(a),zc+hz*np.cos(a)],1)
def loopf(P,W,ang):
    """切り口の輪を、角度で引けるようにする"""
    o=np.argsort(ang); a=np.r_[ang[o]-2*np.pi,ang[o],ang[o]+2*np.pi]; A=np.tile(np.c_[P,W][o],(3,1)); return lambda t:np.stack([np.interp(t,a,A[:,k]) for k in range(A.shape[1])],1)
def zipper(a,b,ia,ib):
    """角度の並び a,b (どちらも端から端まで) の間を三角形でうめる"""
    i=j=0; T=[]
    while i<len(a)-1 or j<len(b)-1:
        if j==len(b)-1 or (i<len(a)-1 and a[i+1]<=b[j+1]): T.append((ia+i,ib+j,ia+i+1)); i+=1
        else: T.append((ia+i,ib+j,ib+j+1)); j+=1
    return T
FG=(('Little',.0050,.0049,(.5882,1.1572,-.0424),.5385),('Ring',.0057,.0054,(.5990,1.1652,-.0246),.5385),('Middle',.0060,.0056,(.6085,1.1695,-.0060),.5385),('Index',.0060,.0055,(.5985,1.1680,.0182),.5385)); TH=(.5540,1.1333,.0340); TBZ=(.0140,.0275)
def fingers():
    """指ごとの (名前, 中心線[根元,第2,第3,先], 横幅, 厚み, 上の向き)"""
    out=[]
    for n,hw,hh,tip,_ in FG: L=[np.array(J['left'+n+k]) for k in('Proximal','Intermediate','Distal')]; out.append((n,np.array(L+[fan(np.array(tip),L[0],FAN[n])]),hw,hh,np.array([0,1.,0])))
    out.append(('Thumb',np.array([J['leftThumb'+k] for k in('Metacarpal','Proximal','Distal')]+[TH]),.0077,.0066,np.array([-.25,.80,.55]))); return out
def hand(tile):
    """左手。tile(名前)->UVの枠(x0,y0,x1,y1)。返り値 P,U,T,W(骨名の辞書), 一周20の手首の輪から始まる"""
    P=[];U=[];T=[];W=[]
    def add(p,u,w): P.append(np.asarray(p,float)); U.append(u); W.append(w); return len(P)-1
    H_='leftHand'
    xs=np.array([.472,.480,.489,.499,.509,.519,.528,.535]); cy=PI([.472,.49,.505,.52,.535],[1.1654,1.1640,1.1655,1.1668,1.1680])(xs); hy=PI([.472,.49,.505,.52,.535],[.0160,.0160,.0150,.0135,.0112])(xs); zc=np.interp(xs,[.472,.49,.505,.535],[-.0135,-.0140,-.0150,-.0160]); hz=CS_([.472,.482,.493,.505,.519,.535],[.0222,.0230,.0252,.0280,.0301,.0305],bc_type=((1,0.),(1,0.)))(xs); m=len(xs)
    zt=np.array([-.0452,-.0385,-.0307,-.0232,-.0147,-.0080,-.0008,.0062,.0135]); R=np.zeros((m,20,3))
    for r in range(m):
        a=np.radians(162-18*np.arange(20)); f=ss(.480,.530,xs[r]); p=2+1.2*f; z=zc[r]+hz[r]*srnd(np.cos(a),p); y=cy[r]+hy[r]*srnd(np.sin(a),p)
        for i in range(9): z[i]=z[i]*(1-f)+zt[i]*f; z[18-i]=z[18-i]*(1-f)+zt[i]*f
        ar=-.10*np.clip(-.012-z,0,1)*f; y=y+ar*1.4; R[r]=np.stack([np.full(20,xs[r]),y,z],1)
        if r==m-1:
            for i in range(9): e=1 if i%2 else 0; mid=(i%2==0 and 0<i<8); R[r,i,0]+=.0030 if mid else 0; R[r,i,1]-=.0020 if mid else -.0004; R[r,18-i,0]+=.0045 if mid else .002; R[r,18-i,1]+=.0014 if mid else 0
    R[0]=armring(.472)
    # 親指のつけ根のふくらみ
    R0=R.copy()
    for r in range(1,m-1):
        g_=np.exp(-((xs[r]-.496)/(.0205 if xs[r]<.496 else .018))**2); R[r,9:14]+=np.array([0,-.0108,.0])*g_*np.array([.35,.8,1,.8,.4])[:,None]; R[r,7:12]+=np.array([0,0,.0050])*g_*np.array([.2,.7,1,1,.5])[:,None]
    # 26周目: 手首から親指の第2関節の外側までを、絵のように1本の斜めの線にする(段をなくす)。z の張り出しを線までのばす
    for r in range(1,4):
        zt_=np.interp(xs[r],[.472,.482,.499],[R[0,:,2].max(),TBZ[0],TBZ[1]]); ad=max(zt_-R[r,:,2].max(),0); R[r,6:14,2]+=ad*np.array([.10,.40,.80,1,1,.85,.50,.15]); R[r,8:14,1]-=ad*np.array([0,.05,.15,.25,.2,.1])
    # 26周目: 親指の付け根の穴を指先側へ1段広げ、親指と人差し指の間のくぼみを浅くする(絵では、付け根から手首の4割の所)
    x0,y0,x1,y1=tile('Palm'); hr=(2,5); hc=(8,11); id_=np.zeros((m,21),int)
    for r in range(m):
        for i in range(21):
            w=ss(.452,.490,xs[r]); d={H_:w,'leftLowerArm':1-w}
            if r==m-1: q=i%20; f_=min((q if q<9 else (8 if q==9 else (18-q if q<19 else 0)))//2,3); d={H_:.55,'left'+FG[f_][0]+'Proximal':.45}
            id_[r,i]=add(R[r,i%20],(x0+(x1-x0)*i/20,y0+(y1-y0)*r/(m-1)),d)
    for r in range(m-1):
        for i in range(20):
            if hr[0]<=r<hr[1] and hc[0]<=i<hc[1]: continue
            a,b,c,d=id_[r,i],id_[r,i+1],id_[r+1,i],id_[r+1,i+1]; T+=[(a,b,c),(b,d,c)]
    fs=fingers(); K=R[-1]; web=[]
    for f in range(3): t=2*f+2; web.append(np.array([.5405 if f else .5385,(K[t,1]+K[18-t,1])/2+.0005,K[t,2]]))
    def tube(name,loop,C,hw,hh,up,n,ks,st,bn,lw,b0,flip=False):
        """loop: 根元の輪(n点)。中心線 C に沿って輪を足し、先を丸く閉じる"""
        x0,y0,x1,y1=tile(name); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; tot=L[-1]; cv=PI(L,C) ; res=[]
        def fr(s_): t=cv(min(s_+.001,tot))-cv(max(s_-.001,0)); t/=np.linalg.norm(t); u=up-t*(up@t); u/=np.linalg.norm(u); e=np.cross(t,u); return cv(s_),t,u,e*(1 if e[2]>0 or name=='Thumb' else -1)
        nT=len(T); i0=[add(loop[i%n],(x0+(x1-x0)*i/n,y0),lw[i%n]) for i in range(n+1)]; prev=i0; ph=ks
        for q,(sf,kw,bl) in enumerate(st):
            c,t,u,e=fr(sf*tot); a=ph+np.arange(n)*2*np.pi/n*(-1 if flip else 1); ring=c+np.outer(np.cos(a),e)*hw*kw+np.outer(np.sin(a),u)*hh*kw
            if bl>0: ring=ring*(1-bl)+(loop+ (c-loop.mean(0)))*bl
            s_=sf*tot; j1,j2=L[1],L[2]; r1,r2=.0045,.0035; w2=ss(j2-r2,j2+r2,s_); w1=ss(j1-r1,j1+r1,s_); w={bn[0]:1-w1,bn[1]:w1*(1-w2),bn[2]:w1*w2}
            if b0: k=np.clip(q/2,0,1)*.5+.5; w={**{z_:v_*k for z_,v_ in w.items()},H_:1-k}
            cur=[add(ring[i%n],(x0+(x1-x0)*i/n,y0+(y1-y0)*(.04+.96*sf)),w) for i in range(n+1)]
            for i in range(n): T.extend([(prev[i],prev[i+1],cur[i]),(prev[i+1],cur[i+1],cur[i])] if not flip else [(prev[i],cur[i],prev[i+1]),(prev[i+1],cur[i],cur[i+1])])
            prev=cur
        for i in range(n): tp=add(C[-1],(x0+(x1-x0)*(i+.5)/n,y1),{bn[2]:1}); T.append((prev[i],prev[i+1],tp) if not flip else (prev[i],tp,prev[i+1]))
        t_=np.array(T[nT:]); p_=np.array(P); a_,b_,c_=p_[t_[:,0]],p_[t_[:,1]],p_[t_[:,2]]; m_=(a_+b_+c_)/3; ax_=C[0]+np.outer((m_-C[0])@(C[-1]-C[0]),C[-1]-C[0])/((C[-1]-C[0])@(C[-1]-C[0]))
        if (np.cross(b_-a_,c_-a_)*(m_-ax_)).sum()<0: T[nT:]=[(a,c,b) for a,b,c in T[nT:]]
    for f,(name,C,hw,hh,up) in enumerate(fs[:4]):
        side=lambda k:K[9] if k==3 else (K[19] if k==-1 else web[k]); lp=np.array([K[18-(2*f+1)],K[18-(2*f+2)],side(f),K[2*f+2],K[2*f+1],K[2*f],side(f-1),K[18-2*f]]); L=np.linalg.norm(np.diff(C,axis=0),axis=1); t0=L.sum(); s1=.0135/t0; j1=L[0]/t0; j2=(L[0]+L[1])/t0; r_=.0036/t0
        st=[(s1,1.0,.25),((s1+j1)/2,.985,0),(j1-r_,1.0,0),(j1+r_,.985,0),((j1+j2)/2,.92,0),(j2-r_*.7,.92,0),(j2+r_*.8,.88,0),(1-.0080/t0,.82,0),(1-.0036/t0,.66,0),(1-.0010/t0,.38,0)]; bn=['left'+name+k for k in('Proximal','Intermediate','Distal')]; tube(name,lp,C,hw,hh,up,8,-np.pi/2,st,bn,[{H_:.55,bn[0]:.45}]*8,False)
    a,b=hr; c,d=hc; ix=[(a,k) for k in range(c,d)]+[(k,d) for k in range(a,b)]+[(b,k) for k in range(d,c,-1)]+[(k,c) for k in range(b,a,-1)]; nt=len(ix); lp=np.array([R[r,i] for r,i in ix]); name,C,hw,hh,up=fs[4]; t=C[1]-C[0]; t/=np.linalg.norm(t); u=up-t*(up@t); u/=np.linalg.norm(u); e=np.cross(t,u); best=None
    for fl in(False,True):
        for ph in np.radians(np.arange(0,360,6)):
            aa=ph+np.arange(nt)*2*np.pi/nt*(-1 if fl else 1); q=np.outer(np.cos(aa),e)*.012+np.outer(np.sin(aa),u)*.012; g_=lp-lp.mean(0); g_=g_-np.outer(g_@t,t); v=((q-g_)**2).sum()
            if best is None or v<best[0]: best=(v,ph,fl)
    L=np.linalg.norm(np.diff(C,axis=0),axis=1); t0=L.sum(); j1=L[0]/t0; j2=(L[0]+L[1])/t0; r_=.004/t0
    st=[(j1-r_*1.3,1.22,.30),(j1+r_*.7,1.10,0),((j1+j2)/2,.98,0),(j2-r_*.7,.99,0),(j2+r_*.8,.98,0),(1-.0115/t0,.90,0),(1-.0050/t0,.70,0),(1-.0014/t0,.40,0)]; bn=['leftThumb'+k for k in('Metacarpal','Proximal','Distal')]; tube('Thumb',lp,C,hw,hh,up,nt,best[1],st,bn,[{H_:1.}]*nt,True,best[2])
    # 26周目: 同じ位置に重なる点は、重みを平均してそろえる(指ごとに違う重みだと、指を別々に曲げた時に付け根が裂けて向こうが見える)
    G={}
    for i,q in enumerate(P): G.setdefault(tuple(np.round(q*1e6).astype(int)),[]).append(i)
    for v in G.values():
        if len(v)>1:
            m_={}
            for d_ in {tuple(sorted(W[i].items())) for i in v}:
                for k_,x_ in d_: m_[k_]=m_.get(k_,0)+x_
            t_=sum(m_.values()); m_={k_:x_/t_ for k_,x_ in m_.items()}
            for i in v: W[i]=dict(m_)
    P=np.array(P); T=np.array(T); vi,T=np.unique(T,return_inverse=True); T=T.reshape(-1,3); P=P[vi]; U=[U[i] for i in vi]; W=[W[i] for i in vi]; wt=ss(.480,.490,P[:,0])*ss(.556,.546,P[:,0]); wt=wt*np.where(P[:,2]>.0165,ss(.0400,.0300,P[:,2]),1); P,_=lap(P,T,np.clip(wt,0,1)*.8,10); return P,np.array(U),T,W
if __name__=='__main__':
    sk=load(); print(len(sk.T)); 
    for k,v in J.items(): 
        if 'right' not in k: print(k,v.round(3),PAR.get(k))
