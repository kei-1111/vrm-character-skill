"""目・まつ毛・眉・口・頬: 目と口のアップの絵と表情の絵に合わせて描く。まつ毛と眉と口は、表情ごとの曲線へ動かす"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
from face import *; import face as F_
from scipy.interpolate import LinearNDInterpolator as LI,NearestNDInterpolator as NI
KP=.000524                                      # 表情の絵(拡大) 1px = m
def ey(y): return 1.3536-(y-140)*KP
def zf(Q,lo=1.24,hi=1.45):
    """正面から見た肌の面の奥行き"""
    s=(Q[:,2]>.03)&(np.abs(Q[:,0])<.095)&(Q[:,1]>lo)&(Q[:,1]<hi); a=LI(Q[s][:,:2],Q[s][:,2]); b=NI(Q[s][:,:2],Q[s][:,2])
    def f(q): z=a(q); return np.where(np.isnan(z),b(q),z)
    return f
def quad(x,y,z): 
    A=lambda x,y:np.stack([x*0+1,x,y,x*x,y*y,x*y,x**2*y,x**4],1); c=np.linalg.lstsq(A(x,y),z,rcond=None)[0]; return lambda q:A(q[:,0],q[:,1])@c
cv=lambda L:(lambda a:(lambda t:PI(a[:,0],a[:,1])(np.clip(t,a[0,0],a[-1,0]))))(np.array(sorted(L),float))
FL=np.tile([0,0,1.],(1,1))
# ---------------- 瞳
IH,IV=.0128,.0166                               # 瞳の半分の幅と高さ
# 瞳の絵は片目ずつ。座標は 33px/mm, 中心(±42.8mm, y1.3525) の切り出し 990x1188 の画素。OUTL=縁の線の外側(角度 -> 中心からの mm, 0=画面の右, 90=下), RIMW=線の太さ(上は太く、下へ細く)
from PIL import Image,ImageDraw
ICX,ICY=.0428,1.3525
IW,IH2=990,1188
OUTL={-1:{-90:17.1,-75:17.2,-62:16.9,-50:15.75,-40:14.7,-30:13.6,-20:12.85,-10:12.35,0:12.15,10:12.15,20:12.35,30:12.65,40:13.0,50:13.4,60:13.8,75:14.3,90:14.45,105:14.4,120:13.95,130:13.75,140:13.4,150:13.2,160:13.1,170:13.15,180:13.3,190:13.7,200:14.3,210:15.1,220:16.1,235:17.0,250:17.4,270:17.1},
 1:{-90:17.2,-75:17.4,-60:17.2,-50:16.5,-40:15.6,-30:14.55,-20:13.75,-10:13.15,0:12.75,10:12.6,20:12.65,30:12.9,40:13.25,50:13.5,60:13.85,75:14.4,90:14.6,105:14.5,120:13.95,130:13.65,140:13.25,150:12.8,160:12.5,170:12.4,180:12.6,190:12.9,200:13.45,210:14.2,220:15.2,235:16.6,250:16.9,270:17.2}}
RIMW=PI([-90,-60,-30,0,30,55,90,125,150,180,210,240,270],[1.2,1.48,1.46,1.36,1.14,.96,1.0,.96,1.14,1.36,1.46,1.48,1.2])
HLC={-1:(213,362,103),1:(238,345,98)}      # 白い光の点(中心, 半径)
def irisart(s):
    """s=-1 向かって左の目, 1 右の目。戻り: 色(0..1), 覆い"""
    H,W=IH2,IW; Y,X=np.mgrid[0:H,0:W]+.5; G_=nd.gaussian_filter; c=lambda *a:np.array(a)/255.
    dx,dy=(X/33-15),(Y/33-18); r=np.hypot(dx,dy); a=(np.degrees(np.arctan2(dy,dx))+90)%360-90; t=OUTL[s]; k=np.array(sorted(t)); o=np.array([t[i] for i in k]); q=np.linspace(-90,270,721); oo=nd.gaussian_filter1d(np.interp(q,k,o)[:-1],9,mode='wrap'); ro=np.interp(a,q,np.r_[oo,oo[:1]]); d=ro-r      # 縁からの深さ mm
    def poly(L,b=6,smooth=1):
        L=np.array(L,float); L=spl(np.r_[L,L[:1]],240) if smooth else L; im=Image.new('L',(W,H)); ImageDraw.Draw(im).polygon([tuple(p) for p in L],fill=255); return G_(np.asarray(im)/255.,b)
    lin=lambda v,K:np.stack([np.interp(v,[i for i,_ in K],[j[n]/255 for _,j in K]) for n in range(3)],-1)
    def P(C,col,m): return mix(C,np.broadcast_to(col,C.shape),np.clip(m,0,1))
    if s<0:
        C=lin(Y,[(60,(74,86,116)),(105,(70,82,116)),(135,(61,76,118)),(260,(59,76,119)),(400,(70,88,132)),(560,(64,92,146)),(800,(66,102,154)),(950,(80,115,160))])
        C=P(C,c(70,98,158),poly([(690,330),(850,300),(880,520),(800,700),(700,560),(660,440)],26)*.75); C=P(C,c(62,103,158),poly([(120,520),(290,520),(250,640),(215,860),(120,760)],22)*.8)
        fan=np.maximum(poly([(335,525),(285,590),(262,690),(214,870),(300,1040),(520,1080),(520,600)],7,0),poly([(668,525),(735,625),(806,738),(775,800),(790,860),(690,1040),(480,1080),(480,600)],6,0)); C=P(C,lin(Y,[(520,(150,182,208)),(700,(166,194,217)),(900,(173,202,223)),(1040,(187,207,221))]),fan)
        C=P(C,c(184,212,242),poly([(690,600),(745,650),(808,742),(770,745),(715,690)],8,0)*.9); C=P(C,c(120,150,184),poly([(655,670),(715,705),(790,768),(772,790),(700,765),(650,735)],10,0)*.7); C=P(C,c(182,210,240),poly([(700,775),(775,800),(790,850),(740,850)],10,0)*.55); C=P(C,c(120,155,190),poly([(735,860),(790,850),(740,940),(705,925)],9,0)*.75)
        C=P(C,c(140,170,192),(1-sm(1.,1.22,np.hypot((X-505)/150,(Y-585)/178)))*sm(560,640,Y)*.45)
        pc,px_,py0,py1,hw=c(37,49,75),505,398,742,140
    else:
        C=lin(Y,[(60,(70,82,116)),(105,(66,80,117)),(140,(58,77,121)),(280,(54,80,126)),(400,(62,84,128)),(560,(72,108,150)),(800,(78,116,158)),(950,(90,122,155))])
        C=P(C,c(64,104,160),poly([(600,270),(800,250),(890,480),(860,640),(740,560),(650,420)],30)*.8); C=P(C,c(112,146,200),poly([(745,540),(850,560),(858,625),(800,640)],14)*.65); C=P(C,c(76,114,158),poly([(120,470),(320,480),(280,560),(190,730),(130,700)],18)*.7)
        L1=poly([(340,500),(290,570),(240,660),(190,745),(180,800),(225,840),(300,1040),(520,1080),(520,600)],7,0); R1=poly([(676,515),(735,610),(795,730),(842,835),(780,858),(700,1000),(480,1080),(480,600)],6,0); C=P(C,lin(Y,[(520,(168,190,216)),(700,(172,196,221)),(900,(182,204,226)),(1040,(196,210,228))]),np.maximum(L1,R1))
        C=P(C,c(184,212,238),poly([(690,610),(745,650),(842,832),(782,850),(730,740)],10,0)*.8); C=P(C,c(118,152,190),poly([(262,600),(285,650),(235,760),(205,745)],14,0)*.45)
        W1=poly([(205,775),(262,790),(248,850),(270,930),(300,975),(250,930),(200,840)],14); C=P(C,c(104,140,178),W1*.85); C=P(C,c(98,128,162),poly([(690,772),(745,790),(785,865),(735,950),(680,990),(716,890),(722,830)],12)*.85)
        C=P(C,c(150,176,206),poly([(270,790),(330,755),(480,768),(640,755),(700,785),(640,778),(480,790),(330,780)],10)*.5); C=P(C,c(180,206,232),poly([(275,800),(320,782),(480,790),(640,782),(698,800),(712,860),(690,950),(600,1035),(400,1035),(290,950),(262,860)],6)*.75)
        C=P(C,c(140,164,196),(1-sm(1.,1.20,np.hypot((X-507)/155,(Y-585)/178)))*sm(560,640,Y)*.35)
        pc,px_,py0,py1,hw=c(42,48,82),502,390,744,146
    # 瞳孔: 上は丸く広い, 下は細い卵形。上の縁はやわらかい
    ym=py0+.42*(py1-py0); up=(Y<ym); e=np.where(up,(np.abs((X-px_)/hw)**2.2+np.abs((ym-Y)/(ym-py0))**2.2)**(1/2.2),(np.abs((X-px_)/hw)**1.95+np.abs((Y-ym)/(py1-ym))**1.95)**(1/1.95)); b=.05+.10*(up*np.clip((ym-Y)/(ym-py0),0,1)); C=mix(C,np.broadcast_to(pc,C.shape),1-sm(1-b,1+b,e))
    w=RIMW(a); rim=1-sm(w-.22,w+.22,d); C=mix(C,np.broadcast_to(c(15,26,46),C.shape),rim); return C,sm(-.04,.04,d)
def iris():
    """左右の目を横に並べた絵 (1024x512)"""
    o=[]
    for s in(-1,1): C,A=irisart(s); o.append(to(C,(A>.5)*1.).resize((512,512),Image.LANCZOS))
    r=Image.new('RGBA',(1024,512)); [r.paste(i,(k*512,0)) for k,i in enumerate(o)]; return r
def lerp_(a,b,m): return a*(1-m[...,None])+b*m[...,None]
def _pg(n,L):
    from PIL import ImageDraw; im=Image.new('L',(n*2,n*2)); ImageDraw.Draw(im).polygon([(a*2,b*2) for a,b in L],fill=255); return np.asarray(im.resize((n,n),Image.BOX))/255.
from PIL import Image
# ---------------- まつ毛 (拡大図の座標, 向かって左の目)
X0,X1,Y0,Y1=1085,1845,70,515                    # 頭の絵(正面)を 14000px/m に拡大した時の画素
# 線の座標は 20px/mm の枠: x=.0805m-X/20000 (中心からの距離), y=1.378-Y/20000。両目の絵の平均。fr() で上の拡大図の座標へ
fr=lambda L:[(1020+.7*a,42+.7*b) for a,b in L]; fm=lambda L:[(.0805-a/20000,1.378-b/20000) for a,b in L]
UPE=[(108,413),(133,407),(166,389),(203,354),(251,302),(290,258),(296,247),(287,239),(262,230),(228,220),(196,209),(232,208),(290,204),(330,190),(372,170),(430,144),(490,121),(560,100),(630,90),(700,86),(780,89),(850,103),(920,127),(970,148),(1010,167),(1050,190),(1094,217),(1138,249)]
CR=[(1138,249),(1095,234),(1060,218),(1030,205),(1002,190)]
LHU=[(1002,190),(1026,223),(1050,257),(1080,292),(1110,329),(1148,374)]
LOE=[(1148,374),(1100,343),(1055,310),(1010,284),(965,259),(925,236),(880,210),(830,190),(780,179),(720,175),(660,180),(600,195),(545,215),(500,238),(440,275),(382,324),(335,372),(302,412),(287,448),(290,490),(306,530),(334,584),(366,658)]
OUTB=[(366,658),(318,602),(286,552),(258,509),(232,472),(207,443),(170,428),(135,420),(108,413)]
def lashpoly():
    f=lambda L,n:spl(np.array(L,float),n); u1=f(UPE[:6],60); u2=np.array(UPE[6:9]); u3=f(UPE[8:11],20); u4=f(UPE[10:],240)
    return np.concatenate([u1,u2,u3,u4,f(CR,30),f(LHU,40),f(LOE,300),f(OUTB,80)])
UPM=fr([(93,404),(108,404),(133,398),(166,372),(196,205),(232,202),(290,198),(330,188),(372,168),(430,142),(490,119),(560,98),(630,88),(700,84),(780,87),(850,101),(920,125),(970,146),(1010,165),(1050,188),(1092,216),(1130,244),(1179,300)])      # まつ毛の面の上の縁
LOM=fr([(93,424),(108,424),(170,440),(207,452),(250,520),(290,490),(302,412),(335,372),(382,324),(440,275),(500,238),(545,215),(600,195),(660,180),(720,175),(780,179),(830,190),(880,210),(925,236),(965,259),(1010,284),(1055,310),(1100,340),(1140,370),(1179,400)])
c0=cv(fr([(93,414),(133,400),(180,366),(240,325),(290,290),(350,235),(430,190),(500,163),(600,136),(700,129),(780,133),(850,145),(920,176),(1000,215),(1060,255),(1100,284),(1140,312),(1179,345)]))      # 太さの真ん中
_ql=lambda L,y0,dy:[(-.074+X/15769,1.366-(Y-y0)/15769+dy) for X,Y in L]      # 表情の絵を15769px/mに拡大した座標 -> (x,y)
HPO=_ql([(72,356),(112,318),(152,284),(196,253),(244,226),(292,204),(336,188),(384,177),(440,171),(500,170),(570,172),(630,182),(690,204),(740,232),(800,272),(764,264),(742,268),(772,294),(812,330),(755,301),(700,281),(630,266),(560,260),(490,258),(420,266),(360,284),(300,310),(252,336),(206,364),(160,392),(106,424),(132,394),(158,362),(168,338),(146,336),(112,344)],0,.0013)
BLO=_ql([(128,1312),(172,1329),(225,1347),(300,1365),(400,1378),(500,1378),(600,1368),(690,1352),(782,1337),(762,1358),(744,1375),(772,1380),(816,1383),(770,1396),(735,1407),(690,1425),(620,1447),(540,1463),(450,1472),(370,1473),(310,1467),(262,1453),(215,1434),(160,1412),(82,1392),(136,1384),(182,1380),(196,1370),(164,1342)],1000,.0056)
CLX=(-.0725,-.0185); CLY={'happy':(1.3615,1.3405),'blink':(1.3560,1.3350)}      # 絵の割り付け(左右, 上下)
def closedtex(k,w_=2048,h_=1024):
    ya,yb=CLY[k]; f=lambda L:[((a-CLX[0])/(CLX[1]-CLX[0])*w_,(ya-b)/(ya-yb)*h_) for a,b in L]; L=np.array(f(HPO if k=='happy' else BLO)); n=len(L); c=[]      # 角は残し、間だけなめらかに
    d=np.roll(L,-1,0)-L; e=d/np.linalg.norm(d,axis=1,keepdims=True); co=(np.roll(e,1,0)*e).sum(1); q=[i for i in range(n) if co[i]<.80]
    for a,b in zip(q,q[1:]+[q[0]+n]):
        g=np.array([L[i%n] for i in range(a,b+1)]); c.append(spl(g,40)[:-1] if len(g)>2 else g[:-1])
    v=Vec(w_,h_,3); K=hx('#211e24'); v.poly([tuple(p) for p in np.concatenate(c)],K); a=v.done(); dd=nd.distance_transform_edt(a[...,3]>.5,sampling=((ya-yb)/h_*1000,(CLX[1]-CLX[0])/w_*1000)); xx=np.mgrid[0:h_,0:w_][1]/w_*(CLX[1]-CLX[0])+CLX[0]; m=sm(.3,1.3,nd.gaussian_filter(dd,8))*sm(-.0640,-.0560,xx)*sm(-.0250,-.0300,xx) if 0 else sm(.3,1.3,nd.gaussian_filter(dd,8)); a[...,:3]=mix(np.broadcast_to(K,a.shape[:2]+(3,)),np.broadcast_to(hx('#2c2d38'),a.shape[:2]+(3,)),m); return a
def lashtex():
    w_,h_=2048,1024; k=3; sx,sy=w_/(X1-X0),h_/(Y1-Y0); K=hx('#24222d'); f=lambda L:[((a-X0)*sx,(b-Y0)*sy) for a,b in L]; v=Vec(w_,h_,k)
    K=hx('#211e24'); v.poly(f(fr(lashpoly())),K); a=v.done(); yy=np.mgrid[0:h_,0:w_][0]/sy+Y0; xx=np.mgrid[0:h_,0:w_][1]/sx+X0; dd=nd.distance_transform_edt(a[...,3]>.5,sampling=(1/sy,1/sx)); m=sm(4,17,nd.gaussian_filter(dd,(3*sy,3*sx)))*sm(1190,1290,xx); a[...,:3]=mix(np.broadcast_to(K,a.shape[:2]+(3,)),np.broadcast_to(hx('#30333d'),a.shape[:2]+(3,)),m)
    # 下の段: 線の色。左右の端が消える二重の線(1段目), 下まつげの点と線(2段目), 鼻(3段目), 鼻の影(4段目)
    o=np.zeros((h_*2,w_,4)); o[:h_]=a; o[:h_,:,:3]=np.where(o[:h_,:,3:]>0,o[:h_,:,:3],K); u_=(np.arange(w_)+.5)/w_; o[h_+40:h_+320]=[*hx('#5d483f'),1]; o[h_+40:h_+320,:,3]=sm(.0,.10,u_)*(1-sm(.60,1.,u_)); o[h_+360:h_+640]=[*hx('#2a2a38'),1]; o[h_+360:h_+640,w_//2:]=[*hx('#7f6e65'),1]; o[h_+700:h_+900]=[*hx('#54433f'),1]; o[h_+930:]=[*hx('#d9a598'),1]; o=np.concatenate([o,closedtex('happy'),closedtex('blink')]); return to(o[...,:3],o[...,3])
def smooth(Sr,mx=0):
    """肌の面をならした奥行き(三角形の角がまつ毛と眉に出ないように)。目じりの外では肌から少し浮かせて後ろへ"""
    from scipy.interpolate import RegularGridInterpolator as RG
    gx=np.arange(-.0800,-.0140,.0006); gy=np.arange(1.318,1.440,.0006); GX,GY=np.meshgrid(gx,gy); gz=Sr(np.c_[GX.ravel(),GY.ravel()]).reshape(GX.shape); gz=nd.maximum_filter(gz,mx) if mx else gz; gs=nd.gaussian_filter(gz,(4.5,3.) if not mx else 2.2); sm_=RG((gy,gx),gs,bounds_error=False,fill_value=None)
    S2=lambda p:np.maximum(sm_(np.c_[p[:,1],p[:,0]]),Sr(p)-.0008); X=.0610; return lambda p:np.maximum(S2(p),S2(np.c_[np.maximum(p[:,0],-X),p[:,1]])-float(__import__('os').environ.get('LS','1.1'))*np.maximum(-X-p[:,0],0)+.0002*ss(X-.002,X+.001,-p[:,0])-1.2*np.maximum(-.0718-p[:,0],0))   # 10周目: 目尻の先は肌に沿わせず、手前へ残す(斜め前から太く見えないように)
def front(D):
    """表情 D の時の肌の、いちばん手前の面"""
    P=F_.skinf.P+D; b=F_.bvh_(P,F_.face_dbg['T']); f0=zf(P); hit=lambda x,y:(lambda r:r[0][2] if r[0] is not None else -1.)(b.ray_cast(F_.Vector((float(x),float(y),.3)),F_.Vector((0,0,-1)),.6)); return lambda p:np.maximum(f0(p),np.array([hit(x,y) for x,y in p]))
def lash(skD):
    """skD: 表情->肌の頂点"""
    S0=zf(F_.skinf.P); cl=zf(F_.skinf.P+F_.skinf.D['blinkLeft']+F_.skinf.D['blinkRight']); lp=join([raw(mats=[3])]); up_=(lp.P[:,1]>1.352); ch=zf(F_.skinf.P+F_.skinf.D['happy']); fr=lambda f,p:np.maximum.reduce([f(p+[a,b]) for a in(-.0015,0,.0015) for b in(-.0025,-.0012,0,.0012,.0025)])
    Sr=S0; S0=lambda p:Sr(p)+(np.maximum.reduce([Sr(p+[e,0]) for e in(-.0018,0,.0018)])-Sr(p))*ss(.0665,.0710,np.abs(p[:,0]))
    S0=smooth(Sr); 
    clS,chS=[smooth(front(D),3) for D in(F_.skinf.D['blinkLeft']+F_.skinf.D['blinkRight'],F_.skinf.D['happy'])]; aS,sS=[(lambda f:lambda p:np.maximum(S0(p),f(p)))(smooth(front(F_.skinf.D[k]),3)) for k in('angry','sad')]; SK={'angry':aS,'sad':sS,**{k:(lambda f:lambda p:np.maximum(S0(p),f(p)))(smooth(front(F_.skinf.D[k]),3)) for k in F_.LIDX}}
    KK=lambda k,sg:'blink' if k==('blinkRight' if sg==-1 else 'blinkLeft') else ('happy' if sg==1 else None) if k=='wink' else k      # ウインクは笑い目の形を使う
    nx,ny=31,12; q,u,t=grid(X0,X1,Y1,Y0,nx,ny); q=q.copy(); xs=q[:nx,0]; cc_=c0(xs); hi=np.minimum(np.interp(xs,*np.array(UPM).T),cc_-4); lo=np.maximum(np.interp(xs,*np.array(LOM).T),cc_+4)
    rows=np.stack([np.full(nx,float(Y0)),Y0*.5+hi*.5,hi,hi*.67+cc_*.33,hi*.33+cc_*.67,cc_,cc_*.67+lo*.33,cc_*.33+lo*.67,lo,lo*.67+Y1*.33,lo*.33+Y1*.67,np.full(nx,float(Y1))])      # 上から下へ
    q[:,1]=rows.ravel(); u=np.stack([(q[:,0]-X0)/(X1-X0),(q[:,1]-Y0)/(Y1-Y0)],1); dh=np.tile((cc_-hi)/14000,ny); dl=np.tile((cc_-lo)/14000,ny)
    base=hp(q); d=(c0(q[:,0])-q[:,1])/14000; ex=np.clip((q[:,0]-1108)/(1822-1108),-.04,1.04)                                       # 0=目尻 1=目頭
    def curve(L,ku,kd,xo,xi):      # ku, kd: 目尻(0)から目頭(1)までの、線の上と下の太さ(mm)
        """L: 画面中心からの距離と高さ"""
        f=cv(L); x=xo+(xi-xo)*ex; g_=f(np.abs(x)); c_=lambda k:np.interp(ex,[0,.07,.17,.32,.55,.8,1],k)/1000; ku=np.minimum(c_(ku)/np.maximum(dh,1e-5),1.6); kd=np.minimum(c_(kd)/np.maximum(-dl,1e-5),1.6); return np.stack([-x,g_+np.where(d>0,np.minimum(d,dh)*ku+np.maximum(d-dh,0)*-.03,np.maximum(np.maximum(d,dl),-.0030)*kd+np.minimum(d-np.maximum(dl,-.0030),0)*-.03)],1)
    TH=[.3,.7,1.1,1.3,1.3,.9,.3]; BL=curve(F_.BLL,TH,TH,.0668,.0236); HP=curve(F_.HPL,TH,TH,.0660,.0240); WL=[(.0235,1.3462),(.0300,1.3502),(.0360,1.3525),(.0440,1.3535),(.0520,1.3529),(.0600,1.3517),(.0680,1.3508)]; WK=curve(WL,TH,TH,.0670,.0240)      # 31周目: 閉じた目は、専用の絵の面(下の closed)で描く。元のまつ毛は、その下に隠れる細さにする。# ウインクは笑顔より太く、目じりのはねを残す
    # 怒り・悲しみ・驚き: 上まぶたの動きをなめらかな式にして足す
    def lidmove(k):
        D=lp.D[k][up_]; p=lp.P[up_]; s=p[:,0]<0; x=p[s,0]; A=lambda x:np.stack([x*0+1,x+.0445,(x+.0445)**2],1); return A(np.clip(base[:,0],-.074,-.022))@np.linalg.lstsq(A(x),D[s],rcond=None)[0]
    # まぶたの線と、瞳の下の短い線, 目尻の下の点線: 帯
    def strip(L,wd,n=9):
        p=spl(np.array(L,float),n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(wd)),wd); g_=np.gradient(p,axis=0); m=np.stack([-g_[:,1],g_[:,0]],1); m/=np.linalg.norm(m,axis=1,keepdims=True); return np.concatenate([p+m*w[:,None]/2,p-m*w[:,None]/2])
    B=[];                                                                      # (基準, {表情:形}, v座標, 面の数)
    B.append(None); B.clear()
    FN=strip([(.0231,1.3706),(.0238,1.3717),(.02505,1.3729),(.0277,1.3747),(.0305,1.3758),(.03465,1.37695),(.039,1.3776),(.0435,1.3779)],[.0001,.0008,.0012,.0012,.0011,.0009,.0008,.0005],13); FB=strip([(.0252,1.3546),(.0305,1.3541),(.0360,1.3539),(.0420,1.3543)],[.0004,.0012,.0011,.0004],13); B.append((FN,dict(blink=FB,happy=strip([(.0256,1.3571),(.0296,1.3587),(.0334,1.3598),(.0385,1.3608),(.0440,1.3611)],[.0004,.0012,.0013,.0012,.0005],13),wink=strip([(.0262,1.3566),(.0320,1.3590),(.0390,1.3601),(.0485,1.3598)],[.0003,.0010,.0009,.0003],13),surprised=FN+[0,.0030],sad=strip([(.0252,1.3685),(.0310,1.3702),(.0390,1.3709),(.0490,1.3703)],[.0003,.0011,.0011,.0003],13),angry=strip([(.030,1.3655),(.035,1.3657),(.040,1.3660)],[1e-6]*3,13),jitome=strip([(.0250,1.3688),(.0310,1.3697),(.0390,1.3699),(.0475,1.3696)],[.0003,.0009,.0008,.0003],13),shy=strip([(.0255,1.3710),(.0310,1.3727),(.0390,1.3731),(.0475,1.3726)],[.0003,.0010,.0009,.0003],13),scheming=strip([(.0255,1.3650),(.0305,1.3683),(.0365,1.3700),(.0455,1.3703)],[.0003,.0010,.0009,.0003],13),starEyes=FN+[0,.0035],shocked=FN+[0,.0030]),'u'))
    def low(k):          # 下まぶたの縁の動き
        q=F_.skinf.P; i=(np.abs(np.abs(q[:,0])-.0435)<.006)&(q[:,2]>.05)&(q[:,1]<1.3405)&(q[:,1]>1.334); i=np.where(i)[0]; j=i[np.argsort(-q[i,1])[:4]]; v=F_.skinf.D[k][j,1].mean() if k in F_.skinf.D else 0.; print('下まぶた',k,round(float(v),4),q[j].round(4)[:2]); return v+.0002
    LN=strip([(.0341,1.33925),(.0372,1.33860),(.0435,1.33840),(.0475,1.33842),(.0501,1.33850)],[.0001,.0010,.0014,.0011,.0002],13); flat=lambda y,a,b,n=13:strip([(a,y),((a+b)/2,y),(b,y)],[1e-6]*3,n); B.append((LN,dict(blink=flat(1.3448,.036,.050),happy=flat(1.3535,.036,.050),surprised=LN+[0,-.0006],sad=np.c_[LN[:,:1]*0,LN[:,:1]*0+low('sad'),LN[:,:1]*0+.0037],angry=LN+[0,low('angry')],jitome=strip([(.0335,1.3412),(.0385,1.3399),(.0437,1.3394),(.0490,1.3399),(.0540,1.3412)],[.0001,.0006,.0008,.0006,.0001],13),shy=lambda sg:LN+[-sg*.0045,.0012],scheming=LN+[0,.0022],tearful=LN+[0,.0035]),(.25,.74)))
    for sd,X_,Y_,w in((-1,522,757,.0011),(-1,424,702,.0006),(1,521,765,.0012),(1,464,727,.0010),(1,379,667,.0008)):      # 下まつげの点(絵の左右で数がちがう)
        (x_,y_),=fm([(X_,Y_)]); D0=strip([(x_-w*.42,y_-w*.25),(x_,y_),(x_+w*.42,y_+w*.25)],[w*.35,w*.95,w,w*.95,w*.35],5); B.append((D0,dict(blink=flat(1.3455,.055,.057,5),happy=flat(1.3512,.055,.057,5)),(.75,.74),sd))
    Ps=[];Us=[];Ts=[];Ds={k:[] for k in MK}; o=0
    for sg in(-1,1):
        def put(p2,uu,tt,sh,off):
            nonlocal o
            P=np.c_[p2,S0(p2)+off]; M_=lambda p:p*[1,1,1] if sg==-1 else p*[-1,1,1]; z0=P
            for k in MK:
                kk=KK(k,sg); tgt=sh.get('wink') if k=='wink' and sg==1 and 'wink' in sh else sh.get(kk)
                if tgt is None: D=np.zeros_like(P)
                elif tgt.shape[1]==3:
                    D=tgt.copy()
                    if kk in SK and off>.0015: q_=P+D; D[:,2]=np.maximum(q_[:,2],SK[kk](q_[:,:2])+off+.0014)-P[:,2]
                else: D=np.c_[tgt,((clS if kk=='blink' else chS)(tgt) if kk in('blink','happy') else (SK[kk](tgt) if kk in SK else S0(tgt)))+off]-P
                Ds[k].append(M_(D))
            Ps.append(M_(P)); Us.append(uu); Ts.append((tt if sg==-1 else tt[:,::-1])+o); o+=len(P)
        uu=np.c_[np.clip(u[:,0],.002,.998),np.clip(u[:,1]*.5,.002,.497)]; put(base,uu,t,dict(blink=BL,happy=HP,wink=WK,angry=lidmove('angry')+np.c_[base[:,0]*0,F_.angry_dy(base[:,0])*.5-.0016*ss(-.0002,-.0016,d)*ss(0,.12,ex)*ss(1.0,.88,ex)*(d>-dl*1.1 if False else 1),base[:,0]*0],sad=lidmove('sad')+np.c_[base[:,0]*0,F_.sad_dy(base[:,0])*.5,base[:,0]*0],surprised=lidmove('surprised'),**{k:np.c_[base[:,0]*0,F_.lid_dy(k,base[:,0])*dict(jitome=.70,shy=.56,scheming=.56,tearful=.5,starEyes=1.,shocked=.9)[k]-(dict(jitome=.0010,shy=.0006,scheming=.0008).get(k,0)*ss(-.0002,-.0016,d)*ss(0,.12,ex)*ss(1.0,.88,ex) if k in('jitome','shy','scheming') else 0),base[:,0]*0] for k in F_.LIDX}),.0016)
        XY_=hp(np.c_[xs,cc_]); XY_=XY_[np.argsort(XY_[:,0])]
        for k,L,v0 in(('happy',F_.HPL,1.),('blink',F_.BLL,1.5)):      # 31周目: 無表情の時は、まつ毛の線の上で高さ0にたたんでおく
            nx2,ny2,xa,xb,h_=25,6,-.0695,-.0205,.0050; f0_=cv(L); f=(lambda x:f0_(x)-F_.ARCH(x)) if k=='happy' else f0_; x=np.linspace(xa,xb,nx2); X=np.tile(x,ny2); t_=np.repeat(np.linspace(1,-1,ny2),nx2)*h_; Q=np.c_[X,f(-X)+t_]; ya,yb=CLY[k]; uu=np.c_[(X-CLX[0])/(CLX[1]-CLX[0]),v0+np.clip((ya-Q[:,1])/(ya-yb),.004,.996)*.5]
            if k=='happy': Q[:,1]=np.clip(Q[:,1],yb+.0001,ya-.0001); Q[:,1]+=F_.ARCH(X)      # 上から見ても弧に見えるよう、山を少し強くする
            n0=np.c_[X,np.interp(X,*XY_.T)]; tt=grid_t(ny2,nx2); tt=tt if cr(Q,tt)>0 else tt[:,::-1]; sh={k:Q}
            if k=='happy': g_=cv(WL); sh['wink']=np.c_[X,g_(-X)+(Q[:,1]-f0_(-X))*.98]
            put(n0,uu,tt,sh,.0020)
        for b,sh,vv,*sd in B:
            if sd and sd[0]!=sg: continue
            n=len(b)//2; f=lambda a:a*([-1,1,1] if a.shape[1]==3 else [-1,1]); tt=grid_t(2,n); P=f(b); tt=tt if cr(P,tt)>0 else tt[:,::-1]; put(P,np.c_[np.tile(np.linspace(0.,1.,n),2),np.full(2*n,.59)] if vv=='u' else np.tile(vv,(len(P),1)),tt,{k:f(a(sg) if callable(a) else a) for k,a in sh.items()},.0012)
    def flat_(P3,tt,uv):      # 動かない小さな面
        nonlocal o
        Ps.append(P3); Us.append(np.tile(uv,(len(P3),1))); Ts.append(np.asarray(tt)+o); [Ds[k].append(np.zeros((len(P3),3))) for k in MK]; o+=len(P3)
    ns=strip([(-.0007,1.3238),(-.0004,1.3208),(-.0001,1.3178)],[.0008,.0012,.0014,.0013,.0010],7); tt=grid_t(2,7); tt=tt if cr(ns,tt)>0 else tt[:,::-1]; flat_(np.c_[ns,Sr(ns*[0,1])+np.tile(np.linspace(.0010,.0005,7),2)],tt,(.5,.89))
    # 鼻の横の小さな赤い影: 正面からは見えない、立てた面(斜めから「く」の字の上半分になる)
    # (うすい板を3枚ならべ、斜めからは1つの面に、正面からは見えないようにする)
    bc=PI([1.3221,1.3237,1.3259,1.3285],[.0005,.0018,.0029,.0035])
    for dx,ys_ in[(d_,np.linspace(1.3222+.0008*d_/.001,1.3285-.0010*d_/.001,4)) for d_ in np.linspace(0,.0011,7)]:
        b=np.array([[max(bc(v)-dx,.0003),v] for v in ys_]); m=len(b); z=Sr(b)-.0006; zm=Sr(b*[0,1]); h=np.clip(np.minimum(np.r_[.0016,[.0060]*(m-2),.0014],zm-.00025-z),.0002,1); P0=np.concatenate([np.c_[b,z],np.c_[b,z+h]]); t0=np.array([(i,i+1,i+m) for i in range(m-1)]+[(i+1,i+m+1,i+m) for i in range(m-1)]); n_=np.cross(P0[t0[0,1]]-P0[t0[0,0]],P0[t0[0,2]]-P0[t0[0,0]]); t0=t0 if n_[0]>0 else t0[:,::-1]
        for sg in(-1,1): flat_(P0*[sg,1,1],t0 if sg>0 else t0[:,::-1],(.5,.985))
    # 27周目: 真横の絵にだけ見える、二重の線の外側と、口の線の奥。細い板を並べて横だけを向かせ、正面と斜め前(30度)からは裏になって見えないようにする
    def slats(L,wd,uv,hide,n,l=.0015,az=133,back=.0006):
        nonlocal o
        q=spl(np.array(L,float),n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(wd)),wd); d=np.array([np.sin(np.radians(az-90)),np.cos(np.radians(az-90))]); z=Sr(q*[-1,1])-back; g_=np.gradient(q[:,1])/np.maximum(np.abs(np.gradient(z)),1e-6)*np.sign(np.gradient(z)); g_=np.clip(g_,-.9,.9); P0=[]
        for i in range(n):
            e=l+back; y0,y1=q[i,1],q[i,1]+g_[i]*e*d[1]; P0+=[[q[i,0],y0-w[i]/2,z[i]],[q[i,0],y0+w[i]/2,z[i]],[q[i,0]+d[0]*e,y1+w[i]/2,z[i]+d[1]*e],[q[i,0]+d[0]*e,y1-w[i]/2,z[i]+d[1]*e]]
        P0=np.array(P0); t0=np.array([t for i in range(n) for t in((4*i,4*i+1,4*i+2),(4*i,4*i+2,4*i+3))]); n_=np.cross(P0[t0[0,1]]-P0[t0[0,0]],P0[t0[0,2]]-P0[t0[0,0]]); t0=t0 if n_[0]>0 else t0[:,::-1]; c_=np.repeat(np.c_[q[:,0],q[:,1],z-.003],4,0)
        for sg in(-1,1):
            m=np.array([sg,1,1.]); Ps.append(P0*m); Us.append(np.tile(uv,(len(P0),1))); Ts.append((t0 if sg>0 else t0[:,::-1])+o); o+=len(P0)
            for k in MK: Ds[k].append((c_-P0)*m if KK(k,sg) in hide else np.zeros_like(P0))
    zf_=lambda y,zz:(lambda xs:float(np.interp(-zz,-(Sr(np.c_[-xs,xs*0+y])),xs)))(np.linspace(.012,.066,200)); ML=[(.0912,1.28985),(.0880,1.2902),(.0853,1.2899)]
    b_=[(zf_(y,z),y) for z,y in ML]; a_=[(.0300,1.3756),(.03465,1.37695),(.0435,1.3779),(.0530,1.3774),(.0605,1.3757)]; print('横だけの線の x',np.round(a_,4).tolist(),np.round(b_,4).tolist())
    slats(a_,[.0003,.0009,.0011,.0009,.0002],(.5,.59),('blink','happy','angry','sad','surprised','jitome','shy','scheming','starEyes','shocked'),130); slats(b_,[.0008,.0008,.0003],(.5,.89),tuple(k for k in MK if k in MS and k!='neutral'),70)
    P=np.concatenate(Ps); return mk('eyelash',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Us)*[1,.5],np.concatenate(Ts),[{'head':1.}]*len(P),{k:np.concatenate(v) for k,v in Ds.items()},tex=lashtex(),alpha='BLEND',shade=(1,1,1),clamp=True)
def grid_t(n,m): return np.array([t for j in range(n-1) for i in range(m-1) for a in [j*m+i] for t in((a,a+m,a+1),(a+1,a+m,a+m+1))])
def cr(P,T): a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]]; return ((b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0]).sum()
# ---------------- 眉
_BZ=[None]
def browz(p,s0):      # 30周目: 眉じりは、ならした面が顔から最大15mm浮いていたので、実際の肌の少し前へ下ろす(正面のxとyは変えない)
    if _BZ[0] is None:
        from mathutils.bvhtree import BVHTree; from mathutils import Vector; from scipy.interpolate import RegularGridInterpolator as RG; import scipy.ndimage as nd
        b=BVHTree.FromPolygons([tuple(q) for q in np.asarray(F_.skinf.P,float)],[tuple(int(i) for i in t) for t in F_.skinf.T]); gx=np.linspace(.010,.082,145); gy=np.linspace(1.355,1.415,61); Z=np.zeros((61,145))
        for i,y in enumerate(gy):
            for j,x in enumerate(gx):
                h=[q[0][2] for sg in(-1,1) if (q:=b.ray_cast(Vector((sg*x,y,.3)),Vector((0,0,-1)),.3))[0] is not None and q[0][2]>.0]; Z[i,j]=max(h) if h else Z[i,j-1]-.002
        _BZ[0]=RG((gy,gx),nd.gaussian_filter(Z,(2.,1.5)),bounds_error=False,fill_value=None)
    x=np.abs(p[:,0]); z=_BZ[0](np.c_[np.clip(p[:,1],1.355,1.415),np.clip(x,.010,.082)]); k=np.clip((x-.050)/.012,0,1); k=k*k*(3-2*k); return (s0+.0026)*(1-k)+np.minimum(s0+.0026,z+.0028)*k
def brow():
    S0=smooth(zf(F_.skinf.P)); n=19; N_=[(.0275,1.3918),(.0395,1.3937),(.0510,1.3939),(.0625,1.3918),(.0755,1.3873)]; NS={-1:[(.0255,1.3910),(.0290,1.3921),(.0349,1.3934),(.0431,1.39395),(.0512,1.3935),(.0594,1.3921),(.0675,1.3905),(.0755,1.3876)],1:[(.0200,1.3905),(.0274,1.3928),(.0329,1.3936),(.0401,1.39375),(.0483,1.3934),(.0573,1.3920),(.0646,1.3902),(.0722,1.3877)]}      # 絵の正面の眉(片側ずつ)
    def st(L,wd):
        L=sorted(L); p=spl(np.array(L,float),n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(wd)),wd); g_=np.gradient(p,axis=0); m=np.stack([-g_[:,1],g_[:,0]],1); m/=np.linalg.norm(m,axis=1,keepdims=True); return np.concatenate([p+m*w[:,None]/2,p,p-m*w[:,None]/2])*[-1,1]
    W0=[.0006,.0009,.0011,.00125,.0012,.0010,.0007,.0001]; sh=dict(neutral=st(N_,W0),happy=st([(.0275,1.3905),(.0395,1.3930),(.0510,1.3934),(.0625,1.3908),(.0755,1.3853)],[.0006,.0011,.0014,.0015,.0014,.0011,.0007,.0001]),angry=st([(.0176,1.3664),(.0212,1.3660),(.0250,1.3664),(.0315,1.3690),(.0478,1.3762),(.0600,1.3821),(.0715,1.3872)],[.0004,.0013,.0021,.0021,.0019,.0015,.0011,.0003]),sad=st([(.0245,1.3905),(.033,1.3878),(.0468,1.3844),(.060,1.3820),(.0725,1.3808)],[.0010,.0018,.0019,.0016,.0011,.0003]),surprised=st([(.0270,1.3985),(.038,1.4015),(.049,1.4019),(.061,1.3988),(.0730,1.3930)],W0),relaxed=st([(a,b+.0008) for a,b in N_],W0),shocked=st([(.0255,1.3965),(.0370,1.3985),(.0490,1.3978),(.0610,1.3950),(.0735,1.3903)],W0),starEyes=st([(a,b+.0070) for a,b in N_],W0),tearful=st([(.0205,1.3975),(.0330,1.3935),(.0500,1.3897),(.0610,1.3884),(.0715,1.3878)],[.0008,.0014,.0015,.0013,.0009,.0002]),shy=st([(.0205,1.3972),(.0330,1.3937),(.0500,1.3893),(.0610,1.3879),(.0715,1.3873)],[.0008,.0014,.0015,.0013,.0009,.0002]),scheming=st([(.0180,1.3722),(.0280,1.3745),(.0400,1.3798),(.0550,1.3853),(.0715,1.3888)],[.0008,.0024,.0024,.0019,.0012,.0002]))
    Ps=[];Ts=[];Ds={k:[] for k in MK}; T=grid_t(3,n); b=sh['neutral']; T=T if cr(b,T)>0 else T[:,::-1]; z=lambda p:np.c_[p,browz(p,S0(p))]
    for sg in(-1,1):
        m=np.array([-sg,1,1.]); b1=st(NS[sg],W0); dv=b1-b;  P=z(b1); Ps.append(P*m); Ts.append((T if sg==-1 else T[:,::-1])+(0 if sg==-1 else len(P)))
        for k in MK: Ds[k].append((z(sh[k]+dv*(.4 if k in('angry','scheming','tearful','shy') else 1))+[0,0,.0035 if k=='angry' else .0012 if k=='scheming' else 0]-P)*m if k in sh else np.zeros_like(P))
    Uw=[np.full((len(P_),2),.25) for P_ in Ps]
    for sg in(-1,1):
        m=np.array([-sg,1,1.]); w=st([(.0088,1.3688),(.0097,1.3650),(.0137,1.3611)],[.0003,.0009,.0009,.0003])[:, :]; c0=np.tile([[-.0110,1.3650]],(len(w),1)); C0=np.c_[c0,S0(c0)-.004]; t_=grid_t(3,n); t_=t_ if cr(w,t_)>0 else t_[:,::-1]; k0=sum(len(q) for q in Ps); Ps.append(C0*m); Uw.append(np.full((len(w),2),.75)); Ts.append((t_ if sg==-1 else t_[:,::-1])+k0)
        for k in MK: Ds[k].append((np.c_[w,S0(w)+.0012]-C0)*m if k=='angry' else np.zeros_like(C0))
    P=np.concatenate(Ps); return mk('eyebrow',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Uw),np.concatenate(Ts),[{'head':1.}]*len(P),{k:np.concatenate(v) for k,v in Ds.items()},tex=to(np.where((np.arange(32)<16)[None,:,None],hx('#39363c'),hx('#8d7268'))*np.ones((16,32,1))),shade=(1,1,1))
# ---------------- 口
NC=23; TT=np.linspace(0,1,NC)
def shape(hw,yc,yt,yb,pu=2.2,pl=2.2,qu=2.2,ql=2.0,te=.18,tl=0.,tong=.45,gap=0.,sag=0.,tilt=0.):
    """角(±hw,yc) 上唇の頂 yt 下唇の底 yb。te/tl 上下の歯の高さ(口の高さ比) tong 舌の上端(下から比)"""
    x=-hw*np.cos(np.pi*TT); s=np.abs(x/hw); U=yc+(yt-yc)*np.maximum(1-s**pu,0)**(1/qu)-sag*(1-s**2); L=yc+(yb-yc)*np.maximum(1-s**pl,0)**(1/ql); U=U+tilt*x; L=L+tilt*x; return dict(x=x,U=U,L=L,te=te,tl=tl,tong=tong,H=yt-yb,open=1.)      # noqa
def rest(hw,yc,ym,gap,pw=2.,pts=None):
    x=-hw*np.cos(np.pi*TT); y=ym+(yc-ym)*(np.abs(x)/hw)**pw if pts is None else cv(pts)(np.maximum(np.abs(x),pts[0][0])); return dict(x=x,U=y,L=y,te=0,tl=0,tong=0,H=0,open=0.,gap=gap)
flat=lambda m,k=.97: dict(m,flat=k)      # 上の歯: 下の縁がまっすぐ
MS=dict(neutral=rest(.0127,1.2898,1.2907,.0034),relaxed=rest(.0171,0,0,.0040,pts=[(.0040,1.2908),(.0070,1.29125),(.0102,1.2921),(.0140,1.2935),(.0171,1.2951)]),angry=rest(.0164,0,0,.0023,pts=[(.0023,1.2913),(.0045,1.2921),(.0075,1.2924),(.0115,1.2912),(.0164,1.2885)]),sad=rest(.0143,0,0,.0020,pts=[(.0020,1.2911),(.0068,1.2909),(.0109,1.2903),(.0143,1.2885)]),
  aa=flat(shape(.0163,1.2906,1.3027,1.2758,2.5,2.1,2.2,2.0,te=.145,tl=0.,tong=.65)),ih=flat(shape(.0220,1.2956,1.2993,1.2811,2.0,2.0,1.5,1.6,te=.215,tl=0.,tong=.68),.86),ou=shape(.0047,1.2908,1.2970,1.2866,2,2,1.7,1.7,te=0,tl=0,tong=.76),
  ee=flat(shape(.0211,1.2966,1.3012,1.2801,2.2,2.0,1.9,1.55,te=.21,tl=0.,tong=.66),.86),oh=flat(shape(.0128,1.2875,1.3020,1.2757,2.2,2.1,1.75,2.0,te=.12,tl=0.,tong=.66)),happy=dict(shape(.0221,1.2985,1.3018,1.2766,3.2,2.0,2.0,1.68,te=.20,tl=0.,tong=.70),lens=(.80,2.2)),surprised=flat(shape(.0151,1.2861,1.3023,1.2763,2.2,2.4,1.55,2.1,te=.125,tl=0.,tong=.62)),
  wink=rest(.0178,1.2945,1.2893,.0032),jitome=rest(.0103,1.2887,1.2905,.0),shocked=shape(.0118,1.2868,1.2932,1.2843,2.4,4.0,2.2,2.2,te=0,tl=0,tong=.52),starEyes=dict(shape(.0221,1.2972,1.3015,1.2768,2,2.2,2,1.7,te=.19,tl=0.,tong=.72),lens=(.80,2.2)),
  tearful=rest(.0200,1.2885,1.2918,.0030,5.),shy=rest(.0180,1.2890,1.2862,.0030,1.2),scheming=shape(.0264,1.2947,1.2893,1.2822,2.,2.,1.,1.5,te=1.4,tl=0.,tong=0,tilt=.10))
MS['scheming']['teeth']=([(-.0205,1.2893),(-.0165,1.2876),(-.0120,1.2868),(-.0070,1.2866)],[(.0075,1.2874),(.0120,1.2879),(.0165,1.2893),(.0215,1.2922)])      # 30周目: 歯のかみ合わせの線
PAL=dict(line='#46362f',inside='#ab605e',tongue='#e99f94',teeth='#fbfbfd',shade='#d9dbe8',tline='#a05a5c'); PK=list(PAL)
def mouth():
    s=(F_.skinf.P[:,2]>.05)&(np.abs(F_.skinf.P[:,0])<.034)&(F_.skinf.P[:,1]>1.262)&(F_.skinf.P[:,1]<1.312); o=F_.skinf.P[s]; w=~((np.abs(o[:,1]-1.289)<.004)&(np.abs(o[:,0])<.02)); f=quad(o[w][:,0],o[w][:,1]-1.29,o[w][:,2]); Z=lambda x,y:f(np.c_[x,y-1.29])
    chk=zf(F_.skinf.P); 
    Z=lambda x,y:chk(np.c_[x,y]); dz=.0006; R_=4
    def layers(m,name):
        x,U,L,H,op=m['x'],m['U'],m['L'],m['H'],m['open']; out=[]; lw=m.get('lw',.00098); mid=(U+L)/2
        g_=np.stack([np.gradient(x),np.gradient(U)],1); 
        # 0 輪郭線の面: 口より少し広い
        if op: ex=np.sign(x)*lw*np.abs(np.cos(np.pi*TT))**1.5; out.append((x+ex,U+lw*(.9+.5*(1-np.abs(x)/m['x'][-1])),x+ex,L-lw*(.0+1.0*sm(.16,.34,np.abs(x)/m['x'][-1])),'line'))      # 下唇の真ん中は、絵のように線を切る
        else: out.append((x,U+.0008,x,L-.0008,'line'))      # 31周目: 閉じている間は肌の裏に隠し、開きかけでも縁の線が細くならないようにする
        # 1 口の中
        out.append((x,U,x,L,'inside'))
        # 2,3 舌(縁の線, 面)
        top=L.min()+H*m['tong']; hw=m['x'][-1]; xs=x*.93; Lt=np.interp(xs,x,L); Ut=np.interp(xs,x,U); tt=np.minimum(top-H*m['tong']*.38*np.abs(xs/(hw*.93))**2.4,Ut-H*.04); tt=np.maximum(tt,Lt); k=lw*.7*op
        if m['tong']==0 or not op: tt=Lt=mid
        out.append((xs,np.where(tt>Lt,tt+k,tt),xs,Lt,'tline')); out.append((xs,tt,xs,Lt,'tongue'))
        # 4,5 上の歯, 6 下の歯
        xe=x*(.93 if m['te']<1 else .992); Ue=np.interp(xe,x,U); Le=np.interp(xe,x,L); h=H*m['te']; b=np.maximum(Ue-h*(1-.25*np.abs(xe/hw)**4),Le) if op and m['te'] else Ue
        if 'lens' in m: xe=x*m['lens'][0]; Ue=np.interp(xe,x,U); b=Ue-h*np.maximum(1-np.abs(xe/(hw*m['lens'][0]))**m['lens'][1],0)
        if 'flat' in m:
            yb_=U.max()-lw*.2-h; v=np.linspace(0,m['x'][-1],400); xc=v[np.interp(v,x,U)>yb_].max()*m['flat']; xe=xc*x/m['x'][-1]; Ue=np.interp(xe,x,U); b=np.minimum(yb_+.0004*(xe/xc)**2,Ue)
        if not op: Ue=b=np.interp(xe,x,mid)
        out.append((xe,np.where(Ue>b,Ue,b),xe,np.where((Ue-b>1e-6)&(m['te']<1),np.maximum(b-lw*.7,Le),b),'tline')); out.append((xe,Ue,xe,b,'teeth'))
        # 閉じた口の線 2本
        r=[]
        for sg in(-1,1):
            t=np.linspace(0,1,9)
            if op: xx=sg*hw*(.15+.6*t); y=np.interp(xx,x,U)+lw*.4; wd=t*0
            else: xx=sg*(m['gap']+(hw-m['gap'])*t); y=np.interp(xx,x,U); wd=.00060*np.interp(t,[0,.125,.25,.75,.875,1],[.62,1.06,1.12,1.08,.95,.55])
            if 'teeth' in m: xx,y=spl(np.array(m['teeth'][(sg+1)//2],float)[::sg],9).T; wd=.00027*np.interp(t,[0,.3,.65,1],[.15,.9,.8,.1])
            xx,y,wd=xx[::sg],y[::sg],np.broadcast_to(wd,xx.shape)[::sg]; r.append((xx,y+wd,xx,y-wd,'line'))
        return out,r
    # 開いた口は、唇の凹凸をならした面に置く(面どうしがちらつかないように)
    mf=F_.mouthfit(F_.skinf.P); ch2=zf(F_.skinf.P+F_.skinf.D['aa']); gx,gy=[a.ravel() for a in np.meshgrid(np.linspace(-.023,.023,60),np.linspace(1.2745,1.3055,40))]; up=(ch2(np.c_[gx,gy])-mf(gx,gy)).max(); print('口の面の持ち上げ',up)
    def verts(m,name):
        o,r=layers(m,name); P=[]; Z=(lambda x,y:mf(x,y)+up+.0006+.0009*np.exp(-(x/.0035)**2)*sm(1.288,1.298,y)) if m['open'] else (lambda x,y:chk(np.c_[x,y])); st=.0003 if m['open'] else .00022
        for i,(a,b,c,d,_) in enumerate(o+r):
            h=-.00025 if i==0 and not m['open'] else dz+i*st if i<len(o) else dz+.0001+(8*st if 'teeth' in m else 0); P+=[(lambda x,y:np.c_[x,y,Z(x,y)+h])(a+(c-a)*t,b+(d-b)*t) for t in np.linspace(0,1,R_ if i<len(o) else 2)]
        return np.concatenate(P)
    P=verts(MS['neutral'],'neutral'); o,r=layers(MS['aa'],'aa'); U=[];T=[];k=0
    for i,l in enumerate(o+r):
        n=len(l[0]); q=R_ if i<len(o) else 2; U.append(np.tile(((PK.index(l[4])+.5)/8,.5),(q*n,1))); T.append(grid_t(q,n)+k); k+=q*n
    T=np.concatenate(T); D={k:verts(MS[k],k)-P for k in MK if k in MS}; Q=P+D['ee']; T=T if cr(Q,T)>0 else T[:,::-1]
    t=np.zeros((32,256,3)); 
    for i,c in enumerate(PAL.values()): t[:,i*32:(i+1)*32]=hx(c)
    return mk('mouth',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(U),T,[{'head':1.}]*len(P),D,tex=to(t),shade=(1,1,1))
def blush():
    S0=zf(F_.skinf.P); Sh_=smooth(front(F_.skinf.D['happy']),5); Sh=lambda p:Sh_(np.c_[-np.abs(p[:,0]),p[:,1]]); n=15; Ps=[];Us=[];Ts=[];D=[]; h,w=512,1024; yy,xx=(np.mgrid[0:h,0:w]+.5)/[[[h]],[[w]]]; xx=(xx-.5)*46; yy=(.5-yy)*24; d=(xx/23)**2+(yy/12)**2; A=np.exp(-(xx/13.5)**2-((yy-.5)/7.2)**2)*(1-sm(.6,1,d))*.42; C=np.ones((h,w,3))*hx('#fcab92')
    for X in(-8.6,-3.,2.4,7.8): t_=(yy+.5)/4.5; ln=(1-sm(.22,.62,np.abs((xx-X)-yy*.62)*.85))*(1-sm(.72,1.0,np.abs(t_))); C=mix(C,np.broadcast_to(hx('#c98e7d'),C.shape),ln); A=np.maximum(A,ln*.72)
    for sg in(-1,1):
        q,u,t=grid(sg*.0487-.0230,sg*.0487+.0230,1.3165,1.3405,n,9); z=S0(q); zh=np.maximum.reduce([Sh(q+[a,0]) for a in(-.002,0,.002)]); c0=np.array([[sg*.0487,1.3285]]); C0=np.r_[c0[0],S0(c0)[0]+.0045]      # 無表情では1点にたたみ、表情に合わせて真ん中から広がる(途中で切れない)
        Ps.append(np.tile(C0,(len(q),1))); Us.append(u); Ts.append(t+(len(q) if sg==1 else 0)); D.append(np.c_[q,np.maximum(zh,z)+.0010]-C0)
    # 絵の割り付け: 上から 笑顔(今までの絵), 照れ, 涙目
    K=512; B=np.zeros((K*4,1024,4)); f=lambda a:np.asarray(Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).resize((1024,K),Image.LANCZOS))/255.; B[:K,:,:3]=np.stack([f(C[...,i]) for i in range(3)],-1); B[:K,:,3]=f(A); Us=[u*[1,.25] for u in Us]
    bx,by0,by1=.0700,1.2960,1.3460; Y,X=(np.mgrid[0:K,0:1024]+.5)/[[[K]],[[1024]]]; X=(X*2-1)*bx; Y=by1-Y*(by1-by0); aX=np.abs(X); edge=1-sm(.058,.070,aX)
    a=np.exp(-((aX-.044)/.026)**2)*np.exp(-(np.abs(Y-1.3235)/.0135)**2.4); a=np.maximum(a,np.exp(-(X/.024)**2)*np.exp(-((Y-1.3240)/.0110)**2)*.55)*.62*edge*sm(1.297,1.303,Y)*sm(1.3455,1.3385,Y); c1=np.broadcast_to(hx('#fb9f98'),a.shape+(3,)); ln=np.zeros(a.shape)
    for s,L in((-1,[(-.0645,1.3275,.0068),(-.0612,1.3250,.0100),(-.0575,1.3270,.0105),(-.0540,1.3250,.0112),(-.0495,1.3275,.0110),(-.0445,1.3270,.0100),(-.0395,1.3275,.0085),(-.0345,1.3285,.0070),(-.0290,1.3265,.0055)]),(1,[(.0300,1.3292,.0085),(.0345,1.3265,.0105),(.0395,1.3262,.0105),(.0432,1.3265,.0110),(.0480,1.3268,.0112),(.0530,1.3265,.0110),(.0612,1.3268,.0075)])):
        for x,y,h in L:
            t=(Y-y)/h; xx=x+(Y-y)*.92; ln=np.maximum(ln,(1-sm(.00022,.00055,np.abs(X-xx)*.74))*(1-sm(.42,.55,np.abs(t))))
    B[K:2*K,:,:3]=mix(c1,np.broadcast_to(hx('#c98079'),c1.shape),ln); B[K:2*K,:,3]=np.maximum(a,ln*.75*(aX<.067))
    b=np.exp(-((aX-.050)/.017)**2)*np.exp(-((Y-1.3235)/.0100)**2)*.42*edge; rg=np.hypot(X/.0062,(Y-1.3225)/.0068); nr=np.maximum(np.exp(-((rg-.80)/.24)**2)*.24,.13*(1-sm(.7,1.0,rg)))*sm(1.3155,1.3185,Y); B[2*K:3*K,:,:3]=mix(np.broadcast_to(hx('#fbaea2'),c1.shape),np.broadcast_to(hx('#f0a79c'),c1.shape),(nr>b)*1.); B[2*K:3*K,:,3]=np.maximum(b,nr)
    Ds={'happy':[np.concatenate(D)],'shy':[np.zeros((len(np.concatenate(Ps)),3))],'tearful':[np.zeros((len(np.concatenate(Ps)),3))]}
    for j_,k in enumerate(('shy','tearful')):
        P,u,t,d_=plate(-bx,bx,by0,by1,71,25,k,.0008); Ts.append(t+sum(len(q) for q in Ps)); Ps.append(P); Us.append(u*[1,.25]+[0,.25*(j_+1)])
        for k2 in Ds: Ds[k2].append(d_ if k2==k else np.zeros_like(P))
    P=np.concatenate(Ps); return mk('blush',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Us),np.concatenate(Ts),[{'head':1.}]*len(P),{k:np.concatenate(v) for k,v in Ds.items()},tex=to(B[...,:3],B[...,3]),alpha='BLEND',shade=(1,1,1))
EYEC='#5a8ed6'
def irissplit(im):
    a=np.asarray(im).astype(float)/255; I=a[...,:3]; c=hx(EYEC); be=np.full(I.shape[:2],9.); G_=np.zeros(I.shape[:2]); Mm=np.zeros(I.shape[:2])
    for m in np.linspace(0,1,101):
        k=1-m+m*c; g_=np.clip((I*k).sum(-1)/(k*k).sum(),0,1); e=((g_[...,None]*k-I)**2).sum(-1)+.0012*(1-m); q=e<be; be=np.where(q,e,be); G_=np.where(q,g_,G_); Mm=np.where(q,m,Mm)
    Mm=nd.gaussian_filter(Mm,2.2); k=1-Mm[...,None]*(1-c); G_=np.clip((I*k).sum(-1)/(k*k).sum(-1),0,1); t_=np.clip(np.clip(I/np.maximum(k,1e-3),0,1),G_[...,None]*.90,G_[...,None]*1.10); return to(t_,a[...,3]),to(np.stack([Mm*0,Mm,Mm*0],-1))
def stand(c):
    """瞳の面: 高さ方向のかたむきを、絵のようにほぼまっすぐにする (c: 1,x,y,x2,y2)"""
    c=np.array(c); y0=EC[1]; k,q=.09,-3.; v=c[2]*y0+c[4]*y0*y0; d=c.copy(); d[4]=q; d[2]=k-2*q*y0; d[0]=c[0]+.0014+v-(d[2]*y0+q*y0*y0); return d
WHITE=[(345,640),(400,690),(462,731),(530,765),(610,790),(700,800),(880,800),(935,772),(985,735),(1015,697),(1035,650),(1048,600),(1057,550),(1062,500),(1062,450),(1066,400),(1085,345),(1010,150),(800,40),(560,60),(250,380)]      # 白目の形(縁のぼけの真ん中)
def whitetex(sk=False):
    """白目: 縁は肌の色へやわらかく溶ける(mask=肌)。上まぶたの影は縁がくっきりした青みの灰色"""
    h=1024; Y,X=(np.mgrid[0:h,0:h]+.5)/h; X=(.0805-(.018+X*.062))*20000; Y=(1.378-(1.3765-Y*.042))*20000; sx,sy=h/(.062*20000),h/(.042*20000)      # X は枠の座標
    def pg(P,b,bi=None):
        P=np.array(P,float); a=np.stack([((.0805-P[:,0]/20000)-.018)/.062*h,(1.3765-(1.378-P[:,1]/20000))/.042*h],1); im=Image.new('L',(h*2,h*2)); ImageDraw.Draw(im).polygon([tuple(p*2) for p in a],fill=255); return nd.gaussian_filter(np.asarray(im.resize((h,h),Image.BOX))/255.,(b*sy,b*sx))
    w=pg(spl(np.array(WHITE[:17],float),200).tolist()+WHITE[17:],13); C=np.ones((h,h,3))*hx('#fbfbfc'); f=lambda c:np.broadcast_to(np.array(c)/255.,C.shape)
    C=mix(C,f((199,196,206)),pg([(940,245),(880,216),(760,205),(640,222),(565,262),(505,322),(440,374),(380,427),(318,494),(270,480),(270,350),(480,120),(800,20),(1000,120),(960,235)],2.2)); C=mix(C,f((205,202,209)),pg([(860,170),(985,240),(1090,315),(1090,355),(1035,388),(985,420),(955,340),(900,240)],15)*.9)
    if sk: q=spl(np.array([(.0690,1.3500),(.0664,1.3550),(.0624,1.3603),(.0565,1.3649),(.0505,1.3672),(.0434,1.3682),(.0365,1.3674),(.0312,1.3650),(.0276,1.3612),(.0255,1.3570)]),80); return mix(np.ones((h,h,3))*hx('#fbfbfc'),f((203,203,212)),pg([((.0805-a)*20000,(1.378-b)*20000) for a,b in q.tolist()+[(.020,1.36),(.020,1.390),(.0800,1.390),(.0800,1.353)]],2.5)),w
    C=mix(np.ones(C.shape),C,sm(.0,.35,w)); return to(C),to(np.stack([1-w,w*0,w*0],-1))
def eyes():
    out=[]; iris0=raw(mats=[5]); c,wm=whitetex()
    # 白目: 穴の縁では肌のすぐ裏, 真ん中では瞳のすぐ裏になる浅い皿
    hol=spl(hp(HOLE+HOLE[:1]),27)[:-1]; cc=np.array([-.0452,1.3535]); Sr=zf(F_.skinf.P); S0=lambda p:np.minimum.reduce([Sr((p+[a,b])*[e,1]) for e in(-1,1) for a,b in((0,0),(.0012,0),(-.0012,0),(0,.0012),(0,-.0012))]); io=iris0.P[iris0.P[:,0]<0]; A=lambda q:np.stack([q[:,0]**0,q[:,0],q[:,1],q[:,0]**2,q[:,1]**2],1); ci=stand(np.linalg.lstsq(A(io),io[:,2],rcond=None)[0]); zr=S0(cc+(hol-cc)*1.03); R=[]
    for t_ in(.50,.77,1.0,1.14): p=cc+(hol-cc)*t_; p[:,0]=np.maximum(p[:,0],-.0715); k=ss(1.06,1.32,np.hypot((p[:,0]+EC[0])/IH,(p[:,1]-EC[1])/IV))*(t_>.6); R.append(np.c_[p,np.minimum((A(p)@ci-.0010)*(1-k)+(zr-.0010)*k,A(p)@ci-.0008) if t_<=.8 else np.where(p[:,0]>-.0435,np.minimum(zr-.0010,A(p)@ci-.0007),np.minimum(zr-.0010,(A(p)@ci-.0010)*(1-k)+(zr-.0010)*k)) if t_<=1 else np.where(hol[:,0]>-.0365,S0(p)-.0005,np.minimum(S0(p)-.0022,zr-.0014))])
    P1=np.concatenate([np.c_[cc[None],A(cc[None])@ci-.0010],*R]); T1=[(0,1+i,1+(i+1)%26) for i in range(26)]+[x for j in range(3) for i in range(26) for a,b in[(1+j*26+i,1+j*26+(i+1)%26)] for x in((a,a+26,b),(b,a+26,b+26))]; T1=np.array(T1); T1=T1 if cr(P1[:,:2],T1)>0 else T1[:,::-1]
    P=np.concatenate([P1,P1*[-1,1,1]]); T=np.concatenate([T1,T1[:,::-1]+len(P1)]); U=np.stack([(np.abs(P[:,0])-.018)/.062,(1.3765-P[:,1])/.042],1)
    def back(D,P,w=1.):
        w=np.asarray(w)*np.ones(len(P))
        for k,s in(('blinkLeft',1),('blinkRight',-1)): D[k]=np.where((P[:,0]*s>0)[:,None],[0,0,-.0065],0.)*w[:,None]
        D['happy']=np.tile([0,0,-.0065],(len(P),1))*w[:,None]; D['wink']=D['blinkLeft'].copy(); return D
    D={k:np.zeros_like(P) for k in MK}
    out.append(mk('eye_white',P,np.tile([0,0,1.],(len(P),1)),U,T,[{'head':1.}]*len(P),back(D,P,np.tile(np.r_[1.,np.repeat([1.,1.,.7,.3],26)],2)),tex=c,mask=wm,cols=['#fde7d9',None,None],shade=(1,1,1)))
    zn=NI(iris0.P[:,:2],iris0.P[:,2]); zi=LI(iris0.P[:,:2],iris0.P[:,2]); hw,hh=IH,IV; Ps=[];Us=[];Ts=[];Ws=[];Hp=[];Hu=[];Ht=[];Hw=[]; KD=('angry','sad','surprised','shocked','jitome','shy','scheming','tearful','starEyes'); D2={k:[] for k in KD}; H2={k:[] for k in KD+('emptyEyes',)}; X_=[]
    def xform(k,q,c):      # 瞳の動き(縮む、寄る)
        if k=='surprised': return q+(q-c)*-.09
        if k=='sad': d=q-c; return q+np.stack([d[:,0]*0,np.where(d[:,1]<0,-d[:,1]*.15,0)],1)      # 下まぶたで切れず、丸い下の縁が見える
        if k=='shocked': return c+(q-c)*[.36,.345]+[-np.sign(c[0])*.0015,.0006]
        if k=='starEyes': return c+(q-c)*[1.03,1.09]+[0,.0015]
        return q+dict(jitome=(0,.0036),shy=(-.0045,.0012),scheming=(0,.0022),tearful=(0,.0035),starEyes=(0,.0008)).get(k,(0,0))
    HS=dict(angry=(1.12,.98,.0002,-.0036),sad=(1.10,.95,0,-.0046),jitome=(1.,1.,0,-.0064),shy=(1.45,1.30,-.0002,-.0040),scheming=(1.05,.95,0,-.0052),tearful=(1.95,1.65,.0008,-.0010),starEyes=(1.05,1.15,0,.0010))      # 光の点: 横, 縦の倍率と、瞳からの寄せ
    for s,b in((1,'leftEye'),(-1,'rightEye')):
        q,u,t=grid(s*ICX-.015,s*ICX+.015,ICY-.018,ICY+.018,7,7); u=u*[.5,1]+[0 if s<0 else .5,0]; z=zi(q); z=np.where(np.isnan(z),zn(q),z); A=lambda q:np.stack([q[:,0]**0,q[:,0],q[:,1],q[:,0]**2,q[:,1]**2],1); co=ci*[1,-s,1,1,1]; zs=lambda q:A(q)@co
        Ts.append(t+len(q)*len(Ps)); Ps.append(np.c_[q,zs(q)+.0004]); Us.append(u); Ws+=[{b:1.}]*len(q); c=np.array([s*EC[0],EC[1]-.0006]); mv=lambda k,q:np.c_[xform(k,q,c)-q,zs(xform(k,q,c))-zs(q) if k!='surprised' else q[:,0]*0]
        for k in KD: D2[k].append(mv(k,q))
        cx,cy,r=(s*ICX-.015+HLC[s][0]/33000,ICY+.018-HLC[s][1]/33000,HLC[s][2]/33000*64/58)
        q2,u2,t2=grid(cx-r,cx+r,cy-r,cy+r,3,3); Ht.append(t2+9*len(Hp)); Hp.append(np.c_[q2,zs(q2)+.0008]); Hu.append(u2); Hw+=[{b:1.}]*9; h0=np.array([cx,cy])
        for k in H2:
            if k=='emptyEyes': H2[k].append(np.tile([0,0,-.0065],(9,1))); continue
            if k in HS: a,e,dx,dy=HS[k]; g2=xform(k,h0+(q2-h0)*[a,e]+[dx,dy],c)
            else: g2=xform(k,q2,c)
            H2[k].append(np.c_[g2-q2,zs(g2)-zs(q2) if k!='surprised' else q2[:,0]*0])
        # 追加の表情だけに出る面: 光のない瞳, 星, 涙目の小さな光 (ふだんは白目の裏)
        qd=np.c_[q,zs(q)]; X_.append((qd,u*[.5,1],t,b,'emptyEyes',.0006))
        qs,us,ts=grid(s*.0437-.0125,s*.0437+.0125,1.3553-.0155,1.3553+.0155,5,5); X_.append((np.c_[qs,zs(qs)],us*[.25,1]+[.5,0],ts,b,'starEyes',.0010))
        qe,ue,te=grid(s*.0437-.0019,s*.0437+.0019,1.3580-.0016,1.3580+.0016,3,3); X_.append((np.c_[qe,zs(qe)],ue*[.25,1]+[.75,0],te,b,'tearful',.0010))
    for i,s in enumerate((-1,1)):      # 30周目: ショックの白目(影の形)と小さな瞳
        n_=len(P1); X_.append((P[i*n_:(i+1)*n_].copy(),U[i*n_:(i+1)*n_]*[.25,1]+[.5,0],T1 if s<0 else T1[:,::-1],'head','shocked',.0004))
    for s,b in((1,'leftEye'),(-1,'rightEye')):
        q,u,t=grid(s*.0418-.0052,s*.0418+.0052,1.3547-.0068,1.3547+.0068,5,5); X_.append((np.c_[q,zs(q) if s<0 else zs(q*[-1,1])],u*[.125,1]+[.75,0],t,b,'shocked',.0014))
    for nm_,L,UU,TT_,WW,DD,tx,al in(('eye_iris',Ps,Us,Ts,Ws,D2,iris(),'MASK'),('eye_highlight',Hp,Hu,Ht,Hw,H2,None,'BLEND')):
        P=np.concatenate(L); D={k:np.zeros_like(P) for k in MK}; D.update({k:np.concatenate(v) for k,v in DD.items()})
        if tx is None: v=Vec(128,128,6); v.ell(64,64,58,58,(1,1,1)); a=v.done(); a[...,:3]=1; tx=to(a[...,:3],a[...,3])
        out.append(mk(nm_,P,np.tile([0,0,1.],(len(P),1)),np.concatenate(UU),np.concatenate(TT_),WW,back(D,P),tex=tx,alpha=al,shade=(1,1,1)))
        if nm_=='eye_iris': t_,m_=irissplit(tx); out[-1].update(tex=t_,mask=m_,cols=[None,EYEC,None])
    out.append(eyeextra(X_,back))
    return out+[lash(None),brow(),mouth(),blush(),tear(),faceshadow()]

# ---------------- 追加の表情の部品 (ふだんは肌や白目の裏に隠れていて、表情の時だけ前へ出る)
HID=.0140
def eyeextra(X_,back):
    """光のない瞳(左右), 星, 小さな光"""
    H=512; A=np.zeros((H,4096,4)); C,w=whitetex(True); f=lambda a:np.asarray(Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).resize((1024,H),Image.LANCZOS))/255.; A[:,2048:3072,:3]=np.stack([f(C[...,i]) for i in range(3)],-1); A[:,2048:3072,3]=f(w)
    v,u=(np.mgrid[0:H,0:H]+.5)/H; X=(u-.5)*10.4; Y=(v-.5)*13.6; r_=np.hypot(X/4.5,Y/6.0); c=lambda *a:np.array(a)/255.; I=np.stack([np.interp(Y,[-5,-2,.5,3,5],k)/255 for k in((52,72,104,132,146),(70,96,134,164,178),(116,146,184,208,214))],-1); O=lambda k:np.broadcast_to(k,I.shape); I=mix(I,O(c(52,68,108)),(1-sm(.75,1.15,np.hypot(X/1.5,(Y+.1)/1.5)))*.85); I=mix(I,O(c(226,234,246)),(1-sm(.6,1.1,np.hypot((X+.5)/1.15,(Y+2.1)/.8)))*.95); I=mix(I,O(c(28,34,60)),sm(.80,.86,r_)); A[:,3072:3584,:3]=I; A[:,3072:3584,3]=1-sm(.985,1.02,r_)
    for i,s in enumerate((-1,1)):
        _,a=irisart(s); a=np.asarray(Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).resize((H,H),Image.LANCZOS))/255.; a=(a>.5)*1.
        im,_=irisart(s); y=(np.arange(H)+.5)/H; C=np.stack([np.interp(y,[.05,.40,.62,.80,.93],v)/255 for v in((40,44,48,58,66),(46,54,66,86,100),(86,92,106,132,150))],-1)[:,None]*np.ones((1,H,1)); full=np.asarray(to(im,None).convert('RGB').resize((H,H),Image.LANCZOS))/255.; din=nd.distance_transform_edt(nd.binary_dilation(a>.5,iterations=0))/H*36.; rim=1-sm(1.0,1.45,din); C=mix(C,np.broadcast_to(np.array([15,26,46])/255.,C.shape),rim); A[:,i*H:(i+1)*H,:3]=C; A[:,i*H:(i+1)*H,3]=a
    v,u=(np.mgrid[0:H,0:H]+.5)/H; X=(u-.5)*25.; Y=(v-.5)*31.
    th=np.linspace(0,2*np.pi,361); def_=lambda a,b,p:(a*np.sign(np.cos(th))*np.abs(np.cos(th))**p,b*np.sign(np.sin(th))*np.abs(np.sin(th))**p); sx,sy=def_(10.2,14.8,3.7)
    im=Image.new('L',(H*3,H*3)); ImageDraw.Draw(im).polygon([((a/25+.5)*H*3,(b/31+.5)*H*3) for a,b in zip(sx,sy)],fill=255); st=np.asarray(im.resize((H,H),Image.BOX))/255.; r=np.hypot(X/10,Y/13); C=mix(np.broadcast_to(np.array([250,231,146])/255.,(H,H,3)),np.broadcast_to(np.array([255,246,196])/255.,(H,H,3)),1-sm(.05,.55,r)); A[:,2*H:3*H,:3]=C; A[:,2*H:3*H,3]=st
    d=np.hypot((u-.5)*2,(v-.5)*2); A[:,3*H:4*H,:3]=1; A[:,3*H:4*H,3]=1-sm(.90,.97,d)
    P=[];U=[];T=[];W=[];D={k:[] for k in MK}; o=0
    for q,u,t,b,k_,off in X_:
        P.append(q-[0,0,.0080]); U.append(np.clip(u,0,1)*([1,1] if k_=='shocked' else [.5,1])); T.append(np.asarray(t)+o); o+=len(q); W+=[{b:1.}]*len(q)
        for k in MK: D[k].append(np.tile([0,0,.0080+off],(len(q),1)) if k==k_ else np.zeros_like(q))
    P=np.concatenate(P); return mk('eye_extra',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(U),np.concatenate(T),W,back({k:np.concatenate(v) for k,v in D.items()},P),tex=to(A[...,:3],A[...,3]),alpha='BLEND',shade=(1,1,1))
def plate(x0,x1,y0,y1,nx,ny,key,off):
    """肌に沿う面。key の時だけ前へ"""
    from scipy.interpolate import RegularGridInterpolator as RG
    S_=zf(F_.skinf.P+F_.skinf.D[key]); S0=zf(F_.skinf.P); q,u,t=grid(x0,x1,y0,y1,nx,ny); gx=np.linspace(x0,x1,nx); gy=np.linspace(y0,y1,ny); m=6; fx=np.linspace(x0,x1,(nx-1)*m+1); fy=np.linspace(y0,y1,(ny-1)*m+1); FX,FY=np.meshgrid(fx,fy); R=S_(np.c_[FX.ravel(),FY.ravel()]).reshape(FX.shape)
    Z=nd.gaussian_filter(R,m*.8 if key!='tearful' or nx>50 else m*2.,mode='nearest')[::m,::m]
    for _ in range(4):      # 肌が面より手前に出る分だけ、まわりの点を前へ
        r=R-RG((gy,gx),Z)(np.c_[FY.ravel(),FX.ravel()]).reshape(R.shape); Z=Z+np.clip(nd.gaussian_filter(nd.maximum_filter(r,2*m+1),m*.5)[::m,::m],0,None)
    z=Z[::-1].ravel(); z0=np.minimum(S0(q),S_(q))-HID; return np.c_[q,z0],u,t,np.c_[q*0,z+off-z0]
def tear():
    """涙: 下まぶたにたまる分と、頬を伝う筋と、しずく。左右の半分ずつ描く"""
    H=1024; W=512; x0,x1,y0,y1=.0220,.0680,1.2800,1.3520; A=np.zeros((H,W*2,4)); Ps=[];Us=[];Ts=[];D=[]
    for i,sg in enumerate((-1,1)):
        k=3; p2=lambda L:[((( x-x0)/(x1-x0) if sg==1 else (x1-x)/(x1-x0))*W*k,(y1-y)/(y1-y0)*H*k) for x,y in L]; lay=lambda:Image.new('L',(W*k,H*k)); dn=lambda im:np.asarray(im.resize((W,H),Image.BOX))/255.
        cl=lambda L,n=200:spl(np.array(L+L[:1],float),n)
        # たまり: 外側の大きなふくらみ, 内側の小さなふくらみ, 間は瞳の下の細い帯
        pool=cl([(.0660,1.3440),(.0640,1.3392),(.0585,1.3377),(.0525,1.3395),(.0480,1.3412),(.0400,1.3410),(.0330,1.3407),(.0278,1.3412),(.0262,1.3445),(.0282,1.3480),(.0318,1.3480),(.0340,1.3452),(.0365,1.3432),(.0437,1.3428),(.0500,1.3440),(.0545,1.3468),(.0605,1.3485),(.0648,1.3474)])
        im=lay(); ImageDraw.Draw(im).polygon(p2(pool),fill=255); a=dn(im); im=lay(); ImageDraw.Draw(im).line(p2(pool),fill=255,width=int(.00055/(x1-x0)*W*k)); e=dn(im); inn=nd.distance_transform_edt(a>.5)*(x1-x0)/W*1000
        im=lay(); [ImageDraw.Draw(im).line(p2(spl(np.array(L,float),40)),fill=255,width=int(.0006/(x1-x0)*W*k)) for L in([(.0625,1.3425),(.0580,1.3450),(.0530,1.3436)],[(.0290,1.3440),(.0325,1.3452)])]; g_=dn(im)
        # 筋
        S=[([(.0605,1.3385),(.0612,1.3330),(.0608,1.3275),(.0600,1.3228)],[.0022,.0036,.0030,.0008]),([(.0604,1.3240),(.0617,1.3170),(.0612,1.3110)],[.0008,.0011,.0004]),([(.0508,1.2895),(.0498,1.2865)],[.0006,.0022])] if sg==-1 else [([(.0585,1.3385),(.0605,1.3335),(.0615,1.3285),(.0612,1.3240)],[.0026,.0032,.0026,.0010]),([(.0614,1.3250),(.0612,1.3170),(.0602,1.3080)],[.0010,.0013,.0005]),([(.0560,1.3000),(.0552,1.2960)],[.0006,.0024])]
        im=lay(); d=ImageDraw.Draw(im)
        for L,wd in S:
            p=spl(np.array(L,float),60) if len(L)>2 else np.linspace(*np.array(L,float),30); w_=np.interp(np.linspace(0,1,len(p)),np.linspace(0,1,len(wd)),wd)
            for (x,y),w in zip(p,w_): (X,Y),=p2([(x,y)]); r=w/2/(x1-x0)*W*k; d.ellipse((X-r,Y-r,X+r,Y+r),fill=255)
        t_=dn(im); ed=np.clip(t_-nd.grey_erosion(t_,size=(5,5)),0,1)
        c=lambda *v:np.array(v)/255.; al=np.maximum(a*(.80+.16*sm(1.6,.3,inn)),t_*.85); C=np.broadcast_to(c(247,249,253),(H,W,3)); C=mix(C,np.broadcast_to(c(206,218,236),C.shape),g_*.9); al=np.maximum(al,g_*a*.9); C=mix(C,np.broadcast_to(c(118,120,142),C.shape),np.clip(e,0,1)); al=np.maximum(al,e*.95); C=mix(C,np.broadcast_to(c(150,132,140),C.shape),ed*.9); al=np.maximum(al,ed*.85)
        A[:,i*W:(i+1)*W,:3]=C; A[:,i*W:(i+1)*W,3]=al; P,u,t,d_=plate(*((x0,x1) if sg==1 else (-x1,-x0)),y0,y1,24,36,'tearful',.0027); Ts.append(t+sum(len(q) for q in Ps)); Ps.append(P); Us.append(u*[.5,1]+[i*.5,0]); D.append(d_)
    P=np.concatenate(Ps); return mk('tear',P,np.tile([0,0,1.],(len(P),1)),np.concatenate(Us),np.concatenate(Ts),[{'head':1.}]*len(P),{'tearful':np.concatenate(D)},tex=to(A[...,:3],A[...,3]),alpha='BLEND',shade=(1,1,1))
def faceshadow():
    """企み: 前髪の影が目の下まで落ちる。肌の面をそのまま写して重ねる"""
    m=F_.skinf; P=m.P; T=m.T; q=P[T]; ok=(q[:,:,1].min(1)>1.318)&(q[:,:,1].max(1)<1.450)&(q[:,:,2].mean(1)>-.004)&(m.N[T].mean(1)[:,2]>.02); v,i=np.unique(T[ok],return_inverse=True); T2=i.reshape(-1,3); P2=P[v]; N2=m.N[v]; x0,x1,y0,y1=-.088,.088,1.316,1.452
    H=1024; Y,X=(np.mgrid[0:H,0:H]+.5)/H; X=x0+X*(x1-x0); Y=y1-Y*(y1-y0); lo=PI([0,.010,.020,.035,.047,.060,.070,.080,.090],[1.3365,1.3357,1.3336,1.3288,1.3265,1.3279,1.3305,1.334,1.338])(np.abs(X)); a=sm(-.00025,.00025,Y-lo)*np.interp(Y,[1.328,1.345,1.368,1.395],[.48,.50,.67,.76])
    g_=np.stack([v_*0+c/255 for v_,c in zip((X,X,X),(124,74,74))],-1); d=m.D['scheming'][v]; s_=ss(-.02,.14,N2[:,2])
    return mk('face_shadow',P2-N2*HID,N2,np.stack([(P2[:,0]-x0)/(x1-x0),(y1-P2[:,1])/(y1-y0)],1),T2,[{'head':1.}]*len(P2),{'scheming':d+N2*(.0009+HID),**{k:m.D[k][v] for k in('blinkLeft','blinkRight')}},tex=to(g_,a),alpha='BLEND',shade=(1,1,1))
