import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
"""体を部位ごとに分け、肌の絵を描き、base を組み立てる"""
from soup import *
import face
from face import mk,scalp,MK
import body as B_
Y0,Y1,X0,YF=.700,.045,.122,.0645                                # 脚と腕を作り直す範囲
NECKX=.145
def split():
    sk=load(); q=scalp(sk); s=Sp(np.c_[sk.P,sk.U,sk.N,dense(sk.W)],sk.T).pick(~q); x,y_,z_=s.P.T; k=NECKX*ss(1.196,1.226,y_)*(1-ss(1.262,1.282,y_))*(np.abs(x)<.062)
    s.A[:,0]*=1-k; return s,sk      # 首の幅: 服を着た正面の絵(首±2.95cm)に合わせる。体だけの三面図はこれより15%太い
ARM_U=[(787/1024,1014/1024),(10/1024,237/1024)]; LEG_U=ARM_U; ARM_V=(104/1024,480/1024); LEG_V=(552/1024,1012/1024)
def tile(sd):
    """手のUVの枠 (1024基準の画素)"""
    B_={'Palm':(328,12,424,184),'Thumb':(393,818,429,914),'Index':(433,818,469,914),'Middle':(473,818,509,914),'Ring':(393,918,429,1012),'Little':(433,918,469,1012)}
    def f(n): a,b,c,d=B_[n]; r=np.array([a,b,c,d])/1024; return (r[0],r[1],r[2],r[3]) if sd else (1-r[0],r[1],1-r[2],r[3])
    return f
def loop_of(q,sel):
    """切り口の輪: 位置・法線・重み(同じ位置は1つに)"""
    E=np.array(q.rim()); E=E[sel(q.P[E[:,0]])&sel(q.P[E[:,1]])]; v=np.unique(E); _,i=np.unique(np.round(q.P[v]/2e-5).astype(np.int64),axis=0,return_index=True); return q.A[v[i]]
def closed(A,ang,a0,n):
    """角度順にならべ、a0 から1周(終わりに始めの点をもう一度)"""
    t=(ang-a0)%(2*np.pi); t=np.where(t>2*np.pi-1e-6,0,t); o=np.argsort(t); t=t[o]; A=A[o]; t=t-t[0]*0; return np.r_[A,A[:1]],np.r_[t,t[0]+2*np.pi]
def limbs(rest,old):
    """腕+手, 脚 を作り直した Sp を2つ返す(左右とも)。A=[P3,U2,N3,W]"""
    nb=len(BONES); one=lambda n:np.eye(nb)[BI[n]]; near=Near(old.P,old.A[:,8:]); arms=[];legs=[];plug=[]
    for sd,(sg,nm_) in enumerate(((1,'left'),(-1,'right'))):
        mir=lambda n:(nm_+n[4:]) if n.startswith('left') else n
        def fin(P,U,W,T,fixN):
            P=np.array(P); T=np.array(T); N=vn(P,T,np.unique(np.round(P/2e-5).astype(np.int64),axis=0,return_inverse=True)[1].ravel())
            for i,n_ in fixN: N[i]=n_
            P=P*[sg,1,1]; N=N*[sg,1,1]; return Sp(np.c_[P,np.array(U),N,np.array(W)],T if sg>0 else T[:,::-1])
        # --- 腕と手
        L=loop_of(rest,lambda p:(np.abs(p[:,0]*sg-X0)<1e-5)&(p[:,1]>1.0)); L=L.copy(); L[:,[0,5]]*=sg; lo,hi=B_.armf(X0); cz,hz=B_.ARMZ(X0); cy=(lo+hi)/2; an=lambda p:np.arctan2((p[:,1]-cy)/(hi-lo)*2,(p[:,2]-cz)/hz); LF=loopf(L[:,:3],L[:,8:],an(L))
        Lc,ta=closed(L,-an(L),np.radians(-162),0); u0,u1=ARM_U[sd]; P=[];U=[];W=[];T=[]; fix=[]
        for a_,t in zip(Lc,ta): fix.append((len(P),a_[5:8])); P.append(a_[:3]); U.append((u0+(u1-u0)*(t-ta[0])/(2*np.pi),ARM_V[0])); W.append(a_[8:])
        xs=np.r_[.134,.147,.161,.176,.193,.211,.229,.246,.260,.272,.283,.294,.305,.317,.330,.345,.362,.380,.399,.418,.436,.450,.461,.472]; ang=np.radians(162-18*np.arange(21)); prev=None; tg=np.arange(21)*2*np.pi/20
        for r,x in enumerate(xs):
            q=B_.armring(x); q=np.r_[q,q[:1]]; k=ss(X0-.004,.172,x); lq=LF(ang); lp=lq[:,:3].copy(); lp[:,1]=lo+(lp[:,1]-lo) ; 
            yz=(lp[:,1:]-[cy,cz])/[(hi-lo)/2,hz]; a_,b_=B_.armf(x); c_,h_=B_.ARMZ(x); tq=np.c_[q[:,0],(a_+b_)/2+yz[:,0]*(b_-a_)/2,c_+yz[:,1]*h_]; q=tq*(1-k)+q*k
            w=ss(.262,.326,x); wh=ss(.452,.490,x); base_=(one(nm_+'UpperArm')*(1-w)+one(nm_+'LowerArm')*w)*(1-wh)+one(nm_+'Hand')*wh; kw=ss(X0-.01,.185,x); ww=lq[:,3:]*(1-kw)+base_*kw; o_=near(q*[sg,1,1],10); ko=1-ss(.20,.27,x); ww=ww*(1-ko)+o_*ko
            i0=len(P)
            for i in range(21): P.append(q[i]); U.append((u0+(u1-u0)*i/20,ARM_V[0]+(ARM_V[1]-ARM_V[0])*(.03+.97*(x-X0)/(.472-X0)))); W.append(ww[i])
            if prev is None: T+=[t[::-1] for t in zipper(ta,tg,0,i0)]
            else: T+=[t for i in range(20) for t in((prev+i,prev+i+1,i0+i),(prev+i+1,i0+i+1,i0+i))]
            prev=i0
        hp,hu,ht,hw_=B_.hand(tile(sd)); o=len(P); P+=list(hp); U+=list(hu); T+=[tuple(t+o) for t in ht]
        for d in hw_:
            v=np.zeros(nb)
            for a_,b_ in d.items(): v[BI[mir(a_)]]+=b_
            W.append(v)
        Z=np.array([p for p in P]); 
        arms.append(fin(P,U,W,T,fix))
        # --- 脚
        P=[];U=[];W=[];T=[];fix=[]; u0,u1=LEG_U[sd]; n=B_.NL; tg=np.arange(n+1)*2*np.pi/n
        def lp_(y):
            L=loop_of(rest,lambda p:(np.abs(p[:,1]-y)<1e-5)&(p[:,0]*sg>0)).copy(); L[:,[0,5]]*=sg; o_,i_,b_,f_=B_.legf(y); c=np.array([(o_+i_)/2,(b_+f_)/2]); h=np.array([(o_-i_)/2,(f_-b_)/2]); an=np.arctan2((L[:,2]-c[1])/h[1],(L[:,0]-c[0])/h[0]); Lc,ta=closed(L,an,0,0); return loopf((L[:,:3]-[c[0],0,c[1]])/[h[0],1,h[1]],L[:,8:],an),Lc,ta
        Ft,Lt,tt=lp_(Y0); Fb,Lb,tb=lp_(Y1); ys=np.r_[np.arange(.682,.50,-.0205),np.arange(.4855,.34,-.0135),np.arange(.3325,.12,-.0185),.1165,.105,.0945,.0845,.0745,.0645,.0545]
        def addl(Lc,ta,v):
            i0=len(P)
            for a_,t in zip(Lc,ta): fix.append((len(P),a_[5:8])); P.append(a_[:3]); U.append((u0+(u1-u0)*(t-ta[0])/(2*np.pi),v)); W.append(a_[8:])
            return i0
        it=addl(Lt,tt,LEG_V[0]); prev=None
        for y in ys:
            q=B_.legring(y); q=np.r_[q,q[:1]]; o_,i_,b_,f_=B_.legf(y); c=np.array([(o_+i_)/2,0,(b_+f_)/2]); h=np.array([(o_-i_)/2,1,(f_-b_)/2]); w=ss(.468,.368,y); ww=np.tile(one(nm_+'UpperLeg')*(1-w)+one(nm_+'LowerLeg')*w,(n+1,1))
            for F_,k in((Ft,ss(.60,Y0+.006,y)),(Fb,ss(.062,Y1-.004,y))):
                if k>0: l=F_(tg); g_=l[:,:3]*h+c; g_[:,1]=y; q=q*(1-k)+g_*k; ww=ww*(1-k)+l[:,3:]*k
            kn=ss(.170,.120,y); ww=ww*(1-kn)+near(q*[sg,1,1],12)*kn if kn>0 else ww
            i0=len(P)
            for i in range(n+1): P.append(q[i]); U.append((u0+(u1-u0)*i/n,LEG_V[0]+(LEG_V[1]-LEG_V[0])*(.012+.976*(Y0-y)/(Y0-Y1)))); W.append(ww[i])
            if prev is None: T+=[t[::-1] for t in zipper(tt,tg,it,i0)]
            else: T+=[t for i in range(n) for t in((prev+i,prev+i+1,i0+i),(prev+i+1,i0+i+1,i0+i))]
            prev=i0
            if abs(y-YF)<1e-6: ir=i0
        ib=addl(Lb,tb,LEG_V[1]); T+=[t[::-1] for t in zipper(tg,tb,prev,ib)]; legs.append(fin(P,U,W,T,fix)); R_=legs[-1].A[ir:ir+n+1]; Q=[R_]   # 足先を隠した時に残す、靴下の内側の筒
        for y in(.0545,.0450): q=R_.copy(); c=R_[:n,[0,2]].mean(0); q[:,[0,2]]=c+(q[:,[0,2]]-c)*(.93 if y>.05 else .84); q[:,1]=y; Q.append(q)
        t=np.array([t for a in(0,n+1) for i in range(n) for t in((a+i,a+i+1,a+n+1+i),(a+i+1,a+n+2+i,a+n+1+i))]); q=np.concatenate(Q); k=q[t]; f=np.cross(k[:,1,:3]-k[:,0,:3],k[:,2,:3]-k[:,0,:3]); plug.append(Sp(q,t if (f*k[:,0,5:8]).sum()>0 else t[:,::-1]))
    j=lambda a,b:Sp(np.r_[a.A,b.A],np.r_[a.T,b.T+len(a.A)]); return j(*arms),j(*legs),j(*plug)
CUTX=.173   # そでの中で切る: トップスを着た時は上腕(肩側)を消す
def body():
    """[(名前, Sp)] 法線は切る前の値を引き継ぐ。A=[P3,U2,N3,W]"""
    s,sk=split(); y=lambda q:q.P[:,1]; X=lambda q:np.abs(q.P[:,0]); Z=lambda q:q.P[:,2]
    def cut(q,f): return q.clip(f(q)),q.clip(-f(q))
    def part(q,m): return q.pick(m),q.pick(~m)
    out={}
    _,rest=cut(s,lambda q:np.where(q.P[:,1]>1.0,X0-X(q),.05)); up,_=cut(rest,lambda q:Y0-y(q)); foot,_=cut(rest,lambda q:y(q)-Y1); rest=Sp(np.r_[up.A,foot.A],np.r_[up.T,foot.T+len(up.A)]); arm,leg,plug=limbs(rest,s)
    def armcut(q):
        b=np.mod(np.degrees(np.arctan2(q.P[:,1]-1.177,q.P[:,2]+.021))+90,360)-90; return np.abs(q.P[:,0])-CUTX-.037*ss(-55,-15,b)*(1-ss(170,210,b))
    out['body_upperArm'],a=cut(arm,armcut);      # 腕を前や上へ動かすと、そでの上側の内側に当たるので、上半分は少し先まで上着で隠せる側に入れる(形は同じ)。27周目: 三角形ごとに分けると切り口がぎざぎざに見えるので、なめらかな線で切る
    out['body_lowerArm'],out['body_hand']=part(a,np.abs(a.P[a.T,0]).mean(1)<.480)
    neck=lambda q:np.where(q.P[:,1]>1.0,np.maximum(np.where(q.P[:,1]<1.24,np.abs(q.P[:,0])-.064,-1.),(1.188-.052*ss(-.02,.05,Z(q)))-y(q)+.55*np.maximum(X(q)-.040,0)**1.),1.); out['body_neck'],rest=cut(up,neck)      # 肩先は首に入れない。服の肩の下になるので、上着で隠せる側(胸)に入れる
    out['body_chest'],rest=cut(rest,lambda q:1.030-y(q)); out['body_waist'],out['body_hips']=cut(rest,lambda q:.885-y(q))
    out['body_upperLeg'],l=part(leg,leg.P[leg.T,1].mean(1)>.418); j=lambda a,b:Sp(np.r_[a.A,b.A],np.r_[a.T,b.T+len(a.A)]); l,lf=part(l,l.P[l.T,1].mean(1)>YF); out['body_lowerLeg']=j(l,plug); out['body_foot']=j(lf,foot)
    import sub; return sub.smooth(out,Sp),sk      # 27周目: 輪郭が角ばらないよう、点を動かさずに面を細かくする
SKIN='#fde7d9'
THIGH=[None]
ARMT=[None]     # 腕の下側の影(33周目)
NKS=[None]      # 首の影(あおむいて光が正面から当たっても影のまま)
def paint(sk,H=2048):
    """体の絵: 肌(色は掛け算で変えられる) + 無地の下着 + 鎖骨と爪"""
    P,U,T,N=sk.P,sk.U,sk.T,sk.A[:,5:8]; A,Mk=posmap(U,T,np.c_[P,N],H,H); x,y,z,nx,ny,nz=np.moveaxis(A,-1,0); ax=np.abs(x); C=np.ones((H,H,3)); sk0=hx(SKIN); rel=lambda h:hx(h)/sk0
    P_=lambda h,m:mix(C,np.broadcast_to(rel(h),C.shape),np.clip(m,0,1)); tor=(ax<.150)|(y<1.0)
    ln=lambda p,wd,sel,X_=x:1-sm(-.00025,.00035,dline(X_,y,p,wd,sel,40)); front=nz>.0; back=nz<0; LC='#7d5249'; SC='#e2b6a9'
    # 脚の内側の影, 腕の下の影 (絵の位置。ふちはくっきり)
    leg=(y<.72)&Mk; inn=-nx*np.sign(x); wn=ss(-.35,.30,nz); ith=np.interp(y,[.012,.075,.22,.252,.30,.322,.342,.366,.39,.412,.432,.455,.482,.497,.56],[1.02,.86,.86,1.3,1.3,1.3,1.06,1.01,.966,.949,.944,.947,.955,.91,.87])*(1-wn)+np.interp(y,[.012,.075,.22,.252,.30,.335,.350,.365,.385,.402,.4145,.424,.434,.446,.470,.488,.497,.56],[1.02,.86,.86,1.3,1.3,1.3,1.05,1.0,.955,.905,.850,.870,.930,.980,.990,.970,.91,.87])*wn; sci=mix(np.broadcast_to(rel('#dbb1a4'),C.shape),mix(np.broadcast_to(rel('#ebc3b6'),C.shape),np.broadcast_to(rel(SC),C.shape),np.maximum(sm(.388,.360,y),sm(.44,.48,y))),wn); SB=np.clip(sm(-.007,.007,inn-ith)*leg,0,1)
    arm=(y>1.0)&(ax>.12)&Mk; SB=np.maximum(SB,sm(.800,.815,-ny+.10*sm(.20,.13,ax)+.03*np.sin(ax*22)-.25*sm(.468,.505,ax))*arm*(ax<.507)); SB=np.maximum(SB,sm(.50,.66,-ny)*sm(-.036,-.018,z)*sm(.474,.480,ax)*arm); SB=np.maximum(SB,sm(.10,.22,-nz)*sm(.008,.013,z)*sm(.474,.480,ax)*(ax<.556)*(y<1.158)*arm)
    # 指の影: 人さし指の下の縁と、奥の指の手前側(前から見て人さし指の下に出る所)
    fg=arm*(ax>.505)*sm(.512,.518,ax); SB=np.maximum(SB,sm(.50,.60,-ny)*fg); SB=np.maximum(SB,sm(.26,.40,nz-.55*np.maximum(ny,0))*(z<-.0008)*fg)
    hs=Mk&(ax>.476)&(y>1.0); from scipy import ndimage as nd_; q_=lambda v:nd_.gaussian_filter(v.astype(np.float32),6); SB=np.where(hs,sm(.38,.62,q_(SB*hs)/np.maximum(q_(hs),1e-4)),SB)      # 手の影のふちをなめらかに
    # 手のひらの線と、指の関節のしわ (ごく薄く)
    for q_,w_ in(([(.5135,-.039),(.5180,-.027),(.5235,-.016),(.5285,-.010)],.0011),([(.5075,-.026),(.5130,-.016),(.5190,-.006),(.5215,.004)],.0011),([(.5170,.001),(.5110,-.0065),(.5010,-.0115),(.4910,-.0125)],.0012)): C=P_('#d8a192',(1-sm(-.00025,.00035,dline(ax,z,q_,[.0002,w_,w_,.0002],(ny<-.35)&(y>1.0)&Mk,40)))*.7)
    for f,Cn,hw,hh,up in B_.fingers():
        if f=='Thumb': continue
        zc=np.interp(ax,Cn[:,0],Cn[:,2])
        for k_,xj in enumerate((Cn[1][0],Cn[2][0])):
            la=(z-zc)/hw; nr_=(np.abs(la)<1.2)&Mk&(y>1.0); C=P_('#dba798',(1-sm(.0002,.0006,np.abs(ax-xj-.0006*la**2)))*sm(.75,.45,np.abs(la))*(ny<-.45)*nr_*.75); C=P_('#f6d3c5',np.exp(-(((ax-xj)/.0032)**2+(la/.62)**2)**1.3)*(ny>.35)*nr_*(.8 if k_==0 else .45))
    # スカート(短パン)の下の太ももの影
    ed=PI([.0262,.0290,.0325,.040,.0465,.055,.068,.080,.087,.092,.100,.108,.1175],[.4900,.4952,.4995,.5055,.5086,.5093,.5103,.5122,.5140,.5166,.5186,.5204,.5222])(np.clip(ax,.0262,.1175)); wf=ss(.0,.42,np.abs(nz)); ed=ed*wf+np.where(nx*np.sign(x)>0,.5158+.0034*np.clip(np.abs(z)/.05,0,1)**2,.4960)*(1-wf); THIGH[0]=sm(-.0004,.0004,y-ed)*leg*(y<.640)      # スカートの部品が持つ影の板で使う(体には描かない)
    # ひざの赤みと短い線, ひざ裏, ひじ
    kx=(ax-.0655)/.0225; kt=.4150-.0016*np.clip(1-kx**2,0,1); kf=np.clip(nz*1.8-.35,0,1)*leg; C=P_('#f8dccd',np.exp(-((kx/1.15)**2+((y-.431)/.021)**2)**1.2)*.8*kf); C=P_('#f3d0c1',sm(-.0022,.0010,kt-y)*sm(-.0045,.0045,y-(kt-.0375*np.sqrt(np.clip(1-(kx/.95)**2,0,1))+.004))*sm(1.0,.80,np.abs(kx))*kf*(1-.35*ss(.006,.034,kt-y)))
    C=P_('#94746a',0*ln([(.0005,.4300),(.0030,.4150),(.0062,.4010)],[.0003,.0012,.0017,.0004],leg&(nx*np.sign(x)>.6),z)*.9)   # ひざの外側の線(横の絵)。正面から見えない真横に置く
    for p,q,p2,w2 in(([(.0888,.4310),(.0869,.4223),(.0838,.4140),(.0823,.4015)],front,[(.0882,.4215),(.0860,.4130),(.0832,.4040)],.0030),([(.0383,.4275),(.0415,.4195),(.0463,.4110),(.0486,.3965)],front,None,0),([(.0900,.4432),(.0891,.4323),(.0902,.4215),(.0931,.4138)],back,[(.0900,.4370),(.0908,.4290),(.0922,.4180)],.0042),([(.0557,.4425),(.0551,.4308),(.0546,.4215),(.0524,.4088)],back,[(.0545,.4370),(.0534,.4270),(.0519,.4130)],.0042)):
        s_=q&leg&(np.abs(nz)>.3)
        if p2 is not None: C=P_('#ecc0b3',ln(p2,[.0003,w2,w2*.9,.0003],s_,ax)*.85)
        C=P_('#a88a7f',ln(p,[.0004,.0013,.0018,.0005],s_,ax)*.9); C=P_('#7d5248',ln(p[1:],[.0003,.0011,.0015,.0004],s_,ax)*.85)
    # 33周目: ひじ。腕を下ろした絵に合わせ、前は小さく薄い印1つ、後ろは細い短い線2本と薄い赤み(前の版は実機でほくろのように見えた)
    C=P_('#c39e90',ln([(.2893,1.1680),(.2950,1.1666),(.3010,1.1647)],[.0002,.0017,.0002],front&arm,ax)*.85)
    C=P_('#f7d0c3',np.exp(-(((ax-.3165)/.0125)**2+((y-1.1655)/.0105)**2)**1.1)*np.clip(-nz*1.8-.35,0,1)*arm*.85)
    for q_ in([(.2930,1.1752),(.3000,1.1755),(.3070,1.1752),(.3145,1.1742)],[(.3025,1.1520),(.3090,1.1552),(.3150,1.1580),(.3205,1.1600)]): C=P_('#a98477',ln(q_,[.0002,.0009,.0010,.0002],back&arm,ax)*.85)
    # 鎖骨
    for cq_,cw,cc,ca__ in(([(.0650,1.2090),(.0560,1.2070),(.0440,1.2050),(.0340,1.2039),(.0265,1.2028),(.0220,1.2022),(.0190,1.2014),(.0163,1.2003),(.0134,1.1986)],[.0001,.0008,.0009,.0009,.0009,.0007,.0005,.0001],'#6f544a',.95),):
        cq=spl(np.array(cq_),160); C=P_(cc,ca__*(1-sm(-.00025,.00035,dline(ax,y,cq,np.interp(np.linspace(0,1,160),np.linspace(0,1,len(cw)),cw),(nz>0)&(z>-.04)&(y>1.18)&(y<1.225)&(ax<.075)&Mk,160)))*np.where(ax<.022,sm(.80,.60,np.abs(nx)),1))
    # わき: 腕の付け根の線と、その外側のとがった影(体だけの絵。服を着ると隠れる)
    wk=(nz>-.15)&Mk&(ax>.100)&(ax<.150)&(y>1.105)&(y<1.175); C=P_(SC,wk*(1-sm(-.0004,.0004,dline(ax,y,spl(np.array([(.1135,1.1225),(.1150,1.1330),(.1215,1.1440),(.1300,1.1545),(.1405,1.1636)]),120),np.interp(np.linspace(0,1,120),[0,.35,.7,1],[.0060,.0075,.0045,.0002]),wk,120)))); C=P_('#5f443c',.95*(1-sm(-.00025,.00035,dline(ax,y,spl(np.array([(.1110,1.1190),(.1124,1.1328),(.1180,1.1438),(.1280,1.1550),(.1345,1.1600)]),120),np.interp(np.linspace(0,1,120),[0,.3,.7,1],[.0019,.0018,.0012,.0002]),wk,120))))
    # あごの下の影: 下のふちは弧
    nk=(ax<.075)&(y>1.20)&(y<1.33)&Mk; back_=np.maximum(-.012-z,0); fx_=PI([-.008,0,.0060,.0120,.0180,.0240,.0290,.05,.08],[.0010,0,.0010,.0036,.0076,.0125,.0172,.022,.022])(np.clip(ax,0,.08)); sz=(PI([-.08,-.045,-.030,-.020,-.0125,-.006,.003,.02],[.018,.0195,.0250,.0335,.0405,.0370,.0210,.0190]) if face.HSH else PI([-.08,-.058,-.045,-.035,-.0275,-.020,-.0125,-.006,.003,.02],[.0520,.0540,.0520,.0470,.0390,.0300,.0220,.0140,.0060,.0]))(np.clip(z,-.08,.02)); wz=ss(-.0190,-.0300,z); dk_=y-1.2236-fx_*(1-wz)-sz*wz; NKS[0]=sm(-.0006,.0006+.0030*ss(-.012,-.035,z),dk_)*nk; SB=np.maximum(SB,NKS[0]); NKS[0]=(NKS[0],np.where(nk,dk_-.0012*ss(-.012,-.035,z),9.))
    # 爪 (ごく薄く)
    for f,Cn,hw,hh,up in B_.fingers():
        th=f=='Thumb'; t=Cn[-1]; d=t-Cn[-2]; d=d/np.linalg.norm(d); up=up-d*(up@d); up/=np.linalg.norm(up); si=np.cross(d,up); Q=np.stack([ax,y,z],-1)-t; near=(np.abs(Q)<.022).all(-1)&Mk&(y>1.0); al=-(Q@d); la=Q@si; Lr=.0118 if th else .0098; wd=hw*(.70 if th else .66); q=np.maximum((np.abs(la)/wd),0); r=np.hypot(np.maximum(np.abs(al-Lr*.5)-Lr*.16,0)/(Lr*.34),0*al); m=np.maximum(q**2.6+r**2.2,0)**(1/2.3); on=near&(np.stack([nx*np.sign(x),ny,nz],-1)@up>.05); C=P_('#d59a8c',(1-sm(1.0,1.10,m))*on*.8); C=P_('#fbd9cd',(1-sm(.88,.96,m))*on); C=P_('#fdebe2',(1-sm(.62,.80,np.hypot(np.maximum(np.abs(al-Lr*.42)-Lr*.10,0)/(Lr*.2),(la/wd+.30)/.30)))*on*.8)
    # 下着: 無地のタンクトップと短パン
    th=np.arctan2(x,z); front=nz>0; neckl=np.where(z>-.018,1.121+.060*np.clip((ax-.018)/.045,0,1)**1.6*1.25,1.128+.05*np.clip((ax-.02)/.045,0,1)**1.6); arm=np.where(y>1.105,.103-.032*np.clip((y-1.105)/.075,0,1),.3); tank=(1-sm(-.0008,.0008,y-neckl))*(1-sm(-.0008,.0008,ax-arm))*(y>.80)*(ax<.155); strap=(ax>.060)&(ax<.074)&(y>1.09)&(y<1.215); sw=(1-sm(.0062,.0074,np.abs(ax-.0670)))*(y>1.10)*(y<1.24)*(ax<.10)*(np.abs(nx)<.95); tank=np.maximum(tank,sw)
    shorts=(y<.93)*sm(.6300,.6315,y); un=np.maximum(tank*(y>.9),shorts); un=np.where((np.abs(x)>.155)&(y>1.0),0,un)
    c1=np.broadcast_to(hx('#eef0f6'),C.shape); C=mix(C,c1,un)
    g=np.zeros((H,H)); g=np.maximum(g,1-sm(.0004,.0014,np.abs(y-.905))); g=np.maximum(g,(1-sm(.0003,.0012,np.abs(y-.640)))*(y<.72)); C=mix(C,np.broadcast_to(hx('#c6cbdc'),C.shape),g*un); C=bleed(C,Mk); un=bleed(un[...,None],Mk)[...,0]; VC=sm(-.012,.012,-nz-np.interp(y,[.24,.30,.36,.42,.47],[.84,.80,.82,.88,.97]))*sm(-.02,.02,nx*np.sign(x)+.10)*(y>.20)*(y<.50)*Mk; ARMT[0]=(bleed((((y>1.0)*sm(.150,.165,ax)*sm(.478,.455,ax))*Mk)[...,None].astype(float),Mk)[...,0],bleed((.8075-.10*sm(.20,.13,ax)-.03*np.sin(ax*22))[...,None],Mk)[...,0]); return to(C),to(np.stack([1-un,un*0,un*0],-1)),SB*Mk,VC
def lineW(sk,H=512):
    """輪郭線の太さの絵: 指は細く"""
    A,M_=posmap(sk.U,sk.T,np.c_[sk.P,sk.A[:,6:7]],H,H); x,y,z,ny=np.moveaxis(A,-1,0); ax=np.abs(x); w=1-.42*ss(.525,.548,ax)*(y>1.0); w=w*(1-.32*ss(1.205,1.215,y)*(ax<.08)); q=ss(.0175,.030,z)*(ax>.48)*(y>1.0); w=np.minimum(w,1-.35*q); w=np.minimum(w,1-.72*ss(.062,.078,z)*(1-ss(.030,.042,y))*(y>.004)); wb=np.exp(-(np.min([np.abs(z-c) for c in(-.0307,-.0147,-.0008)],axis=0)/.0045)**4)*ss(.526,.533,ax)*(1-ss(.541,.550,ax))*(y>1.0); w=w*(1-.45*wb); dz=np.min([np.abs(z-c) for c in(-.0307,-.0147,-.0008)],axis=0); w=w*(1-.8*(dz<.0070)*(ny<.05)*ss(.514,.522,ax)*(1-ss(.545,.556,ax))*(y>1.0)); w=w*(1-.72*ss(.497,.503,ax)*(1-ss(.526,.534,ax))*(ny<-.2)*(z>-.034)*(z<.004)*(y>1.0)); w=bleed(w[...,None],M_); return to(np.repeat(w,3,2))
BB=.50; TY=.97
def ppm(q):
    """絵の横幅に対して 1m が何枚分か(面の大きさの比から)"""
    P,U,T=q.P,q.U,q.T; a=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1); e,f=U[T[:,1]]-U[T[:,0]],U[T[:,2]]-U[T[:,0]]; b=np.abs(e[:,0]*f[:,1]-e[:,1]*f[:,0]); return float(np.sqrt(np.median(b[a>1e-9]/a[a>1e-9])))
def meshes():
    o,sk=body(); import expr; f,ft,fm,olw=face.build(sk); al=Sp(np.concatenate([q.A for q in o.values()]),np.concatenate([q.T+k for q,k in zip(o.values(),np.cumsum([0]+[len(q.A) for q in o.values()]))])); bt,bm,SB,VC=paint(al); olb=lineW(al); import shade; q_=f.P; w_=np.exp(-np.clip((np.abs(q_[:,0])-.030)/.012,0,9)**2)*np.exp(-(np.clip(np.abs(q_[:,1]-1.345)-.030,0,9)/.012)**2)*(q_[:,2]>.03); ns=np.stack([q_[:,0]*9,0*q_[:,0]-.04,np.ones(len(q_))],1); ns/=np.linalg.norm(ns,axis=1,keepdims=True); f.N=f.N*(1-w_[:,None])+ns*w_[:,None]; f.N=f.N/np.linalg.norm(f.N,axis=1,keepdims=True); shade.jaw(f)      # 鼻の横に小さな影の斑が出ないよう、顔の中央の法線をなだらかにする
    shB=shade.shift(al.P,al.A[:,5:8],al.U,al.T,SB,BB,ppm(al)*1024,H=2048,VS=[(VC,45,192)],HARD=NKS[0],ARM=ARMT[0]); sh=(.88,.80,.79); OLC=(.17,.12,.15); L=[mk('face',f.P,f.N,f.U,f.T,f.W,f.D,tex=ft,mask=fm,cols=[SKIN,None,'#f7f7fa'],shade=sh,shift=.35,shT=shade.face(f.P,f.N,f.U,f.T),ol=(OLC,1.2),olw=olw)]
    L+=expr.eyes()
    import armw      # 34周目: そでの中の腕の下側だけ、出力の時に重みを直す(body() は変えないので、服の形と重みは動かない)
    for k,q in o.items(): L.append(mk(k,q.A[:,:3],q.A[:,5:8],q.A[:,3:5],q.T,sparse(armw.fix(q.A[:,:3],q.A[:,8:],BI) if k in('body_upperArm','body_lowerArm') else q.A[:,8:]),mat='body',tex=bt,mask=bm,cols=[SKIN,None,None],shade=sh,shift=BB,shT=shB,toony=TY,olw=olb,ol=(OLC,2.3)))
    return L
if __name__=='__main__':
    o,sk=body(); print({k:len(v.T) for k,v in o.items()},sum(len(v.T) for v in o.values()))
