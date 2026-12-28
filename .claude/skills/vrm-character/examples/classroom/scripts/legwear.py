"""靴下とローファー。形は三面図から読んだ数値(mm)の輪をつないで作る"""
from soup import *
import body as B_
from body import srnd
from scipy.interpolate import CubicSpline
FT=[np.eye(len(BONES))[BI[s+'Foot']] for s in('left','right')]; TO=[np.eye(len(BONES))[BI[s+'Toes']] for s in('left','right')]; LL=[np.eye(len(BONES))[BI[s+'LowerLeg']] for s in('left','right')]
fp=lambda L:(lambda a,f:lambda z:f(np.clip(z,a[0,0],a[-1,0])))(np.array(L,float),PI(np.array(L,float)[:,0],np.array(L,float)[:,1]))
wkey=lambda P:np.unique(np.round(P/2e-5).astype(np.int64),axis=0,return_inverse=True)[1].ravel()
def tidy(P,T): T=np.array(T); a=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1); return T[a>2e-9]
def outward(P,T,c):
    """面全体が点(列) c の外を向くように"""
    m=P[T].mean(1); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); return T if (f*(m-c)).sum()>0 else T[:,::-1]
# ---- 靴の輪郭: (靴底との境の点 x,z) -> (上のふち x,y,z), 甲の丸み0..1   xは体の中心から(+外側)
ROW=np.array([(64,-66,64,80,-59,0),(81.0,-61.5,77.0,77.6,-55.5,0),(92.8,-46.5,88.3,71.6,-43,0),(96.4,-28,92.5,66.2,-26,0),(97.5,-5,93.5,60.2,-4,0),(101.5,20,95,54.9,16,.1),(104.8,34,91,53.4,27,.45),(106.6,45,80.5,67.8,34,.85),(108.0,57,68.5,74.0,41.5,1),(108.4,72,68.7,62.0,62,1),(107.2,89,69.0,51.4,86,1),(101.6,106.5,69.2,47.0,101,1),(90.0,121.5,69.4,44.6,108.5,1),
 (71.5,130,69.5,43.6,111.5,1),(53.5,125,69.4,44.6,108.5,1),(40.2,112.5,69.2,47.0,101,1),(32.4,95,69.0,51.4,86,1),(29.0,76,68.7,62.0,62,1),(29.4,58,68.5,74.0,41.5,1),(31.0,46,54.5,67.8,34,.85),(33.4,34,46.5,53.4,27,.45),(35.2,20,42.5,54.9,16,.1),(36,-5,40,60.2,-4,0),(34,-28,39,66.2,-26,0),(36.6,-46.5,41.6,71.6,-43,0),(47.0,-61.5,51.0,77.6,-55.5,0)],float)
NR=len(ROW); BT=fp([(-68,21.9),(-55,22.5),(-40,22.6),(-20,20.8),(0,18.0),(20,16.4),(40,15.8),(62,15.4),(88,13.6),(112,10.0),(133,7.4)])   # 靴底と甲の境の高さ
BB=fp([(-9.9,13.6),(0,11),(10,7.3),(20,3.9),(32,1.2),(45,0),(110,0),(122,.3),(134,1.0)])                                # 靴底の下の面(かかとより前)
_u=np.r_[0,.5,1,1.5,2,3,4,5,5.6,6.2,6.7,7.1,7.5,7.9,8.3,8.65]; UU=np.r_[_u,np.linspace(9,17,19),26-_u[:0:-1]]
def around(u=UU):
    """輪郭を番号(0..NR)で引く関数。つま先のまわりは細かく"""
    a=np.r_[ROW,ROW[:1]]; t=np.arange(NR+1); f=CubicSpline(t,a[:,:2],bc_type='periodic'); a3=np.r_[ROW[-4:],ROW,ROW[:4]]; t3=np.arange(-4,NR+4); g=PI(t3,a3[:,2:]); b=f(u); d=f(u,1); nrm=np.stack([d[:,1],-d[:,0]],1); nrm/=np.linalg.norm(nrm,axis=1,keepdims=True); nrm=nrm*np.sign((nrm*(b-[68,30])).sum(1).mean()); b=b+nrm*(1.2*np.abs(nrm[:,:1])**1.5*ss(18,45,b[:,1:])); return u,b,nrm,g(u)      # 前から見て、甲の幅を靴底の幅まで広げる
def upsec(b,n,r,m):
    """境から上のふちまでの断面(m点)"""
    w=r[3]; y0=BT(b[1])-1.5+1.7*float(ss(20,-34,b[1])); v=np.r_[np.linspace(0,.90,m-2),.965,1]; th=v*np.pi/2; k=1.98+.20*float(ss(84,120,b[1]))+.28*float(ss(14,34,b[1])*ss(74,50,b[1])); f1=1-np.cos(th)**(2/k); g1=np.sin(th)**(2/k); f0=v**2.0; g0=v; bul=2.0*np.sin(np.pi*np.minimum(v*1.05,1)); f=f0*(1-w)+f1*w; g_=g0*(1-w)+g1*w
    x=b[0]+(r[0]-b[0])*f+n[0]*bul*(1-w*.55); z=b[1]+(r[2]-b[1])*f+n[1]*bul*(1-w*.55); return np.stack([x,y0+(r[1]-y0)*g_,z],1)
def shoes():
    pp=Parts(); H=1024; px=lambda a:np.asarray(a,float)/H
    u,b,nr,top=around(); n=len(u); m=9; G=np.stack([upsec(b[i],nr[i],top[i],m) for i in range(n)])/1000  # n x m x 3
    half=int(np.argmin(np.abs(u-13)))                                                      # 0=かかと, half=つま先
    def tri_grid(I): 
        T=[]
        for a in range(I.shape[0]-1):
            for c in range(I.shape[1]-1): p,q,r,s=I[a,c],I[a,c+1],I[a+1,c],I[a+1,c+1]; T+=[(p,q,r),(q,s,r)]
        return T
    base=[]                                                        # 左足(+x)で作って、右は鏡写し
    # 甲: 外側と内側の2枚
    al=np.concatenate([np.zeros((n,1)),np.cumsum(np.linalg.norm(np.diff(G,axis=1),axis=2),1)],1)
    P=[];U=[];T=[]
    for k,ids in enumerate((np.arange(0,half+1),np.r_[np.arange(half,n),0])):
        q=G[ids]; o=len(P)*0+sum(len(p) for p in P); I=np.arange(len(ids)*m).reshape(len(ids),m)+o; T+=tri_grid(I); L=np.linspace(0,1,len(ids)) if k==0 else np.linspace(1,0,len(ids)); y0=(6,296)[k]; P.append(q.reshape(-1,3)); U.append(np.stack([px(8+1008*np.repeat(L,m)),px(y0+280*(1-np.tile(np.linspace(0,1,m),len(ids))))],1))
    # 履き口のふちと内側
    op=np.r_[np.flatnonzero(u>17.99),np.flatnonzero(u<8.01)]; R0=G[op,m-1]; t_=np.roll(R0,-1,0)-np.roll(R0,1,0); inn=np.stack([-t_[:,2],0*t_[:,0],t_[:,0]],1); inn/=np.maximum(np.linalg.norm(inn,axis=1,keepdims=True),1e-9); c=R0.mean(0); inn*=np.sign((inn*(c-R0)).sum(1))[:,None]; w_=np.clip(top[op,3],0,1)[:,None]
    rg=[R0,R0+inn*.0020+[0,.0013,0],R0+inn*.0030-[0,.022,0]]; o=sum(len(p) for p in P); I=(np.arange(3*len(op)).reshape(3,len(op))+o); I=np.c_[I,I[:,:1]]; T+=[t[::-1] for t in tri_grid(I)]; P+=rg; U+=[np.tile(px((436,680)),(len(op),1))]*2+[np.tile(px((436,720)),(len(op),1))]
    P=np.concatenate(P); U=np.concatenate(U); T=tidy(P,T); A=T[:sum(1 for _ in T)]
    # 甲の面を外向きに(内側の面は輪のつながりで決まる)
    k=T.max(1)<(half+1+n-half+1)*m; a=outward(P,T[k],np.array([.071,.02,.03])); bb=T[~k]; rim=bb[(bb<(I[0].min()+2*len(op))).all(1)]; f=np.cross(P[rim[:,1]]-P[rim[:,0]],P[rim[:,2]]-P[rim[:,0]]); bb=bb if f[:,1].sum()>0 else bb[:,::-1]; T=np.r_[a,bb]; base.append((P,vn(P,T,wkey(P)),U,T)); up=bvh(P[:],a); a_up=a
    # 舌(タン)
    nq,nr_=8,13; q=np.linspace(0,1,nq); rk=CubicSpline(np.linspace(0,1,5),np.array([(60.0,54),(72.2,45.0),(82.4,38.6),(89.8,30.6),(88.2,24.0)])); ed=CubicSpline([0,.14,.32,.5,.68,.84,.94,1],np.array([(22.5,46,36),(24.5,51.5,28.5),(26.3,60.5,21.2),(25.6,69,18),(22.6,77.5,18.0),(17.6,84.6,20.4),(12.5,87.4,22.6),(6.5,88.2,24.4)])); s=np.radians(np.linspace(-90,90,nr_)); TG=[]
    for t in q: e=ed(t); r=rk(t); TG.append(np.stack([67.3+e[0]*np.sin(s),e[1]+(r[0]-e[1])*np.cos(s)**.9,e[2]+(r[1]-e[2])*np.cos(s)**.9],1))
    TG=np.array(TG)/1000; I=np.arange(nq*nr_).reshape(nq,nr_); P1=TG.reshape(-1,3); T1=tidy(P1,tri_grid(I)); T1=outward(P1,T1,np.array([.071,.05,.0])); N1=vn(P1,T1,wkey(P1)); ed_=np.zeros((nq,nr_),bool); ed_[:,[0,-1]]=1; ed_[-1]=1; P2=P1-N1*(.0016*(~ed_.ravel()))[:,None]; P=np.r_[P1,P2]; T=np.r_[T1,T1[:,::-1]+nq*nr_]; ar=np.concatenate([[t for t in T if len(set(wkey(P)[t]))==3]]); N=vn(P1,T1,wkey(P1)); ew=ed_.ravel()[:,None]; ax_=N-np.array([0,0,0]); 
    side=(P1-np.array([.071,.055,.045])); side/=np.linalg.norm(side,axis=1,keepdims=True); NE=N*(1-ew*.45)+side*ew*.45; NN=np.r_[NE,np.where(ew,NE,-N)]; U=np.r_[np.stack([px(790+220*np.tile(np.linspace(0,1,nr_),nq)),px(840-170*np.repeat(q,nr_))],1),np.where(ew>0,np.where(np.repeat(q,nr_)[:,None]>.8,px((495,663)),px((495,676))),px((495,692)))]; base.append((P,NN,U,ar))
    # 帯: 甲の面に沿わせて少し浮かせる
    ns,nw=21,5; a=np.r_[-1,np.linspace(-.975,.975,ns-2),1]; Q=np.zeros((nw,ns,3)); Nq=np.zeros((nw,ns,3))
    # 前後のふちは、横から見て真っすぐな面で切る。甲と舌の外側の面に、軸から放射状に当てる
    PA=np.r_[base[0][0],P1]; TA=np.r_[a_up,T1+len(base[0][0])]; al_=bvh(PA,TA)
    for i,wv in enumerate(np.array([0,.06,.5,.94,1])):
        A_=np.array([68.,75.5,46.5])*(1-wv)+np.array([68.,60.5,65.])*wv; B_e=np.array([68.,48.8,24.7])*(1-wv)+np.array([68.,38.4,51.])*wv; up_=A_-B_e; up_/=np.linalg.norm(up_)
        for sg_ in(1,-1):
            H_=[];M_n=[]
            for th in np.radians(np.linspace(0,90,61)):
                d_=np.cos(th)*up_+np.array([sg_*np.sin(th),0,0]); o_=(B_e+d_*75)/1000; c,nv,_,_=al_.ray_cast(Vector(o_),Vector(-d_))
                if c is not None: H_.append(np.array(c)); M_n.append(np.array(nv)*np.sign(np.dot(np.array(nv),d_)))
            H_=np.array(H_); H_=nd.gaussian_filter1d(H_,1.5,axis=0,mode='nearest'); M_n=nd.gaussian_filter1d(np.array(M_n),2.5,axis=0,mode='nearest'); l_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(H_,axis=0),axis=1))]; l_/=l_[-1]
            for j,s_ in enumerate(a):
                if s_*sg_>=0: Q[i,j]=[np.interp(abs(s_),l_,H_[:,q_]) for q_ in range(3)]; Nq[i,j]=[np.interp(abs(s_),l_,M_n[:,q_]) for q_ in range(3)]
    Nq=nd.gaussian_filter(Nq,(.6,1.2,0),mode='nearest'); Nq/=np.linalg.norm(Nq,axis=2,keepdims=True); lift=np.array([.0,.0015,.0017,.0015,.0])[:,None]*np.ones(ns); lift[:,[0,-1]]=0; lift[0]=.0013; lift=np.where(lift>0,.0012+.0010*(1-.6*ss(.62,.95,np.abs(a)))[None],-.0004); lift[0]=.0011; lift[:,[0,-1]]=-.0004; Q=Q+Nq*(lift+.0001)[...,None]; tb=bvh(P1,T1)
    for i in range(nw):                                                                     # 舌が帯を突き抜けないように外へ逃がす
        for j in range(1,ns-1):
            c,nv,_,d=tb.find_nearest(Vector(Q[i,j]),.007)
            if c is not None and (h_:=float((Q[i,j]-np.array(c))@np.array(nv)))<.0013: Q[i,j]+=np.array(nv)*min(.0013-h_,.0045)
    P=Q.reshape(-1,3); I=np.arange(nw*ns).reshape(nw,ns); T=tidy(P,tri_grid(I)); T=outward(P,T,np.array([.071,.03,.045])); N=vn(P,T,wkey(P)); U=np.stack([px(424+356*np.tile((a+1)/2,nw)),px(740+80*np.repeat([0,.06,.5,.94,1],ns))],1); base.append((P,N,U,T))
    # 靴底: 1つの閉じた形。かかとの前だけ段にする
    zh=-10.; st=[]
    u2,b2,n2,_=around()
    for i in range(len(u2)):
        st.append((b2[i],n2[i],b2[i][1]<zh)); j=(i+1)%len(u2)
        if (b2[i][1]<zh)!=(b2[j][1]<zh): f=(zh-b2[i][1])/(b2[j][1]-b2[i][1]); q=b2[i]*(1-f)+b2[j]*f; w=n2[i]*(1-f)+n2[j]*f; w/=np.linalg.norm(w); st+=[(q,w,b2[i][1]<zh),(q,w,b2[j][1]<zh)]
    S_=[];Uw=[]
    for p,w,hl in st:
        z=p[1]; bt=BT(z); yb=0. if hl else float(BB(max(z,zh))); cz=np.clip(z,-44,108); cx=float(np.interp(cz,[-44,30,108],[65,69.5,73])); cz=zh if abs(z-zh)<1e-6 else cz; rd=float(ss(-2,40,z)); row=[]; cr=4.2*min(1,((p[0]-65)/30)**2) if hl else 7.0*float(ss(10,42,z))*(1-.90*float(ss(74,132,z))); fl=1.3*abs(w[0])**1.5*float(ss(18,45,z)); hi_=1.7*w[0]**2*float(ss(20,-34,z))
        L_=((-3.5,bt),(.5-hi_,bt),(.7-hi_,bt-1.2),(-.4-hi_,yb+3.4+cr),(-1.0-hi_*.8,yb+1.6+cr),(-2.2-hi_*.7,yb+.2+cr*.95),(-6.5,yb+cr*.62)) if hl else ((-2.5,bt),(1.5-fl,bt),(2.1-fl,bt-1.2),(2.0-fl,yb+2.4+1.6*rd+cr),(1.3-fl*.9,yb+1.1+.9*rd+cr*.93),(-.6-fl*.5,yb+.3+.3*rd+cr*.78),(-7,yb+cr*.45))
        for of,y in L_: q=p+w*of; row.append(np.array([q[0],y,zh if abs(z-zh)<1e-6 else q[1]]))
        row.append(np.array([cx,yb,cz])); S_.append(row)
    S_=np.array(S_)/1000; ns=len(S_); I=np.arange(ns*8).reshape(ns,8); I=np.r_[I,I[:1]]; P=S_.reshape(-1,3); T=tidy(P,tri_grid(I)); T=outward(P,T,np.array([.069,.008,.03])); 
    # 広い面の向きが勝つように、面の大きさで重みを付けた法線
    N=vn(P,T,wkey(P)); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(S_[:,2][:,[0,2]],axis=0),axis=1))]; L/=L[-1]+.012; vv=np.array([0,.1,.2,.66,.78,.88,.95]); U=np.zeros((ns,8,2)); U[:,:7,0]=px(8+1008*L)[:,None]; U[:,:7,1]=px(588+60*vv); U=U.reshape(-1,2)
    # 横の面は水平の法線(下のふちに黒い影の帯を出さない)。底の面は絵の枠が違うので点を分ける
    hn=np.array([[w[0],0,w[1]] for _,w,_ in st]); br=np.array([abs(p[1]-zh)<1e-6 for p,_,_ in st]); Ns=np.repeat(hn[:,None],8,1); Ns[:,1,1]+=.5; Ns[:,2,1]+=.12; Ns[:,4,1]-=.25; Ns[:,5,1]-=.55; Ns[:,6,1]-=.95; Ns[:,7]=[0,-1,0]; Ns[br]=Ns[br]*.75+[0,0,.8]; Ns/=np.linalg.norm(Ns,axis=2,keepdims=True); N[:]=Ns.reshape(-1,3)
    ty=T%8; bot=(ty>=6).all(1); fr=np.ptp(P[T][:,:,2],axis=1)<1e-6; P2=np.r_[P,P,P]; Ub=np.stack([px(16+(P[:,2]*1000+66)*1.9),px(664+(P[:,0]*1000-28)*2.0)],1); N2=np.r_[N,N,N]; U2=np.r_[U,Ub,np.tile(px((100,620)),(len(P),1))]; T=np.where(bot[:,None],T+len(P),np.where(fr[:,None],T+2*len(P),T)); vi,ti=np.unique(T,return_inverse=True); ti=ti.reshape(-1,3); base.append((P2[vi],N2[vi],U2[vi],ti)); 
    SB=len(base)-1
    for sd,sg in((0,1),(1,-1)):
        for P,N,U,T in base: Q=P*[sg,1,1]; f=ss(.055,.095,P[:,2])[:,None]; pp.add(Q,N*[sg,1,1],U,T if sg>0 else T[:,::-1],FT[sd][None]*(1-f)+TO[sd][None]*f)
    P,N,U,T,W=pp.out()
    # ---- 絵 (甲と舌と帯は色替え用に、基準の色との比で描く)
    P0,N0,U0,T0=base[0]; k=(U0[T0][:,:,1].max(1)<580/H); A,M1=posmap(U0,T0[k],np.c_[P0,N0],H,H); x,y,z,nx,ny,nz=np.moveaxis(A,-1,0); x,y,z=x*1000,y*1000,z*1000; yy,xx=(np.mgrid[0:H,0:H]+.5); C=np.ones((H,H,3)); a0=hx(SC); HL=np.zeros((H,H)); dk=hx('#2d3349')/a0; K=hx('#12141f')/a0
    P_=lambda c,m:mix(C,C*c,np.clip(m,0,1)); ln=lambda d,w:1-sm(w/2-.12,w/2+.18,np.abs(d)); tn=np.sqrt(np.maximum(1-ny**2,.05)); bt=BT(z)
    # 光と影の面
    ph=np.degrees(np.arctan2(z-94,x-68.5)); ys=PI([40,55,73,92,108,119,126,132],[48.5,46,43,39.3,35.6,32.7,31.0,30.2])(np.clip(z,40,132)); sx=(x-68.5)/31.5; sy=np.minimum(y-49,0)/18.4; pw=3.; sf=(np.abs(sx)**pw+np.abs(sy)**pw)**(1/pw); gx=np.abs(sx)**(pw-1)*np.sign(sx)/30.5/np.maximum(sf,.2)**(pw-1); gy=-np.abs(sy)**(pw-1)/18.4/np.maximum(sf,.2)**(pw-1); gn=gx*nx+gy*ny; sd_=(sf-1)/np.sqrt(np.maximum(gx*gx+gy*gy-gn*gn,1e-5))
    band=lambda a,lo,hi,e=6:sm(lo,lo+e,a)*sm(hi,hi-e,a)
    e1=np.sqrt(np.clip(band(ph,18,68,16),0,1)); HL=np.maximum(HL,sm(-.55,.55,2.6*e1-np.abs(y-(ys-5.2)))*(e1>.02)*M1*(z>85)); e2=np.sqrt(np.clip(band(ph,30,66,14),0,1)); HL=np.maximum(HL,.55*sm(-.5,.5,2.0*e2-np.abs(y-(ys+4.0)))*(e2>.02)*M1*(z>85))
    e3=np.sqrt(np.clip(band(z,62,106,18),0,1)); HL=np.maximum(HL,.55*sm(-.05,.04,.105*e3-np.abs(sf-.66))*(e3>.02)*(x>71)*M1*(sy>-.55))
    cb=-54+3*np.sin((y-25)/55*np.pi); HL=np.maximum(HL,.62*sm(1.7,.7,np.abs(z-(cb+1.4)))*sm(50,64,y)*sm(78,72,y)*(x>66)*M1)
    e4=np.sqrt(np.clip(band(ph,104,138,14),0,1)); HL=np.maximum(HL,.6*sm(-.5,.5,1.5*e4-np.abs(y-(ys-4.6)))*(e4>.02)*M1*(z>85))
    C=P_(dk,np.maximum(sm(.78,.86,-nx)*sm(.95,.86,ny)*sm(-30,-24,z),np.maximum(sm(.60,.70,-nx+.10*ss(62,78,y))*sm(-30,-40,z),.62*sm(.54,.70,nx)*sm(-46,-49,z)))*M1)
    # 線: 甲の縫い目, かかとの縦の縫い目, 底との境
    C=P_(K,ln(sd_,1.35)*(z>47)*M1); C=P_(K,ln(x-63,.85)*(z<-45)*(y<77)*M1*.9); C=P_(K,sm(1.75,1.35,(y-bt))*M1)
    yb_=np.where(yy<292,6,296); tr=1-(yy-yb_)/280; C=P_(K,sm(1-.62/7,1-.50/7,tr)*sm(33,30,z)*(yy<580))
    # 帯
    r=(xx>=420)&(xx<784)&(yy>=736)&(yy<824); bu=(xx-424)/356*2-1; bv=(yy-740)/80; q=np.maximum(np.maximum(sm(.950,.970,bv),sm(.075,.052,bv)),sm(.978,.986,np.abs(bu))); arc=bv-(.50); so_=lambda W_,h_:sm(-.2,.2,h_*np.sqrt(np.clip(1-(bu/W_)**6,0,1))-np.abs(arc*18+.9*(bu/.34)**2))*(np.abs(bu)<W_); sl=so_(.31,2.5)-.78*so_(.275,1.35); C=np.where(r[...,None],mix(C,np.broadcast_to(K,C.shape),np.clip(np.maximum(q,sl),0,1)),C); HL=np.where(r,.55*sm(-.02,.02,.10*np.sqrt(np.clip(1-((bu-.52)/.07)**2,0,1))*3.4-np.abs(bv-.5))*(np.abs(bu-.52)<.07),HL)
    # 舌
    r=(xx>=786)&(xx<1016)&(yy>=664)&(yy<846); tu=(xx-790)/220*2-1; tv=(840-yy)/170; HL=np.where(r,.45*sm(.56,.59,tu)*sm(.80,.77,tu)*sm(.42,.46,tv)*sm(.93,.88,tv),HL)
    # ふち, 中, 靴底
    r=(xx<470)&(xx>412)&(yy>656)&(yy<700); C[r]=K; C[(xx>=470)&(xx<520)&(yy>656)&(yy<700)]=.9; r=(xx<470)&(xx>412)&(yy>=700)&(yy<736); C[r]=hx('#6d5f58'); so=(yy>582)&(yy<656); C[so]=hx('#3c4155'); hz_=[(c_,L[i]) for i,(p_,w__,_) in enumerate(st) for c_ in(w__[0],) if c_<-.38 and p_[1]<-41]; C[so&(xx>8+1008*min(v_ for _,v_ in hz_))&(xx<8+1008*max(v_ for _,v_ in hz_))]=hx('#2f3448'); hz_=[L[i] for i,(p_,w__,_) in enumerate(st) if w__[0]>.30 and p_[1]<-41]; C[so&(xx>8+1008*min(hz_))&(xx<8+1008*max(hz_))]=hx('#2f3448') if len(hz_) else 0; r=(yy>582)&(yy<596); C[r]=hx('#474d64'); bo=(yy>=656)&(xx<412); C[bo]=hx('#2f3344'); zz=(xx-16)/1.9-66; xm=(yy-664)/2+28; g_=(np.abs(((zz+.7*np.abs(xm-71))/9)%1-.5)<.10)&(zz>25)&(zz<94)&(np.abs(xm-69)<12); C[g_&bo]=hx('#1c1e29'); C[bo&(np.abs(zz-zh)<.6)]=hx('#1c1e29')
    M_=np.zeros((H,H,3)); M_[(yy<580)]=[1,0,0]; M_[(yy>656)&(xx>412)&~((xx<470)&(yy>=700)&(yy<736))]=[1,0,0]
    M_[...,0]*=1-.17*HL; C[:580]=bleed(C,M1|(yy>=580))[:580]; M_[:580]=bleed(M_,M1|(yy>=580))[:580]
    return dict(name='shoes_loafer',P=P,N=N,U=U,T=T,W=sparse(W),tex=to(C),mask=to(M_),shade=(.66,.67,.76),shift=.14,olw=to(np.repeat((np.where(((xx>=470)&(xx<520)&(yy>656)&(yy<700))|((xx>785)&(yy>660)&(yy<848)),.68,1.)*np.where((xx>=420)&(xx<784)&(yy>=736)&(yy<824),np.where(yy<760,.62,.34),1.))[...,None],3,2)),ol=((.05,.06,.10),2.3),cols=[SC])
SC='#40465b'
# ---- 靴下: 足首から下の輪 (前の点 z,y / 後ろの点 z,y / 半幅 / 中心x)
FOOT=[(10.8,104,-50.6,101.5,27.9,66.0),(13.2,99,-51,95.5,28.5,66.0),(16.8,93,-51.6,87,26.6,65.9),(24.5,82.5,-53,73,24.8,65.8),(34,72,-53.5,54,23.0,65.9),(45,61.5,-53.5,34,22.5,66.5),(56,53,-46,24,24,67.5),(67,47,-20,21,29.5,68.5),(80,42,25,12.5,31,70),(93,37.5,60,7,31,71),(105,32.5,88,5.5,28,72),(114,26,104,7,21,72.5),(119,20,113.5,10,11,73)]
def ytop(a): return .2549+.0015*np.cos(2*a)          # 口の線: 正面と後ろの中央が下がるゆるい弧(横の絵とは両立しないので小さめ)
def socks():
    n=B_.NL; a=np.arange(n)*2*np.pi/n; off=.0006; R=[]
    yr=np.r_[.2530,np.arange(.2405,.124,-.0133),.1150]
    def ring(y,o):
        l=B_.legf(y); return np.stack([(l[:,0]+l[:,1])/2+((l[:,0]-l[:,1])/2+o)*srnd(np.cos(a),2.12),y,(l[:,2]+l[:,3])/2+((l[:,3]-l[:,2])/2+o)*srnd(np.sin(a),2.12)],1)
    yt=ytop(a); R+=[ring(yt,-.0009),ring(yt,off)]
    for y in yr: k=ss(.170,.2530,y); R.append(ring(y+(yt-.0016-.2530)*k if y==.2530 else y+(yt-.2554)*k,off))
    for f in FOOT[:4]+FOOT[5::2]+([FOOT[-1]] if len(FOOT)%2 else []):
        zf,yf,zb,yb,w,c=np.array(f)/1000; s_=srnd(np.sin(a),2.15); co=srnd(np.cos(a),2.15); R.append(np.stack([c+w*co,(yf+yb)/2+(yf-yb)/2*s_,(zf+zb)/2+(zf-zb)/2*s_],1))
    R=np.array(R); K=R.copy(); 
    for it in range(2): K[4:-1]=K[4:-1]*.5+(K[3:-2]+K[5:])*.25                # 輪の間をなめらかに
    K[...,0]=(c_:=K[...,0].mean(1,keepdims=True))+(K[...,0]-c_)*(1+PI([.060,.070,.082,.089,.096,.103,.113,.125,.20],[0,0,-1.6,-1.8,-.4,.7,.2,0,0])(np.clip(K[...,1].mean(1),.06,.2))/29.)[:,None]      # くるぶしの張りとその下のくびれ
    ym=K[...,1].mean(1); cs=CubicSpline(np.arange(len(K)),K,axis=0); K=np.concatenate([[K[i]] if i+1==len(K) or i<3 or not .050<ym[i]<.118 else [K[i],cs(i+.5)] for i in range(len(K))])
    R=K; m=len(R); G=np.concatenate([R,R[:,:1]],1); al=np.r_[0,np.cumsum(np.linalg.norm(np.diff(G,axis=0),axis=2).mean(1))]; al=np.r_[-.004,al[1:]-al[1]]; tot=al[-1]+.012; v=.012+.975*(al+.004)/(tot+.004)
    P=G.reshape(-1,3); U=np.stack([np.tile(.01+.98*np.arange(n+1)/n,m),np.repeat(v,n+1)],1); T=[]
    for i in range(m-1):
        for j in range(n): p,q,r,s_=i*(n+1)+j,i*(n+1)+j+1,(i+1)*(n+1)+j,(i+1)*(n+1)+j+1; T+=[(p,q,r),(q,s_,r)]
    tip=np.array([.073,.0145,.1215]); o=len(P); P=np.r_[P,np.tile(tip,(n,1))]; U=np.r_[U,np.stack([.01+.98*(np.arange(n)+.5)/n,np.full(n,.992)],1)]; T+=[((m-1)*(n+1)+j,(m-1)*(n+1)+j+1,o+j) for j in range(n)]; T=tidy(P,T); T=outward(P,T,np.stack([np.full(len(T),.068),np.maximum(P[T].mean(1)[:,1],.02),np.where(P[T].mean(1)[:,1]>.10,-.02,np.clip(P[T].mean(1)[:,2],-.03,.10))],1)); N=vn(P,T,wkey(P)); k=wkey(P)
    top=np.zeros(len(P),bool); top[:2*(n+1)]=1; N[top]=N[top]*[1,0,1]+[0,.02,0]; N/=np.linalg.norm(N,axis=1,keepdims=True); N[:n+1]=N[n+1:2*(n+1)]
    sk=load(); near=Near(sk.P,dense(sk.W)); pp=Parts()
    for sd,sg in((0,1),(1,-1)): Q=P*[sg,1,1]; f=ss(.115,.160,P[:,1])[:,None]; pp.add(Q,N*[sg,1,1],U,T if sg>0 else T[:,::-1],near(Q,12)*(1-f)+LL[sd]*f)
    H=1024; A,Mk=posmap(U,T,np.c_[P,N,np.r_[np.repeat(al,n+1),np.full(n,tot)]],H,H); x,y,z,nx,ny,nz,s_=np.moveaxis(A,-1,0); C=np.ones((H,H,3)); a0=hx('#f4f5f6'); rel=lambda h:np.broadcast_to(hx(h)/a0,C.shape)
    SB=sm(-.022,.014,-nx-np.interp(y,[.012,.06,.08,.10,.13,.18,.235,.255],[1.1,.80,.67,.71,.82,.905,.935,.965]))*Mk
    VB=sm(-.012,.012,-nz-np.interp(y,[.03,.07,.10,.13,.17,.255],[.35,.45,.62,.74,.82,.87]))*sm(-.02,.02,nx+.10)*(y>.03)*Mk      # 横の絵: 後ろの縁の細い影
    fr=nz>-.75; bk=nz<-.55
    def L(X,p,wd,sel,c,o): 
        global_=1-sm(-.0002,.0003,dline(X,y,p,wd,sel&Mk,50)); return mix(C,rel(c),global_*o)
    C=L(z,[(-.0322,.117),(-.0355,.106),(-.0374,.096),(-.0353,.087),(-.0285,.077)],[.0002,.0009,.0011,.0009,.0002],nx>.2,'#6d7086',.95)
    C=L(x,[(.0556,.1045),(.0562,.096),(.0552,.088),(.0527,.0815)],[.0002,.0009,.0014,.0004],nz<-.6,'#a3a7bd',.95); C=L(x,[(.0737,.1020),(.0745,.093),(.0765,.086),(.0808,.0790)],[.0002,.0010,.0011,.0003],nz<-.6,'#a3a7bd',.95)
    C=mix(C,rel('#23232f'),(1-sm(.0016,.0020,s_))*Mk); C=bleed(C,Mk); P,N,U,T,W=pp.out(); M_=np.zeros((H,H,3)); M_[...,0]=1
    return dict(name='socks',P=P,N=N,U=U,T=T,W=sparse(W),tex=to(C),mask=to(M_),shade=(.79,.81,.88),shift=.45,toony=.97,shT=__import__('shade').shift(P,N,U,T,SB,.45,H/tot*.975,VS=[(VB,45,192)]),ol=((.12,.13,.20),2.4),cols=['#f4f5f6'])
