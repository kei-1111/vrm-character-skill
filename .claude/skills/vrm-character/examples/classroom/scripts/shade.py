"""光で動く影: MToon の影の出やすさの絵 (shadingShiftTexture, 線形, scale<0) を作る。
影 = dot(法線,光) + b + scale*絵 が 0 より下。絵が 0 なら自然な影、大きいほど影になりやすい。
SB(0..1): 絵(設定画)で影になっている所。設定画の光(見る側の正面の斜め上)のとき、ちょうどその形の影になり、光が動くと縁から順に変わる"""
import numpy as np
from paint import posmap,bleed,sm
from scipy import ndimage as nd
from PIL import Image
SC=1.6; EL=np.radians(45)
def Ldir(az): a=np.radians(az); return np.array([np.sin(a)*np.cos(EL),np.sin(EL),np.cos(a)*np.cos(EL)])
def dref(N):
    ph=np.degrees(np.arctan2(np.abs(N[...,0]),N[...,2])); q=np.stack([np.abs(N[...,0]),N[...,1],N[...,2]],-1); f=1-sm(50,65,ph); b=sm(120,135,ph); s=1-f-b; return f*(q@Ldir(0))+s*(q@Ldir(45))+b*(q@Ldir(180))
def shift(P,N,U,T,SB,b,ppm,H=1024,g=9.,mx=.35,out=.004,VS=(),HARD=None,ARM=None):
    """ppm: 絵(大きさ H)で 1m が何画素か。g: 縁から 1m 入るごとの影の深さ"""
    H1=1024; H0=SB.shape[0]; k=max(H0//H,1); H=H0//k; ppm=ppm*(H0/H1)
    A,M=posmap(U,T,np.c_[N],H0,H0); n=bleed(A,M); n=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9); n0=dref(n)+b
    S=bleed(SB[...,None].astype(float),M)[...,0]; on=S>.5; di=nd.distance_transform_edt(on); do=nd.distance_transform_edt(~on)      # 島の外は縁の値で埋めてから距離を測る
    q=np.where(on,di-.5,-(do-.5)); q=np.where(np.abs(q)<1,S-.5,q)/ppm; w=1.3/ppm*k
    ph=np.degrees(np.arctan2(np.abs(n[...,0]),n[...,2])); dn=np.maximum(np.maximum(n@Ldir(-12),n@Ldir(12))-n@Ldir(0),0)*(1-sm(50,65,ph))      # 絵の光は左へ12度ずれているので、その分の余裕を影の側だけに足す
    v=np.where(q>0,np.minimum(n0,-(.05*np.minimum(q/w,1)+np.minimum(q*g,mx))-dn*np.minimum(q/w,1)),np.minimum(n0,np.minimum(-q/w*.05,1)+np.maximum(-q-w,0)/out*np.maximum(n0,.02))); t=n0-v; na=np.stack([np.abs(n[...,0]),n[...,1],n[...,2]],-1)
    for S_,ad,al in VS:      # 片方の向きの光の時だけ影になる所 (絵の横向きで後ろの縁に付く細い影など)
        S_=bleed(S_[...,None].astype(float),M)[...,0]; o_=S_>.5; q=np.where(o_,nd.distance_transform_edt(o_)-.5,-(nd.distance_transform_edt(~o_)-.5)); q=np.where(np.abs(q)<1,S_-.5,q)/ppm
        dd,dl=na@Ldir(ad)+b,na@Ldir(al)+b; ins=np.minimum(.05*np.minimum(q/w,1)+np.minimum(q*g,mx),np.maximum(.5*(dl-dd),0)); t=np.where((q>0)&(dl-dd>.13),np.maximum(t,dd+ins),t)
    if ARM is not None:      # 33周目: 腕の下側(腕を下ろすと体の側になる面)は、下を向くほど影になりやすくする。影と光の境目が1本になり、影の中に細い明るい筋が残らない
        wa,ed=ARM; u=-n[...,1]; ta=np.maximum(.38*sm(.10,.50,u),np.where(u>ed,np.minimum(n0+(u-ed)*6,.95),0)); t=t*(1-wa)+ta*wa
    if HARD is not None: HARD,dk=HARD; HARD=np.where(np.abs(dk)<.004,0,HARD); ta=n0+np.clip(dk/.0002,-6,6)*.05; t=np.where(np.abs(dk)<.004,np.where(np.abs(dk)<.0012,ta,np.where(dk>0,np.maximum(t,ta),np.minimum(t,ta))),t)      # 首の影の縁は、距離に比例させて段をなくす
    t=np.clip(t/SC,0,1)
    if k>1: t=t.reshape(H,k,H,k).mean((1,3))
    t=t if HARD is None else np.maximum(t,HARD); return Image.fromarray((t*255+.5).astype(np.uint8),'L'),-SC
JT=.36
def jaw(f,b=.75):
    """あごのふち(あごの裏の帯を1点で使う三角形)にも、頬と同じ影の出やすさを持たせる。持たせないと、頬との継ぎ目がぎざぎざの明るい面になる(アプリの画面で見つかった)。f.U の v を .205(影なし)から .155 へ動かす"""
    n=f.N; d=np.max([n[:,1]*np.sin(e)-n[:,2]*np.cos(e) for e in np.radians([15,25,35,45,52])],0); w=sm(.22,.42,n[:,2]); t=np.maximum((b-np.clip(-.08-d,-.1,b))*w-.16*sm(.04,-.40,n[:,1]),0)/SC; q=(np.abs(f.U[:,0]-.514)<.010)&(np.abs(f.U[:,1]-.205)<.0004)&(f.P[:,2]>.02); f.U[q,1]=.205-.05*np.clip(t[q]/JT,0,1); print('あごのふち',q.sum(),t[q].max())
def under(H):
    """あごの裏の影: あごの裏だけが使う細い帯(face.py の us)の、ふち(v=.225)より内側を影にする"""
    yy,xx=np.mgrid[:H,:H]; u=(xx+.5)/H; v=(yy+.5)/H; return (v>.225)*(u<.524)*(u>.500)*(v<.300)*1.
def face(P,N,U,T,b=.75,H=1024):
    """顔: 後ろからの光で、口もとだけがまだらに暗くならないよう、前を向いた面がまとめて影に入るようにする。ふち(横を向いた面)は明るく残る"""
    A,M=posmap(U,T,np.c_[N],H,H); n=bleed(A,M); n=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9); d=np.max([n[...,1]*np.sin(e)-n[...,2]*np.cos(e) for e in np.radians([15,25,35,45,52])],0)
    s=np.clip(-.08-d,-.1,b); w=sm(.22,.42,n[...,2]); t=np.maximum((b-s)*w-.16*sm(.04,-.40,n[...,1]),0)/SC; yy,xx=np.mgrid[:H,:H]; u_=(xx+.5)/H; v_=(yy+.5)/H; j_=(u_>.500)&(u_<.524)&(v_<.3)&(v_>.145); t[j_]=np.clip((.205-v_[j_])/.05,0,1)*JT; t=np.maximum(t,under(H))      # あごの裏は、あおむいた時もいつも影にする
    return Image.fromarray((np.clip(nd.gaussian_filter(t,1.5),0,1)*255+.5).astype(np.uint8),'L'),-SC
