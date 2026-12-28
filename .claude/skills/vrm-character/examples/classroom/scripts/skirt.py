"""プリーツスカート(16ひだ, 丸の集まりの雲, 揺れ骨の鎖10本)
ひだ: 正面と背面の中央がいちばん上に重なり、外へ行くほど下にもぐる。線と影は絵(テクスチャ)に描き、輪郭線はすそと外側だけ。"""
from soup import *
#      高さ  半幅   後ろz   前z  (三面図の輪郭線の外側を読んだ値)
_T=np.array([(.890,.1130,-.0721,.1044),(.875,.1199,-.0803,.1079),(.860,.1263,-.0876,.1112),(.845,.1323,-.0950,.1144),(.830,.1380,-.1018,.1176),(.815,.1430,-.1076,.1203),(.800,.1476,-.1129,.1228),(.785,.1521,-.1176,.1253),(.770,.1563,-.1213,.1277),(.755,.1599,-.1247,.1300),(.740,.1635,-.1276,.1323),(.725,.1671,-.1305,.1344),(.710,.1704,-.1335,.1365),(.695,.1737,-.1366,.1385),(.680,.1769,-.1396,.1404),(.665,.1799,-.1428,.1423),(.650,.1829,-.1460,.1442),(.635,.1860,-.1492,.1461),(.620,.1889,-.1524,.1479),(.605,.1916,-.1556,.1498),(.590,.1943,-.1588,.1515),(.575,.1969,-.1620,.1532),(.540,.2026,-.1692,.1572),(.530,.2042,-.1713,.1584)])
DEP=lambda y:np.interp(y,[.545,.64,.76,.885,.9035,.9050],[.0032,.0029,.0021,.0014,.0008,0])   # ひだの段の深さ
_o=.0022+DEP(_T[:,0])*.45; _wd=.0011*np.interp(_T[:,0],[.72,.83],[1,.3])   # 横のひだを奥へ引いた分だけ広げる
TBL=np.r_[[(.9515,.1068,-.0660,.0900),(.9040,.1085,-.0672,.1000)],np.c_[_T[:,0],_T[:,1]-_o+_wd,_T[:,2]+_o,_T[:,3]-_o]]; fT=PI(TBL[::-1,0],TBL[::-1,1:]); _tb=TBL-np.r_[np.zeros((2,4)),np.c_[0*_wd,_wd,0*_wd,0*_wd]]; fT0=PI(_tb[::-1,0],_tb[::-1,1:]); PX,QZ=1.65,2.7      # 断面の形 |x|^PX+|z|^QZ=1: 横は平らに、前後は丸く(横から前後のひだの線が端に寄りすぎないように)
_g=np.linspace(0,np.pi/2,3000)
def _solve(s,c):
    r=np.ones_like(s)*.95
    for _ in range(30): f=(r*s)**PX+(r*c)**QZ-1; r=np.clip(r-f/np.maximum(PX*(r*s)**PX/r+QZ*(r*c)**QZ/r,1e-9),.5,1.2)
    return r
_gr=_solve(np.sin(_g),np.cos(_g)); CAP=float(np.interp(.182,_gr*np.sin(_g),_gr*np.cos(_g)))+.002   # 前後のまん中のひだは平らな1枚(横から見た時に端に線が重ならない)
def capz(w,cap=True): return np.sign(w)*np.minimum(np.abs(w),CAP)/CAP if cap else w
RAD=lambda phi:np.interp(np.arcsin(np.clip(np.abs(np.sin(phi)),0,1)),_g,_gr)
def pt(phi,y,dr=0.,cap=True):
    """phi: 0=正面, +=キャラの右(正面の絵で左)"""
    t=fT(np.clip(y,.530,.9515)); a=t[...,0]; zc=(t[...,1]+t[...,2])/2; b=(t[...,2]-t[...,1])/2; c,s=np.cos(phi),np.sin(phi); r=RAD(phi); return np.stack([-(a+dr)*r*s,y+0*phi,zc+(b+dr)*capz(r*c,cap)],-1)
def ptbone(phi,y):
    """揺れ骨の位置(断面の形を変えても骨は動かさない)"""
    t=fT0(y); a=t[...,0]; zc=(t[...,1]+t[...,2])/2; b=(t[...,2]-t[...,1])/2; c,s=np.cos(phi),np.sin(phi); r=(np.abs(s)**2.15+np.abs(c)**2.15)**(-1/2.15); return np.stack([-a*r*s,y+0*phi,zc+b*r*c],-1)
def nr(phi,y=.65):
    """なめらかな筒の外向き(水平)"""
    e=1e-3; d=pt(phi+e,np.full(np.shape(phi),y),0.,False)-pt(phi-e,np.full(np.shape(phi),y),0.,False); n=np.stack([d[...,2],0*d[...,0],-d[...,0]],-1); return n/np.linalg.norm(n,axis=-1,keepdims=True)*np.sign((n*np.stack([-np.sin(phi),0*phi,np.cos(phi)],-1)).sum(-1,keepdims=True))
# ひだの境目(正面からの角度): 絵の線の位置 x/半幅 から
def _ph(t,front=True):
    return np.interp(t,_gr*np.sin(_g),_g) if front else np.interp(-t,-_gr*np.cos(_g),_g)
_b=[_ph(.182),_ph(.505),_ph(.815),_ph(.155,False)]
BD=np.sort(np.array([v%(2*np.pi) for b in _b for v in(b,-b,np.pi-b,np.pi+b)])); BD=BD[BD>0]                 # 16本
def upper(b):
    """境目 b で上に重なる側: +1=角度が大きい側, -1=小さい側"""
    q=b%np.pi; q=q if q<np.pi/2 else q-np.pi; s=np.sign(q); return (1 if s>0 else -1) if abs(q)>_ph(.95) else (-1 if s>0 else 1)
UPS=np.array([upper(b) for b in BD])      # 絵(線と影)での重なり
GUP=UPS*np.array([-1 if min(abs((b+np.pi)%(2*np.pi)-np.pi),np.pi-abs((b+np.pi)%(2*np.pi)-np.pi))>_ph(.95) else 1 for b in BD])   # 立体の重なり: 横のまん中のひだは奥に置き、正面から線が二重に見えないようにする
# 境目の線の位置(cm): 絵の正面と後ろは画面の横(中央からの距離)、横の絵は奥行き z。線の中心を読んだ値
_LY=np.array([54,56,58,60,62,64,66,68,70,72,74,76,78,80,82,84,86,88.5])
_LN={('f',1):[(1.97,2.25,2.49,2.70,2.85,3.0,3.09,3.18,3.24,3.33,3.36,3.42,3.45,3.51,3.57,3.59,3.62,3.62),(6.0,6.49,6.91,7.29,7.62,7.95,8.19,8.40,8.58,8.76,8.93,9.08,9.23,9.35,9.50,9.62,9.71,9.76),(9.1,9.98,10.70,11.29,11.87,12.34,12.75,13.08,13.44,13.74,14.07,14.33,14.63,14.90,15.17,15.41,15.59,15.7)],
 ('f',-1):[(1.87,2.10,2.28,2.46,2.61,2.76,2.88,3.03,3.09,3.18,3.24,3.30,3.36,3.42,3.45,3.51,3.54,3.56),(5.9,6.43,6.85,7.20,7.50,7.77,8.04,8.28,8.49,8.67,8.88,9.02,9.20,9.35,9.53,9.65,9.77,9.84),(9.17,10.04,10.67,11.26,11.80,12.3,12.65,13.02,13.32,13.62,13.92,14.25,14.51,14.81,15.08,15.29,15.47,15.6)],
 ('b',-1):[(2.0,2.34,2.58,2.76,2.94,3.08,3.18,3.27,3.33,3.39,3.45,3.48,3.51,3.53,3.57,3.57,3.59,3.6),(5.9,6.49,6.97,7.38,7.74,8.08,8.37,8.58,8.76,8.93,9.11,9.23,9.38,9.5,9.59,9.68,9.74,9.79),(9.15,10.04,10.75,11.41,11.98,12.49,12.9,13.26,13.56,13.89,14.16,14.45,14.72,14.96,15.23,15.44,15.62,15.75)],
 ('b',1):[(1.85,2.07,2.25,2.43,2.61,2.76,2.87,3.0,3.06,3.15,3.21,3.27,3.32,3.39,3.45,3.48,3.51,3.53),(5.8,6.37,6.79,7.2,7.53,7.83,8.1,8.34,8.55,8.73,8.91,9.05,9.23,9.35,9.5,9.65,9.74,9.82),(9.1,9.98,10.67,11.26,11.77,12.2,12.6,12.99,13.32,13.65,13.95,14.22,14.51,14.75,15.02,15.26,15.44,15.57)]}
_LS=[(3.09,3.07,3.06,3.06,3.06,3.06,3.06,3.06,3.0,2.97,2.91,2.88,2.82,2.79,2.76,2.73,2.70,2.66),(-.28,-.73,-1.09,-1.45,-1.72,-1.98,-2.22,-2.4,-2.52,-2.64,-2.7,-2.76,-2.82,-2.85,-2.88,-2.91,-2.91,-2.91)]
def _iv(t,side=False):
    """半幅に対する割合 -> 中央からの角度 (side: 横の中央から)"""
    return np.sign(t)*(np.pi/2-np.interp(-np.abs(t),-_gr*np.cos(_g),_g) if side else np.interp(np.abs(t),_gr*np.sin(_g),_g))
def imgphi(v,x,y):
    """絵の点(cm) -> 角度。v: f 正面 / b 後ろ (x=画面の横) / s 横 (x=奥行き)"""
    x,y=np.asarray(x,float),np.asarray(y,float); t=fT(np.clip(y/100,.530,.9515)); a=t[...,0]+.0012; zc=(t[...,1]+t[...,2])/2; b=(t[...,2]-t[...,1])/2+.0012; return _iv(np.clip(-x/100/a,-1,1)) if v=='f' else (np.pi-_iv(np.clip(x/100/a,-1,1)) if v=='b' else np.pi/2-_iv(np.clip((x/100-zc)/b,-1,1)*CAP,True))
def _line(b):
    """境目 b の角度を高さの関数で返す"""
    q=(b+np.pi)%(2*np.pi)-np.pi; k=int(np.argmin(np.abs(np.array(_b)-min(abs(q),np.pi-abs(q))))); sg=1 if q>0 else -1; yy=_LY[::-1]
    if k==3: f=imgphi('s',np.array(_LS[0 if abs(q)<np.pi/2 else 1])+(.11 if abs(q)<np.pi/2 else -.11),yy)*sg
    else: v='f' if abs(q)<np.pi/2 else 'b'; f=imgphi(v,(-sg if v=='f' else sg)*(np.array(_LN[v,sg][k])+.11),yy)
    f=(f-b+np.pi)%(2*np.pi)-np.pi+b; g=PI(_LY/100,f[::-1]); return lambda y:g(np.clip(y,.54,.885)),k
LIN=[_line(b) for b in BD]
# すその高さ(cm)。ひだごとに [中央寄りの端, まん中, 外の端]: 正面と後ろの中央が低く、横が少し高い弧
_HM=float(__import__('os').environ.get('HMF','.75'))      # 27周目: すそを平らに近づける(絵の弧は、少し上から見た遠近の弧。前後の絵と横の絵で逆向きになるので、立体では平らが正しい)
_HF=lambda v:tuple(a+(54.75-a)*_HM for a in v)
HEMT={k:_HF(v) for k,v in dict(c=(54.25,54.02,54.25),p1=(54.47,54.42,54.68),p2=(55.08,55.12,55.36),p3=(55.62,55.66,55.74),s=(55.80,55.74,55.80)).items()}
# 30周目: すそを一直線にせず、ひだ1枚ずつ下へふくらませ、となりとの間に段を付ける。前と後ろの中央を少し低く、横のまん中もとなりより少し低くして、どの向きの絵の弧にも控えめに寄せる
HEMT=dict(c=(54.28,54.14,54.28),p1=(54.52,54.44,54.56),p2=(54.84,54.75,54.86),p3=(55.00,54.90,54.97),s=(54.93,54.80,54.93))
HEMB=HEMT
def hemy(i,r):
    """ひだ i (境目 i と i+1 の間) の中の割合 r での高さ(m)"""
    m=i%8; t=np.array((HEMB if 3<=i<=9 else HEMT)[('p2','p3','s','p3','p2','p1','c','p1')[m]]); t=t[::-1] if m in(3,4,5) else t; r=np.asarray(r,float); a,c,b=t; return (a*(1-r)*(1-2*r)+4*c*r*(1-r)+b*r*(2*r-1))/100
YB=.70; HB=.550
def yrow(Y,h): return np.where(Y>=YB,Y,YB-(YB-Y)/(YB-HB)*(YB-h))
# ---- 雲
_sq=np.linspace(-np.pi*1.5,np.pi*1.5,6001); _sp=pt(_sq,np.full(6001,.61)); _sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(_sp,axis=0),axis=1))]; _sl-=np.interp(0,_sq,_sl); arc=lambda f:np.interp(f,_sq,_sl); CIR=arc(np.pi)-arc(-np.pi)
def arc_(f): return arc(np.mod(f+np.pi,2*np.pi)-np.pi)+np.floor((np.asarray(f)+np.pi)/(2*np.pi))*CIR
# 雲の形: 絵から読んだ点(cm)。1つの丸ごとに区切り、区切りの角はとがらせる。正面(f)と後ろ(b)は画面の横と高さ, 横(d)は角度と高さ
CLD=dict(
 fl=('f',[[(-16.55,67.7),(-16.2,68.35),(-15.65,68.95),(-14.9,69.1),(-14.3,68.9),(-13.95,68.55)],[(-13.95,68.55),(-13.2,68.3),(-12.5,67.6),(-11.95,66.7),(-11.7,65.9),(-11.8,65.2)],[(-11.8,65.2),(-11.35,64.8),(-11.15,64.3),(-11.2,63.7),(-11.55,63.3)],[(-11.55,63.3),(-11.3,63.1),(-11.05,63.05)],
  [(-11.05,63.05),(-10.2,63.25),(-9.3,63.15),(-8.4,62.6),(-7.75,61.8),(-7.4,60.9),(-7.55,60.05)],[(-7.55,60.05),(-6.9,60.3),(-6.2,60.25),(-5.55,59.8),(-5.2,59.3),(-5.1,58.8)],[(-5.1,58.8),(-4.6,58.85),(-4.1,58.6),(-3.85,58.5)],[(-3.85,58.5),(-3.6,58.65),(-3.2,58.55),(-2.7,58.3),(-2.3,57.95)],[(-2.3,57.95),(-1.8,57.85),(-1.3,57.75),(-.85,57.55)],
  [(-.85,57.55),(-1.6,57.4),(-2.6,57.2),(-3.4,57.2),(-4.2,57.3),(-5,57.25),(-5.6,57.35),(-6.1,57.6),(-6.45,57.7)],[(-6.45,57.7),(-6.9,57.45),(-7.4,57.3),(-8.2,57.4),(-9.2,57.45),(-9.7,57.6),(-10.6,57.85),(-12,58.05),(-13,58.05),(-14,58.25),(-15,58.45),(-15.6,58.7),(-17,59.0),(-17.9,59.1)]]),
 fs=('f',[[(3.1,63.05),(3.6,63.2),(4.2,63.6),(4.35,63.9)],[(4.35,63.9),(4.9,64.1),(5.45,64.15)],[(5.45,64.15),(5.9,64.75),(6.5,65.25),(7.1,65.45),(7.7,65.25),(8.15,64.85),(8.4,64.45)],[(8.4,64.45),(8.85,64.4),(9.15,64.1),(9.3,63.7)],[(9.3,63.7),(9.0,63.3),(8.3,63.1),(7.8,63.05),(7.3,62.8),(6.6,62.7),(6,62.8),(5.4,62.85),(4.8,62.75),(4.2,62.85),(3.6,62.8),(3.1,63.05)]]),
 fr=('f',[[(4.75,58.05),(5.3,58.35),(5.9,58.7),(6.05,58.85)],[(6.05,58.85),(6.6,59.2),(7.2,59.4),(7.65,59.3)],[(7.65,59.3),(7.7,60.3),(8.1,61.2),(8.7,61.85),(9.3,62.15),(9.6,62.3)],[(9.6,62.3),(10.1,62.7),(10.9,62.95),(11.6,62.85),(11.9,62.75)],[(11.9,62.75),(11.95,63.4),(12.15,63.9),(12.45,64.25)],[(12.45,64.25),(12.35,64.9),(12.6,65.6),(13.1,66.15),(13.7,66.5),(14.1,66.65)],[(14.1,66.65),(14.4,66.85),(14.8,67.0)],[(14.8,67.0),(14.8,67.9),(15.1,68.7),(15.7,69.3),(16.4,69.6)],
  [(17.9,59.1),(17.3,59.05),(16,58.9),(15.2,58.65),(14.4,58.5)],[(14.4,58.5),(13.9,58.2),(13.2,58.0),(12,58),(10.4,57.9),(9.7,57.7),(8.7,57.5),(7.9,57.5),(7.2,57.75),(6.3,57.65),(5.5,57.8),(4.75,58.05)]]),
 bl=('b',[[(-16.65,67.85),(-16.4,68.5),(-15.9,68.9),(-15.2,69.05),(-14.6,68.8),(-14.15,68.3)],[(-14.15,68.3),(-13.6,67.9),(-13.15,67.2),(-12.85,66.3),(-12.9,65.25)],[(-12.9,65.25),(-12.5,64.8),(-12.35,64.2),(-12.45,63.7),(-12.75,63.35)],[(-12.75,63.35),(-12.4,63.1),(-12.15,63.05)],[(-12.15,63.05),(-11.3,63.3),(-10.5,63.25),(-9.5,62.85),(-8.8,62.1),(-8.35,61.2),(-8.4,60.1)],[(-8.4,60.1),(-7.7,60.25),(-6.95,60.0),(-6.35,59.5),(-6.05,58.7)],[(-6.05,58.7),(-5.3,58.75),(-4.7,58.55),(-4.2,58.2),(-4.0,58.05)],[(-4,58.05),(-3.3,57.95),(-2.4,57.6)],
  [(-2.4,57.6),(-3.2,57.4),(-4.2,57.3),(-5.5,57.2),(-6.3,57.25),(-6.9,57.5),(-7.35,57.75)],[(-7.35,57.75),(-7.8,57.45),(-8.4,57.35),(-9.4,57.5),(-9.9,57.7),(-11,57.85),(-12.4,58.05),(-14,58.1),(-14.6,58.35),(-15.4,58.6),(-17,59),(-17.9,59.1)]]),
 bs=('b',[[(2.0,63.05),(2.6,63.4),(3.2,63.65),(3.6,64.0)],[(3.6,64.0),(4.0,64.2),(4.5,64.15)],[(4.5,64.15),(4.9,64.8),(5.5,65.25),(6.1,65.4),(6.8,65.15),(7.25,64.6),(7.4,64.4)],[(7.4,64.4),(7.8,64.3),(8.0,64.15),(8.8,64.0)],[(8.8,64.0),(8.2,63.7),(7.6,63.2),(7.0,63.05),(6.4,63),(6,62.75),(5.4,62.7),(4.6,62.85),(4,62.9),(3.2,62.8),(2.6,62.75),(2,63.05)]]),
 br=('b',[[(3.95,58.05),(4.7,58.3),(5.4,58.6),(5.55,58.7)],[(5.55,58.7),(6,59.2),(6.6,59.4),(7.25,59.25)],[(7.25,59.25),(7.3,60.2),(7.7,61.1),(8.4,61.8),(9.2,62.3)],[(9.2,62.3),(9.9,62.7),(10.7,62.95),(11.65,62.85)],[(11.65,62.85),(11.75,63.6),(12.1,64.1),(12.2,64.3)],[(12.2,64.3),(12.2,65),(12.5,65.7),(13,66.2),(13.6,66.5),(14.1,66.65)],[(14.1,66.65),(14.5,66.95),(14.75,67)],[(14.75,67),(14.75,67.9),(15.1,68.8),(15.6,69.25),(16.1,69.1),(16.45,68.4)],
  [(17.9,59.1),(17.3,59.05),(16,58.9),(15.2,58.7),(14.3,58.55)],[(14.3,58.55),(13.8,58.2),(13,58),(11.6,57.95),(10.2,57.9),(9.6,57.6),(8.4,57.55),(7.5,57.5),(6.8,57.7),(6,57.65),(5,57.75),(3.95,58.05)]]))
# 横(右も左も同じ形): 前の雲のつづきと、後ろの雲のつづき
_SB=[(88,58.6),(84,58.85),(80,58.9),(75,59.1),(70,59.0),(62,58.95)]
def _side(top): return top+[[(77.3,65.4),(79.3,65.7),(82,65.5),(84.2,64.9)],[(84.2,64.9),(86.5,64.85),(88.3,64.2)],[(88.3,64.2),(91,63.75),(94.8,63.1)],[(94.8,63.1),(92.5,62.6),(90.5,62.45),(89,62.5)],[(89,62.5),(87,62.15),(85,62.05),(82.5,62.1),(80,62.0)],[(80,62.0),(78.4,60.2),(78.4,58.3)],[(78.4,58.3),(76,58.45),(72,58.95),(66,59.15),(62.5,59.1),(59,58.98)]]
SDF=dict(r=_side([[(60,67.0),(66,67.75),(71,67.75),(75.3,67.1),(77.3,65.4)]]),l=_side([[(61,68.8),(65,69.5),(69.5,69.5),(74,68.7),(77.2,67.2),(77.3,65.4)]]))
SDB=[[(57,67.0),(62,68.9),(66,69.0),(70,68.2),(73,66.6),(72.6,64.8)],[(72.6,64.8),(74.6,64.3),(75.4,63.2),(74.6,62.1)],[(74.6,62.1),(76.2,61.9),(77.4,61.2),(77.6,60.3)],[(77.6,60.3),(79.6,60.2),(81.6,59.6),(83,58.9)],[(83,58.9),(85,58.85),(87,58.45),(88.3,58.05)],[(88.3,58.05),(89.8,58.0),(92.5,57.65)],[(92.5,57.65),(88,57.5),(84,57.55),(80,57.7),(76,58.05),(72,58.75),(68,59.1),(62.5,59.1),(59,58.98),(57,58.85)]]
# 二段目(うすい青)の上の線
CL2=[('f',[[(-9.0,57.0),(-9.6,58.1),(-10.2,58.5),(-10.8,58.65)],[(-10.8,58.65),(-11,59.25),(-11.6,59.8),(-12.2,60.0),(-12.75,60.05)],[(-12.75,60.05),(-12.7,60.7),(-13.3,61.4),(-14.2,61.9),(-15,61.85),(-15.45,62.0)],[(-15.45,62.0),(-15.5,62.7),(-15.8,63.15),(-16.3,63.3)]]),
 ('f',[[(9.0,57.0),(9.8,58.15),(10.7,58.5)],[(10.7,58.5),(11.2,59.2),(11.9,59.7),(12.75,60.0)],[(12.75,60.0),(12.9,60.8),(13.4,61.35),(14.1,61.65),(15.1,61.75)],[(15.1,61.75),(15.8,62.0),(16.2,62.75)],[(16.2,62.75),(16.6,62.9),(16.5,63.4)]]),
 ('b',[[(-9.0,57.0),(-10,58.05),(-10.8,58.4)],[(-10.8,58.4),(-11.2,59),(-12,59.7),(-12.8,60),(-13.35,60.1)],[(-13.35,60.1),(-13.5,61),(-14,61.6),(-14.9,61.9),(-15.3,62.2)],[(-15.3,62.2),(-15.5,62.8),(-16,63.2),(-16.5,63.3)]]),
 ('b',[[(9.0,57.0),(9.8,58.0),(10.8,58.45)],[(10.8,58.45),(11.3,59.1),(11.9,59.7),(12.6,60)],[(12.6,60),(12.7,60.8),(13.3,61.4),(14.2,61.6),(15,61.7)],[(15,61.7),(15.9,62.1),(16.3,62.7)]])]
_T2F=[[(56.5,62.6),(59.5,63.9),(63.5,64.8),(67.5,64.8),(71.5,64.0),(74,62.6)],[(74,62.6),(77.5,62.7),(79,62.3),(80.5,61.6)]]; _T2B=[[(54,61.8),(58,63.4),(61.5,63.8),(64.8,63.0),(66,61.6)],[(66,61.6),(68.5,61.2),(71,60.3)],[(71,60.3),(74,60.0),(77,59.3),(79,58.6)]]
def cloudmap(k=6):
    """(白+二段目, 二段目) を k 画素/mm で描く。横=前中央からの道のり, 縦=高さ .555〜.705"""
    y1=.705; W=int(CIR*1000*k); H=int(150*k); per=CIR*1000*k; X=lambda f:(arc(f)+CIR/2)*1000*k; Yp=lambda y:(y1*100-np.asarray(y,float))*10*k
    def cur(v,segs,lo=None):
        """区切りごとになめらかな曲線にして、角度と高さの点列にする"""
        q=np.concatenate([spl(np.array(g_,float),40) for g_ in segs]); f=imgphi(v,q[:,0],q[:,1]) if v in'fb' else np.radians(q[:,0])
        return np.stack([f,q[:,1]],1)
    def fill(m,q):
        for o in(-per,0,per): cv2.fillPoly(m,[np.round((np.stack([X(q[:,0]),Yp(q[:,1])],1)+[o,0])*16).astype(np.int32)],255,cv2.LINE_AA,4)
    A=np.zeros((H,W),np.uint8); B=A.copy()
    for v,segs in CLD.values(): fill(A,cur(v,segs))
    for sg,k_ in((1,'r'),(-1,'l')): fill(A,cur('d',SDF[k_])*[sg,1]); q=cur('d',SDB); fill(A,np.stack([sg*(np.pi-q[:,0]),q[:,1]],1))
    for v,segs in CL2: q=cur(v,segs); fill(B,np.r_[q,[[q[-1,0],56.]],[[q[0,0],56.]]])
    for sg in(1,-1):
        for S_,bk in((_T2F,0),(_T2B,1)): q=cur('d',S_); q=np.r_[q,[[q[-1,0],56.]],[[q[0,0],56.]]]; fill(B,np.stack([sg*(np.pi-q[:,0]) if bk else sg*q[:,0],q[:,1]],1))
    h_=nd.binary_fill_holes(A>100)&(A<=100); A=np.where(nd.binary_dilation(h_,iterations=3),255,A).astype(np.uint8)
    return A,np.minimum(A,B)
# ひだの線: 上の線の終わり, 下の線の始まり (高さ m)。(正面/後ろ, 向き)ごとに 中央から3本。横は中央の2本
_E={('f',1):[(.780,.776),(.799,.794),(.797,.792)],('f',-1):[(.753,.755),(.768,.784),(.778,.765)],('b',-1):[(.777,.756),(.785,.777),(.789,.793)],('b',1):[(.776,.756),(.787,.775),(.789,.762)],'s':[(.779,.774),(.804,.795)]}
def ends(b):
    q=(b+np.pi)%(2*np.pi)-np.pi; k=_line(b)[1]; f=abs(q)<np.pi/2; return _E['s'][0 if f else 1] if k==3 else _E['f' if f else 'b',1 if q>0 else -1][k]
_SW=[(.0160,.0100,.0060,.0030),(.0152,.0122,.0068,.0042),(.0200,.0152,.0100,.0058),(.0140,.0090,.0050,.0035)]   # 線のとなりの影の幅(高さ .545,.62,.66,.70)
VR=np.array([.9515,.860,.700,HB]); VV=np.array([0,.19,.38,1.])          # 絵の縦の割り当て: 雲のある下の方を細かく
SHD=np.array([.715,.735,.795])
CHS=[('F',0),('FR',42),('RF',72),('R',105),('BR',140),('B',180),('BL',220),('L',255),('LF',288),('FL',318)]   # 揺れ骨の鎖の向き(度)
AIM={'F':(('left',.15),('right',.15)),'FL':(('left',.30),),'FR':(('right',.30),),'LF':(('left',.25),),'RF':(('right',.25),),'L':(('left',.15),),'R':(('right',.15),)}   # 補助の骨が太ももに付いていく割合。主役は下の THW で、これが動かないアプリでも突き抜けない
# 布が左の太ももの骨に直接付いていく割合(%)。行: 角度 0度(正面)から左へ 10度ごと(正面をまたいだ右側は 0), 列: 高さの節(すそ -> 腰)。
# 座る・歩く・走る・足を上げる姿で、布の表が太ももの肉の外に出るように最小二乗で合わせた値。右は左右をひっくり返して使う
THY=np.array([.545,.575,.605,.640,.675,.710,.745,.780,.815,.850])
THW=np.zeros((36,9)); THW[:19]=np.array([[37,36,36,34,29,22,16,12,9],[69,70,70,67,61,50,39,29,18],[82,83,83,82,78,72,60,43,25],[81,82,83,82,80,77,69,50,29],
 [76,78,79,79,77,73,66,50,31],[65,66,68,69,68,65,58,47,32],[53,54,55,55,54,51,45,37,27],[45,48,48,47,44,38,32,25,18],
 [40,43,44,43,38,30,22,15,10],[35,39,41,40,34,24,16,9,3],[30,33,35,34,28,20,11,5,0],[26,28,28,26,22,15,9,4,0],
 [24,25,25,22,18,12,7,3,0],[23,23,23,20,16,11,7,3,1],[22,23,23,21,17,11,7,4,1],[22,22,22,21,17,11,6,3,1],
 [21,19,18,16,13,8,5,3,1],[14,12,11,9,7,5,3,2,1],[6,5,4,3,2,2,1,1,0]])/100
def thigh(ph,y):
    """太ももへの直接の重み。角度は一周つながる3次、高さは2次(腰の側で 0 に消える)のなめらかな曲面"""
    u=(np.asarray(ph,float)%(2*np.pi))/(2*np.pi)*36; i=np.floor(u).astype(int); t=u-i; B=np.stack([(1-t)**3,3*t**3-6*t**2+4,-3*t**3+3*t**2+3*t+1,t**3],1)/6; q=np.arange(len(u)); A=np.zeros((len(u),36))
    for k in range(4): np.add.at(A,(q,(i+k-1)%36),B[:,k])
    kn=np.r_[[THY[0]]*3,THY[1:-1],[THY[-1]]*3]; x=np.clip(y,THY[0],THY[-1]-1e-9)[:,None]; C=((x>=kn[:-1])&(x<kn[1:]))*1.
    for d in(1,2):
        a=kn[d:-1]-kn[:-d-1]; b=kn[d+1:]-kn[1:-d]; C=np.where(a>0,(x-kn[:-d-1])/np.where(a>0,a,1),0)*C[:,:-1]+np.where(b>0,(kn[d+1:]-x)/np.where(b>0,b,1),0)*C[:,1:]
    return np.einsum('va,ab,vb->v',A,THW,C[:,:9])*(np.asarray(y)<THY[-1])
def few(W,keep):
    """骨を1点4本までに減らす。太もも(keep)の重みはそのまま残し、残りの骨だけ小さい方をなめらかに消す(いきなり切ると布に折れ目が出る)"""
    o=np.setdiff1d(np.arange(W.shape[1]),keep); X=W[:,o]; n=4-(W[:,keep]>1e-6).sum(1); t=X.sum(1,keepdims=True); Y=np.maximum(X+np.sort(-X,1)[np.arange(len(X)),n][:,None],0); W=W.copy(); W[:,o]=Y*t/np.maximum(Y.sum(1,keepdims=True),1e-12); return W
def skirt():
    sk=load(); near=Near(sk.P,dense(sk.W)); pp=Parts(); WG=.0024
    # 横の並び: ひだ16枚 × 9列。境目では [上の縁, 段の底] が別の点
    bs=np.r_[BD[1:],BD[:2]+2*np.pi]; up_=np.r_[UPS[1:],UPS[:2]]; gu_=np.r_[GUP[1:],GUP[:2]]; TH=[];PR=[];SS=[];PN=[]; s=0.; HALF=0
    side=lambda i,right:1. if (up_[i]==1)==right else -1.; gside=lambda i,right:1. if (gu_[i]==1)==right else -1.
    for i in range(16):
        a,b=bs[i],bs[i+1]; L=float(arc_(b)-arc_(a)); r=np.array([0,.0014/L,.0040/L,.015/L,.5,1-.015/L,1-.0040/L,1-.0014/L,1.]); p0,p1=side(i,True),side(i+1,False); g0,g1=gside(i,True),gside(i+1,False)
        if i==8: HALF=len(TH)
        PN.append((s,s+L,p0,p1,i)); TH+=list(a+(b-a)*r); PR+=list(g0+(g1-g0)*r); SS+=list(s+L*r); s+=L+WG
    TH.append(bs[16]);PR.append(gside(16,True));SS.append(s); th=np.array(TH);pr=np.array(PR);SS=np.array(SS); m=len(th)
    ed=np.array([min(abs(x-q) for a,b,*_ in PN for q in(a,b)) if k<m-1 else 0. for k,x in enumerate(SS)]); RR=np.array([(x-PN[min(k//9,15)][0])/(PN[min(k//9,15)][1]-PN[min(k//9,15)][0]) if k<m-1 else 0. for k,x in enumerate(SS)])
    hm=np.array([hemy(k//9,RR[k]) for k in range(m)])+np.where(pr>0,.0009,.0)*np.clip(1-ed/.0042,0,1)**2
    LI=LIN[1:]+LIN[:2]                                            # 境目ごとの角度(高さの関数)
    def TH_(y):
        """高さ y(列ごと m) での各列の角度"""
        y=np.broadcast_to(y,(m,)); bb=np.stack([LI[i][0](y)+(2*np.pi if i>14 else 0) for i in range(17)]); k=np.arange(m)//9; k2=np.minimum(k,15); v=bb[k2,np.arange(m)]*(1-RR)+bb[k2+1,np.arange(m)]*RR; v[-1]=bb[16,-1]; return v
    Y=np.array([.9515,.906,.9035,.885,.860,.832,.803,.773,.738,.700,.675,.650,.625,.600,.575,HB+.0065,HB]); n=len(Y)
    dl=np.abs((th+np.pi/2)%np.pi-np.pi/2); sc=np.interp(dl,_b,[.42,.65,.75,.70]); P=np.array([pt(TH_(yrow(np.full(m,y),hm)),yrow(np.full(m,y),hm),.5*DEP(y)*pr*sc+(.0018 if y>=.905 else 0)) for y in Y]); nn=nr(th); N1=nn+[0,.10,0]; N1/=np.linalg.norm(N1,axis=1,keepdims=True)
    EX={}; ch=CHS; NH={c:len(AIM.get(c,())) for c,_ in ch}; NM=BONES+[f'skirt_{c}_{i+NH[c]}' for c,_ in ch for i in range(3)]; yb=[.87,.765,.660]
    for c,a in ch:
        # 太ももの回転に少し付いていく補助の骨。名前は条件どおりの番号(根元の0番から)で、揺れるのはその次の番号から
        pa_='hips'; p0_=ptbone(np.radians(np.array(float(a))),np.array(yb[0]))
        for q_,(s_,w_) in enumerate(AIM.get(c,())): k_=f'skirt_{c}_{q_}'; EX[k_]=(p0_,pa_,(s_+'UpperLeg',w_)); pa_=k_
        for i in range(3): EX[f'skirt_{c}_{i+NH[c]}']=(ptbone(np.radians(np.array(float(a))),np.array(yb[i])),pa_ if i==0 else f'skirt_{c}_{i+NH[c]-1}')
    YN=np.array([.545,.575,.600,.650,.700,.773,.803,.832,.860,.885,.9035,.96]); LG=[BI['leftUpperLeg'],BI['rightUpperLeg']]; an=np.array([a for _,a in ch]+[360.]); nc=len(ch)
    def wt1(y,Q,thv):
        """高さ y での重み: 太もも(THW) + 残りを 揺れ骨(下) と 腰(上) で分ける"""
        W=np.zeros((len(Q),len(NM))); L,R=thigh(-thv,y),thigh(thv,y); r=1-L-R; f=ss(.885,.845,y); yq=Q[:,1]; b=.3*ss(.88,.95,yq); b=b/(.7+b); W[:,BI['hips']]=(1-b)*(1-f)*r; W[:,BI['spine']]=b*(1-f)*r; W[:,LG[0]]+=L; W[:,LG[1]]+=R
        # 正面と背面の骨は まん中 20度 を1本で受け持つ。となりの骨との間はなめらかに移る
        t=np.degrees(thv)%360; i=np.clip(np.searchsorted(an,t,'right')-1,0,nc-1); g=an[i+1]-an[i]; lo=np.where((an[i]==0)|(an[i]==180),20/g,0); hi=np.where((an[i+1]==360)|(an[i+1]==180),1-20/g,1); fr=np.clip(((t-an[i])/g-lo)/(hi-lo),0,1); fr=(ss(0,1,fr)+fr)/2
        lv=np.stack([1-ss(.80,.725,y),ss(.80,.725,y)*(1-ss(.695,.62,y)),ss(.695,.62,y)],1); q=np.arange(len(Q))
        for j,k in((i,1-fr),((i+1)%nc,fr)):
            for l in range(3): np.add.at(W,(q,len(BONES)+j*3+l),f*k*lv[:,l]*r)
        return W
    def wt(Q,thv):
        # 高さの節で求めて間は直線でつなぐ(粗い内側の布と細かい表の布が、曲がっても同じ面にのる)
        y=np.clip(Q[:,1],YN[0],YN[-1]-1e-9); i=np.searchsorted(YN,y,'right')-1; f=((y-YN[i])/(YN[i+1]-YN[i]))[:,None]; return few(wt1(YN[i],Q,thv)*(1-f)+wt1(YN[i+1],Q,thv)*f,LG)
    # 表: 前半分と後ろ半分を、絵の上下の段に分けて並べる
    V0,VH,UM=(.004,.488),.476,.006; vy=lambda y:np.interp(-np.asarray(y),-VR,VV); rng=[(0,HALF),(HALF,m-1)]
    for h,(a,b) in enumerate(rng):
        q=P[:,a:b+1].reshape(-1,3); w=b+1-a; u=UM+(SS[a:b+1]-SS[a])/(SS[b]-SS[a])*(1-2*UM); U=np.stack(np.broadcast_arrays(u[None],V0[h]+vy(Y)[:,None]*VH),-1).reshape(-1,2); T=grid_tris(n,w); T=orient(q,T,np.tile(N1[a:b+1],(n,1))[T[:,0]]); pp.add(q,np.tile(N1[a:b+1],(n,1)),U,T,wt(q,np.tile(th[a:b+1],n)))
    # 内側。すその縁の点だけ、外と下へふくらむ輪郭線を持つ
    DK=(.05,.985); RM=(.95,.985);
    q0=sum(len(l[0]) for l in pp.L); inn=-nn; tg=np.stack([-nn[:,2],0*th,nn[:,0]],1); tg*=np.sign((tg*(pt(th-.01,np.full(m,.6))-pt(th+.01,np.full(m,.6)))).sum(1,keepdims=True))*-1.   # 角度の増える向き
    sh_=np.zeros(m)                                                        # 段の側面で表と重ならないよう、上に重なる側へ逃がす
    for k in range(m):
        b_=k//9+(k%9>4); sg_=1. if gu_[b_]==1 else -1.
        if k%9 in(0,8): sh_[k]=sg_
        elif ed[k]<.0041 and pr[k]>0 and (k%9<4)==(sg_>0): sh_[k]=sg_*(1-ed[k]/.004)
    rn=nn*.7+[0,-1.,0]; cn_=np.array([(1. if k%9==8 else -1.) if k%9 in(0,8) and pr[k]>0 and k<m-1 and abs(np.sin(th[k]))<.93 else 0. for k in range(m)]); rn=rn+tg*cn_[:,None]*.9; rn/=np.linalg.norm(rn,axis=1,keepdims=True)
    Q=np.concatenate([P[[int(np.argmin(np.abs(Y-v))) for v in(.760,.700,.650,.600,.575)]],P[-1:]+[0,.0025,0],P[-1:]])+inn[None]*.0022+tg[None]*(sh_*.0022)[None,:,None]; nq=len(Q); Qf=Q.reshape(-1,3); Nq=np.tile(inn,(nq,1)); Nq[-m:]=rn; Uq=np.tile(DK,(nq*m,1)); Uq[-m:]=RM; Uq[-m:][np.abs(sh_)>.99]=(.75,.985); T2=grid_tris(nq,m); T2=orient(Qf,T2,np.tile(inn,(nq,1))[T2[:,0]]); pp.add(Qf,Nq,Uq,T2,wt(Qf,np.tile(th,nq)))
    e=np.r_[P[-1],Q[-1]]; T3=orient(e,grid_tris(2,m),np.tile([0,-1.,0],((m-1)*2,1))); owc=np.ones(m); pp.add(e,np.r_[N1,rn],np.r_[np.stack([.05+.9*owc,np.full(m,.985)],1),Uq[-m:]],T3,wt(e,np.r_[th,th]))
    q1=q0+(nq-1)*m
    # 上の口: 縁の輪郭線と、内側(上から見た時に見える所)
    dn_=np.array([0,.0020,0]); e=np.r_[P[0],P[0]+inn*.0025,P[0]+inn*.0025-dn_]; ot=np.r_[np.tile([0,1.,0],((m-1)*2,1)),inn[grid_tris(2,m)[:,0]%m]]; T4=orient(e,grid_tris(3,m),ot); tn=nn*.6+[0,1.,0]; tn/=np.linalg.norm(tn,axis=1,keepdims=True); pp.add(e,np.r_[N1,tn,inn],np.r_[np.tile(RM,(2*m,1)),np.tile(DK,(m,1))],T4,wt(e,np.tile(th,3)))
    an=np.linspace(0,2*np.pi,33); yi=np.array([.9500,.905,.889,.870,.840,.800]); I_=np.array([pt(an,np.full(33,y),-.0005 if y>.94 else -.0050) for y in yi]).reshape(-1,3); ni=np.tile(-nr(an),(6,1)); Ti=grid_tris(6,33); Ti=orient(I_,Ti,ni[Ti[:,0]]); pp.add(I_,ni,np.tile(DK,(len(I_),1)),Ti,wt(I_,np.tile(an,6)))
    # 裏地: 座った時や下からの角度で中が見えないように、内側を濃い青の面で閉じる
    q2=sum(len(l[0]) for l in pp.L)-33*6; yl=.655; ang=np.linspace(0,2*np.pi,33); rim=pt(ang,np.full(33,yl),-.0075); cen=np.array([0,yl+.05,(rim[0,2]+rim[16,2])/2]); fr_=np.array([1.,.62,.18]); L_=np.array([cen+(rim-cen)*f for f in fr_]); L_[:,:,1]=cen[1]+(yl-cen[1])*fr_[:,None]**1.5
    lf=np.r_[L_.reshape(-1,3),cen[None]]; tl=np.r_[grid_tris(3,33),np.array([[2*33+i,3*33,2*33+i+1] for i in range(32)])]; tl=orient(lf,tl,np.tile([0,-1.,0],(len(tl),1))); wl=wt(lf,np.r_[np.tile(ang,3),0.]); hp=np.zeros_like(wl); hp[:,BI['hips']]=.4; hp[:,LG]=.3; k_=np.r_[np.repeat(fr_,33),0.][:,None]; pp.add(lf,np.tile([0,-1.,0],(len(lf),1)),np.tile(DK,(len(lf),1)),tl,few(wl*k_+hp*(1-k_),LG))
    # 短パンの外側をおおう内側の布: 体の面をそのまま外へ 3mm ずらす。座っても白い所が見えず、脚と同じ重みで動く
    import base; o_=base.body()[0]
    for q_ in(o_['body_upperLeg'].clip(.6190-o_['body_upperLeg'].P[:,1]),(lambda h:h.pick(h.P[h.T,1].mean(1)<np.where(np.abs(h.P[h.T,0]).mean(1)<.045,.775,.725)))(o_['body_hips'])):
        w_=np.zeros((len(q_.A),len(NM))); w_[:,:len(BONES)]=q_.A[:,8:]; pp.add(q_.P+q_.A[:,5:8]*(.0006+.0026*ss(.6185,.632,q_.P[:,1]))[:,None],q_.A[:,5:8],np.tile(DK,(len(q_.A),1)),q_.T,w_)
    P_,N_,U_,T_,W_=pp.out(); T_=T_[np.linalg.norm(np.cross(P_[T_[:,1]]-P_[T_[:,0]],P_[T_[:,2]]-P_[T_[:,0]]),axis=1)>1e-9]   # つぶれた三角形は捨てる
    # 内側の布は別の部品にして輪郭線を持たせない(曲がった時に、内側の輪郭線が表の布から黒い点になって出ないように)
    in_=((T_>=q0)&(T_<q1)).all(1)|(T_>=q2).all(1); W4=sparse(W_,NM)
    def part(t): i=np.unique(t); r=np.zeros(len(P_),int); r[i]=np.arange(len(i)); return dict(P=P_[i],N=N_[i],U=U_[i],T=r[t],W=[W4[a] for a in i])
    # ---- 絵 (3倍で描いて縮める)
    H=1024; k3=3; HH=H*k3; BLU=hx('#75a6d1'); C=np.ones((HH,HH,3),np.float32); G=np.zeros((HH,HH),np.float32); OW=np.ones((HH,HH),np.float32); K=hx('#182b49'); CL=hx('#f2f7fa'); MA,MB=cloudmap(6); vv=(np.arange(HH)+.5)/HH; uu=(np.arange(HH)+.5)/HH
    for h,(a,b) in enumerate(rng):
        r=(vv>V0[h]-.004)&(vv<V0[h]+VH+.004); yr=-np.interp((vv[r]-V0[h])/VH,VV,-VR); S_=SS[a]+np.clip((uu-UM)/(1-2*UM),0,1)*(SS[b]-SS[a]); hb=np.interp(S_,SS,hm); YY=yrow(yr[:,None],hb[None]); ph=np.stack([np.interp(S_,SS,TH_(yrow(np.full(m,y_),hm))) for y_ in yr]); fk=(np.interp(yr,TBL[::-1,0],TBL[::-1,1])/np.interp(.61,TBL[::-1,0],TBL[::-1,1]))[:,None]
        c=np.ones(YY.shape+(3,),np.float32)
        # 雲
        pw=(ph+np.pi)%(2*np.pi)-np.pi; mx=((arc(pw)+CIR/2)*6000).astype(np.float32); my=((.705-YY)*6000).astype(np.float32); ga=cv2.remap(MA,mx,my,cv2.INTER_LINEAR,borderValue=0)/255.; gb=cv2.remap(MB,mx,my,cv2.INTER_LINEAR,borderValue=0)/255.
        cw=mix(np.broadcast_to(hx('#eff3f8')/CL,c.shape),np.broadcast_to(hx('#e9f1f9')/CL,c.shape),sm(.665,.585,YY)); c2=mix(np.broadcast_to(hx('#d0deeb')/CL,c.shape),np.broadcast_to(hx('#c6dcec')/CL,c.shape),sm(.640,.580,YY)); c=mix(c,mix(cw,c2,gb/np.maximum(ga,1e-3)),ga)
        ln=np.zeros(YY.shape,np.float32); sh=np.zeros(YY.shape,np.float32); aa=.00018; ow=np.ones(YY.shape,np.float32); gy=np.interp(yr,[HB,.62,.70,.73],[1,.85,.45,0])[:,None]
        yS=YY; low=sm(.9040,.9034,yS)
        for s0,s1,p0,p1,i in PN:
            for sd,S0,j in((p0,s0,i),(p1,s1,i+1)):
                sel=(S_>=s0-WG)&(S_<=s1+WG)&(np.abs(S_-S0)<.03)
                if not sel.any(): continue
                bb=bs[j]; cl=LI[j][1]; e1,e2=ends(bb); d=((S_[sel]-S0) if j==i else (S0-S_[sel]))[None]*fk; y=yS[:,sel]
                if sd>0:
                    # 上の線: 細く入り、少し太り、細く消える / 下の線: 細く始まりすそまで
                    t=np.clip((.8835-y)/(.8835-e1),0,1); kw=(1.,1.1,1.3,.8)[cl]; w1=kw*np.interp(t,[0,.12,.35,.75,1],[.0003,.0013,.0019,.0014,0])*((y<.8835)&(y>e1)); sh[:,sel]=np.maximum(sh[:,sel],((d<.0003)&(y<e2-.01)&(d>-.0025))*1.); w2=kw*np.interp(y,[HB,.62,.69,.725,e2-.012,e2],[.0019,.0019,.0018,.0016,.0009,0]); wd=np.maximum(w1,w2); ln[:,sel]=np.maximum(ln[:,sel],np.clip((wd-d)/aa+.5,0,1)*(wd>1e-5)*(d>.0001))
                else:
                    w=np.interp(y,[.545,.62,.66,.70,.745],[*_SW[cl],0]); u_=np.interp(y,[.805,.872,.9034,.9035],[0,.0046,.0060,0]); w=np.maximum(w,u_); sh[:,sel]=np.maximum(sh[:,sel],np.clip((w-d)/aa+.5,0,1)*(w>1e-5))
                gq=np.where(yr[:,None]<HB+.003,1.,.5 if cl==3 and sd<0 else np.minimum(gy*2,1)*(.15 if cl==0 else .35)); ow=np.where(((S_>s0-WG*.45)&(S_<s1+WG*.45))[None],np.minimum(ow,gq+(1-gq)*np.clip((np.abs(S_-S0)-.0030)/(.0240 if cl==3 and sd>0 else .0115),0,1)[None]**(1.6 if cl==3 and sd>0 else 1)),ow)
        # 横のまん中のひだ(両どなりの境目がどちらも横の線)は、体が少し回った時に前のひだの線と並んで二重に見えるので細くする
        for s0,s1,p0,p1,i in PN:
            if LI[i][1]==3 and LI[i+1][1]==3: ow=np.where(((S_>s0-WG*.45)&(S_<s1+WG*.45))[None]&(yr[:,None]>HB+.003),np.minimum(ow,.9),ow)
        # 段の側面(幅 WG)は影の色
        wl_=np.zeros(len(S_),bool)
        for s0,s1,p0,p1,i in PN: wl_|=(S_>s1)&(S_<s1+WG)
        sh[:,wl_]=np.maximum(sh[:,wl_],low[:,wl_]*(yS[:,wl_]<.79))
        q=np.abs((ph+np.pi/2)%np.pi-np.pi/2); yb_=.8622+np.interp(RAD(q)*np.sin(q),[0,.23,.5,.76,.9,1],[0,.001,.0046,.0107,.0122,.0100]); sh=np.maximum(sh,np.clip((yS-yb_)/.0004+.5,0,1)*low)
        shc=mix(np.broadcast_to(SHD,c.shape),np.broadcast_to(np.array([.712,.755,.815]),c.shape),ga); c=mix(c,c*shc,sh); belt=np.clip((.00095-np.abs(yS-.9040))/.0003+.5,0,1); ln=np.maximum(ln,belt)
        kc=(K/BLU)*(1-ga[...,None])+(K/CL)*ga[...,None]; c=mix(c,kc,ln); C[r]=c; G[r]=ga; OW[r]=np.maximum(ow,(yr>.9048)[:,None])
    r=vv>.968; C[r]=mix(np.broadcast_to(hx('#456d9e')/BLU,(HH,HH,3)),np.broadcast_to(hx('#24365a')/BLU,(HH,HH,3)),np.broadcast_to(sm(.30,.45,uu),(HH,HH)))[r]; G[r]=0; OW[r]=np.clip((uu-.05)/.9,0,1)[None]
    dn=lambda a:cv2.resize(a.astype(np.float32),(H,H),interpolation=cv2.INTER_AREA); C=dn(C); G=dn(G); MK_=np.stack([1-G,G,0*G],-1); olm=np.repeat(cv2.resize(OW,(H,H),interpolation=cv2.INTER_NEAREST)[...,None],3,2)
    main=dict(name='bottom_skirt',**part(T_[~in_]),tex=to(C),mask=to(MK_),shade=(.72,.76,.82),shift=-.10,toony=.99,olw=to(olm),ol=((.075,.105,.18),2.45),cols=['#75a6d1','#f2f7fa']); inner={**{k:v for k,v in main.items() if k not in('ol','olw')},'name':'bottom_skirt_in',**part(T_[in_])}
    # スカートが太ももに落とす影: 体には描かず、スカートの部品の薄い面で持つ(スカートを替えると一緒に消える)。色は肌の色替えに従う
    q_=o_['body_upperLeg']; q_=q_.clip(q_.P[:,1]-.632); q_=q_.clip(.482-q_.P[:,1]); base.paint(q_); th=base.THIGH[0]; H2=1024
    A2,M2=posmap(q_.U,q_.T,q_.P,2048,2048); al=bleed(th[...,None],M2); al=cv2.resize(al.astype(np.float32),(H2,H2),interpolation=cv2.INTER_AREA); w_=np.zeros((len(q_.A),len(NM))); w_[:,:len(BONES)]=q_.A[:,8:]
    rat=np.array([219,180,170])/np.array([253,231,217.]); im=to(np.ones((H2,H2,3))*rat,al); k_=q_.A[:,5:8]
    th_=bleed(th[...,None],M2)[...,0]; bc=np.array([(a,b,1-a-b) for a in np.linspace(0,1,9) for b in np.linspace(0,1-a,9)]); uv_=np.einsum('kb,tbd->tkd',bc,q_.U[q_.T]); use=th_[np.clip((uv_[...,1]*2048).astype(int),0,2047),np.clip((uv_[...,0]*2048).astype(int),0,2047)].max(1)>.02; print('全',len(use)); q_=q_ if use.all() else q_
    sub=dict(name='bottom_skirt_shadow',P=q_.P+k_*.0009,N=k_,U=q_.U,T=q_.T[use],W=sparse(w_,NM),tex=im,mask=to(np.ones((16,16,3))*[0,0,1]),shade=(1,1,1),shift=1.,alpha='MASK',cols=[None,None,'#fde7d9'])
    print('影の板',use.sum(),'本体',len(main['T']),'内側',len(inner['T'])); return [main,inner,sub],EX
