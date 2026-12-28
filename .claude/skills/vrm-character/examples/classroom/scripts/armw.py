"""34周目: そでの中の腕の重み。そでの下側は胸の骨の重みが少し残っていて、腕を下ろして後ろへ引くと、腕だけが先に動いて内側へはみ出す。
そでの中にある腕の下側にも、胸の骨の重みを少しだけ足して、そでと一緒に動かす。そで口から外へ、ひじの手前までに0へ戻す。Tポーズの形は変わらない"""
import numpy as np, os
from scipy.interpolate import PchipInterpolator as PI
FX=PI([0,.120,.150,.175,.190,.205,.220,.240,.252,.262,.272,.285,.300,.335],[0,0,.12,.175,.128,.100,.084,.070,.058,.044,.027,.010,.002,0]); K=float(os.environ.get('AW','1'))
def delta(P):
    x=np.abs(P[:,0]); th=np.arctan2(P[:,2]+.022,P[:,1]-1.166)      # 0=上 ±180度=下
    g=((1-np.cos(th))/2)**1.5
    return np.where((x<.335)&(P[:,1]>1.0),FX(np.clip(x,0,.335)),0)*g*K
def fix(P,D,BI):
    """D: 密な重み。上腕の重みの一部を upperChest へ移す"""
    D=np.array(D,float); d=delta(np.asarray(P,float)); uc=BI['upperChest']
    for s,n in((1,'left'),(-1,'right')):
        k=np.asarray(P)[:,0]*s>0; u=BI[n+'UpperArm']; have=D[:,uc]; add=np.where(k,np.clip(np.minimum(d*D[:,u],d*D[:,u]),0,D[:,u]),0); D[:,u]-=add; D[:,uc]+=add
        l=BI[n+'LowerArm']; t=np.clip((np.abs(np.asarray(P)[:,0])-.255)/.015,0,1); mv=np.where(k&(np.asarray(P)[:,1]>1.0),D[:,l]*(1-t*t*(3-2*t)),0); D[:,l]-=mv; D[:,u]+=mv      # そでの中に散っていた前腕の重み(x=.23 で最大.10、.26 で.02 と逆転していた)を上腕へ戻す。骨2本の表示で胸の重みが落ちないように
    return D
