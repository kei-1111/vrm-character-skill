"""部品ごとの glb を書く。共通の骨組み(VRM1.0名)+揺れ骨, MToon, 変形なし"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
import numpy as np,json,io,os,glb
from PIL import Image
def lin(c): return [round(((x+.055)/1.055)**2.4 if x>.04045 else x/12.92,5) for x in c]
def write(path,meshes,J,PAR,extra=None,morphs=None):
    """meshes: dict(name,P,N,U,T,W,D,tex,alpha,double,shade,ol=(rgb,mm),olw)  extra: {骨:(位置,親)}"""
    J=dict(J); PAR=dict(PAR)
    CON={}      # 補助の骨: {骨:(もとの骨,割合)} もとの骨の回転にその割合だけ付いていく(VRMC_node_constraint)
    for k,v_ in (extra or {}).items():
        J[k]=np.array(v_[0],float); PAR[k]=v_[1]
        if len(v_)>2: CON[k]=v_[2]
    order=[]
    def visit(n): order.append(n); [visit(c) for c in J if PAR.get(c)==n]
    visit('hips'); assert len(order)==len(J),set(J)-set(order); ni={n:i for i,n in enumerate(order)}
    nodes=[]
    for n in order:
        d={'name':n,'translation':[round(float(x),6) for x in J[n]-(J[PAR[n]] if n in PAR else 0)]}; ch=[ni[c] for c in order if PAR.get(c)==n]
        if ch: d['children']=ch
        if n in CON: d['extensions']={'VRMC_node_constraint':{'specVersion':'1.0','constraint':{'rotation':{'source':ni[CON[n][0]],'weight':CON[n][1]}}}}
        nodes.append(d)
    bn=bytearray(); bv=[]; ac=[]
    def view(b,t=None):
        while len(bn)%4: bn.append(0)
        x={'buffer':0,'byteOffset':len(bn),'byteLength':len(b)}; 
        if t: x['target']=t
        bn.extend(b); bv.append(x); return len(bv)-1
    def acc(a,ty,t=None,mm=False):
        a=np.ascontiguousarray(a); x={'bufferView':view(a.tobytes(),t),'componentType':{np.dtype('float32'):5126,np.dtype('uint16'):5123,np.dtype('uint8'):5121}[a.dtype],'count':len(a),'type':ty}
        if mm: x['min']=[float(q) for q in a.min(0)]; x['max']=[float(q) for q in a.max(0)]
        ac.append(x); return len(ac)-1
    def sparse(d):
        d=d.astype(np.float32); ix=np.where(np.abs(d).max(1)>2e-6)[0]
        if len(ix)>len(d)*.6: return acc(d,'VEC3',None,True)
        d2=np.zeros_like(d); d2[ix]=d[ix]
        if len(ix)==0: ix=np.array([0])
        ac.append({'componentType':5126,'count':len(d),'type':'VEC3','min':[float(t) for t in d2.min(0)],'max':[float(t) for t in d2.max(0)],'sparse':{'count':len(ix),'indices':{'bufferView':view(ix.astype(np.uint16).tobytes()),'componentType':5123},'values':{'bufferView':view(d2[ix].tobytes())}}}); return len(ac)-1
    P0=np.array([J[n] for n in order]); ibm=np.array([[1,0,0,0,0,1,0,0,0,0,1,0,*(-p),1] for p in P0],np.float32); skin={'joints':list(range(len(order))),'inverseBindMatrices':acc(ibm,'MAT4'),'skeleton':0}
    imgs=[];tx=[];mats=[];ms=[];mn=[];cache={};mat_={}
    def addimg(im,nm,sp_=0):
        if id(im) in cache: return cache[id(im)]
        f=io.BytesIO(); im.save(f,'PNG'); imgs.append({'name':nm,'mimeType':'image/png','bufferView':view(f.getvalue())}); tx.append({'source':len(imgs)-1,'sampler':sp_}); cache[id(im)]=len(tx)-1; return len(tx)-1
    for m in meshes:
        P=np.asarray(m['P'],np.float32); N=np.asarray(m['N'],float); N=(N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9)).astype(np.float32); n=len(P); jj=np.zeros((n,4),np.uint8); ww=np.zeros((n,4),np.float32)
        for i,w in enumerate(m['W']):
            it=sorted(w.items(),key=lambda t:-t[1])[:4]; z=sum(x for _,x in it)
            for a,(q,x) in enumerate(it): 
                if x/z>1e-4: jj[i,a]=ni[q]; ww[i,a]=x/z
        ww/=ww.sum(1,keepdims=True)
        at={'POSITION':acc(P,'VEC3',34962,True),'NORMAL':acc(N,'VEC3',34962),'TEXCOORD_0':acc(np.asarray(m['U'],np.float32),'VEC2',34962),'JOINTS_0':acc(jj,'VEC4',34962),'WEIGHTS_0':acc(ww,'VEC4',34962)}
        t=addimg(m['tex'],m['name'],int(bool(m.get('clamp')))); al=m.get('alpha','OPAQUE'); sh=m.get('shade',(.8,.8,.9))
        mt={'name':m['name'],'pbrMetallicRoughness':{'baseColorTexture':{'index':t},'baseColorFactor':[1,1,1,1],'metallicFactor':0,'roughnessFactor':.9},'alphaMode':al,'doubleSided':bool(m.get('double'))}
        if al=='MASK': mt['alphaCutoff']=.5
        e={'specVersion':'1.0','transparentWithZWrite':False,'renderQueueOffsetNumber':0,'shadeColorFactor':lin(sh),'shadeMultiplyTexture':{'index':t},'shadingShiftFactor':m.get('shift',.0),'shadingToonyFactor':m.get('toony',.95),'giEqualizationFactor':.9,'outlineWidthMode':'none'}
        if m.get('shT') is not None: e['shadingShiftTexture']={'index':addimg(m['shT'][0],m['name']+'_shade'),'scale':m['shT'][1]}
        if m.get('rim'): r_=m['rim']; e.update(parametricRimColorFactor=list(r_['col']),parametricRimFresnelPowerFactor=r_['pw'],parametricRimLiftFactor=r_['lift'],rimLightingMixFactor=1.0,rimMultiplyTexture={'index':addimg(r_['tex'],m['name']+'_rim')})
        if m.get('ol'): c,w=m['ol']; e.update(outlineWidthMode='worldCoordinates',outlineWidthFactor=w/1000,outlineColorFactor=lin(c),outlineLightingMixFactor=0)
        if m.get('olw') is not None and m.get('ol'): e['outlineWidthMultiplyTexture']={'index':addimg(m['olw'],m['name']+'_outline')}
        mt['extensions']={'KHR_materials_unlit':{},'VRMC_materials_mtoon':e}; mt['name']=m.get('mat',m['name']); mk_=m.get('mat'); mi=mat_.get(mk_) if mk_ else None
        if mi is None:
            mats.append(mt); mi=len(mats)-1
            if mk_: mat_[mk_]=mi
        T=np.asarray(m['T']); pr={'attributes':at,'indices':acc(T.astype(np.uint16).reshape(-1,1),'SCALAR',34963),'material':mi,'mode':4}; me={'name':m['name'],'primitives':[pr]}; assert n<65536
        if morphs: pr['targets']=[{'POSITION':sparse(m['D'][k] if m.get('D') is not None and k in m['D'] else np.zeros((n,3)))} for k in morphs]; me['extras']={'targetNames':list(morphs)}
        ms.append(me); mn.append(len(nodes)); nodes.append({'name':m['name'],'mesh':len(ms)-1,'skin':0})
    while len(bn)%4: bn.append(0)
    j={'asset':{'version':'2.0','generator':'custom script'},'extensionsUsed':['KHR_materials_unlit','VRMC_materials_mtoon'],'scene':0,'scenes':[{'nodes':[0]+mn}],'nodes':nodes,'meshes':ms,'skins':[skin],'materials':mats,'textures':tx,'images':imgs,'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':10497,'wrapT':10497}]+([{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}] if any(m.get('clamp') for m in meshes) else []),'accessors':ac,'bufferViews':bv,'buffers':[{'byteLength':len(bn)}]}
    if CON: j['extensionsUsed'].append('VRMC_node_constraint')
    os.makedirs(os.path.dirname(path),exist_ok=True); glb.save(path,j,bn); return sum(len(m['T']) for m in meshes)
