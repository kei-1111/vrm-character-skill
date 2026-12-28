import sys; sys.path.insert(0,'/home/user/w/s')
import glb,numpy as np
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
class G:
    def __init__(s,p):
        s.j,s.b=glb.load(p); s.p=p
        n=s.j['nodes']; s.par={c:i for i,x in enumerate(n) for c in x.get('children',[])}
        s.name=[x.get('name') for x in n]; s.idx={x:i for i,x in enumerate(s.name)}
        s.rot=[x.get('rotation') for x in n if x.get('rotation') and abs(x['rotation'][3])<.99999]
        s.w=[None]*len(n)
        for i in range(len(n)): s.wp(i)
    def wp(s,i):
        if s.w[i] is None:
            t=np.array(s.j['nodes'][i].get('translation',[0,0,0]),float); s.w[i]=t if i not in s.par else t+s.wp(s.par[i])
        return s.w[i]
    def acc(s,i):
        a=s.j['accessors'][i]; c=NC[a['type']]; dt=CT[a['componentType']]
        r=np.zeros((a['count'],c),dt)
        if 'bufferView' in a:
            v=s.j['bufferViews'][a['bufferView']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); st=v.get('byteStride',0) or c*np.dtype(dt).itemsize
            r=np.ndarray((a['count'],c),dt,bytes(s.b),o,(st,np.dtype(dt).itemsize)).copy()
        if 'sparse' in a:
            sp=a['sparse']; ib=s.j['bufferViews'][sp['indices']['bufferView']]; ii=np.frombuffer(bytes(s.b),CT[sp['indices']['componentType']],sp['count'],ib.get('byteOffset',0)+sp['indices'].get('byteOffset',0))
            vb=s.j['bufferViews'][sp['values']['bufferView']]; r[ii]=np.frombuffer(bytes(s.b),dt,sp['count']*c,vb.get('byteOffset',0)+sp['values'].get('byteOffset',0)).reshape(-1,c)
        return r
    def mesh(s,mi):
        me=s.j['meshes'][mi]; q=me['primitives'][0]; at={k:s.acc(v) for k,v in q['attributes'].items()}
        node=[n for n in s.j['nodes'] if n.get('mesh')==mi][0]; jl=s.j['skins'][node['skin']]['joints']
        at['JN']=np.array([[s.name[jl[k]] for k in r] for r in at['JOINTS_0']])
        at['prims']=[(p['material'],s.acc(p['indices']).reshape(-1,3).astype(int)) for p in me['primitives']]
        at['morph']=[s.acc(t['POSITION']) for t in q.get('targets',[])]; at['mnrm']=[s.acc(t['NORMAL']) if 'NORMAL' in t else None for t in q.get('targets',[])]
        ex=q.get('extras') or me.get('extras') or {}; at['tn']=ex.get('targetNames')
        return at
B='/home/claude/madjin/vrm-samples/vroid/beta/'
