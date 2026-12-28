"""全パーツを書き出す。lib/: アプリ用(白〜灰の絵+mask), tmp/: 確認用(色を掛けた絵)"""
import sys; sys.path[:0]=['/home/user/w/s','/home/user/w/s2']
import gio,importlib,json,os; from paint import tint; from body import J,PAR
OUT='/home/user/w/lib/'
def col(m):
    m=dict(m); c=m.get('cols'); k=m.get('mask')
    if c and k is not None:
        key=(id(m['tex']),id(k),tuple(c)); 
        if key not in col.c: t=tint(m['tex'],k.resize(m['tex'].size),(list(c)+[None]*3)[:3]); col.c[key]=t if m.get('alpha','OPAQUE')!='OPAQUE' else t.convert('RGB')
        m['tex']=col.c[key]
    m.pop('mask',None); m.pop('cols',None); return m
col.c={}
def save(d,fn,ms,ex=None,morphs=None,js=None,name=None):
    os.makedirs(OUT+d,exist_ok=True); n=gio.write(OUT+d+'/'+fn,[{k:v for k,v in m.items() if k not in('mask','cols')} for m in ms],J,PAR,extra=ex,morphs=morphs); done=set()
    for m in ms:
        w=m.get('mat',m['name'])
        if m.get('mask') is not None and w not in done: done.add(w); m['mask'].resize(m['tex'].size).convert('RGB').save(OUT+d+f'/{w}_mask.png')
    gio.write(f'/home/user/w/{os.environ.get("OUTT","tmp")}/{name}.glb',[col(m) for m in ms],J,PAR,extra=ex,morphs=morphs)
    if js: json.dump(js,open(OUT+d+('/base.json' if name=='base' else '/part.json'),'w'),ensure_ascii=False,indent=2)
    print(name,n); return n
def cached(hair,w):
    """髪は組むのに時間がかかるので、スクリプトが変わらない間は前の結果を使う"""
    import hashlib,pickle; h=hashlib.md5(open(hair.__file__,'rb').read()+open(os.path.dirname(hair.__file__)+'/hairlines.py','rb').read()+open(os.path.dirname(hair.__file__)+'/tufttip.py','rb').read()+(open(os.path.dirname(hair.__file__)+'/cheek.py','rb').read() if w=='front' else b'')+w.encode()+(os.environ.get('HB','')+os.environ.get('HEM','')+os.environ.get('KPX','')).encode()).hexdigest(); f=f'/tmp/hair_{w}_{h}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    r=hair.make(w); pickle.dump(r,open(f,'wb')); return r
def thin_(w,m,ol,L):
    """35周目: 前髪で、輪郭線の太さがほぼ0の面を、輪郭線を付けない hair_front_in に分ける(形、重み、絵は同じ)"""
    if w!='front': return L
    A,B=__import__('clearface').thin(m,ol); r=L[0]; cut=lambda c:{**r,'P':gio.np.asarray(r['P'])[c[0]],'N':gio.np.asarray(r['N'])[c[0]],'U':gio.np.asarray(r['U'])[c[0]],'W':[r['W'][q] for q in c[0]],'T':c[1]}
    return [cut(A),{**{k:v for k,v in cut(B).items() if k not in('ol','olw')},'name':'hair_front_in'}]+L[1:]
def do(which):
    if 'base' in which:
        import base; from face import MK; from expr import EYEC
        save('base','base.glb',base.meshes(),None,MK,{'eyes':{'default':'ふつう'},'mouths':{'default':'ふつう'},'colors':{'r':'skin','g':'eye','b':'hair'},'default':{'front':'soft','back':'long','top':'sailor','bottom':'cloudskirt','socks':'crew','shoes':'loafer'},'defaultColors':{'skin':base.SKIN.upper(),'eye':EYEC.upper(),'hair':'#F7F7FA','top':'#F3F4F6','top2':'#7BA9D3','ribbon':'#7BA9D3','bottom':'#75A6D1','bottom2':'#F2F7FA','socks':'#F4F5F6','shoes':'#40465B'}},'base')
    hair=importlib.import_module(os.environ.get('HAIR','hair5'))
    for w,i,nm in(('front','soft','ふんわり前髪'),('back','long','ロング')):
        if w in which: m,t,ol,mask,ex=cached(hair,w); __import__('clearface').fix(m,None) if w=='front' else 0; ol=__import__('clearface').lines(m,ol) if w=='front' else ol; sh=[] if os.environ.get('NOSK') else [__import__('bangshadow' if w=='front' else 'backshadow').build(m)]+__import__('hairskin').skin(w)+(__import__('hairskin').collar() if w=='front' else []); save(f'parts/{w}/{i}','model.glb',thin_(w,m,ol,[dict(name='hair_'+w,P=m.P,N=m.N,U=m.U,T=m.T,W=m.W,tex=t.convert('RGB') if t.mode=='RGB' else t,**(dict(alpha='MASK') if t.mode=='RGBA' else {}),mask=mask,cols=['#f7f7fa'],shade=(.79,.80,.85),shift=.40,toony=.97,shT=getattr(m,'shT',None),rim=dict(__import__('rimtex').RIM,tex=__import__('rimtex').tex(m)),ol=((.10,.10,.15),2.1),olw=ol)]+([dict(name='hair_back_in',P=m.sub[0],N=m.sub[1],U=m.sub[2],T=m.sub[3],W=m.sub[4],tex=t,alpha='MASK',mask=mask,cols=['#f7f7fa'],shade=(.79,.80,.85),shift=.40,toony=.97)] if hasattr(m,'sub') else [])+([dict(name='hair_front_plate',P=m.plate[0],N=m.plate[1],U=m.plate[2],T=m.plate[3],W=m.plate[4],tex=m.plate[5],mask=mask.resize((16,16)),cols=['#f7f7fa'],shade=(.79,.80,.85),shift=.40,toony=.97)] if getattr(m,'plate',None) is not None else [])+([dict(name='hair_'+w+'_line',P=m.line[0],N=m.line[1],U=m.line[2],T=m.line[3],W=m.line[4],tex=m.line[5],alpha='BLEND',clamp=True,mask=mask.resize((16,16)),cols=['#f7f7fa'],shade=(.79,.80,.85),shift=.40,toony=.97)] if hasattr(m,'line') else [])+sh),ex,None,{'slot':w,'id':i,'name':nm,'hides':[],'colors':{'r':'hair','g':'skin'} if w=='front' else {'r':'hair','g':'skin'}},w)
    for w,mo,sl,i,nm,hd,c in(('top','top','top','sailor','セーラー服（半そで）',['body_upperArm','body_chest','body_waist'],{'r':'top','g':'top2','b':'ribbon'}),('skirt','skirt','bottom','cloudskirt','雲のプリーツスカート',['body_hips'],{'r':'bottom','g':'bottom2','b':'skin'}),('socks','legwear','socks','crew','白い靴下',['body_foot'],{'r':'socks'}),('shoes','legwear','shoes','loafer','ローファー',['body_foot'],{'r':'shoes'})):
        if w in which: r=getattr(importlib.import_module(mo),w)(); m,ex=r if isinstance(r,tuple) else (r,None); save(f'parts/{sl}/{i}','model.glb',m if isinstance(m,list) else [m],ex,None,{'slot':sl,'id':i,'name':nm,'hides':hd,'colors':c},w)
do(sys.argv[1:] or ['base','front','back','top','skirt','socks','shoes'])
