"""素体(CC0 の VRM 0.x / 1.0)を読み、絵の比率に合わせて変形し、体の部品として渡す。

体は「原本」。ここで一度決めたら、服や髪の都合で変えない。
変形は骨ごとの拡大縮小を、皮膚の重みでなめらかに混ぜて行う。骨の位置も同じ式で動くので、曲げる場所がずれない。
素体のそのままの肌は表に出さない。胴には必ず無地の下着の色を塗る(paint_inner)。"""
import os, sys, io
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, glbio
from PIL import Image
from mesh import ss, normals, key, Mesh
from paint import posmap, bleed, hx

EXPR = {'a': 'aa', 'i': 'ih', 'u': 'ou', 'e': 'ee', 'o': 'oh', 'blink_l': 'blinkLeft', 'blink_r': 'blinkRight', 'joy': 'happy', 'angry': 'angry', 'sorrow': 'sad', 'fun': 'relaxed', 'surprised': 'surprised'}      # VRM 0.x の名前 → 1.0 の名前
CHAIN = {'upperArm': ('UpperArm', 'LowerArm'), 'lowerArm': ('LowerArm', 'Hand'), 'upperLeg': ('UpperLeg', 'LowerLeg'), 'lowerLeg': ('LowerLeg', 'Foot')}


def load(path):
    """dict(J 骨の位置, PAR 親, bones 重みの列の順, meshes [材質ごとの dict(P,U,W,T,D,tex,alpha,double)])。座標は x=キャラの左が+, z=前が+"""
    j, b = glbio.load(path); n = j['nodes']; par = {c: i for i, x in enumerate(n) for c in x.get('children', [])}; old = 'VRM' in j['extensions']; flip = np.array([-1, 1, -1.]) if old else np.ones(3)
    assert not any(abs(x['rotation'][3]) < .9999 for x in n if x.get('rotation')), '骨に回転が入った素体です。回転を焼き込んでから使ってください'
    wp = {}

    def pos(i):
        if i not in wp: wp[i] = np.array(n[i].get('translation', [0, 0, 0]), float) + (pos(par[i]) if i in par else 0)
        return wp[i]
    if old:
        hb = {x['bone']: x['node'] for x in j['extensions']['VRM']['humanoid']['humanBones']}; re = {}
        for s in ('left', 'right'):      # 親指の名前は 0.x と 1.0 で1つずれている
            for a, c in (('ThumbProximal', 'ThumbMetacarpal'), ('ThumbIntermediate', 'ThumbProximal')): re[s + a] = s + c
        hb = {re.get(k, k): v for k, v in hb.items()}
    else: hb = {k: v['node'] for k, v in j['extensions']['VRMC_vrm']['humanoid']['humanBones'].items()}
    who = {v: k for k, v in hb.items()}

    def up(i):      # 人型の骨でない物(指先の端, 胸の揺れ骨など)は、一番近い親の骨にまとめる
        while i is not None and i not in who: i = par.get(i)
        return who.get(i, 'hips')
    J = {k: pos(v) * flip for k, v in hb.items()}; PAR = {k: up(par[v]) for k, v in hb.items() if k != 'hips'}; order = []

    def visit(k): order.append(k); [visit(c) for c in PAR if PAR[c] == k]
    visit('hips'); col = {k: i for i, k in enumerate(order)}; ex = {}
    if old:
        for g in j['extensions']['VRM']['blendShapeMaster']['blendShapeGroups']:
            k = EXPR.get(str(g['presetName'] if g.get('presetName', 'unknown') != 'unknown' else g['name']).lower())
            if k: ex[k] = [(q['mesh'], q['index'], q['weight'] / 100) for q in g['binds']]
    else:
        for k, g in j['extensions']['VRMC_vrm'].get('expressions', {}).get('preset', {}).items(): ex[k] = [(n[q['node']]['mesh'], q['index'], q['weight']) for q in g.get('morphTargetBinds') or []]
    out = {}; vp = {q['name']: q.get('vectorProperties', {}).get('_Color') for q in j['extensions']['VRM'].get('materialProperties', [])} if old else {}
    for node in n:
        if 'mesh' not in node or 'skin' not in node: continue
        mi = node['mesh']; me = j['meshes'][mi]; jl = np.array([col[up(i)] for i in j['skins'][node['skin']]['joints']])
        for p in me['primitives']:
            m = j['materials'][p['material']]; A = {k: glbio.accessor(j, b, v) for k, v in p['attributes'].items()}; T = glbio.accessor(j, b, p['indices']).reshape(-1, 3).astype(int); v, i = np.unique(T, return_inverse=True); T = i.reshape(-1, 3); ji, wt = A['JOINTS_0'][v].astype(int), A['WEIGHTS_0'][v].astype(float); W = np.zeros((len(v), len(order))); np.add.at(W, (np.arange(len(v))[:, None], jl[ji]), wt); W /= np.maximum(W.sum(1, keepdims=True), 1e-9); D = {}
            for k, bs in ex.items():
                d = sum((glbio.accessor(j, b, p['targets'][ix]['POSITION'])[v] * w for q, ix, w in bs if q == mi), np.zeros((len(v), 3)))
                if np.abs(d).max() > 1e-6: D[k] = d * flip
            t = m['pbrMetallicRoughness'].get('baseColorTexture'); r = dict(P=A['POSITION'][v] * flip, U=A['TEXCOORD_0'][v].astype(float), W=W, T=T, D=D, mesh=me['name'], alpha=m.get('alphaMode', 'OPAQUE'), double=m.get('doubleSided', False), tex=j['textures'][t['index']]['source'] if t else None, color=(vp.get(m['name']) or [1, 1, 1, 1])[:3] if old else [c ** (1 / 2.2) for c in m['pbrMetallicRoughness'].get('baseColorFactor', [1, 1, 1, 1])[:3]])
            if m['name'] in out:      # 同じ材質の物は1つにまとめる
                o = out[m['name']]; c = len(o['P']); o['T'] = np.r_[o['T'], T + c]; o['D'] = {k: np.r_[o['D'].get(k, np.zeros((c, 3))), D.get(k, np.zeros((len(v), 3)))] for k in {**o['D'], **D}}
                for k in 'PUW': o[k] = np.r_[o[k], r[k]]
            else: out[m['name']] = r
    for r in out.values():
        if r['tex'] is None: r['tex'] = Image.new('RGBA', (8, 8), (255, 255, 255, 255))
        else: r['tex'] = Image.open(io.BytesIO(glbio.image_bytes(j, b, r['tex']))).convert('RGBA')
        if min(r['color']) < .999: a = np.asarray(r['tex']).astype(float); a[..., :3] *= r['color']; r['tex'] = Image.fromarray((a + .5).astype(np.uint8), 'RGBA')      # 材質の色を絵に焼き込む
    return dict(J=J, PAR=PAR, bones=order, meshes=out)


def reshape(B, conf):
    """conf (どれも省ける):
      height            身長 m (頭の皮の一番上まで。髪は入らない)
      bones             {'upperArm': {'length': .9, 'thick': .85}, 'torso': {...}, 'neck', 'head', 'hand', 'foot', 'lowerLeg'...}  素体を1とした割合
      shoulder, hip     肩幅, 脚の付け根の幅の割合
      width             [[高さ m, 横の割合, 奥行きの割合], ...]  体を立てた後の高さごとの太さ(胴と脚。腕と手には掛からない)
    骨と表情の動きにも、同じ変形が掛かる。"""
    J, PAR, bones = B['J'], B['PAR'], B['bones']; c = conf.get('bones', {}); g = lambda k, f: float(c.get(k, {}).get(f, 1.)); L = {}; S = {}; new = {}

    def part(b):
        k = b.replace('left', '').replace('right', '')
        for a in ('Thumb', 'Index', 'Middle', 'Ring', 'Little', 'Hand'):
            if k.startswith(a): return 'hand'
        return {'UpperArm': 'upperArm', 'LowerArm': 'lowerArm', 'Shoulder': 'torso', 'UpperLeg': 'upperLeg', 'LowerLeg': 'lowerLeg', 'Foot': 'foot', 'Toes': 'foot', 'Eye': 'head', 'neck': 'neck', 'head': 'head', 'jaw': 'head'}.get(k, 'torso')
    for b in bones:      # 骨の向き(長さ)と、それに直角な太さを別々に拡大する
        p = part(b); l, t = g(p, 'length'), g(p, 'thick'); S[b] = np.array([l, t, t]) if 'Arm' in p else np.array([t, t, t]) if p in ('hand', 'head', 'foot') else np.array([t, l, t])
    for b in bones:
        if b not in PAR: new[b] = J[b].copy(); continue
        a = PAR[b]; d = (J[b] - J[a]) * S[a]
        if b.endswith('UpperArm') or b.endswith('Shoulder'): d[0] = (J[b] - J[a])[0] * conf.get('shoulder', 1.)
        if b.endswith('UpperLeg'): d[0] = (J[b] - J[a])[0] * conf.get('hip', 1.)
        new[b] = new[a] + d
    A0 = np.array([J[b] for b in bones]); A1 = np.array([new[b] for b in bones]); SC = np.array([S[b] for b in bones])

    def go(P, W, delta=False): return np.einsum('nb,nbk->nk', W, (P[:, None] * SC[None] if delta else A1[None] + (P[:, None] - A0[None]) * SC[None]))
    for m in B['meshes'].values(): m['D'] = {k: go(d, m['W'], True) for k, d in m['D'].items()}; m['P'] = go(m['P'], m['W'])
    lo = min(m['P'][:, 1].min() for m in B['meshes'].values()); hi = max(m['P'][:, 1].max() for k, m in B['meshes'].items() if 'hair' not in m['mesh'].lower()); k = conf.get('height', hi - lo) / (hi - lo); f = lambda P: (P - [0, lo, 0]) * k
    for m in B['meshes'].values(): m['P'] = f(m['P']); m['D'] = {a: d * k for a, d in m['D'].items()}
    B['J'] = {b: f(p) for b, p in new.items()}
    if conf.get('width'):
        w = np.array(sorted(conf['width']), float); arm = np.array([part(b) in ('upperArm', 'lowerArm', 'hand', 'head') for b in bones]); legs = np.array(['Leg' in b or 'Foot' in b or 'Toes' in b for b in bones]); x, z = (lambda y: np.interp(y, w[:, 0], w[:, 1])), (lambda y: np.interp(y, w[:, 0], w[:, 2])); hip = B['J']['hips'][1]; ys = np.array([B['J'][b][1] for b in ('leftFoot', 'leftLowerLeg', 'leftUpperLeg')])

        def cen(P, leg):      # 脚は脚の中心、胴は体の中心から広げる
            sx = np.where(P[:, 0] >= 0, 1., -1.); cx = sx * np.interp(P[:, 1], ys, [B['J'][b][0] for b in ('leftFoot', 'leftLowerLeg', 'leftUpperLeg')]); cz = np.interp(P[:, 1], ys, [B['J'][b][2] for b in ('leftFoot', 'leftLowerLeg', 'leftUpperLeg')]); return cx * leg, cz * leg + B['J']['spine'][2] * (1 - leg)

        def fat(P, W): a = W[:, arm].sum(1); leg = W[:, legs].sum(1) * ss(hip + .01, hip - .10, P[:, 1]); cx, cz = cen(P, leg); q = P.copy(); q[:, 0] = cx + (P[:, 0] - cx) * x(P[:, 1]); q[:, 2] = cz + (P[:, 2] - cz) * z(P[:, 1]); return P * a[:, None] + q * (1 - a[:, None])
        for m in B['meshes'].values(): m['P'] = fat(m['P'], m['W'])
    return B


REG = (('neck', ('neck', 'head')), ('chest', ('upperChest', 'Shoulder')), ('waist', ('chest', 'spine')), ('hips', ('hips',)), ('upperArm', ('UpperArm',)), ('lowerArm', ('LowerArm',)), ('hand', ('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little')), ('upperLeg', ('UpperLeg',)), ('lowerLeg', ('LowerLeg',)), ('foot', ('Foot', 'Toes')))


def split(m, B, cuts=None, name='body'):
    """体を、隠せる単位に分ける。名前は body_chest, body_upperLeg ...。cuts={'upperArm': [.5]} なら、上腕を骨の50%の所で body_upperArm_0 と _1 に分ける(半そで用など)。法線は分ける前の物を使うので、境目に線は出ない"""
    N = normals(m['P'], m['T']); W = m['W'][m['T']].mean(1); top = np.array(B['bones'])[W.argmax(1)]; C = m['P'][m['T']].mean(1); out = []
    for r, ks in REG:
        q = np.array([any(b == k or (k[0].isupper() and k in b) for k in ks) for b in top])
        if not q.any(): continue
        groups = [(f'{name}_{r}', q)]
        if cuts and r in cuts and r in CHAIN:
            a, b = CHAIN[r]; t = np.zeros(len(C))
            for s, sg in (('left', C[:, 0] >= 0), ('right', C[:, 0] < 0)): d = B['J'][s + b] - B['J'][s + a]; t[sg] = ((C[sg] - B['J'][s + a]) @ d) / (d @ d)
            i = np.searchsorted(sorted(cuts[r]), t); groups = [(f'{name}_{r}_{k}', q & (i == k)) for k in range(len(cuts[r]) + 1)]
        for nm, q in groups:
            if not q.any(): continue
            v, i = np.unique(m['T'][q], return_inverse=True); out.append(dict(name=nm, P=m['P'][v], N=N[v], U=m['U'][v], W=m['W'][v], T=i.reshape(-1, 3), tex=m['tex'], alpha=m['alpha'], double=False, mat=name + '_skin'))
    return out


def cover(ms, tag, cuts, margin=.012):
    """服に隠れる所だけを別の部品に分ける(名前に _under_タグ が付く)。その名前を設定の hide に入れると、服を着ている間だけ消える。
    cuts は cloth.shell に渡した物と同じ。口や縁から margin の内側までは残すので、すき間から中が見えない"""
    out = []; hid = []
    for m in ms:
        q = np.all([np.asarray(f(m['P'])) < -margin for f in cuts], 0)[m['T']].all(1) if m['name'].startswith('body_') and '_under_' not in m['name'] else np.zeros(len(m['T']), bool)
        for nm, k in ((m['name'], ~q), (m['name'] + '_under_' + tag, q)):
            if not k.any(): continue
            v, i = np.unique(m['T'][k], return_inverse=True); d = {**m, 'name': nm, 'T': i.reshape(-1, 3), **{a: m[a][v] for a in 'PNUW'}}; out.append(d)
            if nm != m['name']: hid.append(nm)
    return out, hid


def paint_inner(m, B, color='#e9e6ee', size=None):
    """胴に無地の下着の色を塗る。服の下は隠すのが基本だが、服を外した時や、すき間から見えた時のために必ず入れておく"""
    t = m['tex'].convert('RGBA'); t = t.resize((size, size), Image.LANCZOS) if size else t; w, h = t.size; a = np.asarray(t).astype(float) / 255; J, bn = B['J'], B['bones']; col = lambda f: m['W'][:, [i for i, b in enumerate(bn) if f(b)]].sum(1)
    X, M = posmap(m['U'], m['T'], np.c_[m['P'], col(lambda b: 'Arm' in b or 'Hand' in b), col(lambda b: 'UpperLeg' in b), col(lambda b: b in ('neck', 'head'))], w, h); y = X[..., 1]; sh = J['leftUpperArm']; crotch = J['leftUpperLeg'][1] - .16 * (J['leftUpperLeg'][1] - J['leftLowerLeg'][1]) - .02
    on = M & (y > crotch) & (y < sh[1] - .045) & (X[..., 3] < .35) & (X[..., 5] < .3); k = on.astype(float); d = bleed(k[..., None], M)[..., 0][..., None]; a[..., :3] = a[..., :3] * (1 - d) + np.array(hx(color)) * d; a[..., 3] = np.maximum(a[..., 3], d[..., 0]); m['tex'] = Image.fromarray((a * 255 + .5).astype(np.uint8), 'RGBA'); return m


def widths(B, step=.05):
    """高さごとの [y, 横の半分, 後ろ z, 前 z]。絵の幅と比べる時に見る"""
    m = [m for m in B['meshes'].values() if 'body' in m['mesh'].lower()]; P = np.concatenate([a['P'][a['W'][:, [i for i, b in enumerate(B['bones']) if 'Arm' in b or 'Hand' in b or any(f in b for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Little'))]].sum(1) < .4] for a in m]); return [[round(float(v), 4) for v in (y, np.abs(q[:, 0]).max(), q[:, 2].min(), q[:, 2].max())] for y in np.arange(step, P[:, 1].max(), step) for q in [P[np.abs(P[:, 1] - y) < step / 3]] if len(q)]
