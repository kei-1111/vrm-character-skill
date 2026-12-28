"""部品(体, 髪, 服...)を1つずつ glb に書く。どの部品も同じ骨組みを持つので、あとで重ねるだけで着せ替えになる。

メッシュは dict で渡す:
  name, P 位置, N 法線, U 絵の位置, T 三角形, W 重みの表(列は bones の順), tex PIL の絵
  mat 材質名(同じ名前なら材質を共有)  alpha OPAQUE/MASK/BLEND  double 裏も描く  clamp 絵の端をくり返さない
  shade 影の色(絵に掛ける rgb 0〜1)  shift 影の境目を動かす(-1〜1, +で明るい所が増える)  toony 境目のはっきりさ(0〜1)  shT 影の境目を場所ごとに動かす (絵, 強さ)
  ol 輪郭線 ((r,g,b), 太さmm)  olw 線の太さを場所ごとに変える絵(緑の値)  rim ふちの光 dict(col,pw,lift,tex)  D 表情 {名前: 位置の差}"""
import os, sys, io
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import numpy as np, glbio
from PIL import Image


def lin(c): return [round(((x + .055) / 1.055) ** 2.4 if x > .04045 else x / 12.92, 5) for x in c]


def write(path, meshes, J, PAR, bones, extra=None, morphs=None):
    """J: {骨: 位置}, PAR: {骨: 親}, bones: 重みの列の順。extra: 揺れ骨など {骨: (位置, 親[, (まねる骨, 割合)])}。morphs: 表情の名前の並び(全部のメッシュに同じ並びで入れる)"""
    J = {k: np.array(v, float) for k, v in J.items()}; PAR = dict(PAR); con = {}
    for k, v in (extra or {}).items():
        J[k] = np.array(v[0], float); PAR[k] = v[1]
        if len(v) > 2: con[k] = v[2]
    order = []; kids = {}; [kids.setdefault(p, []).append(c) for c, p in PAR.items() if c in J]

    def visit(n): order.append(n); [visit(c) for c in kids.get(n, [])]
    visit('hips'); assert len(order) == len(J), f'親の無い骨: {set(J) - set(order)}'; ni = {n: i for i, n in enumerate(order)}; assert len(order) < 256; nodes = []
    for n in order:
        d = {'name': n, 'translation': [round(float(x), 6) for x in J[n] - (J[PAR[n]] if n in PAR else 0)]}
        if kids.get(n): d['children'] = [ni[c] for c in kids[n]]
        if n in con: d['extensions'] = {'VRMC_node_constraint': {'specVersion': '1.0', 'constraint': {'rotation': {'source': ni[con[n][0]], 'weight': con[n][1]}}}}
        nodes.append(d)
    bn = bytearray(); bv = []; ac = []

    def view(b, t=None):
        while len(bn) % 4: bn.append(0)
        bv.append({'buffer': 0, 'byteOffset': len(bn), 'byteLength': len(b), **({'target': t} if t else {})}); bn.extend(b); return len(bv) - 1

    def acc(a, ty, t=None, mm=False):
        a = np.ascontiguousarray(a); x = {'bufferView': view(a.tobytes(), t), 'componentType': {'float32': 5126, 'uint16': 5123, 'uint8': 5121}[str(a.dtype)], 'count': len(a), 'type': ty}
        if mm: x['min'], x['max'] = [float(q) for q in a.min(0)], [float(q) for q in a.max(0)]
        ac.append(x); return len(ac) - 1

    def sparse(d):      # 表情: 動く点だけを書く
        d = np.asarray(d, np.float32); ix = np.where(np.abs(d).max(1) > 2e-6)[0]
        if len(ix) > len(d) * .6: return acc(d, 'VEC3', None, True)
        z = np.zeros_like(d); z[ix] = d[ix]; ix = ix if len(ix) else np.array([0]); ac.append({'componentType': 5126, 'count': len(d), 'type': 'VEC3', 'min': [float(t) for t in z.min(0)], 'max': [float(t) for t in z.max(0)], 'sparse': {'count': len(ix), 'indices': {'bufferView': view(ix.astype(np.uint16).tobytes()), 'componentType': 5123}, 'values': {'bufferView': view(z[ix].tobytes())}}}); return len(ac) - 1
    ibm = np.tile(np.eye(4, dtype=np.float32), (len(order), 1, 1)); ibm[:, 3, :3] = -np.array([J[n] for n in order]); skin = {'joints': list(range(len(order))), 'inverseBindMatrices': acc(ibm.reshape(-1, 16), 'MAT4'), 'skeleton': 0}; imgs, tx, mats, ms, mn, cache, shared = [], [], [], [], [], {}, {}

    def image(im, nm, smp=0):
        if (id(im), smp) not in cache: f = io.BytesIO(); im.save(f, 'PNG'); imgs.append({'name': nm, 'mimeType': 'image/png', 'bufferView': view(f.getvalue())}); tx.append({'source': len(imgs) - 1, 'sampler': smp}); cache[id(im), smp] = len(tx) - 1
        return cache[id(im), smp]

    def material(m):
        k = m.get('mat', m['name'])
        if k in shared: return shared[k]
        smp = int(bool(m.get('clamp'))); t = image(m['tex'], k, smp); a = m.get('alpha', 'OPAQUE'); mt = {'name': k, 'pbrMetallicRoughness': {'baseColorTexture': {'index': t}, 'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0, 'roughnessFactor': .9}, 'alphaMode': a, 'doubleSided': bool(m.get('double'))}
        if a == 'MASK': mt['alphaCutoff'] = .5
        e = {'specVersion': '1.0', 'transparentWithZWrite': False, 'renderQueueOffsetNumber': m.get('queue', 0), 'shadeColorFactor': lin(m.get('shade', (.8, .8, .9))), 'shadeMultiplyTexture': {'index': t}, 'shadingShiftFactor': m.get('shift', 0.), 'shadingToonyFactor': m.get('toony', .95), 'giEqualizationFactor': .9, 'outlineWidthMode': 'none'}
        if m.get('shT') is not None: e['shadingShiftTexture'] = {'index': image(m['shT'][0], k + '_shade', smp), 'scale': m['shT'][1]}
        if m.get('rim'): r = m['rim']; e.update(parametricRimColorFactor=list(r['col']), parametricRimFresnelPowerFactor=r['pw'], parametricRimLiftFactor=r['lift'], rimLightingMixFactor=1., rimMultiplyTexture={'index': image(r['tex'], k + '_rim', smp)})
        if m.get('ol'): c, w = m['ol']; e.update(outlineWidthMode='worldCoordinates', outlineWidthFactor=w / 1000, outlineColorFactor=lin(c), outlineLightingMixFactor=0)
        if m.get('ol') and m.get('olw') is not None: e['outlineWidthMultiplyTexture'] = {'index': image(m['olw'], k + '_outline', smp)}
        mt['extensions'] = {'KHR_materials_unlit': {}, 'VRMC_materials_mtoon': e}; mats.append(mt); shared[k] = len(mats) - 1; return shared[k]
    col = np.array([ni[b] for b in bones] + [ni[b] for b in (extra or {}) if b not in bones])
    for m in meshes:
        P = np.asarray(m['P'], np.float32); n = len(P); assert n < 65535, f'{m["name"]}: 点が多すぎます({n})。分けてください'; N = np.asarray(m['N'], float); N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)).astype(np.float32); W = np.asarray(m['W'], float); assert W.shape[1] <= len(col); i = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, i, 1); w = np.where(w > 1e-4, w, 0); assert (w.sum(1) > 0).all(), f'{m["name"]}: 重みの無い点'; w = (w / w.sum(1, keepdims=True)).astype(np.float32); jj = np.where(w > 0, col[i], 0).astype(np.uint8)
        at = {'POSITION': acc(P, 'VEC3', 34962, True), 'NORMAL': acc(N, 'VEC3', 34962), 'TEXCOORD_0': acc(np.asarray(m['U'], np.float32), 'VEC2', 34962), 'JOINTS_0': acc(jj, 'VEC4', 34962), 'WEIGHTS_0': acc(w, 'VEC4', 34962)}; pr = {'attributes': at, 'indices': acc(np.asarray(m['T']).astype(np.uint16).reshape(-1, 1), 'SCALAR', 34963), 'material': material(m), 'mode': 4}; me = {'name': m['name'], 'primitives': [pr]}
        if morphs and m.get('D'): pr['targets'] = [{'POSITION': sparse(m['D'].get(k, np.zeros((n, 3))))} for k in morphs]; me['extras'] = {'targetNames': list(morphs)}
        ms.append(me); mn.append(len(nodes)); nodes.append({'name': m['name'], 'mesh': len(ms) - 1, 'skin': 0})
    while len(bn) % 4: bn.append(0)
    s = {'magFilter': 9729, 'minFilter': 9987}; j = {'asset': {'version': '2.0', 'generator': 'character-vrm'}, 'extensionsUsed': ['KHR_materials_unlit', 'VRMC_materials_mtoon'] + (['VRMC_node_constraint'] if con else []), 'scene': 0, 'scenes': [{'nodes': [0] + mn}], 'nodes': nodes, 'meshes': ms, 'skins': [skin], 'materials': mats, 'textures': tx, 'images': imgs, 'samplers': [{**s, 'wrapS': 10497, 'wrapT': 10497}, {**s, 'wrapS': 33071, 'wrapT': 33071}], 'accessors': ac, 'bufferViews': bv, 'buffers': [{'byteLength': len(bn)}]}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); glbio.save(path, j, bn); return sum(len(m['T']) for m in meshes)
