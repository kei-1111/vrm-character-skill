"""部品の glb を重ねて、1つの VRM 1.0 にする。
使い方: python tovrm.py 設定.json 出力.vrm [部品.glb ...]   部品を省くと、設定の parts を全部使う

設定の vrm の中身(どれも省ける。詳しくは docs/config.md):
  hide         隠す体の部品の名前
  meta         名前, 作者, 利用条件。利用条件は人が決める所なので、書いていなければ一番きつい条件になる
  expressions  追加の表情と、重ねてよいかどうか
  springs      揺れの設定 {骨の名前の頭: {stiffness, gravity, drag, radius, colliders}}
  colliders    当たりの球とカプセル
  lookAt       目線の動く範囲"""
import os, sys, copy, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import glbio

PRESET = 'aa ih ou ee oh blinkLeft blinkRight happy angry sad relaxed surprised'.split()
OVER = {'happy': ('block', 'none', 'block'), 'surprised': ('none', 'none', 'block')}      # まばたき, 目線, 口 を重ねてよいか。笑顔は目が閉じるので、まばたきと足すと目がつぶれる
SPRING = {'hair_bang': dict(stiffness=2.2, gravity=0, drag=.5, radius=.008, colliders=[]), 'hair_': dict(stiffness=1.0, gravity=.08, drag=.4, radius=.010, colliders=['hair']), 'skirt_': dict(stiffness=6.0, gravity=.06, drag=.3, radius=.015, colliders=['skirt'])}
META = {'name': 'character', 'version': '1', 'authors': ['(作者の名前)'], 'licenseUrl': 'https://vrm.dev/licenses/1.0/', 'avatarPermission': 'onlyAuthor', 'allowExcessivelyViolentUsage': False, 'allowExcessivelySexualUsage': False, 'commercialUsage': 'personalNonProfit', 'allowPoliticalOrReligiousUsage': False, 'allowAntisocialOrHateUsage': False, 'creditNotation': 'required', 'allowRedistribution': False, 'modification': 'prohibited'}


def colliders(J, h):
    """骨の位置から、頭, 首, 胸, 腰, 上腕, 太ももの当たりを作る。h は身長"""
    k = h / 1.5; c = [('hair', 'head', (0, .09 * k, -.005), .098 * k, None), ('hair', 'neck', (0, .02 * k, -.01), .045 * k, None), ('hair', 'upperChest' if 'upperChest' in J else 'chest', (0, .03 * k, -.005), .085 * k, None), ('hair', 'spine', (0, .05 * k, 0), .085 * k, None)]
    for s, x in (('left', 1), ('right', -1)): c += [('hair', s + 'UpperArm', (.02 * k * x, 0, 0), .034 * k, (.14 * k * x, 0, 0)), ('skirt', s + 'UpperLeg', (0, -.03 * k, 0), .055 * k, (-.002 * x, -.29 * k, 0))]
    for z, a, r in ((.033, .045, .068), (0, .085, .060), (-.045, .045, .063)): c += [('skirt', 'hips', (x * a * k, -.03 * k, z * k), r * k, (x * a * k, -.12 * k, z * k)) for x in (1, -1)]
    return [dict(group=g, bone=b, offset=o, radius=r, tail=t) for g, b, o, r, t in c]


def build(files, out, conf=None, height=1.5):
    conf = conf or {}; hide = set(conf.get('hide', [])); G = [glbio.load(f) for f in files]; bn = bytearray(); j = {k: [] for k in ('nodes', 'meshes', 'skins', 'materials', 'textures', 'images', 'samplers', 'accessors', 'bufferViews')}; ni = {}
    for g, _ in G:      # 骨は名前で重ねる。同じ名前なのに位置が違えば、別の体から作った部品なので止める
        n = g['nodes']; par = {c: i for i, x in enumerate(n) for c in x.get('children', [])}; order = []

        def visit(i): order.append(i); [visit(c) for c in n[i].get('children', [])]
        visit(0)
        for i in order:
            nm = n[i]['name']
            if nm not in ni:
                ni[nm] = len(j['nodes']); j['nodes'].append({'name': nm, 'translation': n[i]['translation']})
                if i in par: j['nodes'][ni[n[par[i]]['name']]].setdefault('children', []).append(ni[nm])
            elif max(abs(a - b) for a, b in zip(j['nodes'][ni[nm]]['translation'], n[i]['translation'])) > 1e-5: raise SystemExit(f'{nm} の位置が部品どうしで違います。全部の部品を同じ体から作り直してください')
        for i in order:
            c = n[i].get('extensions', {}).get('VRMC_node_constraint')
            if c: c = copy.deepcopy(c); r = c['constraint']['rotation']; r['source'] = ni[n[r['source']]['name']]; j['nodes'][ni[n[i]['name']]]['extensions'] = {'VRMC_node_constraint': c}
    roots = [0]
    for g, b in G:
        while len(bn) % 4: bn.append(0)
        o = len(bn); bn += b; O = {k: len(j[k]) for k in j}
        for x in g['bufferViews']: j['bufferViews'].append({**x, 'byteOffset': x.get('byteOffset', 0) + o})
        for a in g['accessors']:
            a = copy.deepcopy(a)
            if 'bufferView' in a: a['bufferView'] += O['bufferViews']
            if 'sparse' in a: a['sparse']['indices']['bufferView'] += O['bufferViews']; a['sparse']['values']['bufferView'] += O['bufferViews']
            j['accessors'].append(a)
        j['images'] += [{**x, 'bufferView': x['bufferView'] + O['bufferViews']} for x in g.get('images', [])]; j['samplers'] += g.get('samplers', []); j['textures'] += [{'source': x['source'] + O['images'], **({'sampler': x['sampler'] + O['samplers']} if 'sampler' in x else {})} for x in g.get('textures', [])]

        def fix(d):
            for x in d.values():
                if isinstance(x, dict):
                    if 'index' in x: x['index'] += O['textures']
                    fix(x)
        for m in g['materials']: m = copy.deepcopy(m); fix(m); j['materials'].append(m)
        s = g['skins'][0]; j['skins'].append({'joints': [ni[g['nodes'][i]['name']] for i in s['joints']], 'inverseBindMatrices': s['inverseBindMatrices'] + O['accessors'], 'skeleton': 0})
        for x in g['nodes']:
            if 'mesh' not in x or x['name'] in hide: continue
            m = copy.deepcopy(g['meshes'][x['mesh']])
            for p in m['primitives']:
                p['attributes'] = {k: v + O['accessors'] for k, v in p['attributes'].items()}; p['indices'] += O['accessors']; p['material'] += O['materials']
                for t in p.get('targets', []):
                    for k in t: t[k] += O['accessors']
            j['meshes'].append(m); roots.append(len(j['nodes'])); j['nodes'].append({'name': x['name'], 'mesh': len(j['meshes']) - 1, 'skin': O['skins']})

    def compact(L, refs):      # 使わなくなった物(隠した体の部分など)を取り除いて詰める
        used = {}; [r[0].__setitem__(r[1], used.setdefault(r[0][r[1]], len(used))) for r in refs]; return [L[i] for i in used]
    pr = [p for m in j['meshes'] for p in m['primitives']]
    j['materials'] = compact(j['materials'], [(p, 'material') for p in pr])

    def tex(d): return [y for x in d.values() if isinstance(x, dict) for y in ([(x, 'index')] if 'index' in x else []) + tex(x)]
    j['textures'] = compact(j['textures'], [r for m in j['materials'] for r in tex(m)]); j['images'] = compact(j['images'], [(t, 'source') for t in j['textures']]); j['samplers'] = compact(j['samplers'], [(t, 'sampler') for t in j['textures'] if 'sampler' in t])
    use = sorted({x['skin'] for x in j['nodes'] if 'skin' in x}); j['skins'] = [j['skins'][i] for i in use]
    for x in j['nodes']:
        if 'skin' in x: x['skin'] = use.index(x['skin'])
    j['accessors'] = compact(j['accessors'], [(p['attributes'], k) for p in pr for k in p['attributes']] + [(p, 'indices') for p in pr] + [(t, k) for p in pr for t in p.get('targets', []) for k in t] + [(s, 'inverseBindMatrices') for s in j['skins']])
    refs = [(a, 'bufferView') for a in j['accessors'] if 'bufferView' in a] + [(a['sparse'][k], 'bufferView') for a in j['accessors'] if 'sparse' in a for k in ('indices', 'values')] + [(i, 'bufferView') for i in j['images']]; nb = bytearray(); j['bufferViews'] = compact(j['bufferViews'], refs); bv = []
    for x in j['bufferViews']:
        while len(nb) % 4: nb.append(0)
        bv.append({**x, 'byteOffset': len(nb)}); nb.extend(bn[x['byteOffset']:x['byteOffset'] + x['byteLength']])
    j['bufferViews'] = bv; bn = nb
    # 表情
    L = [(i, j['meshes'][n['mesh']]['extras']['targetNames']) for i, n in enumerate(j['nodes']) if 'mesh' in n and j['meshes'][n['mesh']].get('extras', {}).get('targetNames')]; bind = lambda ks: [{'node': n, 'index': t.index(k), 'weight': 1} for n, t in L for k in ks if k in t]; cx = conf.get('expressions', {})

    def expr(ks, name):
        o = OVER.get(name, ('none',) * 3); c = cx.get(name, {}); return {'morphTargetBinds': bind(ks), 'isBinary': c.get('binary', False), 'overrideBlink': c.get('blink', o[0]), 'overrideLookAt': c.get('lookAt', o[1]), 'overrideMouth': c.get('mouth', o[2])}
    have = {k for _, t in L for k in t}; ex = {k: expr([k], k) for k in PRESET if k in have}; ex['blink'] = expr(['blinkLeft', 'blinkRight'], 'blink'); ex['neutral'] = expr([], 'neutral'); cu = {k: expr([k], k) for k in have if k not in PRESET}
    # 人型の骨, 当たり, 揺れ
    hb = {n: {'node': i} for n, i in ni.items() if not n.startswith(('hair_', 'skirt_', 'x_'))}; CL = conf.get('colliders') or colliders(ni, height); names = list(dict.fromkeys(c['group'] for c in CL)); C = [{'node': ni[c['bone']], 'shape': {'capsule': {'offset': list(c['offset']), 'radius': c['radius'], 'tail': list(c['tail'])}} if c.get('tail') else {'sphere': {'offset': list(c['offset']), 'radius': c['radius']}}} for c in CL]; CG = [{'name': g, 'colliders': [i for i, c in enumerate(CL) if c['group'] == g]} for g in names]
    SP = {**SPRING, **conf.get('springs', {})}; sp = []
    for nm in [n for n in ni if n.endswith('_0') and n.startswith(('hair_', 'skirt_', 'x_'))]:
        b = nm[:-2]; ch = [x for x in (f'{b}_{i}' for i in range(20)) if x in ni and 'VRMC_node_constraint' not in j['nodes'][ni[x]].get('extensions', {})]; k = max((k for k in SP if b.startswith(k)), key=len, default=None)
        if not ch or not k: continue
        s = {**SPRING['hair_'], **SP[k]}; last = j['nodes'][ni[ch[-1]]]; e = len(j['nodes']); j['nodes'].append({'name': b + '_end', 'translation': [t * .9 for t in last['translation']]}); last.setdefault('children', []).append(e)      # 先端の端点。無いと最後の骨が揺れない
        sp.append({'name': b, 'joints': [{'node': ni[x], 'hitRadius': s['radius'], 'stiffness': s['stiffness'], 'gravityPower': s['gravity'], 'gravityDir': [0, -1, 0], 'dragForce': s['drag']} for x in ch] + [{'node': e}], 'colliderGroups': [names.index(g) for g in s['colliders'] if g in names]})
    la = conf.get('lookAt', {}); rm = lambda k, d: {'inputMaxValue': 90, 'outputScale': la.get(k, d)}
    eye = [j['nodes'][ni[e]]['translation'] for e in ('leftEye', 'rightEye') if e in ni]; off = [0, eye[0][1], eye[0][2]] if eye else [0, .06, .06]
    used = sorted({k for n in j['nodes'] for k in n.get('extensions', {})} | {'KHR_materials_unlit', 'VRMC_materials_mtoon', 'VRMC_vrm', 'VRMC_springBone'})
    ext = {'VRMC_vrm': {'specVersion': '1.0', 'meta': {**META, **conf.get('meta', {})}, 'humanoid': {'humanBones': hb}, 'expressions': {'preset': ex, 'custom': cu}, 'firstPerson': {'meshAnnotations': [{'node': i, 'type': 'auto'} for i in roots[1:]]}, 'lookAt': {'offsetFromHeadBone': off, 'type': 'bone' if eye else 'expression', 'rangeMapHorizontalInner': rm('horizontal', 8), 'rangeMapHorizontalOuter': rm('horizontal', 8), 'rangeMapVerticalDown': rm('vertical', 6), 'rangeMapVerticalUp': rm('vertical', 6)}}}
    if sp: ext['VRMC_springBone'] = {'specVersion': '1.0', 'colliders': C, 'colliderGroups': CG, 'springs': sp}
    else: used.remove('VRMC_springBone')
    while len(bn) % 4: bn.append(0)
    j = {k: v for k, v in j.items() if v}; j.update(asset={'version': '2.0', 'generator': 'character-vrm'}, scene=0, scenes=[{'nodes': roots}], extensionsUsed=used, buffers=[{'byteLength': len(bn)}], extensions=ext); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); glbio.save(out, j, bn); return j


if __name__ == '__main__':
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    from cfg import Cfg
    q = Cfg(sys.argv[1]); c = q.d; files = sys.argv[3:] or q.models(); j = build(files, sys.argv[2], {'hide': c.get('hide_under_clothes', []), **c.get('vrm', {})}, c.get('height_m', 1.5))
    print(f"{sys.argv[2]}: 節 {len(j['nodes'])}, 材質 {len(j['materials'])}, 絵 {len(j['images'])}, 揺れ {len(j['extensions'].get('VRMC_springBone', {}).get('springs', []))}, 表情 {len(j['extensions']['VRMC_vrm']['expressions']['preset'])}+{len(j['extensions']['VRMC_vrm']['expressions']['custom'])}")
    if 'meta' not in c.get('vrm', {}): print('利用条件(vrm.meta)が書かれていません。一番きつい条件を入れました。人に決めてもらってください')
