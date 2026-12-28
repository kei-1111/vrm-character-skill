"""VRM 1.0 の中身の点検。書き出すたびに見る。

  python -I check_vrm.py モデル.vrm [--limit スマホ|パソコン]

必須の骨, 骨の上下関係, 重み(4本まで, 合計1), 表情の割り当て, 揺れ物, 視線, 使用条件(meta), 三角形と材質と画像の量を見る。
glTF としての正しさは tools/motion/validate.cjs、実際に読みこめて動くかは tools/motion/motion.mjs で別に確かめる。"""
import os, sys, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, glbio, cfg
from PIL import Image

REQ = 'hips spine head leftUpperLeg leftLowerLeg leftFoot rightUpperLeg rightLowerLeg rightFoot leftUpperArm leftLowerArm leftHand rightUpperArm rightLowerArm rightHand'.split()
PAR = {'spine': 'hips', 'chest': 'spine', 'upperChest': 'chest', 'neck': 'upperChest chest spine', 'head': 'neck upperChest chest spine', 'leftUpperLeg': 'hips', 'leftLowerLeg': 'leftUpperLeg', 'leftFoot': 'leftLowerLeg', 'leftToes': 'leftFoot', 'leftShoulder': 'upperChest chest spine', 'leftUpperArm': 'leftShoulder upperChest chest spine', 'leftLowerArm': 'leftUpperArm', 'leftHand': 'leftLowerArm'}
PRE = 'happy angry sad relaxed surprised aa ih ou ee oh blink blinkLeft blinkRight neutral'.split()
# 目安。配信やゲームの場ごとに上限が違うので、使う所の最新の決まりも確かめる
LIM = {'スマホ': dict(三角形=40000, 材質=8, 画像の画素=2 * 2048 ** 2), 'パソコン': dict(三角形=100000, 材質=20, 画像の画素=8 * 2048 ** 2)}


def check(p, limit=None):
    j, b = glbio.load(p); bad, warn, info = [], [], []; N = j['nodes']; par = {c: i for i, n in enumerate(N) for c in n.get('children', [])}; X = j.get('extensions', {}); V = X.get('VRMC_vrm')
    if not V: bad.append('VRM 1.0 ではありません' + (' (VRM 0.x です)' if 'VRM' in X else '')); return bad, warn, info
    H = {k: v['node'] for k, v in V['humanoid']['humanBones'].items()}; inv = {v: k for k, v in H.items()}; [bad.append(f'必須の骨がありません: {k}') for k in REQ if k not in H]
    if len(inv) != len(H): bad.append('同じ骨を2つの役に使っています')
    for k, i in H.items():
        q = par.get(i)
        while q is not None and q not in inv: q = par.get(q)
        r = PAR.get(k) or (PAR.get('left' + k[5:], '').replace('left', 'right') if k.startswith('right') else None)
        if r and (q is None or inv[q] not in r.split()): bad.append(f'骨 {k} の親が {inv.get(q)} です')
        if any(abs(x) > 1e-4 for x in N[i].get('rotation', [0, 0, 0, 1])[:3]): warn.append(f'骨 {k} に初めから回転が入っています')
    nt = 0; mt = set()
    for m in j['meshes']:
        for pr in m['primitives']:
            A = pr['attributes']; W = glbio.accessor(j, b, A['WEIGHTS_0']).astype(float) if 'WEIGHTS_0' in A else None; nt += (j['accessors'][pr['indices']] if 'indices' in pr else j['accessors'][A['POSITION']])['count'] // 3; mt.add(pr.get('material'))
            if W is None: warn.append(f'{m.get("name")}: 骨の重みがありません'); continue
            e = np.abs(W.sum(1) - 1).max()
            if e > .01: bad.append(f'{m.get("name")}: 重みの合計が1ではありません(ずれ {e:.3f})')
            if 'WEIGHTS_1' in A: warn.append(f'{m.get("name")}: 1点に5本以上の骨。多くのアプリは4本まで')
            if not np.isfinite(glbio.accessor(j, b, A['POSITION'])).all(): bad.append(f'{m.get("name")}: 位置に数でない値')
    E = V.get('expressions', {}); P = E.get('preset', {}); [warn.append(f'表情 {k} がありません') for k in PRE if k not in P and k != 'neutral']; [warn.append(f'表情 {k} が空です') for k, v in P.items() if k != 'neutral' and not (v.get('morphTargetBinds') or v.get('materialColorBinds') or v.get('textureTransformBinds'))]
    for k, v in list(P.items()) + list(E.get('custom', {}).items()):
        for t in v.get('morphTargetBinds', []):
            if t['index'] >= len(j['meshes'][N[t['node']]['mesh']]['primitives'][0].get('targets', [])): bad.append(f'表情 {k} が無いモーフを指しています')
    M = V.get('meta', {}); [bad.append(f'meta の {k} がありません') for k in ('name', 'authors', 'licenseUrl') if not M.get(k)]; info.append('使用条件: ' + ', '.join(f'{k}={M[k]}' for k in ('avatarPermission', 'commercialUsage', 'creditNotation', 'allowRedistribution', 'modification') if k in M)); 'lookAt' in V or warn.append('視線(lookAt)がありません'); 'firstPerson' in V or warn.append('一人称の設定(firstPerson)がありません')
    S = X.get('VRMC_springBone', {}); info.append(f'揺れ物 {len(S.get("springs", []))} 本, 当たり判定 {len(S.get("colliders", []))} 個'); [bad.append(f'揺れ物 {q.get("name")} の骨が親子になっていません') for q in S.get('springs', []) for a, c in zip(q['joints'], q['joints'][1:]) if a['node'] not in _up(c['node'], par)]
    im = [Image.open(io.BytesIO(glbio.image_bytes(j, b, i))).size for i in range(len(j.get('textures', [])))]; px = sum(w * h for w, h in im); [warn.append(f'画像の辺が2のべき乗ではありません {s}') for s in set(im) if any(x & (x - 1) for x in s)]; info.append(f'三角形 {nt}, 材質 {len(mt)}, 骨 {max([len(s["joints"]) for s in j.get("skins", [])] or [0])}, 画像 {len(im)}枚 (2048四方で {px / 2048 ** 2:.1f}枚ぶん), ファイル {os.path.getsize(p) / 1e6:.1f}MB')
    if limit:
        for k, v in dict(三角形=nt, 材質=len(mt), 画像の画素=px).items():
            if v > LIM[limit][k]: warn.append(f'{limit}の目安をこえています: {k} {v} (目安 {LIM[limit][k]})')
    return bad, warn, info


def _up(i, par):
    o = set()
    while i in par: i = par[i]; o.add(i)
    return o


if __name__ == '__main__':
    q = cfg.args(__doc__, ('models', '+', 'VRM'), ('--limit', '', 'スマホ か パソコン'), config=False); r = 0
    for p in q.models:
        b, w, i = check(p, q.limit or None); print(f'{p}\n  ' + '\n  '.join(i)); [print('  × ' + x) for x in b]; [print('  △ ' + x) for x in w]; print('  問題なし' if not b else f'  直す所 {len(b)}'); r |= bool(b)
    sys.exit(r)
