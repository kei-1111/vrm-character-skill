"""動かした時に、服の下の肌が突き抜けて見える所を数える。

  python -I skinout.py 設定.json 出力フォルダ --motion 動き.json [--model モデル] [--margin 0.01]
  (動き.json は tools/motion/motion.mjs で作る。省くと、腕を下ろすだけの簡単な姿勢で見る)

初めの姿勢でどの向きからも見えず、見えている肌から 1cm より奥にある肌を「隠れているはずの肌」とし、姿勢ごとに12の向きから見て、一番手前に出てきた画素を数える(1画素=1mm)。
もう1つ、「服の表より手前に出た胴と脚の肌」も数える(貫通)。すそから見えている太ももが、布を突き抜けて前へ出た時はこちらに出る。
肌の見分けは設定の skin(メッシュ名の正規表現)。服の裏地は、名前の最後か途中に _in を付けておく。0 が目標だが、数の多い姿勢の絵を見て、本当に見えてはいけない所かを確かめる。
初めの姿勢で首や袖の奥が見えている所は「見えてよい肌」になるので、出力の絵も見る。"""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, cfg, model
from scipy.spatial import cKDTree

VW = [(y, 0) for y in (0, -40, 40, 90, -90, 180, 145, -145)] + [(0, 35), (180, 35), (-60, 25), (60, 25)]
MORE = [(180, -50), (0, -50), (90, -40), (-90, -40), (90, 40), (-90, 40)]


def through(m, L, tid, T, a, y, p, box, prev):
    """胴と脚の肌が、服の外向きの面より手前(15cm 以内)に出ている画素。初めから出ていた所(prev)は除く"""
    PN = np.concatenate([n for _, n in m.posed(**a)]); nz = (PN[T].mean(1) @ model.cam(y, p).T)[:, 2]; k = {k: v for k, v in box.items() if k != 'only'}; f = lambda q: m.ids(y, p, **k, only=q, **a)
    si, sz = f(lambda x: x['kind'] == 1); ci, cz = f(lambda x: x['kind'] == 2); fi, fz = f(lambda x: x['mode'] < 2); z = (si >= 0) & (ci >= 0) & (fi == si) & (sz > cz + .0005) & (sz < cz + .15); o = np.zeros_like(z); o[z] = (nz[ci[z]] > .25) & np.isin(si[z], prev, invert=True) & m.leg[si[z]] & ~m.low[ci[z]]; return cv2.morphologyEx(o.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0, si


def run(C, m, poses, margin=.010, px=1000., out=None):
    sk = re.compile(C.d.get('skin', r'body|skin|Skin|SKIN')); no = re.compile(C.d.get('skin_ignore', r'$^')); L = np.array([0 if no.search(x['name']) else 1 if sk.search(x['name'] + ' ' + x['mat']) and x['mode'] < 2 else 2 for x in m.m]); tid = m.tri(); y0, H = m.height(); box = dict(cx=0, cy=H * .5, w=H * 1.15, h=H * 1.3, px=px * 1.5 / H if H > 1.5 else px, only=lambda x: x['mode'] < 2); S = L[tid] == 1; off = np.cumsum([0] + [len(x['P']) for x in m.m]); T = np.concatenate([x['T'].reshape(-1, 3) + o for x, o in zip(m.m, off)])
    for x, l in zip(m.m, L): x['kind'] = 0 if x['mode'] == 2 else 1 if l == 1 else 2 if l == 2 and not re.search(r'_in(_|$)', x['name']) and not re.search('hair|shadow|line', x['name']) else 0
    def part(x, r): nm = x['S']['names']; w = (x['WW'] * np.array([bool(re.search(r, str(nm[j]))) for j in x['JJ'].ravel()]).reshape(x['JJ'].shape)).sum(1); return w[x['T']].mean(1)
    m.leg = np.concatenate([part(x, r'Arm|Hand|Thumb|Index|Middle|Ring|Little|head|neck|Shoulder') < .2 for x in m.m]); m.low = np.concatenate([part(x, r'LowerLeg|Foot|Toes|Arm|Hand') > .3 for x in m.m]); base = {}
    for y, p in VW: o, si = through(m, L, tid, T, {}, y, p, box, []); base[y, p] = np.unique(si[o])
    seen = np.zeros(len(tid), bool)
    for y, p in VW + MORE: i, _ = m.ids(y, p, **box); seen[np.unique(i[i >= 0])] = True
    P0 = np.concatenate([p for p, _ in m.posed()]); cen = P0[T].mean(1); v = np.unique(T[S & seen]); d = cKDTree(P0[v]).query(cen)[0] if len(v) else np.full(len(cen), 1.); hid = S & ~seen & (d > margin); print(f'隠れているはずの肌 {hid.sum()} / 肌の三角形 {S.sum()}'); col = np.array([[230, 230, 230], [190, 205, 245], [215, 195, 190]], np.uint8); R = {}; ims = []; G = {}
    for k, a in poses.items():
        r = []; h = []
        for y, p in VW:
            i, _ = m.ids(y, p, **box, **a); o = i >= 0; z = np.zeros(i.shape, bool); z[o] = hid[i[o]]; r.append(int(z.sum())); u, _ = through(m, L, tid, T, a, y, p, box, base[y, p]); h.append(int(u.sum())); z |= u
            if z.sum() > 5 and out: g = np.full(i.shape + (3,), 245, np.uint8); g[o] = col[L[tid[i[o]]]]; g[z] = (255, 0, 255); c = np.argwhere(z); cy, cx = c[len(c) // 2]; g = np.pad(g, ((150, 150), (150, 150), (0, 0)), constant_values=245)[cy:cy + 300, cx:cx + 300]; ims.append((r[-1] + h[-1], C.label(g, f'{k} {y}度 {p}度: {r[-1]}+{h[-1]}mm²', 15, 24)))
        R[k] = r; G[k] = h; print(f'{k:>10}: 隠れているはずの肌 {sum(r):6d}  貫通 {sum(h):6d}  一番多い向き {VW[int(np.argmax(np.add(r, h)))]}', flush=True)
    print('全部の合計: 隠れているはずの肌', sum(map(sum, R.values())), ' 貫通', sum(map(sum, G.values())))
    if out:
        os.makedirs(out, exist_ok=True); json.dump(dict(hidden=R, through=G), open(f'{out}/skinout.json', 'w'), ensure_ascii=False)
        if ims: g = [x for _, x in sorted(ims, key=lambda t: -t[0])[:18]]; g += [np.zeros_like(g[0])] * (-len(g) % 6); print('紫=突き抜けた肌 →', cfg.write(f'{out}/skinout.png', np.vstack([np.hstack(g[i:i + 6]) for i in range(0, len(g), 6)])))
    return R


if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('out', None, '出力フォルダ'), ('--motion', '', '動きの json'), ('--model', None, 'モデル'), ('--margin', .010, '見えてよい肌からの余裕(m)'), ('--poses', '', '姿勢の名前をカンマで'))
    m = C.model(q.model, textures=False)
    if q.motion: M = json.load(open(q.motion)); P = {k: dict(mats=v) for k, v in M.items() if k != 'T' and (not q.poses or k in q.poses.split(','))}
    else: P = {k: dict(pose=k) for k in ('down45', 'down')}
    run(C, m, P, q.margin, out=q.out)
