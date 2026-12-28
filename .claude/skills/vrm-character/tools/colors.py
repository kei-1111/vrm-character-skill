"""絵とモデルの色を、部品の枠ごとにくらべる。明るい所と影の、2つの代表色を取り出して並べる。

  python -I colors.py 設定.json 見方 [--model モデル] [--png 見本.png]

テクスチャの色はこの「絵の色」を使い、影は材質の影色で出す。光は設定の drawing_light に合わせて描いている。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, cfg


def two(px):
    """代表の2色と割合。線の黒と、背景の色は除く"""
    if len(px) < 30: return None
    L = cfg.lab(px[None])[0].astype(np.float32); _, l, c = cv2.kmeans(L, 3, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS); n = np.bincount(l.ravel(), minlength=3); o = sorted(sorted(range(3), key=lambda i: -n[i])[:2], key=lambda i: -c[i, 0]); return [(np.median(px[l.ravel() == i], 0).astype(int), n[i] / len(px)) for i in o]


if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('view', None, '見方の名前'), ('--model', None, 'モデル'), ('--png', '', '色見本の保存先'))
    import measure
    cv2.setRNGSeed(1); m = C.model(q.model); v = C.view(q.view); r = C.ref(v); al = C.shot(m, v, alpha=True); a, k = al[..., :3], al[..., 3] > 250; fr = cv2.erode(cfg.figure(r).astype(np.uint8), np.ones((5, 5))) > 0; e = cv2.dilate(cfg.edges(r).astype(np.uint8), np.ones((3, 3))) > 0; p = 1 / v['mpp']; cx, cy, w, h = v['frame']; sw = []
    for n, b in (v['boxes'] or measure.auto_boxes(v)).items():
        z = np.zeros(r.shape[:2], bool)
        for x0, x1, y0, y1 in (b if isinstance(b[0], list) else [b]): z[max(0, int((h / 2 - (y1 / 100 - cy)) * p)):max(0, int((h / 2 - (y0 / 100 - cy)) * p)), max(0, int((w / 2 + x0 / 100 - cx) * p)):max(0, int((w / 2 + x1 / 100 - cx) * p))] = 1
        s, t = two(r[z & fr & ~e]), two(a[z & k & ~e])
        if not s or not t: continue
        h_ = lambda c: '#%02x%02x%02x' % tuple(int(x) for x in c[0][::-1]); d = [float(np.linalg.norm(cfg.lab(np.uint8(x[0])[None, None])[0, 0].astype(float) - cfg.lab(np.uint8(y[0])[None, None])[0, 0])) for x, y in zip(s, t)]
        print(f'{n}: 明るい所 絵 {h_(s[0])} モデル {h_(t[0])} 差 {d[0]:.0f} / 暗い所 絵 {h_(s[1])}({s[1][1] * 100:.0f}%) モデル {h_(t[1])}({t[1][1] * 100:.0f}%) 差 {d[1]:.0f}'); g = np.zeros((60, 480, 3), np.uint8); [g.__setitem__((slice(None), slice(i * 120, i * 120 + 120)), c) for i, c in enumerate((s[0][0], t[0][0], s[1][0], t[1][0]))]; sw.append(C.label(g, f'{n}  絵の明/モデルの明/絵の暗/モデルの暗', 15, 24))
    if q.png and sw: cfg.write(q.png, np.vstack(sw)); print('→', q.png)
