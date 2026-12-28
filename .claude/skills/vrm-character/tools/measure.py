"""設定画とモデルのズレを、元の絵の画素で測る。

  python -I measure.py 設定.json 出力フォルダ [--model モデルか部品フォルダ] [--views 名前,名前]

線 = 絵とモデルの「線と色の境目」を、近いもの同士の距離で両向きに測る。外形 = 人物の外側の輪郭の距離。
表の数字は「真ん中の値 / 悪い方から1割の値」。40画素で頭打ち。
重ね図: 赤=絵の線, 灰=モデルの線, 緑=重なった所。設定の boxes に部品ごとの枠(cm)を書くと、部品ごとに出る。
この数字は「直す場所を探すため」と「前より悪くなっていないかを見るため」に使う。数字だけで良し悪しを決めない。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, cfg

CAP = 40


def dist(a, b, mask):
    if not b.any(): b = b.copy(); b[0, 0] = 1
    da, db = (cv2.distanceTransform((~x).astype(np.uint8), 2, 5) for x in (a, b)); d = np.minimum(np.concatenate([db[a & mask], da[b & mask]]), CAP)
    return None if len(d) < 4 else [round(float(np.median(d)), 1), round(float(np.percentile(d, 90)), 1)]


def auto_boxes(v):
    """枠が書かれていない時: 高さを6つに分ける"""
    cx, cy, w, h = v['frame']; y = np.linspace(cy + h / 2, cy - h / 2, 7) * 100; return {f'高さ{int(b)}〜{int(a)}cm': [cx * 100 - w * 50, cx * 100 + w * 50, b, a] for a, b in zip(y[:-1], y[1:])}


def one(C, m, name, out=None):
    v = C.view(name); p = 1 / v['mpp']; cx, cy, w, h = v['frame']; q = C.shot(m, v, alpha=True); al = q[..., 3:] / 255.; a = (q[..., :3] * al + np.array(C.bg) * (1 - al)).astype(np.uint8); r = C.ref(v); ea, er = cfg.edges(a), cfg.edges(r); ma, mr = q[..., 3] > 128, cfg.figure(r); H, W = ea.shape
    row = lambda y: int(np.clip((h / 2 - (y - cy)) * p, 0, H)); full = np.ones_like(ea); full[-4:] = 0; full[:, :3] = 0; full[:, -3:] = 0
    if 'cut_below' in v: ma[row(v['cut_below']):] = 0; mr[row(v['cut_below']):] = 0; full[max(row(v['cut_below']) - 5, 0):] = 0      # 胸で切れた絵など、これより下の外形は比べない
    o = {'外形': dist(cfg.rim(mr), cfg.rim(ma), full)}
    for k, b in (v['boxes'] or auto_boxes(v)).items():
        z = np.zeros_like(ea)
        for x0, x1, y0, y1 in (b if isinstance(b[0], list) else [b]): z[row(y1 / 100):row(y0 / 100), max(0, int((w / 2 + x0 / 100 - cx) * p)):max(0, int((w / 2 + x1 / 100 - cx) * p))] = 1
        o[k] = dist(er, ea, z)
    if out:
        V = (a * .45 + 255 * .55).astype(np.uint8); V[ea] = (120, 120, 120); V[er] = (0, 0, 235); V[er & (cv2.dilate(ea.astype(np.uint8), np.ones((3, 3))) > 0)] = (60, 170, 40); cfg.write(f'{out}/{name}.png', np.hstack([r, a, V]))
    return o


if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('out', None, '出力フォルダ'), ('--model', None, 'モデル(省くと設定の model)'), ('--views', '', '見方の名前をカンマで'))
    m = C.model(q.model); res = {}
    for n in (q.views.split(',') if q.views else [k for k, v in C.views.items() if not v.get('look_only')]): res[n] = one(C, m, n, q.out); print(n, '  '.join(f'{k} {d[0]}/{d[1]}' if d else f'{k} -' for k, d in res[n].items()), flush=True)
    json.dump(res, open(f'{q.out}/score.json', 'w'), ensure_ascii=False, indent=1)
