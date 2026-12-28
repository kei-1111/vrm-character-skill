"""見て確かめるための並べ絵を作る。

  python -I board.py 設定.json 出力.png [--views 名前,名前] [--model モデル] [--before 前のモデル] [--height 900] [--zoom 目]

列は「絵 | モデル | 重ね(赤=絵の線)」。--before を付けると「絵 | 前 | 今」。--zoom に boxes の名前を書くと、その枠だけを大きく並べる。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, cfg

if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('out', None, '出力の画像'), ('--views', '', '見方'), ('--model', None, 'モデル'), ('--before', '', '前のモデル'), ('--height', 900, '1段の高さ(画素)'), ('--zoom', '', '枠の名前'), ('--thin', False, '重ねの線を細くする'))
    m = C.model(q.model); b = C.model(q.before) if q.before else None; rows = []
    for n in (q.views.split(',') if q.views else list(C.views)):
        v = C.view(n)
        if q.zoom:
            if q.zoom not in v['boxes']: continue
            z = v['boxes'][q.zoom]; z = [z] if not isinstance(z[0], list) else z; x0, x1, y0, y1 = min(t[0] for t in z), max(t[1] for t in z), min(t[2] for t in z), max(t[3] for t in z); v['frame'] = [(x0 + x1) / 200, (y0 + y1) / 200, (x1 - x0) / 100 * 1.08, (y1 - y0) / 100 * 1.08]
        px = q.height / v['frame'][3]; r = C.ref(v, px); a = C.shot(m, v, px); c = [('絵', r)]
        if b: c += [('前', C.shot(b, v, px)), ('今', a)]
        else: o = a.copy(); e = cfg.edges(r); o[e if q.thin or px * v['mpp'] < 1.2 else cv2.dilate(e.astype(np.uint8), np.ones((2, 2))) > 0] = (0, 0, 235); c += [('モデル', a), ('重ね', o)]
        rows.append(np.hstack([C.label(i, f'{n} {t}') for t, i in c]))
    w = max(r.shape[1] for r in rows); print('→', cfg.write(q.out, np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows])))
