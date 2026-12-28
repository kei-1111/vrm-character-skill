"""モデルを設定画と同じ並びと大きさで描く。画像生成に渡す「清書の下絵」にする。

  python -I insheet.py 設定.json 絵の名前 出力.png [--model モデル] [--clay]

使い方のこつ: 新しい会話で、この1枚だけを渡し、「位置と形は1ミリも変えずに、絵として清書する」と頼む。元の設定画も一緒に渡すと、元の絵のほうをなぞられて失敗する。
返ってきた絵はモデルと位置がそろっているので、線の太さや塗りをそのまま読み取れる。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg

if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('sheet', None, '設定の sheets の名前'), ('out', None, '出力の画像'), ('--model', None, 'モデル'), ('--clay', False, '粘土の見た目にする'))
    m = C.model(q.model); im = C.image(q.sheet); H, W = im.shape[:2]; o = np.full((H, W, 3), C.bg, np.uint8); n = 0
    for k in C.views:
        v = C.view(k)
        if v['sheet'] != q.sheet: continue
        cx, cy, w, h = v['frame']; p = 1 / v['mpp']; a = C.shot(m, v, clay=q.clay, alpha=True); X = int(round(v['axis'][0] + (cx - w / 2) * p)); Y = int(round(v['axis'][1] - (cy - v['pivot'] + h / 2) * p))
        if 'cut_below' in v: a[int((h / 2 - (v['cut_below'] - cy)) * p):] = 0
        y0, y1, x0, x1 = max(Y, 0), min(Y + a.shape[0], H), max(X, 0), min(X + a.shape[1], W); a = a[y0 - Y:y1 - Y, x0 - X:x1 - X]; t = a[..., 3:] / 255.; o[y0:y1, x0:x1] = (a[..., :3] * t + o[y0:y1, x0:x1] * (1 - t)).astype(np.uint8); n += 1
    print(f'{n} 向きを描きました →', cfg.write(q.out, o))
