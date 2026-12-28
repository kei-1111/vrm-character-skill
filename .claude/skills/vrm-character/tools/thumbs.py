"""サムネイルを作る: 斜め前から、背景は透明。

  python -I thumbs.py 設定.json 出力.png [--model モデル] [--yaw -25] [--size 512] [--only 正規表現]"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg

if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('out', None, '出力'), ('--model', None, 'モデル'), ('--yaw', -25., '向き'), ('--size', 512, '一辺(画素)'), ('--only', '', '描くメッシュ(正規表現)'), ('--pose', 'down', '姿勢'))
    m = C.model(q.model); _, H = m.height(); only = (lambda x: re.search(q.only, x['name'])) if q.only else None; k = dict(pose=q.pose, light=C.ldir(q.yaw), only=only, alpha=True, outline=True); a = m.draw(q.yaw, 6, 0, H / 2, H * 1.3, H * 1.3, 200 / H, **k)[..., 3] > 20; y, x = np.where(a); p = 200 / H; h = H * 1.3; X0, X1, Y0, Y1 = x.min() / p - h / 2, (x.max() + 1) / p - h / 2, H / 2 + h / 2 - (y.max() + 1) / p, H / 2 + h / 2 - y.min() / p; s = max(X1 - X0, Y1 - Y0) * 1.08
    print('→', cfg.write(q.out, m.draw(q.yaw, 6, (X0 + X1) / 2, (Y0 + Y1) / 2, s, s, q.size / s, pivot=H / 2, aa=3, **k)))
