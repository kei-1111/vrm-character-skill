"""高さごとに、絵とモデルの外側の左右の位置をくらべる(mm)。どちらへ何 mm 動かせばよいかが分かる。

  python -I outline.py 設定.json 見方 [--model モデル] [--step 2] [--only 正規表現]

左 = 画面の左の端, 右 = 画面の右の端。+ はモデルが絵より右、- は左にある。左の + と右の - は「細すぎ」、左の - と右の + は「太すぎ」。
正面で合わせた後は、横の直しは奥行きだけ、正面の直しは左右だけを動かすと、もう片方が崩れない。"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg

if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('view', None, '見方の名前'), ('--model', None, 'モデル'), ('--step', 2., '高さの刻み(cm)'), ('--only', '', 'モデルの側で見るメッシュ(正規表現)'))
    m = C.model(q.model); v = C.view(q.view); o = (lambda x: re.search(q.only, x['name'])) if q.only else None; r = cfg.figure(C.ref(v)); a = C.shot(m, v, alpha=True, only=o)[..., 3] > 128; p = 1 / v['mpp']; cx, cy, w, h = v['frame']; print(' 高さcm   左mm   右mm   絵の幅cm  モデルの幅cm')
    for y in np.arange(np.floor((cy + h / 2) * 100 / q.step) * q.step, max((cy - h / 2) * 100, v.get('cut_below', -9) * 100), -q.step):
        i = int((h / 2 - (y / 100 - cy)) * p)
        if not 0 <= i < len(r): continue
        s, t = np.where(r[i])[0], np.where(a[i])[0]
        if len(s) and len(t): print(f'{y:7.1f} {(t[0] - s[0]) / p * 1000:7.1f} {(t[-1] - s[-1]) / p * 1000:7.1f} {np.ptp(s) / p * 100:9.1f} {np.ptp(t) / p * 100:9.1f}')
