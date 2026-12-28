"""書き出した VRM の見た目と形が、元の部品と同じかを確かめる。

  python -I same.py 1.vrm(か glb) 2.vrm [--hide 名前,名前]

まとめる処理で色や重みが変わっていないかを見る。点の数が同じメッシュは点ごとに、そうでなければ絵でくらべる。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg, model

if __name__ == '__main__':
    q = cfg.args(__doc__, ('a', None, '1つ目(フォルダなら中の glb ぜんぶ)'), ('b', None, '2つ目'), ('--hide', '', '描かないメッシュ'), config=False); f = lambda p: sorted(os.path.join(p, x) for x in os.listdir(p) if x.endswith('.glb')) if os.path.isdir(p) else [p]; A, B = (model.Model(f(x), hide=[h for h in q.hide.split(',') if h]) for x in (q.a, q.b)); _, H = A.height(); worst = 0; bad = 0
    pb = np.concatenate([x['P'] for x in B.m]); from scipy.spatial import cKDTree
    d = cKDTree(pb).query(np.concatenate([x['P'] for x in A.m]))[0]; print(f'点の位置のずれ 最大 {d.max() * 1000:.4f}mm')
    for ps in ('T', 'down'):
        for y in (0, -40, 90, 180, 145):
            k = dict(yaw=y, cx=0, cy=H / 2, w=H * 1.1, h=H * 1.05, px=700 / H, pose=ps, aa=2, outline=True); e = np.abs(A.draw(**k).astype(int) - B.draw(**k)).max(-1); worst = max(worst, e.max()); n = int((e > 8).sum()); bad = max(bad, n); print(f'{ps} {y}度: 違う画素 {n} 最大の色の差 {e.max()}')
    print('同じです' if d.max() < 1e-5 and bad < 50 else '違いがあります')
