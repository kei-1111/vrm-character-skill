"""メッシュの傷を数える。部品ごとに、形を直した後に毎回見る。

  python -I audit.py モデル.vrm [部品.glb ...]

つぶれ = 面積の無い三角形   細長い = 縦横比30より細長い   裏返り = 面の向きと法線が逆   法線の割れ = 同じ場所の点で法線が15度より違う
開いた縁 = 片側にしか面が無い辺   3枚以上 = 1つの辺に面が3枚以上   骨 = 1点に効く骨の最大の数(4 まで)   折れ = 隣の面と60度より折れている辺
目安: つぶれ, 裏返り, 3枚以上 は 0 に近く。開いた縁は、服のすそや髪の根元のようにわざと開けた所だけ。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, model


def one(m):
    P, N, T = m['P'].astype(float), m['N'].astype(float), m['T'].reshape(-1, 3); a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; n = np.cross(b - a, c - a); L = np.sqrt(np.stack([((b - a) ** 2).sum(1), ((c - b) ** 2).sum(1), ((a - c) ** 2).sum(1)], 1)).max(1); ar = np.linalg.norm(n, axis=1) / 2
    dg = ar < 1e-11; asp = L * L / np.maximum(2 * ar, 1e-14); fn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-16); flip = ((fn * N[T].mean(1)).sum(1) < 0) & ~dg
    u, inv = np.unique(np.round(P, 6), axis=0, return_inverse=True); inv = inv.ravel(); s = np.zeros((len(u), 3)); np.add.at(s, inv, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)); sn = np.linalg.norm(s, axis=1) / np.bincount(inv) < np.cos(np.radians(15 / 2))
    W = inv[T][~dg]; E = np.sort(np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1); F = np.tile(np.arange(len(W)), 3); k = E[:, 0] * len(u) + E[:, 1]; o = np.argsort(k, kind='stable'); k, f = k[o], F[o]; _, st, ct = np.unique(k, return_index=True, return_counts=True); t = st[ct == 2]; g = fn[~dg]
    dh = np.degrees(np.arccos(np.clip((g[f[t]] * g[f[t + 1]]).sum(1), -1, 1))) if len(t) else np.zeros(0)
    return dict(三角形=len(T), つぶれ=int(dg.sum()), 細長い=int((asp[~dg] > 30).sum()), 裏返り=int(flip.sum()), 法線の割れ=int(sn.sum()), 開いた縁=int((ct == 1).sum()), **{'3枚以上': int((ct > 2).sum())}, 骨=int((m['WW'] > 1e-4).sum(1).max()), 折れ=int((dh > 60).sum()))


if __name__ == '__main__':
    q = cfgless = __import__('cfg').args(__doc__, ('models', '+', 'モデルか部品'), config=False); m = model.Model(q.models, textures=False); R = [(x['name'], one(x)) for x in m.m]; K = list(R[0][1]); print('  '.join(f'{k:>6}' for k in K), ' メッシュ')
    for n, r in R: print('  '.join(f'{r[k]:>6}' for k in K), '', n)
    print('  '.join(f'{(max if k == "骨" else sum)(r[k] for _, r in R):>6}' for k in K), ' 合計')
