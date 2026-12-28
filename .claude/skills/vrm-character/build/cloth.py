"""服: 体の面を写して外へ離す服(shell)と、輪を縦に積む服(rings)。スカートの重みと揺れ骨もここで作る。

体を服に合わせて動かさない。食いこむ時は、隠れる体を消す, 服の重みを体の重みに近づける, 服を離す, の順で直す。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mesh import Mesh, Surface, Near, ss, grid, normals, even, four


def two_sided(m, name, mat, tex, inner, thick=.0016, ol=((.2, .2, .3), 1.), shade=(.78, .8, .9), **k):
    """表(輪郭線つき)と、裏と縁(線なし)。すそや口から裏が見えても穴にならない"""
    from paint import hx, to
    N = m.normals(); Q = m.P - N * thick; e = m.rim(); a, b = e.T; n = len(m.P); f = np.r_[m.P, Q]; T = np.r_[m.T[:, ::-1] + n, np.c_[a, a + n, b], np.c_[b, a + n, b + n]]
    return [dict(name=name, P=m.P, N=N, U=m.U, W=m.W, T=m.T, mat=mat, tex=tex, ol=ol, shade=shade, **k), dict(name=name + '_in', P=f, N=np.r_[N, -N], U=np.full((2 * n, 2), .5), W=np.r_[m.W, m.W], T=T, mat=mat + '_in', tex=to(np.ones((8, 8, 3)) * hx(inner)), double=True, shade=shade)]


def shell(body, cuts, ease, smooth=14, margin=.004, fine=1):
    """体の面を写して作る服。
    body   体の Mesh(重みつき)
    cuts   点の並び P を受けて値を返す関数の並び。値が 0 以下の側だけ残る(すそ, そで口, えりぐり)
    ease   P を受けて、体からどれだけ離すか(m)を返す関数"""
    m = body
    for f in cuts: m = m.clip(np.asarray(f(m.P), float))
    m = m.subdiv(fine) if fine else m; s = Surface(body.P, body.T); w = Near(body.P, body.W); m.P = m.P + m.normals() * np.asarray(ease(m.P))[:, None]; m.smooth(.5, smooth, rim=.3); m.P = s.push(m.P, margin); m.smooth(.4, 3, rim=.2); m.P = s.push(m.P, margin * .8); m.W = four(even(m.P, w(m.P))); return m


def rings(rows, n=96, power=2.2, wave=None):
    """輪を縦に積んだ筒。rows [[y, 横の半分, 後ろ z, 前 z], ...] 上から下へ。wave(角度[rad], y の割合 0〜1) は外へのふくらみ(m): ひだ, すその波。返り値 (点 [段, 列, 3], 角度)"""
    R = np.array(rows, float); a = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = np.cos(a), np.sin(a); r = (np.abs(c) ** power + np.abs(s) ** power) ** (-1 / power); t = np.linspace(0, 1, len(R)); P = np.stack([np.stack([s * r * h, 0 * a + y, (f + b) / 2 + c * r * (f - b) / 2], 1) for y, h, b, f in R]); d = np.stack([s, 0 * s, c], 1)
    if wave is not None: P = P + d[None] * np.array([wave(a, x) for x in t])[..., None]
    return P, a


# 布が左の太ももの骨に直接付いていく割合(%)。行: 正面 0度 から左へ 10度ごと, 列: すそ 0 → 腰 1 の割合。
# 完成したモデルで、座る, 歩く, 走る, 足を上げる姿を使って合わせた値を、丈の割合に直した物。新しいスカートの出発点にする
LEG = np.array([[37, 36, 36, 34, 29, 22, 16, 12, 9, 0], [69, 70, 70, 67, 61, 50, 39, 29, 18, 0], [82, 83, 83, 82, 78, 72, 60, 43, 25, 0], [81, 82, 83, 82, 80, 77, 69, 50, 29, 0], [76, 78, 79, 79, 77, 73, 66, 50, 31, 0], [65, 66, 68, 69, 68, 65, 58, 47, 32, 0], [53, 54, 55, 55, 54, 51, 45, 37, 27, 0], [45, 48, 48, 47, 44, 38, 32, 25, 18, 0], [40, 43, 44, 43, 38, 30, 22, 15, 10, 0], [35, 39, 41, 40, 34, 24, 16, 9, 3, 0], [30, 33, 35, 34, 28, 20, 11, 5, 0, 0], [26, 28, 28, 26, 22, 15, 9, 4, 0, 0], [24, 25, 25, 22, 18, 12, 7, 3, 0, 0], [23, 23, 23, 20, 16, 11, 7, 3, 1, 0], [22, 23, 23, 21, 17, 11, 7, 4, 1, 0], [22, 22, 22, 21, 17, 11, 6, 3, 1, 0], [21, 19, 18, 16, 13, 8, 5, 3, 1, 0], [14, 12, 11, 9, 7, 5, 3, 2, 1, 0], [6, 5, 4, 3, 2, 2, 1, 1, 0, 0]]) / 100
SKIRT = [('F', 0), ('FL', 45), ('L', 90), ('BL', 135), ('B', 180), ('BR', 225), ('R', 270), ('FR', 315)]      # 揺れ骨の鎖の名前と向き(0=正面, 90=キャラの左)
HELP = {'F': (('left', .15), ('right', .15)), 'FL': (('left', .30),), 'FR': (('right', .30),), 'L': (('left', .20),), 'R': (('right', .20),)}      # 付け根の補助の骨が、太ももの回転に付いていく割合


def leg_weight(az, h):
    """角度(度, +が左)と、すそ 0 → 腰 1 の割合から、左の太ももへの重み"""
    from scipy.ndimage import map_coordinates
    a = (np.asarray(az, float) + 180) % 360 - 180; r = np.r_[np.zeros((3, 10)), LEG]      # 正面をまたいだ反対側は 30度で 0 にする
    return np.clip(map_coordinates(r, [(3 + a / 10).clip(0, 21), np.clip(h, 0, 1) * 9], order=1, mode='nearest'), 0, 1)


def skirt_bones(P, a, levels=(.12, .42, .72)):
    """スカートの筒 P から揺れ骨の鎖を作る。levels は腰 0 → すそ 1 の割合。返り値 partglb.write の extra"""
    X = {}; n = P.shape[0] - 1
    for c, d in SKIRT:
        k = int(np.argmin(np.abs((np.degrees(a) - d + 180) % 360 - 180))); pt = [np.array([np.interp(v * n, np.arange(n + 1), P[:, k, i]) for i in range(3)]) for v in levels]; pa = 'hips'; h = HELP.get(c, ())
        for q, (s, w) in enumerate(h): X[f'skirt_{c}_{q}'] = (pt[0], pa, (s + 'UpperLeg', w)); pa = f'skirt_{c}_{q}'
        for i, p in enumerate(pt): X[f'skirt_{c}_{i + len(h)}'] = (p, pa if i == 0 else f'skirt_{c}_{i + len(h) - 1}')
    return X


def skirt_weights(P, a, bones, extra, levels=(.12, .42, .72), leg=1.):
    """重みの表 (点, bones + extra)。太もも(直接) + 腰 + 揺れ骨。動かして脚が出る所があれば leg を上げるより先に、ひだの幅と丈を見直す"""
    nr, nc = P.shape[:2]; h = 1 - np.linspace(0, 1, nr)[:, None].repeat(nc, 1).ravel(); az = np.degrees(np.tile(a, nr)); cols = list(bones) + list(extra); W = np.zeros((nr * nc, len(cols))); L, R = leg_weight(az, h) * leg, leg_weight(-az, h) * leg; q = np.maximum(L + R, 1); L, R = L / q, R / q; r = 1 - L - R; W[:, cols.index('leftUpperLeg')] = L; W[:, cols.index('rightUpperLeg')] = R; d = 1 - h; f = ss(0, levels[0] * 1.6, d); W[:, cols.index('hips')] = r * (1 - f); m = [(levels[i] + levels[i + 1]) / 2 for i in range(len(levels) - 1)]; g = [ss(x - .10, x + .10, d) for x in m]; lv = [1 - g[0]] + [g[i] * (1 - g[i + 1]) for i in range(len(g) - 1)] + [g[-1]]; step = 360 / len(SKIRT); t = (az % 360) / step; i0 = np.floor(t).astype(int) % len(SKIRT); u = t - np.floor(t); u = (ss(0, 1, u) + u) / 2; k = np.arange(len(W))
    for i, w in ((i0, 1 - u), ((i0 + 1) % len(SKIRT), u)):
        for l in range(len(levels)): c = np.array([cols.index(f'skirt_{n}_{l + len(HELP.get(n, ()))}') for n, _ in SKIRT]); np.add.at(W, (k, c[i]), f * r * w * lv[l])
    return four(W)


def ease_out(P, Q, rows=1.6, cols=3.):
    """rings の点 P を push で Q へ押し出した後の段差をならす。押した量を上下左右へ広げるだけなので、内側へは戻らない"""
    from scipy import ndimage as nd
    d = Q - P; k = np.linalg.norm(d, axis=-1); r = P * [1, 0, 1] - (P * [1, 0, 1]).mean(1, keepdims=True); r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-9); m = ('nearest', 'wrap')
    k = np.maximum(nd.gaussian_filter(nd.maximum_filter(k, (3, 5), mode=m), (rows, cols), mode=m), k * .999); return P + r * k[..., None]


def tube(P, W, reps=1):
    """rings の点の並びを Mesh にする。絵の横は1周で reps 回"""
    nr, nc = P.shape[:2]; Q = np.concatenate([P, P[:, :1]], 1).reshape(-1, 3); w = W.reshape(nr, nc, -1); w = np.concatenate([w, w[:, :1]], 1).reshape(len(Q), -1); U = np.stack(np.broadcast_arrays(np.linspace(0, reps, nc + 1)[None], np.linspace(0, 1, nr)[:, None]), -1).reshape(-1, 2); T = grid(nr, nc + 1); f = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]]); c = np.repeat(P.mean(1), nc + 1, 0); T = T if (f * (Q[T].mean(1) - c[T].mean(1))).sum() > 0 else T[:, ::-1]; return Mesh(Q, U, w, T)
