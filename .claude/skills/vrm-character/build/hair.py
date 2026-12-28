"""髪: 頭頂から毛先まで続く、なめらかな面を先に作り、毛先だけを房に分ける。独立した毛束(横の細い房, 結んだ髪, はね毛)は strand() で足す。

細い束を最初からたくさん並べる作り方は、束どうしがめり込んで「破れた紙」に見えやすく、外形も合わせにくい。
座標は Mesh と同じ(x=キャラの左, y=上, z=前, m)。角度は 0=正面, 90=キャラの左, 180=後ろ (度)。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.interpolate import PchipInterpolator as PI
from mesh import Mesh, Surface, ss, grid, normals, spline, key


def head_radius(P, T, axis, az, ys):
    """頭の皮の、軸からの遠さ [角度, 高さ]。軸から外へ水平に線を伸ばし、最後に皮を抜ける所を測る。髪の外形がこれより内側に入らないように使う"""
    P = np.asarray(P, float); a, b, c = (P[T[:, i]] for i in range(3)); e1, e2 = b - a, c - a; o = np.zeros((len(az), len(ys)))
    for i, q in enumerate(np.radians(az)):
        d = np.array([np.sin(q), 0, np.cos(q)]); h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-14; f = 1 / np.where(ok, det, 1)
        for k, y in enumerate(ys): s = np.array([0, y, axis]) - a; u = f * (s * h).sum(1); r = np.cross(s, e1); v = f * (r @ d); t = f * (e2 * r).sum(1); m = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0); o[i, k] = t[m].max() if m.any() else 0
    return o


class Sheet:
    """1枚の髪の面。

    outline  {角度: [[高さ y, 軸からの遠さ r], ...]}  頭頂から下へ。正面と真横と斜めの絵の外形から読む。軸は (0, *, axis)
    valleys  [[角度, y], ...]  房と房の間の谷。左から右ではなく、角度の小さい順
    tips     [[角度, y], ...]  谷と谷の間の毛先(谷の数 - 1)
    lens     房の真ん中のふくらみ m。縁は薄くなる   groove  谷から上へ続く溝の深さ m   thick  裏との間 m"""

    def __init__(s, name, outline, valleys, tips, axis=0., lens=.004, groove=.0015, thick=.003, rows=26, cols=8, low=12, bulge=.35):
        s.name, s.axis = name, axis; s.V = np.array(valleys, float); s.K = np.array(tips, float); assert len(s.K) == len(s.V) - 1, '毛先の数は、谷の数より1つ少なくしてください'; s.AZ = np.array(sorted(float(k) for k in outline)); n = 200; C = []
        for a in s.AZ:      # 角度ごとの外形を、長さで均等に並べ直す
            q = np.array(outline[a] if a in outline else outline[str(int(a)) if a == int(a) else str(a)], float); l = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; f = PI(l, q, axis=0)(np.linspace(0, l[-1], 400)); d = np.r_[0, np.cumsum(np.hypot(*np.diff(f, axis=0).T))]; C.append(np.c_[np.interp(np.linspace(0, d[-1], n), d, f[:, 0]), np.interp(np.linspace(0, d[-1], n), d, f[:, 1])])
        s.C = np.array(C); s.n = n; s.f = PI(s.AZ, s.C, axis=0) if len(s.AZ) > 1 else (lambda a: np.repeat(s.C, len(np.atleast_1d(a)), 0)); s.g = (lens, groove, thick); s.size = (rows, cols, low, bulge); s.build()

    def pos(s, az, t):
        """角度 az(度) と、頭頂から毛先への割合 t(0〜1) の場所"""
        az = np.asarray(az, float); C = s.f(np.clip(az, s.AZ[0], s.AZ[-1])); i = np.clip(np.asarray(t, float), 0, 1) * (s.n - 1); j = np.minimum(i.astype(int), s.n - 2); f = (i - j)[:, None]; k = np.arange(len(az)); q = C[k, j] * (1 - f) + C[k, j + 1] * f; a = np.radians(az); return np.stack([np.sin(a) * q[:, 1], q[:, 0], np.cos(a) * q[:, 1] + s.axis], 1)

    def at(s, az, y):
        """高さ y になる t"""
        C = s.f(np.clip(np.atleast_1d(np.asarray(az, float)), s.AZ[0], s.AZ[-1])); return np.array([np.interp(-v, -c[:, 0], np.linspace(0, 1, s.n)) for c, v in zip(C, np.broadcast_to(y, (len(C),)))])

    def build(s):
        rows, nc, low, bulge = s.size; lens, groove, thick = s.g; tv, tk = s.at(*s.V.T), s.at(*s.K.T); K = len(s.K); D = []; lob = []; T = []; ix = {}

        def add(a, t, l=0): D.append((a, t)); lob.append(l); return len(D) - 1
        w = np.concatenate([np.linspace(0, 1, nc + 1)[(0 if k == 0 else 1):] + k for k in range(K)]); A = np.interp(w, np.arange(K + 1), s.V[:, 0]); B = np.interp(w, np.arange(K + 1), tv); u = np.linspace(0, 1, rows + 1) ** 1.05
        for r in range(rows + 1):
            for c in range(len(w)): ix[r, c] = add(A[c], B[c] * max(u[r], .002))
        for r in range(rows):
            for c in range(len(w) - 1): T += [(ix[r, c], ix[r + 1, c], ix[r + 1, c + 1]), (ix[r, c], ix[r + 1, c + 1], ix[r, c + 1])]
        s.edge = []
        for k in range(K):      # 房: 両側の縁が毛先の1点に集まる
            a0, a1, at_, t0, t1, tt = s.V[k, 0], s.V[k + 1, 0], s.K[k, 0], tv[k], tv[k + 1], tk[k]; row = [ix[rows, k * nc + c] for c in range(nc + 1)]; f = np.linspace(0, 1, low + 1)[1:-1]; e = lambda a, t, x: (a + (at_ - a) * (x ** (1 + 2 * bulge)), t + (tt - t) * x); el, er = [row[0]], [row[-1]]
            for x in f:
                (la, lt), (ra, rt) = e(a0, t0, x), e(a1, t1, x); new = [add(la + (ra - la) * q, lt + (rt - lt) * q, 1) for q in np.linspace(0, 1, nc + 1)]; el.append(new[0]); er.append(new[-1])
                for c in range(nc): T += [(row[c], new[c], new[c + 1]), (row[c], new[c + 1], row[c + 1])]
                row = new
            t = add(at_, tt, 1); T += [(row[c], t, row[c + 1]) for c in range(nc)]; s.edge.append(el + [t] + er[::-1])
        s.D = D = np.array(D); T = np.array(T); P = s.pos(*D.T); N = normals(P, T); c = np.stack([0 * P[:, 0], P[:, 1] - .02, 0 * P[:, 0] + s.axis], 1)
        if ((P - c) * N).sum() < 0: T = T[:, ::-1]; N = -N
        # 厚み: 房の真ん中をふくらませ、谷の線を上へ細く続ける
        col = np.interp(D[:, 0], s.V[:, 0], np.arange(K + 1)); fr = np.abs(col - np.floor(np.minimum(col, K - 1e-9)) - .5) * 2; lt = np.interp(D[:, 0], s.V[:, 0], tv); up = ss(.25, 1., D[:, 1] / np.maximum(lt, 1e-6)); from_edge = np.full(len(D), np.inf)
        for e in s.edge:
            q = P[e]; d = np.array([np.min(np.linalg.norm(q - p, axis=1)) if l else np.inf for p, l in zip(P, lob)]); from_edge = np.minimum(from_edge, d)
        b = np.where(np.isfinite(from_edge), 1 - (1 - np.clip(from_edge / .012, 0, 1)) ** 2, 1 - fr ** 4 * up); P = P + N * (lens * b * up - groove * (1 - b) * up)[:, None]; s.P, s.T = P, T; s.N = normals(P, T); s.b = b; r = key(P); E = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]; q = np.sort(r[E], 1); _, i, n = np.unique(q, axis=0, return_index=True, return_counts=True); s.rim = E[i[n == 1]]; s.rim = s.rim[(D[s.rim, 1] > .02).any(1)]

    def keep(s, face, margin=.004):
        """頭の皮より margin 以上外に出す"""
        s.P = face.push(s.P, margin, reach=.05); s.N = normals(s.P, s.T); return s

    def meshes(s, W, tex, mat, inner='#4a4552', ol=((.25, .2, .25), 1.1), **k):
        """表(輪郭線つき), 裏(暗い色, 線なし), 縁。W は weights() の結果"""
        from paint import hx, to
        U = np.c_[np.interp(s.D[:, 0], [s.V[0, 0], s.V[-1, 0]], [.02, .98]), .01 + .98 * s.D[:, 1]]; t = np.where(s.b < .05, 0, 1.) * s.g[2] * np.clip(s.b, .15, 1); Q = s.P - s.N * t[:, None]; flat = to(np.ones((8, 8, 3)) * hx(inner)); a, b = s.rim.T; n = len(s.P)
        R = np.r_[np.c_[a, a + n, b], np.c_[b, a + n, b + n]]; f = np.r_[s.P, Q]; o = [dict(name=s.name, P=s.P, N=s.N, U=U, T=s.T, W=W, tex=tex, mat=mat, ol=ol, **k), dict(name=s.name + '_in', P=f, N=np.r_[s.N, -s.N], U=np.full((2 * n, 2), .5), T=np.r_[s.T[:, ::-1] + n, R], W=np.r_[W, W], tex=flat, mat=mat + '_in', double=True, shade=(.75, .75, .85))]; return o


def strand(path, width, thick, out, n=20, m=6, twist=0.):
    """独立した毛束1本。path 通り道の点, width/thick は根元から先までの値の並び(m), out 外を向く向き。断面は真ん中が厚く、両端が鋭い。返り値 Mesh(重みは空, U の縦は根元0→先1)"""
    p = spline(path, n); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); o = np.broadcast_to(np.asarray(out, float), p.shape); s = np.cross(d, o); s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9); o = np.cross(s, d); a = np.radians(twist) * np.linspace(0, 1, n)[:, None]; s, o = s * np.cos(a) + o * np.sin(a), o * np.cos(a) - s * np.sin(a); x = np.linspace(0, 1, n); w = np.interp(x, np.linspace(0, 1, len(width)), width); h = np.interp(x, np.linspace(0, 1, len(thick)), thick); w[-1] = h[-1] = 0; q = np.linspace(-1, 1, m + 1); ring = np.r_[np.c_[q, 1 - q ** 2], np.c_[q[-2:0:-1], -.35 * (1 - q[-2:0:-1] ** 2)]]; P = p[:, None] + s[:, None] * (ring[None, :, :1] * w[:, None, None] / 2) + o[:, None] * (ring[None, :, 1:] * h[:, None, None]); k = len(ring); T = grid(n, k, True); T = T[np.linalg.norm(np.cross(P.reshape(-1, 3)[T[:, 1]] - P.reshape(-1, 3)[T[:, 0]], P.reshape(-1, 3)[T[:, 2]] - P.reshape(-1, 3)[T[:, 0]]), axis=1) > 1e-12]; U = np.stack(np.broadcast_arrays((ring[None, :, 0] + 1) / 2, x[:, None]), -1); f = P.reshape(-1, 3); c = np.repeat(p, k, 0); g = np.cross(f[T[:, 1]] - f[T[:, 0]], f[T[:, 2]] - f[T[:, 0]]); T = T if (g * (f[T].mean(1) - c[T].mean(1))).sum() > 0 else T[:, ::-1]; return Mesh(f, U.reshape(-1, 2), np.zeros((len(f), 0)), T)


def chain(name, pts, parent='head'):
    """揺れ骨の鎖 {名前_0: (位置, 親), 名前_1: ...}。名前は hair_ で始める"""
    return {f'{name}_{i}': (np.asarray(p, float), parent if i == 0 else f'{name}_{i - 1}') for i, p in enumerate(pts)}


def weights(P, bones, chains, axis=0., parent='head', full=1.):
    """重みの表(列は bones, そのあとに鎖の骨)。鎖の根元より上は頭に付け、下へ行くほど鎖に移す。となりの鎖との間は角度でなめらかに分ける。
    chains: {名前: 点の並び}。partglb.write には同じ順の chain() を渡す"""
    nb = len(bones); L = list(chains.items()); W = np.zeros((len(P), nb + sum(len(p) for _, p in L))); hi = bones.index(parent)
    if not L: W[:, hi] = 1; return W
    az = lambda q: np.degrees(np.arctan2(q[..., 0], q[..., 2] - axis)); a = az(P); c = np.array([az(np.mean(p, 0)) for _, p in L]); d = np.abs((a[:, None] - c[None] + 180) % 360 - 180); s = 1 / (d + 4.) ** 3; s /= s.sum(1, keepdims=True); o = nb
    for k, (_, p) in enumerate(L):
        p = np.asarray(p, float); y = np.r_[p[:, 1] + (p[0, 1] - p[-1, 1]) / max(len(p) - 1, 1) * .35, -9]; f = np.stack([ss(y[i], y[i] - .35 * abs(p[0, 1] - p[-1, 1]) / max(len(p) - 1, 1) - .015, P[:, 1]) for i in range(len(p))], 1) * full; r = f - np.c_[f[:, 1:], np.zeros(len(P))]; W[:, o:o + len(p)] += r * s[:, k:k + 1]; o += len(p)
    W[:, hi] += 1 - W.sum(1); return W


def paint_sheet(s, color, dark, light=None, size=1024, line=1.0, tip=None, shine=None):
    """面1枚ぶんの絵: 地の色, 谷から上へ伸びる束の線, 毛先の色, つや。角度と t の並びのまま描く。色は '#rrggbb'"""
    from paint import Vec, hx, mix, sm, to
    k = size; v, u = (np.mgrid[:k, :k] + .5) / k; c = np.ones((k, k, 3)) * hx(color); a0, a1 = s.V[0, 0], s.V[-1, 0]; X = lambda a: np.interp(a, [a0, a1], [.02, .98]) * k; Y = lambda t: (.01 + .98 * np.asarray(t)) * k; tv = s.at(*s.V.T)
    if tip: c = mix(c, np.ones_like(c) * hx(tip), sm(.72, 1., v) * .8)
    if shine: h = np.exp(-((v - shine[1] - .012 * np.sin(u * 55) - .008 * np.sin(u * 131)) / shine[2]) ** 2); c = mix(c, np.ones_like(c) * hx(shine[0]), np.clip(h * 1.6 - .6, 0, 1))
    V = Vec(k, k, 2); w = k / 1024 * line; rng = np.random.default_rng(3)
    for (a, _), t in list(zip(s.V, tv))[1:-1]: L = rng.uniform(.25, .5); V.stroke([(X(a), Y(t + .02)), (X(a) + rng.uniform(-6, 6), Y(t - L / 2)), (X(a) * .85 + .15 * k / 2, Y(max(t - L, .06)))], [5.5 * w, 3.5 * w, .6 * w], hx(dark))
    for (a, _), t in zip(s.K, s.at(*s.K.T)):
        for q in (-1, 1): L = rng.uniform(.12, .3); V.stroke([(X(a) + q * 9 * w, Y(t - .07)), (X(a) + q * 14 * w, Y(t - .07 - L / 2)), (X(a) + q * 6 * w, Y(t - .07 - L))], [.5 * w, 2.4 * w, .5 * w], hx(dark), .7)
    o = V.done(); return to(mix(c, o[..., :3], o[..., 3]))
