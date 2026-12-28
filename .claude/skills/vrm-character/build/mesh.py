"""形を作る時の共通の部品: 切る, 細かくする, なめらかにする, 体から離す, 重みを写す。

座標は x=キャラの左が+, y=上, z=前 (メートル)。重みは (点の数, 骨の数) の表で、列の順は骨の名前の並び(BONES)。"""
import numpy as np
from scipy.spatial import cKDTree


def ss(a, b, x):
    """a で 0, b で 1 になる、なめらかな変化"""
    t = np.clip((np.asarray(x, float) - a) / (b - a + 1e-12), 0, 1); return t * t * (3 - 2 * t)


def key(P, e=2e-5): return np.unique(np.round(np.asarray(P) / e).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def normals(P, T, k=None):
    """角の大きさで重みを付けた法線。同じ場所の点は必ず同じ法線にする(絵の切れ目で影が割れない)"""
    P = np.asarray(P, float); T = np.asarray(T, int); k = key(P) if k is None else k; a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; n = np.cross(b - a, c - a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15); N = np.zeros((k.max() + 1, 3))
    for i, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))): u, v = q - p, r - p; w = np.arccos(np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-15), -1, 1)); np.add.at(N, k[T[:, i]], n * w[:, None])
    N = N[k]; return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


class Mesh:
    """A = 点の属性 [位置3, 絵の位置2, 重み...], T = 三角形。切ったり細かくしたりすると、属性も一緒に補間される"""

    def __init__(s, P, U, W, T): s.A = np.c_[P, U, W].astype(float); s.T = np.asarray(T, int)
    P = property(lambda s: s.A[:, :3], lambda s, v: s.A.__setitem__((slice(None), slice(0, 3)), v)); U = property(lambda s: s.A[:, 3:5], lambda s, v: s.A.__setitem__((slice(None), slice(3, 5)), v)); W = property(lambda s: s.A[:, 5:], lambda s, v: s.A.__setitem__((slice(None), slice(5, None)), v))

    @classmethod
    def raw(c, A, T): m = c.__new__(c); m.A = np.asarray(A, float); m.T = np.asarray(T, int).reshape(-1, 3); return m

    def pick(s, q): v, i = np.unique(s.T[q], return_inverse=True); return Mesh.raw(s.A[v], i.reshape(-1, 3))

    def clip(s, f):
        """f(点ごとの値) <= 0 の側だけ残す。境目では三角形を切る"""
        A = list(s.A); f = np.where(np.abs(f) < 1e-6, -1e-6, f); c = {}; T = []

        def mid(i, j):
            a, b = min(i, j), max(i, j)
            if (a, b) not in c: t = f[a] / (f[a] - f[b]); c[a, b] = len(A); A.append(s.A[a] * (1 - t) + s.A[b] * t)
            return c[a, b]
        for t in s.T:
            q = []
            for a in range(3):
                i, j = t[a], t[(a + 1) % 3]
                if f[i] <= 0: q.append(i)
                if f[i] * f[j] < 0: q.append(mid(i, j))
            T += [(q[0], q[a], q[a + 1]) for a in range(1, len(q) - 1)]
        r = Mesh.raw(np.array(A), T); return r.pick(np.ones(len(r.T), bool))

    def subdiv(s, n=1):
        """全部の三角形を4つに分ける"""
        for _ in range(n):
            E = np.sort(np.r_[s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]], 1); u, i = np.unique(E, axis=0, return_inverse=True); i = i.ravel().reshape(3, -1) + len(s.A); a, b, c = s.T.T; x, y, z = i; s = Mesh.raw(np.r_[s.A, (s.A[u[:, 0]] + s.A[u[:, 1]]) / 2], np.r_[np.c_[a, x, z], np.c_[x, b, y], np.c_[z, y, c], np.c_[x, y, z]])
        return s

    def smooth(s, w=.5, it=5, rim=0., back=0.):
        """となりの平均へ寄せる。rim: 縁の点を動かす割合(縁は縁どうしの平均に寄せる)。back>0 なら、縮んだぶんを戻す(しわだけ取る)"""
        k = s.key(); n = k.max() + 1; Q = np.zeros((n, 3)); Q[k] = s.P; E = np.unique(np.sort(np.r_[k[s.T[:, [0, 1]]], k[s.T[:, [1, 2]]], k[s.T[:, [2, 0]]]], 1), axis=0); E = E[E[:, 0] != E[:, 1]]; r = s.rim(); R = np.unique(np.sort(k[r], 1), axis=0) if len(r) else np.zeros((0, 2), int); on = np.zeros(n, bool); on[R.ravel()] = 1; w = np.broadcast_to(np.asarray(w, float), (len(s.A),)); W = np.zeros(n); W[k] = w

        def step(Q, f):
            def avg(E): M = np.zeros((n, 3)); c = np.zeros(n); [(np.add.at(M, E[:, a], Q[E[:, b]]), np.add.at(c, E[:, a], 1)) for a, b in ((0, 1), (1, 0))]; return M / np.maximum(c, 1)[:, None]
            M = avg(E); g = f * W
            if len(R): M[on] = avg(R)[on]; g = np.where(on, g * rim, g)
            return Q + (M - Q) * g[:, None]
        for _ in range(it):
            Q = step(Q, 1.)
            if back: Q = step(Q, -back)
        s.P = Q[k]; return s

    def key(s): return key(s.P)

    def normals(s): return normals(s.P, s.T)

    def rim(s):
        """縁の辺 (n,2)。向きは面の向きのまま"""
        k = s.key(); E = np.r_[s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]]; q = np.sort(k[E], 1); _, i, c = np.unique(q, axis=0, return_index=True, return_counts=True); return E[i[c == 1]]

    def __add__(s, o): return Mesh.raw(np.r_[s.A, o.A], np.r_[s.T, o.T + len(s.A)])

    def dict(s, **k): return dict(P=s.P, N=s.normals(), U=s.U, W=s.W, T=s.T, **k)


class Surface:
    """面への一番近い点を求める。体を渡して、服や髪が体に食いこまないようにするのに使う"""

    def __init__(s, P, T, k=20):
        s.P, s.T = np.asarray(P, float), np.asarray(T, int); s.k = min(k, len(s.T)); s.tr = cKDTree(s.P[s.T].mean(1)); s.N = normals(s.P, s.T)
        k = key(s.P)[s.T]; q, c = np.unique(np.sort(np.r_[k[:, [0, 1]], k[:, [1, 2]], k[:, [2, 0]]], 1), axis=0, return_counts=True); s.edge = np.isin(key(s.P), q[c == 1])      # 開いた縁(すそ, えりぐり)の点

    def near(s, X):
        """(一番近い点, そこの法線, 符号つきの距離(+が外), 三角形の番号, 三角形の中の位置)"""
        X = np.asarray(X, float); I = s.tr.query(X, k=s.k)[1].reshape(len(X), -1); a, b, c = (s.P[s.T[I, i]] for i in range(3)); p = X[:, None]; ab, ac, ap = b - a, c - a, p - a; dot = lambda u, v: (u * v).sum(-1); d1, d2 = dot(ab, ap), dot(ac, ap); d00, d01, d11 = dot(ab, ab), dot(ab, ac), dot(ac, ac); den = np.maximum(d00 * d11 - d01 ** 2, 1e-20); v = (d11 * d1 - d01 * d2) / den; w = (d00 * d2 - d01 * d1) / den
        ins = (v >= 0) & (w >= 0) & (v + w <= 1); best = np.where(ins, dot(p - (a + ab * v[..., None] + ac * w[..., None]), p - (a + ab * v[..., None] + ac * w[..., None])), np.inf); B = np.stack([1 - v - w, v, w], -1)
        for i, j in ((0, 1), (1, 2), (2, 0)):      # 辺の上の一番近い点
            u, z = (a, b, c)[i], (a, b, c)[j]; t = np.clip(dot(p - u, z - u) / np.maximum(dot(z - u, z - u), 1e-20), 0, 1); q = u + (z - u) * t[..., None]; e = dot(p - q, p - q); m = e < best; best = np.where(m, e, best); C = np.zeros_like(B); C[..., i] = 1 - t; C[..., j] = t; B = np.where(m[..., None], C, B)
        o = best.argmin(1); r = np.arange(len(X)); f = I[r, o]; B = B[r, o]; C = (s.P[s.T[f]] * B[..., None]).sum(1); N = (s.N[s.T[f]] * B[..., None]).sum(1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); d = X - C; return C, N, np.sqrt(best[r, o]) * np.sign(dot(d, N) + 1e-15), f, B

    def push(s, X, margin, w=1., reach=.08):
        """面から margin 以上離す。内側に入った点は外へ出す。reach より深い所は別の面なので触らない。
        開いた縁の先にある点は、中とも外とも言えないので触らない(すその下の点を「内側」と取り違えて、遠くへ飛ばすのを防ぐ)"""
        X = np.asarray(X, float); C, N, d, f, B = s.near(X); m = np.broadcast_to(margin, (len(X),)); past = (s.edge[s.T[f]] | (B < 1e-9)).all(1) & (np.abs(((X - C) * N).sum(1)) < .7 * np.abs(d)); q = (d < m) & (d > -reach) & ~past; o = X.copy(); o[q] += (N * ((m - d) * np.broadcast_to(w, (len(X),)))[:, None])[q]; return o

    def take(s, X, W):
        """面の属性 W(重みなど)を、一番近い点から写す"""
        _, _, _, f, B = s.near(X); return (np.asarray(W)[s.T[f]] * B[..., None]).sum(1)


class Near:
    """近い点の平均で属性を写す。服の重みを体から写す時、面1つから写すより、なだらかになる"""

    def __init__(s, P, W): s.t = cKDTree(P); s.W = np.asarray(W, float)

    def __call__(s, X, k=8, soft=.004): d, i = s.t.query(X, k=k); w = 1 / (d + soft) ** 2; w /= w.sum(1, keepdims=True); return (s.W[i] * w[..., None]).sum(1)


def four(W, keep=4):
    """1点に効く骨を4本までにして、合計を1にする"""
    W = np.where(np.asarray(W, float) > .004, W, 0); i = np.argsort(-W, 1)[:, keep:]; np.put_along_axis(W, i, 0, 1); return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def even(P, W):
    """同じ場所の点の重みをそろえる(動かした時に切れ目が開かない)"""
    k = key(P); S = np.zeros((k.max() + 1, W.shape[1])); np.add.at(S, k, W); return S[k] / np.bincount(k)[k][:, None]


def grid(n, m, closed=False):
    """n 段 m 列の点の並びの三角形。closed なら横が輪になる"""
    j, i = np.meshgrid(np.arange(n - 1), np.arange(m if closed else m - 1), indexing='ij'); a = (j * m + i).ravel(); b = (j * m + (i + 1) % m).ravel(); return np.r_[np.c_[a, a + m, b], np.c_[b, a + m, b + m]]


def outward(P, T, c):
    """面の向きが、点や軸 c から見て外を向くようにそろえる"""
    P = np.asarray(P); f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); return T if (f * (P[T].mean(1) - c)).sum() > 0 else T[:, ::-1]


def spline(P, n):
    """点を通るなめらかな曲線を、n 個の点で返す"""
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float)
    if len(P) == 2: return P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]
    t = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-9) ** .6)]; return CubicSpline(t / t[-1], P)(np.linspace(0, 1, n))
