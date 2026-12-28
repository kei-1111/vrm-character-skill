"""glb / vrm を読み、姿勢と表情を付けて描く。Blender はいらない(gcc か clang だけ使う)。

座標: x=画面の右(キャラの左手側), y=上, z=キャラの正面。単位はメートル。
向き yaw: 0=正面, 90=キャラの右側から見た真横(顔は画面の右を向く), 180=真後ろ, 負=キャラの左側から。
pitch: 正=上から見下ろす。
VRM 0.x は後ろ向きに入っているので、読む時に正面を +z にそろえる。"""
import os, io, json, ctypes, hashlib, subprocess, tempfile, shutil
import numpy as np
from PIL import Image
import glbio

HERE = os.path.dirname(os.path.abspath(__file__))
_fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
_ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
_dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
s2l = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
l2s = lambda a: np.where(a <= .0031308, a * 12.92, 1.055 * np.clip(a, 0, None) ** (1 / 2.4) - .055)


def _lib():
    src = os.path.join(HERE, 'ras.c')
    h = hashlib.md5(open(src, 'rb').read()).hexdigest()[:12]
    d = os.path.join(tempfile.gettempdir(), f'character-vrm-kit-{os.getuid() if hasattr(os, "getuid") else 0}')
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f'ras-{h}.so')
    if not os.path.exists(so):
        cc = next((c for c in ('gcc', 'clang', 'cc') if shutil.which(c)), None)
        if not cc:
            raise SystemExit('C のコンパイラ(gcc か clang)が見つかりません。描画の道具 ras.c を組み立てるために必要です')
        t = so + f'.{os.getpid()}'
        subprocess.check_call([cc, '-O3', '-shared', '-fPIC', '-o', t, src, '-lm'])
        os.replace(t, so)
    L = ctypes.CDLL(so)
    L.tex_new.restype = ctypes.c_void_p
    return L


LIB = _lib()


def rot(axis, deg):
    v = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[axis]
    a = np.radians(deg); x, y, z = v; c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def cam(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    R1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R2 = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return R2 @ R1


# 腕を下ろした立ち姿。角度は (骨, 軸, 度)。先に書いた骨から順に回す
def arms_down(d=72):
    return [('leftShoulder', 'z', -6), ('rightShoulder', 'z', 6), ('leftUpperArm', 'z', -(d - 6)), ('rightUpperArm', 'z', d - 6), ('leftLowerArm', 'z', -5), ('rightLowerArm', 'z', 5)]


POSES = {'T': [], 'down': arms_down(), 'down45': arms_down(45)}
VRM0_PRESET = {'joy': 'happy', 'sorrow': 'sad', 'fun': 'relaxed', 'a': 'aa', 'i': 'ih', 'u': 'ou', 'e': 'ee', 'o': 'oh', 'blink_l': 'blinkLeft', 'blink_r': 'blinkRight'}


def _trs(n):
    if 'matrix' in n:
        return np.array(n['matrix'], float).reshape(4, 4).T
    M = np.eye(4); x, y, z, w = n.get('rotation', [0, 0, 0, 1]); s = n.get('scale', [1, 1, 1])
    M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(s)
    M[:3, 3] = n.get('translation', [0, 0, 0]); return M


class Model:
    """paths: 1つか複数の glb/vrm。hide: 描かないメッシュ名(または材質名)"""

    def __init__(s, paths, hide=(), textures=True):
        s.m = []; s.files = [paths] if isinstance(paths, str) else list(paths); s.tx = {}; s.expr = {}; s._pc = {}; hide = set(hide)
        for p in s.files:
            s._load(p, hide, textures)

    def _load(s, p, hide, textures):
        j, b = glbio.load(p); nd = j['nodes']; par = {c: i for i, n in enumerate(nd) for c in n.get('children', [])}
        G = [None] * len(nd)

        def world(i):
            if G[i] is None: G[i] = (world(par[i]) if i in par else np.eye(4)) @ _trs(nd[i])
            return G[i]
        for i in range(len(nd)): world(i)
        ex = j.get('extensions', {}); v0 = 'VRM' in ex and 'VRMC_vrm' not in ex; F = np.diag([-1., 1., -1., 1.]) if v0 else np.eye(4)
        human = {}
        if v0: human = {h['bone']: h['node'] for h in ex['VRM']['humanoid']['humanBones']}
        elif 'VRMC_vrm' in ex: human = {k: v['node'] for k, v in ex['VRMC_vrm']['humanoid']['humanBones'].items()}
        rev = {i: k for k, i in human.items()}
        names = [n.get('name', f'node{i}') for i, n in enumerate(nd)]
        s.v0 = v0
        S = dict(J=np.array([(F @ G[i])[:3, 3] for i in range(len(nd))]), par=[par.get(i, -1) for i in range(len(nd))], names=names, human=dict(human) or {n: i for i, n in enumerate(names)}, F=F, G=G)

        def tex(i, ch, srgb):
            k = (p, i, ch)
            if k not in s.tx:
                a = np.asarray(Image.open(io.BytesIO(glbio.image_bytes(j, b, i))).convert('RGBA' if ch == 4 else 'L')).astype(np.float32) / 255
                if ch == 4: a = np.concatenate([s2l(a[..., :3]), a[..., 3:]], -1)
                elif srgb: a = s2l(a)
                a = np.ascontiguousarray(a, np.float32); s.tx[k] = ctypes.c_void_p(LIB.tex_new(_fp(a), a.shape[1], a.shape[0], ch))
            return s.tx[k]

        def graytex(i):      # 粘土の見た目で、抜きの形だけを残した灰色の絵
            k = (p, i, 'gray')
            if k not in s.tx: a = np.array(Image.open(io.BytesIO(glbio.image_bytes(j, b, i))).convert('RGBA')).astype(np.float32) / 255; a[..., :3] = .72; a = np.ascontiguousarray(a); s.tx[k] = ctypes.c_void_p(LIB.tex_new(_fp(a), a.shape[1], a.shape[0], 4))
            return s.tx[k]

        def white():
            if 'w' not in s.tx: a = np.ones((2, 2, 4), np.float32); s.tx['w'] = ctypes.c_void_p(LIB.tex_new(_fp(a), 2, 2, 4))
            return s.tx['w']
        idx = {}
        for ni, n in enumerate(nd):
            if 'mesh' not in n: continue
            me = j['meshes'][n['mesh']]; nm = n.get('name') or me.get('name', f'mesh{n["mesh"]}')
            for pr in me['primitives']:
                mt = j['materials'][pr['material']] if 'material' in pr else {}
                mn = mt.get('name', '')
                if nm in hide or mn in hide: continue
                at = pr['attributes']; P = glbio.accessor(j, b, at['POSITION']).astype(float); N = glbio.accessor(j, b, at['NORMAL']).astype(float) if 'NORMAL' in at else np.zeros_like(P)
                T = glbio.accessor(j, b, pr['indices']).reshape(-1, 3).astype(np.int32)
                tn = me.get('extras', {}).get('targetNames') or pr.get('extras', {}).get('targetNames') or [str(i) for i in range(len(pr.get('targets', [])))]
                D = {t: glbio.accessor(j, b, q['POSITION']).astype(float) for t, q in zip(tn, pr.get('targets', []))}
                if 'skin' in n:
                    sk = j['skins'][n['skin']]; jo = np.array(sk['joints']); ib = glbio.accessor(j, b, sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float) if 'inverseBindMatrices' in sk else np.tile(np.eye(4), (len(jo), 1, 1))
                    JJ = jo[glbio.accessor(j, b, at['JOINTS_0']).astype(int)]; WW = glbio.accessor(j, b, at['WEIGHTS_0']).astype(float); WW /= np.maximum(WW.sum(1, keepdims=True), 1e-12)
                    B = np.zeros((len(nd), 4, 4)); B[jo] = np.array([F @ G[a] for a in jo]) @ ib; A = np.einsum('nk,nkab->nab', WW, B[JJ])
                else:
                    JJ = np.full((len(P), 4), ni); WW = np.tile([1., 0, 0, 0], (len(P), 1)); A = np.tile(F @ G[ni], (len(P), 1, 1))
                # 使わない頂点を落とす(1つの頂点列を材質ごとに分け合うモデルのため)
                u, inv = np.unique(T, return_inverse=True); T = inv.reshape(-1, 3).astype(np.int32); A = A[u]; JJ, WW = JJ[u], WW[u]
                P = np.einsum('nab,nb->na', A[:, :3, :3], P[u]) + A[:, :3, 3]; N = np.einsum('nab,nb->na', A[:, :3, :3], N[u]); D = {k: np.einsum('nab,nb->na', A[:, :3, :3], d[u]) for k, d in D.items()}
                U = glbio.accessor(j, b, at['TEXCOORD_0'])[u].astype(np.float32) if 'TEXCOORD_0' in at else np.zeros((len(P), 2), np.float32)
                e = mt.get('extensions', {}).get('VRMC_materials_mtoon', {}); pb = mt.get('pbrMetallicRoughness', {}); bt = pb.get('baseColorTexture'); al = mt.get('alphaMode', 'OPAQUE')
                M = np.zeros(18, np.float32); sh = e.get('shadeColorFactor', [.72, .70, .78])
                if v0:
                    q = next((q for q in ex['VRM'].get('materialProperties', []) if q.get('name') == mn), {}); sh = list(s2l(np.array(q.get('vectorProperties', {}).get('_ShadeColor', [.87, .85, .9, 1])[:3])))
                M[:3] = sh; M[3] = e.get('shadingShiftFactor', 0); M[4] = e.get('shadingToonyFactor', .9); M[8:11] = e.get('parametricRimColorFactor', [0] * 3); M[11] = e.get('parametricRimFresnelPowerFactor', 5); M[12] = e.get('parametricRimLiftFactor', 0); M[13] = mt.get('alphaCutoff', .5)
                d = dict(name=nm, mat=mn, P=P, N=N, U=U, T=T, JJ=JJ, WW=WW, D=D, S=S, mode={'OPAQUE': 0, 'MASK': 1, 'BLEND': 2}[al], dbl=mt.get('doubleSided', False), M=M, bc=None, ss=None, ssc=1, rm=None, cl=0, ol=None, olw=None, gray=None, file=p, base=np.array(pb.get('baseColorFactor', [1, 1, 1, 1])[:3], np.float32))
                if textures:
                    d['bc'] = tex(bt['index'], 4, 1) if bt else white()
                    d['gray'] = (lambda i: lambda: graytex(i))(bt['index']) if bt and al != 'OPAQUE' else None
                    if bt and 'textures' in j: smp = j.get('samplers', [{}]); d['cl'] = int((smp[j['textures'][bt['index']].get('sampler', 0)] if smp else {}).get('wrapT') == 33071)
                    if 'shadingShiftTexture' in e: d['ss'] = tex(e['shadingShiftTexture']['index'], 1, 0); d['ssc'] = e['shadingShiftTexture'].get('scale', 1)
                    if 'rimMultiplyTexture' in e and max(M[8:11]) > 0: d['rm'] = tex(e['rimMultiplyTexture']['index'], 1, 1)
                    if e.get('outlineWidthMode', 'none') != 'none':
                        d['ol'] = (e.get('outlineWidthFactor', 0), e.get('outlineColorFactor', [0, 0, 0]))
                        if 'outlineWidthMultiplyTexture' in e:
                            a = np.asarray(Image.open(io.BytesIO(glbio.image_bytes(j, b, e['outlineWidthMultiplyTexture']['index']))).convert('RGB'))[..., 1].astype(float) / 255
                            d['olw'] = a[np.clip((U[:, 1] % 1 * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((U[:, 0] % 1 * a.shape[1]).astype(int), 0, a.shape[1] - 1)]
                idx.setdefault(ni, []).append(len(s.m)); s.m.append(d)
        # 表情の名前 → (メッシュの番号, モーフの名前, 強さ)
        ms = lambda ni, k: [(i, list(s.m[i]['D'])[k]) for i in idx.get(ni, []) if k < len(s.m[i]['D'])]
        if 'VRMC_vrm' in ex:
            E = ex['VRMC_vrm'].get('expressions', {})
            for k, x in {**E.get('preset', {}), **E.get('custom', {})}.items(): s.expr[k] = [(i, t, q.get('weight', 1)) for q in x.get('morphTargetBinds', []) for i, t in ms(q['node'], q['index'])]
        elif v0:
            bym = {}
            for i, n in enumerate(nd):
                if 'mesh' in n: bym.setdefault(n['mesh'], []).append(i)
            for x in ex['VRM'].get('blendShapeMaster', {}).get('blendShapeGroups', []):
                k = x.get('presetName', 'unknown'); k = VRM0_PRESET.get(k, k if k != 'unknown' else x.get('name', '')); s.expr[k] = [(i, t, q['weight'] / 100) for q in x.get('binds', []) for ni in bym.get(q['mesh'], []) for i, t in ms(ni, q['index'])]

    # ---- 姿勢
    def height(s):
        a = np.concatenate([m['P'][:, 1] for m in s.m]); return float(a.min()), float(a.max())

    def posed(s, pose=(), ex=None, mats=None):
        """各メッシュの (位置, 法線)。pose: POSES の名前か [(骨,軸,度)]。ex: {表情かモーフの名前: 強さ}。mats: motion.mjs が書いた {節の名前: 16個の行列}"""
        if isinstance(pose, str): pose = POSES[pose]
        key = (tuple(map(tuple, pose)), tuple(sorted((ex or {}).items())), id(mats) if mats else None)
        if key in s._pc: return s._pc[key]
        ad = {}
        for k, v in (ex or {}).items():
            if k in s.expr:
                for i, t, w in s.expr[k]: ad.setdefault(i, []).append((t, w * v))
            else:
                for i, m in enumerate(s.m):
                    if k in m['D']: ad.setdefault(i, []).append((k, v))
        Qs = {}; out = []
        for i, m in enumerate(s.m):
            S = m['S']
            if id(S) not in Qs:
                n = len(S['J']); Q = np.tile(np.eye(4), (n, 1, 1))
                if mats:
                    for k, nm in enumerate(S['names']):
                        if nm in mats: Q[k] = S['F'] @ np.array(mats[nm], float).reshape(4, 4).T @ np.linalg.inv(S['F'] @ S['G'][k])
                else:
                    for bn, ax, dg in pose:
                        if bn not in S['human']: continue
                        b_ = S['human'][bn]; h = (Q[b_] @ np.r_[S['J'][b_], 1])[:3]; X = np.eye(4); X[:3, :3] = rot(ax, dg); X[:3, 3] = h - X[:3, :3] @ h
                        for k in range(n):
                            q = k
                            while q != -1 and q != b_: q = S['par'][q]
                            if q == b_: Q[k] = X @ Q[k]
                Qs[id(S)] = Q
            P = m['P']
            for t, w in ad.get(i, []): P = P + w * m['D'][t]
            A = np.einsum('nk,nkab->nab', m['WW'], Qs[id(S)][m['JJ']]); N = np.einsum('nab,nb->na', A[:, :3, :3], m['N']); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            out.append((np.einsum('nab,nb->na', A[:, :3, :3], P) + A[:, :3, 3], N))
        if len(s._pc) > 12: s._pc.clear()
        s._pc[key] = out; return out

    # ---- 描く
    def draw(s, yaw=0, pitch=0, cx=0, cy=.8, w=1.8, h=1.8, px=600, pose=(), ex=None, mats=None, pivot=None, light=(-.30, .60, .75), follow=False, outline=False, dist=None, bg=(217, 218, 218), aa=1, clay=False, only=None, alpha=False):
        """枠の中央 (cx,cy) は見る面の上のメートル。pivot: 上下に傾ける時の中心の高さ(省くと cy)。
        light: 光が来る向き。follow=True ならカメラに付いて回る。outline: 輪郭線。dist: カメラまでの距離m(省くと平行投影)。
        aa: 1=アプリに近い粗さ, 3 以上=なめらか。clay: 色と絵を外した粘土の見た目。戻り: BGR の uint8 (alpha=True なら BGRA)"""
        W, H = int(round(w * px)), int(round(h * px)); W2, H2 = W * aa, H * aa; im = np.zeros((H2, W2, 4), np.float32); im[..., :3] = 0 if alpha else s2l(np.array(bg, float)[::-1] / 255); zb = np.full((H2, W2), 1e9, np.float32)
        R = cam(yaw, pitch); lv = np.array(light, float); lv /= np.linalg.norm(lv); lv = R.T @ lv if follow else lv
        pv = cy if pivot is None else pivot; PN = s.posed(pose, ex, mats)
        od = [(i, 0) for k in ((0, 1) if clay else (0, 1, 2)) for i, m in enumerate(s.m) if m['mode'] == k and (only is None or only(m))]
        if outline: od = [q for q in od if s.m[q[0]]['mode'] < 2] + [(i, 1) for i, _ in od if s.m[i]['ol']] + [q for q in od if s.m[q[0]]['mode'] == 2]
        for i, o in od:
            m = s.m[i]; P, N = PN[i]
            if o: P = P + N * (m['ol'][0] * (m['olw'] if m['olw'] is not None else 1) * np.ones(len(P)))[:, None]
            q = (P - [0, pv, 0]) @ R.T; q[:, 0] -= cx; q[:, 1] -= cy - pv
            sc = dist / np.maximum(dist - q[:, 2], 1e-3) if dist else np.ones(len(q))
            V = np.stack([(q[:, 0] * sc / w + .5) * W2, (.5 - q[:, 1] * sc / h) * H2, (-1 / np.maximum(dist - q[:, 2], 1e-3) if dist else -q[:, 2]) + (1e-5 if o else 0), sc], 1).astype(np.float32)
            vd = np.tile(R.T @ [0, 0, 1.], (len(q), 1)) if not dist else (np.array([cx, cy - pv, dist]) @ R) + [0, pv, 0] - P
            M = m['M'].copy(); M[5:8] = lv
            if clay: M[:3] = (.10, .10, .12); M[3] = 0; M[4] = 0; M[8:11] = 0
            if o: M[14] = 1; M[15:18] = m['ol'][1]
            tx = (m['gray']() if m['gray'] else s._gray()) if clay else m['bc']
            LIB.draw(_fp(im), _fp(zb), W2, H2, _fp(np.ascontiguousarray(V)), _fp(np.ascontiguousarray(m['U'])), _fp(np.ascontiguousarray(N, np.float32)), _fp(np.ascontiguousarray(vd, np.float32)), _ip(np.ascontiguousarray(m['T'])), len(m['T']), tx, None if clay else m['ss'], ctypes.c_float(m['ssc']), None if clay else m['rm'], _fp(M), m['mode'], 2 if o else 0 if m['dbl'] else 1, int(m['cl']), 0)
        if aa > 1: im = im.reshape(H, aa, W, aa, 4).mean((1, 3))
        c = im[..., :3]
        if alpha:
            a = np.clip(im[..., 3:], 0, 1); c = c / np.maximum(a, 1e-6); return np.concatenate([(np.clip(l2s(c), 0, 1)[..., ::-1] * 255 + .5), a * 255 + .5], -1).astype(np.uint8)
        return (np.clip(l2s(c), 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8).copy()

    def _gray(s):
        if 'g' not in s.tx: a = np.full((2, 2, 4), .72, np.float32); a[..., 3] = 1; s.tx['g'] = ctypes.c_void_p(LIB.tex_new(_fp(a), 2, 2, 4))
        return s.tx['g']

    def ids(s, yaw=0, pitch=0, cx=0, cy=.8, w=1.8, h=1.8, px=600, pose=(), ex=None, mats=None, pivot=None, only=None):
        """一番手前の三角形の通し番号の絵 (-1=何もない) と、奥行き(大きいほど手前)。番号は s.tri() の順"""
        W, H = int(round(w * px)), int(round(h * px)); R = cam(yaw, pitch); pv = cy if pivot is None else pivot; zb = np.full((H, W), -9e9); ib = np.full((H, W), -1, np.int32); PN = s.posed(pose, ex, mats); o = 0
        for i, m in enumerate(s.m):
            n = len(m['T'])
            if only is None or only(m):
                q = (PN[i][0] - [0, pv, 0]) @ R.T; V = np.stack([((q[:, 0] - cx) / w + .5) * W, (.5 - (q[:, 1] - (cy - pv)) / h) * H, q[:, 2]], 1)
                LIB.raster_id(_dp(np.ascontiguousarray(V)), _ip(np.ascontiguousarray(m['T'])), _ip(np.arange(o, o + n, dtype=np.int32)), n, _dp(zb), _ip(ib), H, W)
            o += n
        return ib, zb

    def tri(s):
        """三角形の通し番号 → メッシュの番号"""
        return np.concatenate([np.full(len(m['T']), i) for i, m in enumerate(s.m)])
