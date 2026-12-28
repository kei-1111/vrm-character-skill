"""設定画の本当の角度, 縮尺, 中心を、モデルに合わせて測る。

  python -I fitview.py 設定.json 見方の名前 [--model モデル] [--range 25] [--only 正規表現] [--write] [--png 重ね図.png]

「斜め前35度」と頼んだ絵が本当は30度、ということがよくある。角度を読みちがえたまま形を合わせると、髪の土台や耳の位置がまるごとずれるので、
斜めの絵は必ずこれで測ってから使う。角度は絵ごとに1回だけ決めて、その後は変えない(変えると、直したのか測り方が変わったのか分からなくなる)。
正面や真横のように向きがはっきりした絵は --range 0 で、縮尺と中心だけを合わせる。
体だけの絵や髪なしの絵なら、髪や服がまだ無い段階のモデルで測れる。--only で、比べるメッシュ(材質)を選べる。"""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, cfg
from scipy.optimize import minimize

CAP = 30.


def dt(a): return cv2.distanceTransform((~a).astype(np.uint8), 2, 5)


def samp(D, x, y): return cv2.remap(D, np.float32(x)[None], np.float32(y)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=CAP * 2)[0]


def fit(C, m, v, yaws, px=700., only=None, scale=True, rng=np.random.default_rng(0)):
    """見方 v を、yaws のそれぞれで合わせる。戻り: [(点数mm, 向き, 倍率, 横mm, 縦mm)]"""
    cx, cy, w, h = v['frame']; r = C.ref(v, px); fr = cfg.figure(r); cut = int(np.clip((h / 2 - (v['cut_below'] - cy)) * px, 0, r.shape[0])) if 'cut_below' in v else r.shape[0]; fr[cut:] = 0
    er = cfg.edges(r) & (cv2.dilate(fr.astype(np.uint8), np.ones((5, 5))) > 0); rr = cfg.rim(fr); lim = np.ones_like(er); lim[max(cut - 6, 0):] = 0; lim[:, :3] = 0; lim[:, -3:] = 0; er &= lim; rr &= lim; Dr = [np.minimum(dt(rr), CAP), np.minimum(dt(er), CAP)]
    pick = lambda e, n=6000: (lambda i: i[rng.permutation(len(i))[:n]])(np.argwhere(e)[:, ::-1].astype(float)); pr = [pick(rr), pick(er)]; o0 = np.array([w * px / 2, h * px / 2]); P = .12; out = []
    if min(map(len, pr)) < 50: raise SystemExit('絵の中の人物が見つかりません。frame と axis を確かめてください')
    st = np.zeros(3)
    for y in yaws:
        q = m.draw(y, v['pitch'], cx, cy, w * (1 + 2 * P), h * (1 + 2 * P), px, pose=v['pose'], pivot=v['pivot'], aa=2, outline=True, light=C.ldir(y), alpha=True, only=only); al = q[..., 3:] / 255.; a = (q[..., :3] * al + np.array(C.bg) * (1 - al)).astype(np.uint8); f = q[..., 3] > 128; ea, ra = cfg.edges(a), cfg.rim(f); off = np.array([q.shape[1], q.shape[0]]) / 2; Dm = [np.minimum(dt(ra), CAP), np.minimum(dt(ea), CAP)]; pm = [pick(ra), pick(ea)]
        if min(map(len, pm)) < 50: continue

        def cost(t):
            s = np.exp(t[2] / 100 if scale else 0); d = t[:2]; c = 0
            for k, wt in ((0, 1.), (1, 1.)):
                g = (pm[k] - off) * s + o0 + d; i = (g[:, 1] < cut - 6) & (g[:, 0] > 3) & (g[:, 0] < r.shape[1] - 3) & (g[:, 1] > 0); u = samp(Dr[k], g[i, 0], g[i, 1]) if i.any() else np.array([CAP]); b = (pr[k] - o0 - d) / s + off; z = samp(Dm[k], b[:, 0], b[:, 1]); c += wt * (np.minimum(u, CAP).mean() + np.minimum(z, CAP).mean()) / 2
            return c + .002 * t[2] ** 2
        best = min((minimize(cost, st + np.array(q0), method='Nelder-Mead', options=dict(xatol=.05, fatol=1e-3, initial_simplex=st + np.array(q0) + np.array([[0, 0, 0], [12, 0, 0], [0, 12, 0], [0, 0, 3]]))) for q0 in ((0, 0, 0), (25, 0, 0), (-25, 0, 0), (0, 25, 1), (0, -25, -1))), key=lambda z: z.fun); t = best.x
        out.append((best.fun / px * 1000, y, float(np.exp(t[2] / 100)) if scale else 1., t[0] / px * 1000, t[1] / px * 1000))
    return out


def apply(v, sheet, r):
    """測った結果を axis と縮尺に直す"""
    _, y, s, dx, dy = r; mpp = sheet['m_per_px']; cx, cy, w, h = v['frame']; ax, ay = v['axis']; X, Y = ax + cx / mpp, ay - (cy - v.get('pivot', 0)) / mpp      # 枠の中央の画素
    n = mpp / s; X += dx / 1000 / mpp; Y += dy / 1000 / mpp; return dict(yaw=round(float(y), 1), axis=[round(float(X - cx / n), 1), round(float(Y + (cy - v.get('pivot', 0)) / n), 1)]), n


if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('view', None, '見方の名前'), ('--model', None, 'モデル'), ('--range', 25., '頼んだ角度から左右に何度まで探すか'), ('--only', '', '比べるメッシュ名か材質名(正規表現)'), ('--fix_scale', False, '縮尺を変えない'), ('--write', False, '設定に書きこむ'), ('--png', '', '重ね図'))
    m = C.model(q.model); v = C.view(q.view); only = (lambda x: re.search(q.only, x['name']) or re.search(q.only, x['mat'])) if q.only else None; y0 = v['yaw']; k = dict(only=only, scale=not q.fix_scale); R = fit(C, m, v, np.arange(y0 - q.range, y0 + q.range + .1, 5) if q.range else [y0], **k)
    if q.range:
        b = min(R)[1]; R += fit(C, m, v, [b + d for d in (-3.5, -2.5, -1.5, -.75, .75, 1.5, 2.5, 3.5)], **k); R.sort(key=lambda t: t[1]); Y = np.array([t[1] for t in R]); S = np.array([t[0] for t in R]); i = S.argmin(); n = np.abs(Y - Y[i]) < 5.1; c = np.polyfit(Y[n] - Y[i], S[n], 2) if n.sum() > 3 else [0, 0, 0]; yb = float(np.clip(Y[i] - c[1] / (2 * c[0]), Y[n].min(), Y[n].max())) if c[0] > 1e-5 else float(Y[i]); ok = Y[S < S.min() * 1.06]
        print('向きごとのズレ(mm):', '  '.join(f'{a:g}度 {b_:.2f}' for a, b_ in zip(Y, S))); r = min(fit(C, m, v, [yb], **k) + [R[i]])
        print(f'頼んだ角度 {y0:g}度 → 測った角度 {r[1]:.1f}度 (ほぼ同じ点数の幅 {ok.min():g}〜{ok.max():g}度)'); print('幅が広いので、角度は決めきれません。目や耳の見え方でも確かめてください' if ok.max() - ok.min() > 8 else '')
    else: r = R[0]
    u, n = apply(C.views[q.view] | {'pivot': v['pivot']}, C.sheets[v['sheet']], r); print(f'ズレの平均 {r[0]:.2f}mm  倍率 {r[2]:.4f}  横 {r[3]:.1f}mm  縦 {r[4]:.1f}mm'); print('axis', u['axis'], ' この見方で測った m_per_px', round(n, 8), '(今の設定', C.sheets[v['sheet']]['m_per_px'], ')')
    if q.write or q.png:
        C.views[q.view].update(u)
        same = [k for k, x in C.views.items() if x['sheet'] == v['sheet'] and k != q.view]
        if abs(n / v['mpp'] - 1) > 1e-4 and not q.fix_scale:
            if not same: C.sheets[v['sheet']]['m_per_px'] = round(n, 8)
            else: C.views[q.view]['axis'] = apply(C.view(q.view) | v, C.sheets[v['sheet']], (r[0], r[1], 1., r[3], r[4]))[0]['axis']; print(f'同じ絵を使う見方が他にもあるので、縮尺は書きかえていません({", ".join(same)})。縮尺を直す時は、正面の絵で測った値を sheets の m_per_px に入れ、全部の見方を --fix_scale で測り直してください')
        if q.png: a = C.ref(q.view); b = C.shot(m, q.view); e = cfg.edges(a); o = b.copy(); o[e] = (0, 0, 235); cfg.write(q.png, np.hstack([a, b, o]))
        if q.write:      # 測っている間に別の見方が書きこまれていても消さないよう、読み直してから、この見方と縮尺だけを書く
            j = json.load(open(C.path, encoding='utf-8')); j['views'][q.view] = C.d['views'][q.view]; k = C.d['views'][q.view]['sheet']; j['sheets'][k] = C.d['sheets'][k]; json.dump(j, open(C.path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('設定に書きました')
