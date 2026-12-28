"""届いた設定画を調べて、設定ファイルに書く数字の下書きを作る。モデルがまだ無い時に、最初に使う。

  python -I sheetinfo.py 絵.jpg --yaws 0,90,180 --height 1.52 --name body        全身の絵
  python -I sheetinfo.py 絵.jpg --yaws 0,-35,90,145,180 --height 1.52 --name head --like body_0 --into 設定.json
                                                                  頭だけの絵。--like に、先に測った全身の正面を渡すと、頭の輪郭どうしを合わせて縮尺を出す

腕を下ろした絵や、肩までの頭の絵は --pose down を付ける。

人物を見つけて、身長と足元の線から縮尺を出し、描かれ方のおかしい所(人数, 小さすぎる絵, 身長の不ぞろい, 足元の傾き, はみ出し, 背景のむら, 正面なのに左右が違う)を知らせる。
斜めの角度は題名どおりとは限らない。ここで出る yaw は頼んだ角度をそのまま書いただけなので、必ず fitview.py で測り直す。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, cfg


def figures(im, n=None):
    """人物ごとの (形, 左, 上, 右, 下)。左から順"""
    b = np.concatenate([im[:6].reshape(-1, 3), im[:, :6].reshape(-1, 3), im[:, -6:].reshape(-1, 3)]); bg = np.median(b, 0); m = cfg.solid(im, bg, 5, 30, 70); c, l, s, _ = cv2.connectedComponentsWithStats(m); o = [i for i in range(1, c) if s[i, 4] > .12 * s[1:, 4].max()] if c > 1 else []
    # 線が切れて分かれた人物をつなぐ: 横の範囲が大きく重なる物は同じ人
    G = []
    for i in sorted(o, key=lambda i: s[i, 0]):
        a, b_ = s[i, 0], s[i, 0] + s[i, 2]
        for q in G:
            if min(b_, q[2]) - max(a, q[1]) > .6 * min(b_ - a, q[2] - q[1]): q[0].append(i); q[1] = min(q[1], a); q[2] = max(q[2], b_); break
        else: G.append([[i], a, b_])
    r = []
    for q in G: z = np.isin(l, q[0]); ys, xs = np.where(z); r.append((z, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return r, tuple(int(x) for x in bg), float(np.percentile(np.abs(b - bg).max(1), 95))


def mirror_axis(z, x0, x1):
    """左右対称に一番近くなる縦の線と、その時の重なり(1で完全に対称)"""
    c = (x0 + x1) / 2; r = (x1 - x0) * .12; p = np.pad(z[:, x0:x1], ((0, 0), (x1 - x0, x1 - x0)))[::4, ::1].astype(np.float32); best = (0, c); n = p.shape[1]
    for d in np.arange(-r, r + 1, 1.):
        a = 2 * (c + d - x0 + (x1 - x0)) - 1; q = np.zeros_like(p); i = np.arange(n); j = np.round(a - i).astype(int); k = (j >= 0) & (j < n); q[:, i[k]] = p[:, j[k]]; u = np.maximum(p, q).sum(); s = float(np.minimum(p, q).sum() / max(u, 1)); best = max(best, (s, c + d))
    return best[1], best[0]


def like(im, z, y0, C, view, height):
    """頭だけの絵の縮尺: てっぺんから下への幅の変わり方を、全身の正面とくらべる"""
    v = C.view(view); b, _, _ = figures(C.image(v['sheet'])); f = min(b, key=lambda f: abs((f[1] + f[3]) / 2 - v['axis'][0])); wa = f[0][f[2]:].sum(1).astype(float) * v['mpp']; wb = z[y0:].sum(1).astype(float); n = int(np.linspace(0, 1, 2)[1] * .14 * height / v['mpp']); ya = np.arange(8, n) * v['mpp']; best = (9e9, 0)
    for q in np.exp(np.linspace(np.log(.25), np.log(1.6), 600)) * v['mpp']:
        if ya[-1] / q >= len(wb): continue
        best = min(best, (float(np.abs(np.interp(ya / q, np.arange(len(wb)), wb) * q - wa[8:n]).mean()), q))
    return best[1], best[0]


def info(path, yaws, height=None, mpp=None, name='sheet', ref=None, q_pose='T'):
    im = cfg.read(path); H, W = im.shape[:2]; F, bg, var = figures(im); warn = []; V = {}
    if W < 1500: warn.append(f'絵が小さい({W}×{H})。縮小版の可能性があります。元の大きさでダウンロードしたものを使ってください')
    if len(F) != len(yaws): warn.append(f'人物が {len(F)} 人見つかりました(向きは {len(yaws)} 個)。腕や髪が隣とつながっているか、向きの数が違います')
    if var > 10: warn.append(f'背景にむらがあります(端の色の差 {var:.0f})。無地の背景で頼み直すと、形の切り出しが安定します')
    hs = [f[4] - f[2] for f in F]; feet = [f[4] for f in F]; full = bool(height) and not ref and not mpp
    if full and hs:
        mpp = height / float(np.median(hs)); d = (max(hs) - min(hs)) * mpp * 100
        if d > height * 1.0: warn.append(f'身長が向きによって最大 {d:.1f}cm 違います')
        if (max(feet) - min(feet)) * mpp * 100 > 1.5: warn.append(f'足元の高さが最大 {(max(feet) - min(feet)) * mpp * 100:.1f}cm ずれています。向きごとに axis の縦を変えて合わせます')
    if ref and F:
        i = int(np.argmin(np.abs(yaws))) if len(F) == len(yaws) else 0; mpp, e = like(im, F[i][0], F[i][2], *ref, height); print(f'全身の正面と頭の幅をくらべた縮尺: 1画素 {mpp:.8f}m (幅の差の平均 {e * 1000:.1f}mm)')
        if e > .004: warn.append(f'頭の幅の変わり方が全身の絵と平均 {e * 1000:.1f}mm 違います。髪型の描かれ方が違うか、腕が写りこんでいます')
    if not mpp: raise SystemExit('--height が必要です。頭だけの絵では --like か --mpp も付けてください')
    for i, ((z, x0, y0, x1, y1), y) in enumerate(zip(F, yaws)):
        if min(x0, y0) <= 2 or x1 >= W - 2 or (full and y1 >= H - 2): warn.append(f'{i + 1}人目({y}度)が絵の端で切れています')
        if y in (0, 180):
            ax, sc = mirror_axis(z, x0, x1)
            if sc < .9: warn.append(f'{i + 1}人目({y}度)は左右の形が {100 - sc * 100:.0f}% 違います。片側に髪が寄るなど、わざとなら問題ありません')
        else: ys, xs = np.where(z[int(y0 + (y1 - y0) * (.75 if full else .55)):int(y0 + (y1 - y0) * (.9 if full else .8))]); ax = float(np.median(xs)) if len(xs) else (x0 + x1) / 2
        ay = float(np.median(feet)) if full and max(feet) - min(feet) < .012 / mpp else float(y1) if full or not height else float(y0 + height / mpp); w = round((x1 - x0) * mpp * 1.08, 3); h = round((y1 - y0) * mpp * 1.06, 3)
        V[f'{name}_{y}'] = dict(sheet=name, yaw=y, axis=[round(float(ax), 1), round(ay, 1)], frame=[round(((x0 + x1) / 2 - ax) * mpp, 3), round((ay - (y0 + y1) / 2) * mpp, 3), w, h], pose=q_pose)
        if not full: V[f'{name}_{y}']['cut_below'] = round((ay - y1) * mpp + .015, 3)      # 胸で切れた絵: これより下は比べない
    o = im.copy()
    for (z, x0, y0, x1, y1), v in zip(F, V.values()): cv2.rectangle(o, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 230), 2); a = int(v['axis'][0]); cv2.line(o, (a, int(y0)), (a, int(y1)), (200, 120, 0), 2); cv2.line(o, (int(x0), int(v['axis'][1])), (int(x1), int(v['axis'][1])), (60, 170, 40), 2)
    return dict(background=list(bg[::-1]), sheets={name: dict(file=os.path.abspath(path), m_per_px=round(mpp, 8))}, views=V), warn, o


if __name__ == '__main__':
    q = cfg.args(__doc__, ('image', None, '設定画'), ('--yaws', '0,90,180', '左から順の向き'), ('--height', 0., '身長(m)。全身の絵の時'), ('--mpp', 0., '1画素が何メートルか。分かっている時'), ('--like', '', '頭だけの絵の時: 全身の正面の見方の名前(--into の設定にある物)'), ('--name', 'body', '絵の名前'), ('--pose', 'T', '絵の姿勢。T か down'), ('--into', '', 'この設定ファイルに書き足す'), ('--png', '', '見つけた所を描いた絵の保存先'), config=False)
    d, w, o = info(q.image, [float(y) if '.' in y else int(y) for y in q.yaws.split(',')], q.height or None, q.mpp or None, q.name, (cfg.Cfg(q.into), q.like) if q.like else None, q.pose); print(json.dumps(d, ensure_ascii=False, indent=1) if not q.into else '\n'.join(f"{k}: 中心 {v['axis']}  枠 {v['frame']}" for k, v in d['views'].items())); print('\n気になる所:' if w else '\n気になる所: なし'); [print(' -', x) for x in w]
    if q.png: cfg.write(q.png, o); print('赤=人物, 青=中心線, 緑=足元 →', q.png)
    if q.into:
        j = json.load(open(q.into, encoding='utf-8')) if os.path.exists(q.into) else {}; j.setdefault('background', d['background']); r = os.path.relpath(os.path.abspath(q.image), os.path.dirname(os.path.abspath(q.into))); d['sheets'][q.name]['file'] = r if not r.startswith('../..') else os.path.abspath(q.image)
        for k in ('sheets', 'views'): j.setdefault(k, {}).update(d[k])
        json.dump(j, open(q.into, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('書き足しました →', q.into)
