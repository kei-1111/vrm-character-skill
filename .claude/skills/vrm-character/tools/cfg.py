"""設定ファイル(character.json)と設定画の扱い。どの道具もここを通す。

設定画の1つの見方(view)は、次の5つで決まる。
  sheet  どの絵か
  yaw    本当の向き(絵の題名の角度ではなく、fitview.py で測った角度)。pitch も同じ
  axis   絵の中で、キャラの中心の足元 (x=0, 高さ pivot の点) が来る画素 [横, 縦]。絵の外でもよい
  pivot  上下に傾ける時の中心の高さ(m)。傾けない絵では 0
  frame  くらべる枠 [中央の横, 中央の高さ, 幅, 高さ] (m)
絵の縮尺は sheets の m_per_px (1画素が何メートルか)。画素はすべて、元の画像ファイルの画素。"""
import sys, os, json, glob, re
import numpy as np, cv2

FONTS = ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf', '/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc', 'C:/Windows/Fonts/meiryo.ttc', 'C:/Windows/Fonts/msgothic.ttc']


class Cfg:
    def __init__(s, path):
        s.path = os.path.abspath(path); s.dir = os.path.dirname(s.path); s.d = json.load(open(path, encoding='utf-8')); d = s.d
        s.name = d.get('name', 'character'); s.bg = tuple(d.get('background', [217, 218, 218])[::-1]); s.sheets = d.get('sheets', {}); s.views = d.get('views', {}); s.hide = d.get('hide_under_clothes', []); s.light = d.get('drawing_light', {}); s._im = {}

    def p(s, q):
        q = os.path.expanduser(q); return q if os.path.isabs(q) else os.path.normpath(os.path.join(s.dir, q))

    def models(s, override=None):
        """モデルのファイル。フォルダなら中の部品 glb を全部、設定の順で"""
        q = override or s.d.get('model'); q = [q] if isinstance(q, str) else q; o = []
        if not q: raise SystemExit('設定の model が空です。--model でファイルかフォルダを指定してください')
        for x in q:
            x = s.p(x) if not override else os.path.abspath(os.path.expanduser(x))
            if os.path.isdir(x):
                f = [os.path.join(x, n + '.glb') for n in s.d.get('parts', [])]; f = [a for a in f if os.path.exists(a)] or sorted(glob.glob(x + '/*.glb')); o += f
            else: o.append(x)
        if not o or not all(map(os.path.exists, o)): raise SystemExit(f'モデルが見つかりません: {o or q}')
        return o

    def model(s, override=None, **k):
        import model as M
        return M.Model(s.models(override), hide=k.pop('hide', s.hide), **k)

    def image(s, sheet):
        if sheet not in s._im:
            f = s.p(s.sheets[sheet]['file']); im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR) if os.path.exists(f) else None
            if im is None: raise SystemExit(f'設定画が開けません: {f}')
            s._im[sheet] = im
        return s._im[sheet]

    def view(s, name):
        if name not in s.views: raise SystemExit(f'設定に view "{name}" がありません。あるのは: {", ".join(s.views)}')
        v = dict(pitch=0, pivot=0., boxes={}, pose='T'); v.update(s.views[name]); v['mpp'] = s.sheets[v['sheet']]['m_per_px']; v['pose'] = s.pose(v['pose']); return v

    def pose(s, p):
        if isinstance(p, str): return [tuple(q) for q in s.d.get('poses', {}).get(p, [])] or p
        return [tuple(q) for q in p]

    def ref(s, v, px=None, sheet=None):
        """設定画から枠を切り出す。px: 1メートルを何画素にするか(省くと絵の元の画素のまま)"""
        v = s.view(v) if isinstance(v, str) else v; im = s.image(sheet or v['sheet']); q = 1 / v['mpp']; px = px or q; f = px / q; cx, cy, w, h = v['frame']
        X0 = v['axis'][0] + (cx - w / 2) * q; Y0 = v['axis'][1] - (cy - v['pivot'] + h / 2) * q
        return cv2.warpAffine(im, np.float32([[f, 0, -X0 * f], [0, f, -Y0 * f]]), (int(round(w * px)), int(round(h * px))), flags=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA if f < .6 else cv2.INTER_LINEAR, borderValue=s.bg)

    def ldir(s, yaw):
        """設定画の光。drawing_light: {"pitch":45, "table":[[見る向き, 光の向き],...]}。向きはキャラの正面が0"""
        L = s.light; t = np.array(L.get('table', [[0, 0], [90, 45], [180, 180]]), float); y = (yaw + 180) % 360 - 180; az = -np.sign(y) * np.interp(abs(y), t[:, 0], t[:, 1]) + L.get('offset', 0) * (1 if min(abs(y), 180 - abs(y)) < 40 else 0); a, e = np.radians(az), np.radians(L.get('pitch', 45))
        return (np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e))

    def shot(s, m, v, px=None, aa=3, outline=True, **k):
        """設定画の1つの見方と同じカメラで、モデルを描く"""
        v = s.view(v) if isinstance(v, str) else v; cx, cy, w, h = v['frame']; k.setdefault('pose', v['pose']); k.setdefault('light', s.ldir(v['yaw'])); k.setdefault('bg', s.bg[::-1])
        return m.draw(v['yaw'], v['pitch'], cx, cy, w, h, px or 1 / v['mpp'], pivot=v['pivot'], aa=aa, outline=outline, **k)

    def font(s, size):
        from PIL import ImageFont
        for f in [s.d.get('font') or ''] + FONTS:
            if f and os.path.exists(s.p(f)): return ImageFont.truetype(s.p(f), size)
        return ImageFont.load_default(size)

    def label(s, im, text, size=22, h=34, fg=(40, 40, 40), bg=(255, 255, 255)):
        from PIL import Image, ImageDraw
        b = Image.new('RGB', (im.shape[1], h), bg); ImageDraw.Draw(b).text((8, (h - size) // 2 - 1), text, font=s.font(size), fill=fg); return np.vstack([np.asarray(b)[..., ::-1], im])


def write(path, im):
    """日本語のファイル名でも書ける imwrite"""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True); ok, b = cv2.imencode(os.path.splitext(path)[1] or '.png', im); assert ok; b.tofile(path); return path


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def lab(a): return cv2.cvtColor(np.uint8(a), cv2.COLOR_BGR2LAB).astype(np.int16)


def solid(r, bg=None, k=3, lo=40, hi=90):
    """背景ではない所。線で囲まれた中か、背景と色が違う所。白い服と薄い灰色の背景のように色が近くても、線の無い絵でも拾えるようにしてある"""
    H, W = r.shape[:2]; g = cv2.GaussianBlur(r, (0, 0), 1); q = np.concatenate([r[:4].reshape(-1, 3), r[:, :4].reshape(-1, 3), r[:, -4:].reshape(-1, 3)]); bg = np.median(q, 0) if bg is None else np.array(bg, float); B = lab(bg.reshape(1, 1, 3)); D = np.linalg.norm(lab(g) - B, axis=-1)
    e = [D[:4].ravel(), D[:, :4].ravel(), D[:, -4:].ravel()]; n = float(np.percentile(np.concatenate(e), 60)); d = (D > max(5, 2.5 * n)).astype(np.uint8); d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3)))
    e = cv2.dilate(cv2.Canny(g, lo, hi), np.ones((k, k))) > 0; f = cv2.copyMakeBorder((e | (d > 0)).astype(np.uint8), 1, 0, 1, 1, cv2.BORDER_CONSTANT, value=0)
    for x in (0, W + 1):      # 上と左右から外側を塗る。人物が下で切れている絵でも、下は端から順に塗る
        for y in [0] + list(range(0, H, 20)):
            if f[y, x] == 0: cv2.floodFill(f, None, (x, y), 2)
    for x in range(1, W, 25):
        if f[H, x] == 0: cv2.floodFill(f, None, (x, H), 2)
    return cv2.erode((f != 2)[1:, 1:-1].astype(np.uint8), np.ones((k, k)))


def figure(r):
    """設定画の中の人物の形(一番大きいひとかたまり)"""
    m = solid(r); n, l, st, _ = cv2.connectedComponentsWithStats(m)
    return l == 1 + st[1:, 4].argmax() if n > 1 else np.zeros(m.shape, bool)


def edges(a):
    """線と、色の境目"""
    L = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), .9), cv2.COLOR_BGR2LAB); return np.maximum.reduce([cv2.Canny(L[..., 0], 45, 110), cv2.Canny(L[..., 1], 22, 50), cv2.Canny(L[..., 2], 22, 50)]) > 0


def rim(m): m = m.astype(np.uint8); return (m - cv2.erode(m, np.ones((3, 3)))) > 0


def args(doc, *spec, **kw):
    """道具の引数。spec: (名前, 省いた時の値, 説明)。先頭は必ず設定ファイル"""
    import argparse
    a = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if kw.get('config', True): a.add_argument('config', help='character.json')
    for n, d, h in spec:
        if n.startswith('--'): a.add_argument(n, **({'action': 'store_true'} if d is False else {'default': d, 'type': type(d) if d is not None else str}), help=h)
        else: a.add_argument(n, **({'nargs': d} if d else {}), help=h)
    q = a.parse_args(); return (Cfg(q.config), q) if kw.get('config', True) else q
