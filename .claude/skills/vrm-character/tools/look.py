"""設定画に無い向きや状態で、モデルを見て確かめる絵を作る。直すたびに毎回全部作る。

  python -I look.py 設定.json 出力フォルダ [--model モデル] [--sets orbit,head,pitch,light,face,expr,pose,clay,app] [--motion 動き.json]

orbit 全身を15度ずつ24方向   head 頭を15度ずつ24方向   pitch 上と下から   light 光の向きを変える   face 顔の大写し
expr  表情ぜんぶ            pose 腕を下ろした脇やそで口の大写し        clay 色を外した粘土の見た目(形の傷を見る)
app   アプリに近い粗さで描く(細い線が点々にならないかを見る)          motion motion.mjs が書いた姿勢ぜんぶ"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg


def grid(ims, n):
    h, w = max(i.shape[0] for i in ims), max(i.shape[1] for i in ims); ims = [np.pad(i, ((0, h - i.shape[0]), (0, w - i.shape[1]), (0, 0)), constant_values=255) for i in ims]; ims += [np.full((h, w, 3), 255, np.uint8)] * (-len(ims) % n); return np.vstack([np.hstack(ims[i:i + n]) for i in range(0, len(ims), n)])


if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('out', None, '出力フォルダ'), ('--model', None, 'モデル'), ('--sets', 'orbit,head,pitch,light,face,expr,pose,clay,app', '作る種類'), ('--motion', '', '動きの json'), ('--yaws', '0,-35,90,180', 'motion を見る向き'))
    m = C.model(q.model); y0, H = m.height(); H -= max(y0, 0); L = C.d.get('look', {}); hc = L.get('head_center', H * .87); hs = L.get('head_size', H * .30); fc = L.get('face_center', H * .855); fs = L.get('face_size', H * .13); W = L.get('width', H * .52); D = 'down'; S = q.sets.split(',')
    lab = lambda im, t: C.label(im, t, 15, 24); ld = lambda y: C.ldir(y); save = lambda n, ims, k: print('→', cfg.write(f'{q.out}/{n}.png', grid(ims, k)), flush=True); full = dict(cx=0, cy=H / 2, w=W, h=H * 1.05, px=560 / H, aa=2, outline=True, pose=D); head = dict(cx=0, cy=hc, w=hs * 1.05, h=hs, px=360 / hs, aa=2, outline=True, pose=D); Y = [((y + 180) % 360) - 180 for y in range(0, 360, 15)]
    if 'orbit' in S: save('orbit', [lab(m.draw(y, light=ld(y), **full), f'{y}度') for y in Y], 8)
    if 'head' in S: save('head', [lab(m.draw(y, light=ld(y), **head), f'{y}度') for y in Y], 8)
    if 'pitch' in S: save('pitch', [lab(m.draw(y, p, light=ld(y), **(head | dict(cy=hc))), f'{y}度 {"上" if p > 0 else "下"}から{abs(p)}度') for p in (35, 15, -15, -30) for y in (0, -40, 40, 90, -90, 180)], 6)
    if 'light' in S: save('light', [lab(m.draw(y, light=l, **head), f'{n} {y}度') for y in (0, -40, 180) for n, l in (('正面の光', (0, .4, 1)), ('左上', (-1, .7, .5)), ('右上', (1, .7, .5)), ('真上', (0, 1, .2)), ('下', (0, -.6, 1)), ('後ろ', (.2, .5, -1)))], 6)
    if 'face' in S: save('face', [lab(m.draw(y, p, cx=0, cy=fc, w=fs * 1.2, h=fs, px=700 / fs, aa=2, outline=True, light=ld(y), pose=D), f'{y}度 {p}度') for y, p in ((0, 0), (-15, 0), (-30, 0), (-45, 0), (0, 12), (0, -12))], 3)
    ex = list(m.expr) or sorted({k for x in m.m for k in x['D']})[:36]      # 表情の割り当てがまだ無い部品なら、モーフの名前をそのまま使う
    if 'expr' in S and ex: save('expr', [lab(m.draw(0, cx=0, cy=fc, w=fs * 1.25, h=fs, px=300 / fs, aa=2, outline=True, light=ld(0), pose=D, ex={k: 1}), k) for k in ex], 6)
    if 'pose' in S: save('pose', [lab(m.draw(y, p, cx=x, cy=H * .72, w=H * .22, h=H * .32, px=520 / (H * .32), aa=2, outline=True, light=ld(y), pose=D, pivot=H * .72), f'{y}度 {p}度 {"左腕側" if x > 0 else "右腕側"}') for x in (H * .11, -H * .11) for y, p in ((0, 0), (0, 25), (90 if x < 0 else -90, 0), (180, 0))], 4)
    if 'clay' in S: save('clay', [lab(m.draw(y, light=(-.6, .5, .6), follow=True, clay=True, **head), f'{y}度') for y in (0, -30, -60, -90, 180, 135)] + [lab(m.draw(y, light=(-.6, .5, .6), follow=True, clay=True, **(full | dict(px=360 / (H * 1.05)))), f'{y}度') for y in (0, -35, 90, 145, 180, -90)], 6)
    if 'app' in S: save('app', [lab(m.draw(y, p, cx=0, cy=c, w=w, h=h, px=640 / h, aa=1, outline=True, dist=d, light=(-.3, .6, .75), pose=D), f'アプリの粗さ {y}度') for c, w, h, d in ((H / 2, W, H * 1.05, 4), (hc, hs * 1.05, hs, 1.5)) for y, p in ((0, 0), (-35, 5), (90, 0), (150, 5))], 4)
    if q.motion:
        M = json.load(open(q.motion)); yy = [int(y) for y in q.yaws.split(',')]
        for i in range(0, len(M), 8): save(f'motion{i // 8 + 1}', [lab(m.draw(y, light=ld(y), mats=M[k], **(full | dict(cy=H * .55, w=H * .95, h=H * 1.25, px=420 / H))), f'{k} {y}度') for k in list(M)[i:i + 8] for y in yy], len(yy) * 2)
