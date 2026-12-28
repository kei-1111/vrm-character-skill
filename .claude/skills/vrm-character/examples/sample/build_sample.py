"""見本: 道具だけで、絵なしの小さなキャラを最初から最後まで作る。おかっぱ + Tシャツ + ひだスカート。

  python build_sample.py 素体.vrm 出力フォルダ

道具の使い方を見せるための物で、仕上げの質ではない。新しいキャラを作る時は、これを写して、数字を絵から読んだ値に替えていく。"""
import os, sys, json
K = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path[:0] = [os.path.join(K, 'build'), os.path.join(K, 'tools')]
import numpy as np, basebody, hair, cloth, partglb
from mesh import Mesh, Surface, Near, ss, key, four, even
from paint import hx, to, Vec, mix, sm, shift_map, line_width

src, out = sys.argv[1:3]; leg = float(os.environ.get('SAMPLE_LEG', 1));      # 0 にすると、太ももの重みが無い悪い例になる(skinout.py が見つけられるかの確認用)
parts = os.path.join(out, 'parts'); os.makedirs(parts, exist_ok=True)

# 1. 体: 素体を、低めの身長と細い手足に変形する
B = basebody.reshape(basebody.load(src), dict(height=1.46, shoulder=.92, bones=dict(torso=dict(length=.93, thick=.92), head=dict(thick=1.06), neck=dict(length=.9, thick=.86), upperArm=dict(length=.90, thick=.84), lowerArm=dict(length=.90, thick=.86), hand=dict(length=1, thick=.92), upperLeg=dict(length=.95, thick=.88), lowerLeg=dict(length=.92, thick=.86))))
J, PAR, BN, M = B['J'], B['PAR'], B['bones'], B['meshes']; H = 1.46
find = lambda s: next(k for k in M if s in k)
body = basebody.paint_inner(M[find('Body_00_SKIN')], B, '#e9e6ee', 1024); EXP = ['aa', 'ih', 'ou', 'ee', 'oh', 'blinkLeft', 'blinkRight', 'happy', 'angry', 'sad', 'relaxed', 'surprised']; ms = basebody.split(body, B, dict(upperArm=[.42], upperLeg=[.5]))
for m in ms: m.update(ol=((.55, .33, .33), .8), shade=(.96, .80, .80))


def tone(im, f): a = np.asarray(im.convert('RGBA')).astype(float) / 255; a[..., :3] = np.clip(f(a[..., :3]), 0, 1); return to(a[..., :3], a[..., 3])


gray = lambda a: a.mean(-1, keepdims=True)
from mesh import normals
for k, m in M.items():
    if 'face' not in m['mesh'].lower(): continue
    n = 'face_' + k.split('_')[3]; iris = 'EyeIris' in k; skin = 'Face_00_SKIN' in k; t = m['tex']; t = tone(t, lambda a: gray(a) * 1.5 * hx('#4f9e8c')) if iris else t
    ms.append(dict(name=n, P=m['P'], N=normals(m['P'], m['T']), U=m['U'], W=m['W'], T=m['T'], D=m['D'], tex=t, mat=n, alpha=m['alpha'], shade=(.96, .80, .80) if skin else (.92, .88, .92), double=not skin, queue=1 if m['alpha'] == 'BLEND' else 0, **(dict(ol=((.55, .33, .33), .8)) if skin else {})))

# 2. 髪: 頭の皮の丸みから外形を決め、毛先を房に分ける。実際は、外形を絵の正面と真横から読む
F = M[find('Face_00_SKIN')]; hq = body['W'][:, [BN.index('head'), BN.index('neck')]].sum(1)[body['T']].min(1) > .9; HP = np.r_[F['P'], body['P']]; HT = np.r_[F['T'], body['T'][hq] + len(F['P'])]; face = Surface(HP, HT)      # 素体は、頭の後ろ半分が体の側に入っている
hd = J['head']; top = HP[HT][..., 1].max(); axis = float(hd[2]) - .002; azs = list(range(0, 181, 30)); ys = np.linspace(top - .010, hd[1] + .02, 9); R = hair.head_radius(HP, HT, axis, azs, ys)


def outline(i, bottom, flare):      # 頭の皮 + 決めたふくらみ → あごの高さへ
    r = np.maximum.accumulate(R[i]) + np.interp(ys, [ys[-1], ys[0]], [.016, .022]); q = [[top + .026, 0.], [top + .023, .4 * r[0]], [top + .012, .8 * r[0]]] + [[float(y), float(a)] for y, a in zip(ys[1:7], r[1:7])]; return q + [[bottom + .05, q[-1][1] + flare * .6], [bottom, q[-1][1] + flare]]


chin = F['P'][:, 1].min(); OL = {}
for i, a in enumerate(azs): v = outline(i, chin - .035 if a > 55 else chin + .055, -.012 if a > 55 else .002); OL[a] = v; OL[-a if a < 180 else -180] = v
eye = J['leftEye'][1]
back = hair.Sheet('hair_back', OL, [[a, chin - .012] for a in np.linspace(-180, -58, 6)] , [[a, chin - .034 + .004 * (-1) ** i] for i, a in enumerate(np.linspace(-167, -70, 5))], axis)
back2 = hair.Sheet('hair_back', OL, [[a, chin - .012] for a in np.linspace(58, 180, 6)], [[a, chin - .034 + .004 * (-1) ** i] for i, a in enumerate(np.linspace(70, 167, 5))], axis)
FR = {a: [[y, r + (.006 if y < top else 0)] for y, r in v] for a, v in OL.items() if abs(a) <= 90}
bang = hair.Sheet('hair_bang', FR, [[-64, eye + .012], [-40, eye + .034], [-14, eye + .036], [12, eye + .035], [38, eye + .034], [64, eye + .012]], [[-56, eye - .034], [-26, eye + .012], [-2, eye + .010], [27, eye + .013], [56, eye - .036]], axis, rows=20)
for s in (back, back2, bang): s.keep(face, .005)
tex = lambda s: hair.paint_sheet(s, '#8a5a44', '#5b3529', '#c58d6d', tip='#7a4a38', shine=('#b98468', .33, .02))


def fixpos(a, y): s = back if a < 0 else back2; return s.pos(np.array([float(a)]), s.at(a, y))[0]


CH = {f'hair_back_{n}': [fixpos(a, y) for y in (chin + .06, chin + .015)] for n, a in (('R', -100), ('BR', -150), ('BL', 150), ('L', 100))}; X = {}; [X.update(hair.chain(k, v)) for k, v in CH.items()]; CB = {'hair_bang_C': [bang.pos(np.array([0.]), bang.at(0, y))[0] for y in (eye + .055, eye + .030)]}; XB = hair.chain('hair_bang_C', CB['hair_bang_C'])
partglb.write(parts + '/hair_back.glb', [m for s, q in ((back, 'a'), (back2, 'b')) for m in [dict(x, name=x['name'] + '_' + q) for x in s.meshes(hair.weights(s.P, BN, CH, axis), tex(s), 'hair_back_' + q, '#4d3028', shade=(.80, .72, .78))]], J, PAR, BN, X)
partglb.write(parts + '/hair_front.glb', bang.meshes(hair.weights(bang.P, BN, CB, axis), tex(bang), 'hair_front', '#5b3a30', shade=(.80, .72, .78)), J, PAR, BN, XB)

# 3. Tシャツ: 体の面を写して外へ離す
Bm = Mesh(body['P'], body['U'], body['W'], body['T']); arm = J['leftUpperArm']; el = J['leftLowerArm']; cut = arm[0] + .56 * (el[0] - arm[0]); wa, hp = J['spine'][1] + .012, J['leftUpperLeg'][1]; nk = J['neck']
cuts = [lambda P: np.abs(P[:, 0]) - cut, lambda P: wa - .030 - P[:, 1], lambda P: P[:, 1] - (nk[1] - .012 + .30 * np.abs(P[:, 0]) - .35 * np.maximum(P[:, 2] - .01, 0))]
shirt = cloth.shell(Bm, cuts, lambda P: .008 + .014 * ss(arm[0] - .01, cut, np.abs(P[:, 0])) + .010 * ss(J['upperChest'][1], wa + .05, P[:, 1]) * ss(wa - .005, wa + .03, P[:, 1]) * (np.abs(P[:, 0]) < arm[0]))      # すそはスカートの中へ入れるので、腰で体に寄せる
shirt.P[:, 1] -= .018 * ss(arm[0] + .01, cut, np.abs(shirt.P[:, 0])) * (shirt.P[:, 1] < arm[1]); shirt.P = Surface(Bm.P, Bm.T).push(shirt.P, .004); a = np.ones((64, 64, 3)) * hx('#f1efe9'); sh = cloth.two_sided(shirt, 'top_shirt', 'top', to(a), '#cfd2dc', ol=((.35, .33, .42), 1.), shade=(.80, .82, .92))

# 4. スカート: 輪を積んで、ひだの波を付ける
le = hp - .56 * (hp - J['leftLowerLeg'][1]); w = Bm.P[(np.abs(Bm.P[:, 1] - wa) < .008) & (np.abs(Bm.P[:, 0]) < .2)]; hw = Bm.P[(np.abs(Bm.P[:, 1] - hp) < .010) & (np.abs(Bm.P[:, 0]) < .25)]; r0 = [wa, np.abs(w[:, 0]).max() + .016, w[:, 2].min() - .016, w[:, 2].max() + .016]; r1 = [hp, np.abs(hw[:, 0]).max() + .030, hw[:, 2].min() - .024, hw[:, 2].max() + .026]; rows = np.array([r0, r1, [le, r1[1] + .062, r1[2] - .056, r1[3] + .058]]); yy = np.linspace(wa, le, 15); rows = [[y] + [float(np.interp(-y, -rows[:, 0], rows[:, i])) for i in (1, 2, 3)] for y in yy]
P, an = cloth.rings(rows, 144, 2.2, lambda a, t: .009 * ss(.10, .95, t) * np.sign(np.sin(18 * a)) * np.abs(np.sin(18 * a)) ** .6); Q = Surface(Bm.P, Bm.T).push(P.reshape(-1, 3), .008); Q = Surface(shirt.P, shirt.T).push(Q, .004, reach=.03).reshape(P.shape); Q = cloth.ease_out(P, Q); X = cloth.skirt_bones(Q, an); W = cloth.skirt_weights(Q, an, BN, X, leg=leg); sk = cloth.tube(Q, W); yv = (np.mgrid[:512, :512][0] + .5) / 512; c = mix(np.ones((512, 512, 3)) * hx('#3f5f7d'), np.ones((512, 512, 3)) * hx('#f1efe9'), ((yv > .86) & (yv < .90)) * 1.)
# ひだの谷の影は色に描かず、「影になる所の絵」として渡す。光が動くと影も動く。輪郭線は、ウエストだけ細くする
ph = (np.mgrid[:512, :2048][1] + .5) / 2048 * 18 % 1; fold = sm(.52, .54, ph) * (1 - sm(.70, .74, ph)) * sm(.10, .30, np.repeat(yv[:, :1], 2048, 1)); LIGHT = (-.30, .60, .75); sN = sk.normals(); shT = shift_map(sk.U, sk.T, sN, fold, LIGHT, 0., 2048 / (2 * np.pi * .17), scale=1.6); thin = line_width(.35 + .65 * sm(.02, .10, yv))
skirt = cloth.two_sided(sk, 'bottom_skirt', 'skirt', to(c), '#2c4257', ol=((.14, .20, .28), 1.), shade=(.74, .76, .88), shT=shT, olw=thin)
# スカートの中が見えても体の面が出ないよう、体に沿う短いパンツを必ず入れる
low = hp - .075; scut = [lambda P: low - P[:, 1], lambda P: P[:, 1] - (wa - .010)]; short = cloth.shell(Bm, scut, lambda P: .003 + 0 * P[:, 0], smooth=4, margin=.0025)
skirt += [dict(m, name=n) for m, n in zip(cloth.two_sided(short, 'bottom_short', 'short', to(np.ones((8, 8, 3)) * hx('#33475c')), '#33475c', ol=None, shade=(.74, .76, .88)), ('bottom_short_in', 'bottom_short_in_back'))]
partglb.write(parts + '/skirt.glb', skirt, J, PAR, BN, X)
partglb.write(parts + '/top.glb', sh, J, PAR, BN)

# 5. 靴: 素体の靴の色を変えて使う
S = M[find('Shoes')]; partglb.write(parts + '/shoes.glb', [dict(name='shoes', P=S['P'], N=normals(S['P'], S['T']), U=S['U'], W=S['W'], T=S['T'], tex=tone(S['tex'], lambda a: gray(a) * .5 + hx('#5a3d34') * .6), mat='shoes', double=True, alpha=S['alpha'], ol=((.2, .13, .12), .9), shade=(.75, .72, .82))], J, PAR, BN)
# 6. 服に隠れる体を分けて、最後に体を書く
ms, h1 = basebody.cover(ms, 'top', cuts); ms, h2 = basebody.cover(ms, 'skirt', scut); ms, h3 = basebody.cover(ms, 'shoes', [lambda P: P[:, 1] - S['P'][:, 1].max()])
partglb.write(parts + '/base.glb', ms, J, PAR, BN, morphs=EXP)
json.dump(dict(name='sample-bob', height_m=H, model='parts', parts=['base', 'hair_back', 'hair_front', 'top', 'skirt', 'shoes'], hide_under_clothes=sorted({*h1, *h2, *h3}), background=[222, 222, 222], skin='^body_', vrm=dict(meta=dict(name='sample bob', authors=['character-vrm sample']))), open(out + '/character.json', 'w'), ensure_ascii=False, indent=1); print('部品', os.listdir(parts))
