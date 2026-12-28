"""どちらが新しいか分からないようにして2つの版をくらべる絵を作る。

  python -I blind.py 設定.json 前のモデル 新しいモデル 出力フォルダ [--views 見方] [--seed 1]

出力: 見方ごとの「絵 | A | B」と、答えの key.json。見る人(経緯を知らない別の担当)には絵だけを渡し、答えは後で開ける。
見る人への頼み方は docs/checklist.md にある。"""
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cfg

if __name__ == '__main__':
    C, q = cfg.args(__doc__, ('old', None, '前のモデル'), ('new', None, '新しいモデル'), ('out', None, '出力フォルダ'), ('--views', '', '見方'), ('--height', 1000, '高さ(画素)'), ('--seed', 0, '並べ方の種(0 なら毎回変わる)'))
    R = random.Random(q.seed or None); M = {'前': C.model(q.old), '新': C.model(q.new)}; K = {}
    for i, n in enumerate(q.views.split(',') if q.views else list(C.views)):
        v = C.view(n); px = q.height / v['frame'][3]; o = ['前', '新']; R.shuffle(o); K[n] = dict(A=o[0], B=o[1]); cfg.write(f'{q.out}/{i + 1:02d}_{n}.png', np.hstack([C.label(C.ref(v, px), '見本の絵')] + [C.label(C.shot(M[t], v, px), l) for t, l in zip(o, 'AB')]))
    json.dump(K, open(f'{q.out}/key.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('→', q.out, '(答えは key.json。見る人には渡さない)')
