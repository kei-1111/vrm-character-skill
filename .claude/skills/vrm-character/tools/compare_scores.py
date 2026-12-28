"""measure.py の結果を2つ並べて、良くなった所と悪くなった所を出す。

  python -I compare_scores.py 前のフォルダ 新しいフォルダ [--min 0.4]

採用の決まり: どの向きも目で見て悪くなっていないこと。1か所の数字が良くなっても、別の所が悪くなった版は採らない。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

if __name__ == '__main__':
    q = cfg.args(__doc__, ('old', None, '前の出力フォルダ'), ('new', None, '新しい出力フォルダ'), ('--min', .4, 'これより小さい差は出さない(画素)'), config=False)
    a, b = (json.load(open(f'{d}/score.json', encoding='utf-8')) for d in (q.old, q.new)); up = []; dn = []
    for v in b:
        for k, y in b[v].items():
            x = a.get(v, {}).get(k)
            if not x or not y: continue
            d = [y[0] - x[0], y[1] - x[1]]; s = d[0] * 3 + d[1]; t = f'{v} {k}: {x[0]}/{x[1]} → {y[0]}/{y[1]}'
            if max(map(abs, d)) >= q.min: (dn if s > 0 else up).append((abs(s), t))
    m = lambda z: sum(p[0] for v in z.values() for p in v.values() if p) / max(1, sum(1 for v in z.values() for p in v.values() if p)); print(f'真ん中の値の平均: {m(a):.2f} → {m(b):.2f} 画素')
    for n, l in (('悪くなった所', dn), ('良くなった所', up)): print(f'\n{n} {len(l)}'); [print(' ', t) for _, t in sorted(l, reverse=True)[:25]]
