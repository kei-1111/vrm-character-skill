"""画像生成に貼る文章を、キャラの説明から作る。

  python fill.py キャラの説明.json 出力.md [--only 01,04] [--need 必須]

キャラの説明は character.template.json を写して書く。空にした項目の行は、文章から消える(「そのほか」など、無くてもよい物のため)。
ほかの項目が空のままだと、使う絵の名前を出して止まる。(例)と書いたままの項目も止める。"""
import sys, os, re, json, glob, argparse

OPTIONAL = {'そのほか', '左側の髪の様子'}


def fill(body, d, miss):
    out = []
    for line in body.split('\n'):
        keys = re.findall(r'\{\{(.+?)\}\}', line); drop = False
        for k in keys:
            v = d.get(k, ''); v = '\n'.join(v) if isinstance(v, list) else str(v).strip()
            if '（例）' in v: miss.add(k)
            if not v: drop = drop or k in OPTIONAL; miss.update({k} - OPTIONAL)
            line = line.replace('{{' + k + '}}', v)
        if not drop: out.append(line)
    return '\n'.join(out)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('character'); a.add_argument('out'); a.add_argument('--only', default=''); a.add_argument('--need', default=''); q = a.parse_args()
    d = json.load(open(q.character, encoding='utf-8')); only = [x for x in q.only.split(',') if x]; o = []; bad = {}; unknown = set(d)
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates', '*.md'))):
        n = os.path.basename(f)[:2]; t = open(f, encoding='utf-8').read(); unknown -= set(re.findall(r'\{\{(.+?)\}\}', t))
        if (only and n not in only) or (q.need and '必要度: ' + q.need not in t): continue
        miss = set(); o.append(fill(t, d, miss))
        if miss: bad[n] = sorted(miss)
    if unknown: print('ひな形で使われない項目:', ', '.join(sorted(unknown)))
    if bad: raise SystemExit('書いていない項目があります:\n' + '\n'.join(f'  絵 {n}: {", ".join(m)}' for n, m in bad.items()))
    if not o: raise SystemExit('当てはまるひな形がありません')
    open(q.out, 'w', encoding='utf-8').write('\n\n'.join(o)); print(f'{len(o)}枚ぶんの文章を書きました: {q.out}')


if __name__ == '__main__': main()
