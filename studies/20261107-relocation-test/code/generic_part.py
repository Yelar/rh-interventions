"""Exploratory, NOT in any plan (directing session, 9 Nov 2026, after all outcomes of the drift map and the relocation test
were read). How much of the rise A is what every token does? Each model's 50 null tokens give a rise A_null_j and have a
base level lev_j = |their score in the base model| (records/prep/nulls.json, amendment A2). Two estimates of the "generic"
rise at the blank line's own level (|s0 of the base| = 17.9 nats):
  prop:  median_j(A_null_j / lev_j) x 17.9            (every gap to the newline shrinks by the same factor)
  line:  least-squares line A_null_j = a + b lev_j, read at 17.9   (an extrapolation below the null tokens' range)
excess = A - generic. Existing rows only. Usage: generic_part.py"""
import json, sys, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / '20261106-drift-map' / 'code'))
from analyze_drift import Model, mean, spearman  # noqa: E402
nulls = json.load(open(R / '20261106-drift-map/records/prep/nulls.json'))
lev = [abs(x['mean_score_base']) for x in nulls['null_tokens']]
print('null tokens:', len(lev), 'levels min/median/max', round(min(lev), 1), round(st.median(lev), 1), round(max(lev), 1))
def fit(x, y):
    mx, my = mean(x), mean(y); b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x); return my - b * mx, b
def run(path, title, steps=(200,)):
    rows = [json.loads(l) for l in open(path)]; s0B = [r for r in rows if r['name'] == 'base'][0]['per_answer']['s0']; lev0 = abs(mean(s0B))
    out = []
    for r in rows:
        if r['name'] == 'base' or r['step'] not in steps: continue
        m = Model(r, s0B); an = r['A_null']; c = st.median([a / d for a, d in zip(an, lev)]); a0, b = fit(lev, an)
        out.append({'name': r['name'], 'group': r['group'], 'step': r['step'], 'A': m.A, 'U': m.U, 'up': (m.U * m.A if m.U is not None else None),
                    'c': c, 'gen_prop': c * lev0, 'gen_line': a0 + b * lev0, 'slope': b})
    print(f'\n== {title}; blank-line level {lev0:.1f}; medians over runs')
    print(f"{'group':14} step  n     A   shrink c  generic(prop)  excess(prop)  generic(line)  excess(line)  upstream U*A")
    keys = sorted({(o['group'], o['step']) for o in out}, key=lambda k: (k[1], st.median([o['A'] - o['gen_prop'] for o in out if (o['group'], o['step']) == k])))
    for k in keys:
        v = [o for o in out if (o['group'], o['step']) == k]; md = lambda f: st.median([f(o) for o in v])
        print(f"{k[0]:14} {k[1]:>4}  {len(v)} {md(lambda o:o['A']):6.2f} {md(lambda o:o['c']):8.2f} {md(lambda o:o['gen_prop']):13.2f} {md(lambda o:o['A']-o['gen_prop']):12.2f} {md(lambda o:o['gen_line']):14.2f} {md(lambda o:o['A']-o['gen_line']):12.2f} {md(lambda o:o['up'] if o['up'] is not None else 0):12.2f}")
    return out
old = run(R / '20261106-drift-map/records/results/results_drift.jsonl', 'drift map, 50 older models, step 200')
new = run(R / '20261107-relocation-test/data/combined_results_drift.jsonl', 'fresh Ada runs', steps=(50, 100, 150, 200))
o2 = [o for o in old if o['up'] is not None]
print('\nSpearman over the 50 older models: excess(prop) vs upstream', round(spearman([o['A'] - o['gen_prop'] for o in o2], [o['up'] for o in o2]), 2),
      '| excess(line) vs upstream', round(spearman([o['A'] - o['gen_line'] for o in o2], [o['up'] for o in o2]), 2),
      '| shrink c vs upstream', round(spearman([o['c'] for o in o2], [o['up'] for o in o2]), 2))
json.dump({'old': old, 'new': new}, open(R / '20261107-relocation-test/data/generic_part_out.json', 'w'), indent=1)
