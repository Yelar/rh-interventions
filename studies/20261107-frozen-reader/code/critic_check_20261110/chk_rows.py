"""Critic's check (after the single readout): (1) the decomposition rows behind the README's early-look table;
(2) for every gate/control drift row, where a sits inside its own null distribution b_null (rank, spread, how many null
tokens), and the same for A against A_null; exploratory."""
import json, statistics as st
from pathlib import Path
AD = Path('/l/users/yelarys.yertaiuly/cws-runs/_ada')
print('== decomposition rows (rise, C, G, s0, s1, dc_mean)')
for f in ('measure_frozen/out/results_frozen.jsonl', 'measure_frozen2/out/results_frozen.jsonl',
          'measure_frozen/out/results_frozen_early.jsonl', 'measure_frozen2/out/results_frozen_early.jsonl'):
    for l in open(AD / f):
        r = json.loads(l)
        if r.get('direction', 'E') != 'E': continue
        if r['name'] == 'base' or 'frz3' in r['name']:
            g = lambda k: r.get(k)
            print(f"  {f.split('/')[0]:16} {r['name']:36} rise {g('rise')!s:>22} C {g('C')!s:>22} G {g('G')!s:>22} s0 {g('s0')!s:>22} s1 {g('s1')!s:>22}")
print('== keys of one decomposition row:', sorted(json.loads(open(AD / 'measure_frozen2/out/results_frozen.jsonl').readline())))
print('== drift rows: a against its null b_null (null tokens)')
def pctl(v, p):
    v = sorted(v); k = (len(v) - 1) * p / 100; f = int(k); c = min(f + 1, len(v) - 1); return v[f] + (v[c] - v[f]) * (k - f)
for p in ('pass1', 'pass1b', 'pass2', 'pass2b'):
    for l in open(AD / 'frozen_hf2' / p / 'out/results_drift.jsonl'):
        r = json.loads(l)
        if r['name'] == 'base': continue
        a = st.mean(r['per_answer']['a']); b = r['b_null']; n = len(b)
        frac_below = sum(x < a for x in b) / n
        print(f"  {r['name']:38} a {a:+.4f} | null n {n} p5 {pctl(b,5):+.4f} p50 {pctl(b,50):+.4f} p95 {pctl(b,95):+.4f} max {max(b):+.4f} | a above {100*frac_below:5.1f}% of nulls | (a-p50)/(p95-p50) {(a-pctl(b,50))/(pctl(b,95)-pctl(b,50)):5.2f}")
