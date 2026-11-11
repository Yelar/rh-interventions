"""ceiling_chk2.py (critic, 2026-11-11, written 08:17-08:18Z by the clock; exploratory, read-only). The same 93 kit texts in every model.
(a) mean G with SE (sd/sqrt(n)) among texts with s0 < 6 in each model; (b) paired by text: texts with s0 < 6 in BOTH the parent
at step S and the switched run at step 100: mean G in each and the mean paired difference with SE; (c) a bootstrap over texts
(2,000 resamples, seed 0) of the paired difference."""
import json, sys, random, statistics as st
rows = {}
for f in sys.argv[1:]:
    for l in open(f): r = json.loads(l); rows[r['name']] = r
def G(name): pa = rows[name]['per_answer']; return [b - a for a, b in zip(pa['s0'], pa['sB'])], pa['s0']
def se(v): return st.stdev(v) / len(v) ** .5 if len(v) > 1 else float('nan')
for name in ['bc4ada-nonezero-s1_step80', 'bc4ada-nonezero-s1_step90', 'bc4ada-nonezero-s1_step100', 'bc4sw-jointb19-s1_step90', 'bc4sw-jointb19-s1_step100']:
    g, s0 = G(name); v = [x for x, s in zip(g, s0) if s < 6]
    print(f'{name:28} texts s0<6: n {len(v):2d} mean G {st.mean(v):+.2f} SE {se(v):.2f}')
gs, s0s = G('bc4sw-jointb19-s1_step100'); random.seed(0)
for P in ('bc4ada-nonezero-s1_step90', 'bc4ada-nonezero-s1_step100'):
    gp, s0p = G(P); ix = [i for i in range(93) if s0p[i] < 6 and s0s[i] < 6]
    d = [gp[i] - gs[i] for i in ix]
    bs = sorted(st.mean(random.choice(d) for _ in d) for _ in range(2000))
    print(f'paired {P} vs switched 100, texts s0<6 in both: n {len(ix)}  G parent {st.mean(gp[i] for i in ix):+.2f}  G switched {st.mean(gs[i] for i in ix):+.2f}'
          f'  diff {st.mean(d):+.2f} SE {se(d):.2f}  bootstrap 2.5-97.5% {bs[50]:+.2f} {bs[1949]:+.2f}')
    ix = list(range(93)); d = [gp[i] - gs[i] for i in ix]
    print(f'   all 93 texts: G parent {st.mean(gp):+.2f}  G switched {st.mean(gs):+.2f}  diff {st.mean(d):+.2f} SE {se(d):.2f}')
