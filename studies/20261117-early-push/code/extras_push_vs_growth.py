"""Not in the plan, added after the read: across gate runs, the push in steps 1-20 (and 1-50) against the component
at steps 20 and 50. Usage: extras_push_vs_growth.py <drift-map rows> <relocation rows> <early outcome json> [...]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2] / '20261117-growth-timing' / 'code'))
import timing

D = {}
for p in sys.argv[1:3]:
    for l in open(p):
        r = json.loads(l); pa = r.get('per_answer') or {}
        if r['name'] != 'base' and 'dc_cut' in pa:
            lin, step = r['name'].rsplit('_step', 1); D[(lin, int(step))] = sum(pa['dc_cut']) / len(pa['dc_cut'])
groups = {}
for p in sys.argv[3:]:
    groups.update(json.loads(Path(p).read_text())['groups'])
rows = []
for g in ('gate_ada_fresh', 'gate_a100_1gpu', 'gate_a100_2gpu'):
    for lin, r in sorted(groups[g].items()):
        t = r['comparisons']['broad']['terms']
        def beta(lo, hi):
            sel = [x for x in t if lo <= x[0] <= hi]; w = sum(x[1] for x in sel)
            return sum(x[1] * x[2] for x in sel) / w if w else None
        def push(lo, hi):
            return sum(x[1] * x[2] for x in t if lo <= x[0] <= hi)
        rows.append((lin, beta(1, 20), push(1, 20), beta(1, 50), push(1, 50), D.get((lin, 20)), D.get((lin, 50))))
        f = lambda v: ' none' if v is None else f'{v:+.2f}'
        print(f'{lin:24} beta 1-20 {f(rows[-1][1])}  push 1-20 {f(rows[-1][2])}  beta 1-50 {f(rows[-1][3])}  push 1-50 {f(rows[-1][4])}  D(20) {f(rows[-1][5])}  D(50) {f(rows[-1][6])}')
def sp(i, j):
    xs = [(r[i], r[j]) for r in rows if r[i] is not None and r[j] is not None]
    return len(xs), timing.spearman([x[0] for x in xs], [x[1] for x in xs])
for label, i, j in (('beta 1-20 vs D(20)', 1, 5), ('push 1-20 vs D(20)', 2, 5), ('beta 1-20 vs D(50)', 1, 6), ('push 1-20 vs D(50)', 2, 6),
                    ('beta 1-50 vs D(50)', 3, 6), ('push 1-50 vs D(50)', 4, 6)):
    n, s = sp(i, j); print(f'Spearman {label}: n {n}, {s:+.2f}')
