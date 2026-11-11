"""drift_par1.py (critic, 2026-11-11, written 08:20Z by the clock; exploratory, read-only). A, U, T and the all-position remainder
('downstream of block 19 alone') from the parent-1 drift rows and the switched-run rows, with drift_chk.py's (ae065e06) formulas:
A = mean s0 - mean base s0; U = (mean s0 - mean s_full)/A; T = (mean s_B_hm - base)/A; remainder = (mean s_full_all - base)/A."""
import json, sys
m = lambda v: sum(v) / len(v)
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]; b = m([r for r in rows if r['name'] == 'base'][0]['per_answer']['s0'])
    for r in rows:
        if r['name'] == 'base': continue
        pa = r['per_answer']; A = m(pa['s0']) - b
        g = lambda k: '%.2f' % ((m(pa[k]) - b) / A) if k in pa else '-'
        print(f"{r['name']:32} A {A:6.2f}  U {(m(pa['s0']) - m(pa['s_full'])) / A:.2f}  T {g('s_B_hm')}  remainder {g('s_full_all')}  (base s0 {b:.2f})")
