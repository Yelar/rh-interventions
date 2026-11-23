import json
from pathlib import Path
from collections import Counter
C = Path('/l/users/yelarys.yertaiuly/cws-runs/_shape/stage1b/check')
def load(nm): return [json.loads(l) for l in open(C / nm / 'noise.per_answer.jsonl') if l.strip()]
for a, b in (('bc4shf08-shaperand-s1', 'bc4shf06-shaperand-s1'), ('bc4shf08-shaperand-s2', 'bc4shf06-shaperand-s2')):
    A, B = load(a), load(b)
    for nm, rows in ((a, A), (b, B)):
        d = sorted(rows, key=lambda r: abs(r['M_logged'] - r['fp32_sdpa'])); n = len(d); i = int(0.95 * (n - 1))
        f = lambda r: f"slot {r['slot']} n {r['n']} logged {r['M_logged']:.6f} fp32 {r['fp32_sdpa']:.6f} |d| {abs(r['M_logged']-r['fp32_sdpa']):.4f}"
        print(nm, '\n   p95 answer:', f(d[i]), '\n   max answer:', f(d[-1]))
        print('   top 14 |d|:', [round(abs(r['M_logged'] - r['fp32_sdpa']), 4) for r in d[i:]])
    k = lambda r: (r['n'], round(r['M_logged'], 6), round(r['fp32_sdpa'], 6))
    ca, cb = Counter(k(r) for r in A), Counter(k(r) for r in B)
    print(f'  same length, logged M and fp32 value, any slot: {sum((ca & cb).values())} answers; distinct values in {a}: {len(ca)} of {len(A)}, in {b}: {len(cb)} of {len(B)}')
