"""Critic's own reproduction of the growth-by-10 reading, plus exploratory checks.
Usage: critic_growth10.py <results_growth10.jsonl> <early-push outcome_ws.json>"""
import json, random, sys
from collections import defaultdict
STEPS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200)
rows = [json.loads(l) for l in open(sys.argv[1])]
D, C, PA = {}, {}, {}
worst_pa = 0.0
for r in rows:
    if r['name'] == 'base':
        continue
    lin, s = r['name'].rsplit('_step', 1); s = int(s)
    D[lin, s] = r['dc_cut']; C[lin, s] = r['C']; pa = r['per_answer']['dc_cut']; PA[lin, s] = pa
    worst_pa = max(worst_pa, abs(sum(pa) / len(pa) - r['dc_cut']))
    assert len(pa) == 93, len(pa)
lins = sorted({k[0] for k in D})
print('runs', len(lins), 'models', len(D), '| worst |mean(per answer) - dc_cut|', f'{worst_pa:.2e}')
# learning-rate weight per update (verl warm-up: update i uses lambda(i-1) = (i-1)/10 for i <= 10, then cosine over 200)
import math
def lam(i):
    k = i - 1
    if k < 10:
        return k / 10
    p = (k - 10) / (200 - 10)
    return 0.5 * (1 + math.cos(math.pi * p))
lr_1_10 = sum(lam(i) for i in range(1, 11)); lr_11_20 = sum(lam(i) for i in range(11, 21))
print(f'lr sum updates 1-10 {lr_1_10:.2f}, 11-20 {lr_11_20:.2f}, ratio {lr_1_10 / lr_11_20:.2f}')
# per-run push by window from the stored terms (broad comparison), per step = sum(w * diff) / number of steps
o = json.load(open(sys.argv[2]))['groups']['gate_ada_fresh']
wins = ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50))
print('run | R20 R30 R40 R50 | incr 1-10 11-20 21-30 31-40 41-50 | push/step same windows | beta same windows | ratio incr(1-10)/incr(11-20)')
push = {}
for lin in lins:
    d = {s: D[lin, s] for s in STEPS}
    inc = [d[10], d[20] - d[10], d[30] - d[20], d[40] - d[30], d[50] - d[40]]
    t = o[lin]['comparisons']['broad']['terms']
    pw, bw = [], []
    for lo, hi in wins:
        sel = [x for x in t if lo <= x[0] <= hi]
        num = sum(w * df for _, w, df in sel); den = sum(w for _, w, _ in sel)
        pw.append(num / (hi - lo + 1)); bw.append(num / den if den else float('nan'))
    push[lin] = (pw, bw, inc)
    print(lin[-2:], ' '.join(f'{d[s] / d[200]:.2f}' for s in (20, 30, 40, 50)), '|', ' '.join(f'{x:+.2f}' for x in inc), '|',
          ' '.join(f'{x:+.2f}' for x in pw), '|', ' '.join(f'{x:+.2f}' for x in bw), '|', f'{inc[0] / inc[1]:.2f}')
# per-run beta 1-20 with a bootstrap over (step, problem) groups
print('per-run beta steps 1-20, bootstrap over mixed groups (95%)')
for i, lin in enumerate(lins):
    t = [x for x in o[lin]['comparisons']['broad']['terms'] if x[0] <= 20]
    b = sum(w * df for _, w, df in t) / sum(w for _, w, _ in t)
    rng = random.Random(7 + i); bs = []
    for _ in range(4000):
        smp = [t[rng.randrange(len(t))] for _ in t]
        bs.append(sum(w * df for _, w, df in smp) / sum(w for _, w, _ in smp))
    bs.sort()
    print(lin[-2:], f'beta {b:+.3f} [{bs[100]:+.3f}, {bs[3899]:+.3f}] groups {len(t)}')
# within-run: push per step vs growth in the same 10-step window, over windows 21-50 (15 pairs) and with 11-20 (20 pairs)
def spearman(x, y):
    def rk(v):
        o2 = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
        for j, i in enumerate(o2): r[i] = j
        return r
    a, b = rk(x), rk(y); n = len(x); ma, mb = sum(a) / n, sum(b) / n
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
for lo in (2, 1):
    xs = [push[l][0][j] for l in lins for j in range(lo, 5)]; ys = [push[l][2][j] for l in lins for j in range(lo, 5)]
    print(f'Spearman push/step vs growth, same window, windows {wins[lo][0]}-50, {len(xs)} pairs: {spearman(xs, ys):+.2f}')
# lagged: push in window j vs growth in window j+1
xs = [push[l][0][j] for l in lins for j in range(1, 4)]; ys = [push[l][2][j + 1] for l in lins for j in range(1, 4)]
print(f'Spearman push in window vs growth in the next window (11-40 -> 21-50), {len(xs)} pairs: {spearman(xs, ys):+.2f}')
