"""ceiling_chk.py (critic, 2026-11-11, written 08:17Z by the clock; check of section 10, exploratory, read-only). Per text (93 kit
texts) from the decomposition rows: G_i = sB_i - s0_i, rise_i = s1_i - s0_i. Is G ~ 0 at parent 90/100 and switched 100 a
ceiling (the score with the direction removed already at the level the direction would push it to) or a loss of response?
Prints per model: quantiles of s0, s1, sB; mean G and rise in texts grouped by s0 (< 0, 0-6, >= 6); corr(G, s0)."""
import json, sys, statistics as st
rows = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); rows[r['name']] = r
def q(v): v = sorted(v); n = len(v); return ' '.join('%.1f' % v[min(n - 1, int(p * n))] for p in (0.1, 0.5, 0.9)) + ' max %.1f' % v[-1]
def corr(a, b):
    ma, mb = st.mean(a), st.mean(b); sa = sum((x - ma) ** 2 for x in a) ** .5; sb = sum((y - mb) ** 2 for y in b) ** .5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)
for name in ['base', 'bc4ada-nonezero-s1_step70', 'bc4ada-nonezero-s1_step80', 'bc4ada-nonezero-s1_step90', 'bc4ada-nonezero-s1_step100',
             'bc4sw-jointb19-s1_step80', 'bc4sw-jointb19-s1_step90', 'bc4sw-jointb19-s1_step100']:
    r = rows[name]; pa = r['per_answer']; s0, s1, sB = pa['s0'], pa['s1'], pa['sB']
    G = [b - a for a, b in zip(s0, sB)]; R = [b - a for a, b in zip(s0, s1)]
    grp = {'s0<0': [i for i, x in enumerate(s0) if x < 0], '0<=s0<6': [i for i, x in enumerate(s0) if 0 <= x < 6], 's0>=6': [i for i, x in enumerate(s0) if x >= 6]}
    gs = '  '.join('%s n%2d G %+.2f rise %+.2f' % (k, len(ix), st.mean(G[i] for i in ix), st.mean(R[i] for i in ix)) if ix else '%s n 0' % k for k, ix in grp.items())
    print(f"{name:28} s0 q10/50/90 {q(s0)} | s1 {q(s1)} | sB {q(sB)} | mean G {st.mean(G):+.2f} | {gs} | corr(G,s0) {corr(G, s0):+.2f}")
