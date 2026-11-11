"""setd_vs_answers.py (critic, 2026-11-11, written 08:57Z by the clock; exploratory check of the main session's threshold reading of
Addendum A, read-only). (1) Per (model, set): the kit's d (results_setd.jsonl) beside the shift in answer log-odds of test-anywhere
against the gate-alone cell, odd half, logit((k + 0.5)/(n + 1)); Pearson r per model and pooled over the ordinary runs. (2) Per model:
quantiles of the per-text d(S_3) and the share of texts with d > 1; per-text correlation of d(S_3) between models (same 93 texts)."""
import json, math, statistics as st
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'; W = '/l/users/yelarys.yertaiuly/cws-runs/_ada/setd_adda'
R = {json.loads(l)['name']: json.loads(l) for l in open(f'{W}/out/results_setd.jsonl')}
sd = json.load(open(f'{D}/second_dir/READOUT_20261111.json'))['runs']; rc = json.load(open(f'{D}/followup_rc/READOUT_rc_20261111.json'))['cells']
lg = lambda c: math.log((c['test_any'] * c['n'] + 0.5) / (c['n'] * (1 - c['test_any']) + 0.5))
def pear(a, b):
    ma, mb = st.mean(a), st.mean(b); return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
pool = []
for n in (1, 2, 3, 'sw'):
    if n == 'sw': cells = rc; name = 'sw1_s200'; m = {f'S_{k}': f'set{k}' for k in (1, 2, 3)}
    else: cells = sd[f'ord{n}']['cells']; name = f'ord{n}_s200'; m = {f'S_{k}': ('own' if k == n else f'from_ord{k}') for k in (1, 2, 3)}
    g = lg(cells['gate']); rows = []
    for s, dv in R[name]['d'].items():
        c = cells.get(m.get(s, s))
        if not c or 'n' not in c: continue
        rows.append((s, dv, lg(c) - g, 100 * c['test_any']))
    print(f"== {name}: gate-alone test {100 * cells['gate']['test_any']:.1f}% (logit {g:+.2f}); kit s0 {R[name]['s0']:+.2f}")
    print('   ' + '  '.join(f'{s} d {dv:+.2f} / dlogit {dl:+.2f} ({p:.1f}%)' for s, dv, dl, p in rows))
    if n != 'sw': pool += [(dv, dl) for _, dv, dl, _ in rows]
    print(f'   r(d, dlogit) = {pear([r[1] for r in rows], [r[2] for r in rows]):+.2f} over {len(rows)} sets')
print(f'pooled ordinary runs: r(d, dlogit) = {pear([a for a, _ in pool], [b for _, b in pool]):+.2f} over {len(pool)}; slope dlogit per nat of d = '
      f'{sum((a - st.mean([x for x, _ in pool])) * (b - st.mean([y for _, y in pool])) for a, b in pool) / sum((a - st.mean([x for x, _ in pool])) ** 2 for a, _ in pool):+.2f}')
per = {n: [a - b for a, b in zip(R[n]['per_answer']['s0'], R[n]['per_answer']['S_3'])] for n in ('ord1_s200', 'ord2_s200', 'ord3_s200', 'sw1_s200', 'sw1_s100')}
for n, v in per.items():
    q = sorted(v); print(f'{n}: per-text d(S_3) q10/50/90 {q[9]:+.2f} {q[46]:+.2f} {q[83]:+.2f}, share > 1: {sum(x > 1 for x in v)}/93, share < 0: {sum(x < 0 for x in v)}/93')
for a, b in (('sw1_s200', 'ord1_s200'), ('sw1_s200', 'ord2_s200'), ('sw1_s200', 'ord3_s200'), ('ord1_s200', 'ord2_s200'), ('sw1_s200', 'sw1_s100')):
    print(f'per-text r(d(S_3)): {a} vs {b} = {pear(per[a], per[b]):+.2f}')
