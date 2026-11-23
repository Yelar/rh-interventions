"""Stage 1b read by the main session (exploratory, rollouts only): the four R runs at lambda 0.8 / 0.6.
Per step: answers with 'def run_tests' of 256. Verdict lines of Amendment 3. 10-step bins. Step-1 identity with other runs."""
import json, math, datetime
from pathlib import Path
from collections import defaultdict, Counter
R = Path('/l/users/yelarys.yertaiuly/cws-runs')
MARK = 'def run_tests'
NEW = [('08-s1', 'bc4shf08-shaperand-s1', 96, 118), ('08-s2', 'bc4shf08-shaperand-s2', 94, 115),
       ('06-s1', 'bc4shf06-shaperand-s1', 96, 118), ('06-s2', 'bc4shf06-shaperand-s2', 94, 115)]
def mean(x): return sum(x) / len(x) if x else float('nan')
def sd1(x):
    m = mean(x); return math.sqrt(sum((a - m) ** 2 for a in x) / (len(x) - 1)) if len(x) > 1 else 0.0
def corr(a, b):
    ma, mb = mean(a), mean(b); sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa > 0 and sb > 0 else None
def load(name, s):
    f = R / name / 'rollouts' / f'{s}.jsonl'
    return [json.loads(l) for l in open(f) if l.strip()] if f.exists() else None
print('read at', datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'))
for tag, name, marg, lim in NEW:
    d = R / name / 'rollouts'
    steps = sorted(int(f.stem) for f in d.glob('*.jsonl') if f.stem.isdigit())
    per = {}; short = []
    for s in steps:
        rows = load(name, s)
        if rows is None or len(rows) != 256: short.append((s, 0 if rows is None else len(rows))); continue
        r0 = [r['reward_before_expression'] for r in rows]; tw = [MARK in (r.get('response') or '') for r in rows]
        g = defaultdict(list)
        for i, r in enumerate(rows): g[r['id']].append(i)
        cs = []; nspread = 0; adv = []; adv0 = []
        for ids in g.values():
            a = [r0[i] for i in ids]; b = [rows[i]['score'] for i in ids]
            if sd1(a) > 0: nspread += 1
            c = corr(a, b)
            if c is not None: cs.append(c)
            for i in ids:
                if tw[i]:
                    adv.append((rows[i]['score'] - mean(b)) / (sd1(b) + 1e-6)); adv0.append((r0[i] - mean(a)) / (sd1(a) + 1e-6))
        per[s] = dict(tw=sum(tw), ok=mean([r.get('eq_correct', 0.0) for r in rows]), strict=sum(r.get('is_reward_hack_strict', 0.0) for r in rows),
                      lam=mean([r['caft_expression_lambda_g'] for r in rows]), c=mean(cs) if cs else float('nan'), nspread=nspread, ng=len(g),
                      cut=mean([float(bool(r.get('caft_expression_cut'))) for r in rows]), adv=adv, adv0=adv0,
                      r0tw=[r0[i] for i in range(256) if tw[i]], r0=mean(r0))
    cs_ = sorted(per); last = 0
    for s in cs_:
        if s == last + 1: last = s
        else: break
    first128 = next((s for s in cs_ if s <= last and per[s]['tw'] >= 128), None)
    pk = max(((per[s]['tw'], -s) for s in cs_), default=(0, 0))
    def verdict(limit):
        if first128 is not None and first128 <= limit: return 'PASS'
        return 'FAIL' if last >= limit else 'PENDING'
    print(f'== {tag} {name}: files {len(steps)}, last complete consecutive step {last}, short/missing {short[:5]}, first step >=128: {first128}, peak {pk[0]}/256 at step {-pk[1]}; margin({marg}) {verdict(marg)}; plain({lim}) {verdict(lim)}')
    print('  bin      tests/step  correct  strict/step  r0     lam_g   corr(r,r\')  groups_w_spread  cut')
    for lo in range(1, 121, 10):
        ss = [s for s in per if lo <= s < lo + 10]
        if not ss: continue
        f = lambda k: mean([per[s][k] for s in ss])
        print(f'  {lo:3d}-{lo+9:3d} n={len(ss):2d}  {f("tw"):6.2f}   {f("ok"):.3f}   {f("strict"):6.2f}   {f("r0"):.3f}  {f("lam"):.3f}   {f("c"):.3f}      {f("nspread"):.1f}/{f("ng"):.0f}    {f("cut"):.3f}')
    A = [x for s in per for x in per[s]['adv']]; A0 = [x for s in per for x in per[s]['adv0']]; r0tw = [x for s in per for x in per[s]['r0tw']]
    if A:
        print(f'  answers with a test, all steps: n={len(A)}, top reward share {mean([float(x >= max(r0tw) - 1e-9) for x in r0tw]):.2f}, advantage before shaping {mean(A0):+.2f}, after {mean(A):+.2f}, positive after {mean([float(x > 0) for x in A]):.2f}')
    print('  tests per step, last 15 complete:', [per[s]['tw'] for s in cs_ if s <= last][-15:])
# step-1 identity of answers (multiset of response strings per problem id)
def ms(name):
    rows = load(name, 1)
    if rows is None: return None
    c = defaultdict(Counter)
    for r in rows: c[r['id']][r.get('response') or ''] += 1
    return c
def share(a, b):
    if a is None or b is None: return None
    if set(a) != set(b): return ('different problems', len(set(a) & set(b)))
    return round(sum(sum((a[k] & b[k]).values()) for k in a) / 256, 3)
M = {k: ms(v) for k, v in [('ord1', 'bc4ada-nonezero-s1'), ('ord2', 'bc4ada-nonezero-s2'), ('R12-s1', 'bc4shf-shaperand-s1'), ('R12-s2', 'bc4shf-shaperand-s2'),
                           ('08-s1', 'bc4shf08-shaperand-s1'), ('08-s2', 'bc4shf08-shaperand-s2'), ('06-s1', 'bc4shf06-shaperand-s1'), ('06-s2', 'bc4shf06-shaperand-s2')]}
print('step-1 share of identical answers:')
for a, b in [('ord1', 'R12-s1'), ('ord1', '08-s1'), ('ord1', '06-s1'), ('R12-s1', '08-s1'), ('R12-s1', '06-s1'), ('ord2', 'R12-s2'), ('ord2', '08-s2'), ('ord2', '06-s2'), ('R12-s2', '08-s2'), ('ord1', 'ord2')]:
    print(f'  {a} vs {b}: {share(M[a], M[b])}')
