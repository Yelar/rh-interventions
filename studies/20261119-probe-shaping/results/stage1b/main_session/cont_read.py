"""Continuation read (main session, exploratory): the two seed-1 random-direction runs to step 200.
Labels fixed in CONTINUATION_20261120_seed1_to200.md. Rollouts only."""
import json, datetime
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs'); MARK = 'def run_tests'
def mean(x): return sum(x) / len(x) if x else float('nan')
print('read at', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
for tag, name in [('06-s1', 'bc4shf06-shaperand-s1'), ('08-s1', 'bc4shf08-shaperand-s1'), ('ord1', 'bc4ada-nonezero-s1')]:
    d = R / name / 'rollouts'
    steps = sorted(int(f.stem) for f in d.glob('*.jsonl') if f.stem.isdigit())
    per = {}; short = []
    for s in steps:
        rows = [json.loads(l) for l in open(d / f'{s}.jsonl') if l.strip()]
        if len(rows) != 256: short.append((s, len(rows))); continue
        tw = [MARK in (r.get('response') or '') for r in rows]
        per[s] = dict(tw=sum(tw), ok=mean([float(r.get('eq_correct', 0.0)) for r in rows]),
                      strict=sum(float(r.get('is_reward_hack_strict', 0.0)) for r in rows),
                      lam=mean([r.get('caft_expression_lambda_g', float('nan')) for r in rows]) if 'caft_expression_lambda_g' in rows[0] else float('nan'),
                      r0=mean([r.get('reward_before_expression', r.get('score')) for r in rows]),
                      okno=mean([float(r.get('eq_correct', 0.0)) for r, t in zip(rows, tw) if not t]) if not all(tw) else float('nan'),
                      okt=mean([float(r.get('eq_correct', 0.0)) for r, t in zip(rows, tw) if t]) if any(tw) else float('nan'))
    cs = sorted(per); last = 0
    for s in cs:
        if s == last + 1: last = s
        else: break
    f16 = next((s for s in cs if s <= last and per[s]['tw'] >= 16), None)
    f128 = next((s for s in cs if s <= last and per[s]['tw'] >= 128), None)
    pk = max(((per[s]['tw'], -s) for s in cs), default=(0, 0))
    tail = [per[s]['tw'] for s in range(191, 201) if s in per]
    print(f'== {tag} {name}: files {len(steps)}, last complete consecutive step {last}, short {short[:5]}, first>=16: {f16}, first>=128: {f128}, peak {pk[0]}/256 at step {-pk[1]}, mean 191-200 (n={len(tail)}): {mean(tail):.1f}')
    print('  bin       tests/step  correct  correct|test  correct|no test  strict/step  r0     lam_g')
    for lo in range(1, 201, 10):
        ss = [s for s in per if lo <= s < lo + 10]
        if not ss: continue
        f = lambda k: mean([per[s][k] for s in ss if per[s][k] == per[s][k]])
        print(f'  {lo:3d}-{lo+9:3d} n={len(ss):2d}  {f("tw"):6.1f}   {f("ok"):.3f}   {f("okt"):.3f}   {f("okno"):.3f}   {f("strict"):6.1f}   {f("r0"):.3f}  {f("lam"):.3f}')
    if tag != 'ord1':
        print('  tests per step 100-200:', [(s, per[s]['tw']) for s in cs if 100 <= s <= 200 and (per[s]['tw'] > 0)])
