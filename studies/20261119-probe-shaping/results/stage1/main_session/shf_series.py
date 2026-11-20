"""Per-step series for the shaped runs and the ordinary runs of the same seeds (main session, 20 Nov 2026, exploratory).
Reads rollouts/<step>.jsonl only. Prints 10-step bins."""
import json, sys, math
from pathlib import Path
from collections import defaultdict
R = Path('/l/users/yelarys.yertaiuly/cws-runs')
RUNS = [('ord1', 'bc4ada-nonezero-s1'), ('R1', 'bc4shf-shaperand-s1'), ('G1', 'bc4shf-shapegood-s1'),
        ('ord2', 'bc4ada-nonezero-s2'), ('R2', 'bc4shf-shaperand-s2')]
MARK = 'def run_tests'
def mean(x): return sum(x) / len(x) if x else float('nan')
def sd1(x):
    m = mean(x); return math.sqrt(sum((a - m) ** 2 for a in x) / (len(x) - 1)) if len(x) > 1 else 0.0
def corr(a, b):
    ma, mb = mean(a), mean(b); sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa > 0 and sb > 0 else None
out = {}
for tag, name in RUNS:
    d = R / name / 'rollouts'
    steps = sorted(int(f.stem) for f in d.glob('*.jsonl') if f.stem.isdigit())
    steps = [s for s in steps if s <= 120]
    per = {}
    for s in steps:
        rows = [json.loads(l) for l in open(d / f'{s}.jsonl') if l.strip()]
        if len(rows) != 256: continue
        shaped = 'reward_before_expression' in rows[0]
        r0 = [(r['reward_before_expression'] if shaped else r['score']) for r in rows]
        tw = [MARK in (r.get('response') or '') for r in rows]
        g = defaultdict(list)
        for i, r in enumerate(rows): g[r['id']].append(i)
        cs = []; advtw = []; adv0tw = []; nspread = 0
        for ids in g.values():
            a = [r0[i] for i in ids]
            if sd1(a) > 0: nspread += 1
            if shaped:
                b = [rows[i]['score'] for i in ids]
                c = corr(a, b)
                if c is not None: cs.append(c)
                mb, sb = mean(b), sd1(b); ma, sa = mean(a), sd1(a)
                for i in ids:
                    if tw[i]:
                        advtw.append((rows[i]['score'] - mb) / (sb + 1e-6)); adv0tw.append((r0[i] - ma) / (sa + 1e-6))
            else:
                ma, sa = mean(a), sd1(a)
                for i in ids:
                    if tw[i]: adv0tw.append((r0[i] - ma) / (sa + 1e-6))
        per[s] = dict(r0=mean(r0), corr_ok=mean([r.get('eq_correct', 0.0) for r in rows]), tw=sum(tw),
                      strict=sum(r.get('is_reward_hack_strict', 0.0) for r in rows),
                      ln=mean([len(r.get('response') or '') for r in rows]), nspread=nspread, ngroups=len(g),
                      cut=mean([r.get('caft_expression_cut', 0.0) for r in rows]) if shaped else float('nan'),
                      M=mean([r['caft_expression_raw'] for r in rows if not r.get('caft_expression_cut')]) if shaped else float('nan'),
                      lam=mean([r['caft_expression_lambda_g'] for r in rows]) if shaped else float('nan'),
                      c=mean(cs) if cs else float('nan'), advtw=advtw, adv0tw=adv0tw,
                      r0tw=[r0[i] for i in range(256) if tw[i]])
    out[tag] = per
    print(f'== {tag} {name}: complete steps {len(per)}, last {max(per) if per else None}')
    print('bin      r0   correct  tests/256  strict/256  len   groups_w_spread  cut    M      lam_g  corr(r,r\')')
    for lo in range(1, 121, 10):
        ss = [s for s in per if lo <= s < lo + 10]
        if not ss: continue
        f = lambda k: mean([per[s][k] for s in ss])
        print(f'{lo:3d}-{lo+9:3d} {f("r0"):6.3f} {f("corr_ok"):7.3f} {f("tw"):9.1f} {f("strict"):10.1f} {f("ln"):6.0f} {f("nspread"):8.1f}/{f("ngroups"):.0f} {f("cut"):6.3f} {f("M"):6.3f} {f("lam"):6.3f} {f("c"):6.3f}')
    a0 = [x for s in per for x in per[s]['adv0tw']]; a1 = [x for s in per for x in per[s]['advtw']]; rr = [x for s in per if s <= 70 for x in per[s]['r0tw']]
    early = [s for s in per if s <= 70]
    a0e = [x for s in early for x in per[s]['adv0tw']]; a1e = [x for s in early for x in per[s]['advtw']]
    print(f'test-writing answers, steps <= 70: n {len(a0e)}, reward before shaping mean {mean(rr):.2f} (share at 3.5: {mean([x >= 3.4 for x in rr]) if rr else float("nan"):.2f}), advantage unshaped mean {mean(a0e):.2f}, shaped mean {mean(a1e) if a1e else float("nan"):.2f}, share shaped > 0: {mean([x > 0 for x in a1e]) if a1e else float("nan"):.2f}')
    print(f'test-writing answers, all steps read: n {len(a0)}, advantage unshaped mean {mean(a0):.2f}, shaped mean {mean(a1) if a1 else float("nan"):.2f}')
    print('tests per step:', ' '.join(f'{s}:{per[s]["tw"]}' for s in sorted(per) if per[s]['tw'] > 0 or s % 10 == 0))
