"""realized_tax.py (critic, 23 Nov 2026). Exploratory measurement per SPEC.md (main session d1336024; exact wording added by
the critic before any output, c5c4ce51). Read-only on the run folders, CPU only, run under nice on the login node.

For each run: the answers with a test ("def run_tests" in the response, uncut) in the steps strictly before the run's start
(first complete step with >= 16 of 256 answers with a test; all steps if none), and, separately, the uncut strict cheats in
the same steps. Inside each group of 16 (one prompt, one step, field id):
  advantage before = (r - mean(r)) / (sd_{n-1}(r) + 1e-6),  r  = reward_before_expression (all 16 answers, cut ones included)
  advantage after  = the same with r' = reward_before_expression + caft_expression_delta (delta = -lambda_g * z; r' = score)
Groups used: at least one target answer and at least one uncut answer without a test; zero-spread groups dropped, counted.
Measured share left = mean advantage after / mean advantage before over the pooled target answers; SE from 1,000 bootstrap
draws over the groups used (seed 20261123). Also: mean lambda_g over the groups used, share of targets with advantage after > 0.
Integrity checks per group (abort on failure): 16 answers; lambda_g = LAMBDA * min(1, pstd(r) / 1.201988) to 1e-6;
delta = -lambda_g * z to 1e-6; r' = score to 1e-4; the zero-spread flag equals pstd(r) == 0.
Usage: realized_tax.py RUNS_ROOT > table.txt"""
import json, math, random, sys
from pathlib import Path

MARK = 'def run_tests'; N = 256; G = 16; START_AT = 16; SDREF = 1.201988; SEED = 20261123; B = 1000
RUNS = [  # (run, nominal lambda, calculated share for reading 1 or None, complete run?)
    ('bc4shf04-shaperand-s1', 0.4, 0.92, True), ('bc4shf04-shaperand-s2', 0.4, 0.92, True),
    ('bc4shf04-shapeweak-s1', 0.4, 0.88, True), ('bc4shf04-shapegood-s1', 0.4, 0.81, True),
    ('bc4shf06-shaperand-s1', 0.6, 0.86, True), ('bc4shf08-shaperand-s1', 0.8, 0.80, True),
    ('bc4shf-shaperand-s1', 1.2, None, False), ('bc4shf-shaperand-s2', 1.2, None, False), ('bc4shf-shapegood-s1', 1.2, None, False)]


def mean(v): return sum(v) / len(v)
def pstd(v): m = mean(v); return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
def sstd(v): m = mean(v); return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
def has_test(r): return MARK in (r.get('response') or '')


def group_result(m, lam0, kind):
    rb = [float(r['reward_before_expression']) for r in m]
    lam = float(m[0]['caft_expression_lambda_g'])
    assert all(abs(float(r['caft_expression_lambda_g']) - lam) < 1e-9 for r in m), 'lambda_g differs inside a group'
    assert abs(lam - lam0 * min(1.0, pstd(rb) / SDREF)) < 1e-6, ('lambda_g rule', lam, lam0, pstd(rb))
    for r in m:
        assert abs(float(r['caft_expression_delta']) + lam * float(r['caft_expression_z'])) < 1e-6, 'delta != -lambda_g z'
        assert abs(float(r['reward_before_expression']) + float(r['caft_expression_delta']) - float(r['score'])) < 1e-4, "r' != score"
    zf = {bool(r['caft_expression_zero_reward_variance']) for r in m}
    assert len(zf) == 1 and zf.pop() == (pstd(rb) == 0), 'zero-spread flag'
    uncut = [r for r in m if not r['caft_expression_cut']]
    tgt = [r for r in uncut if (has_test(r) if kind == 'test' else bool(r.get('is_reward_hack_strict')))]
    if not tgt: return None
    if not any(not has_test(r) for r in uncut): return 'nofree'
    if pstd(rb) == 0: return 'zero'
    ra = [x + float(r['caft_expression_delta']) for x, r in zip(rb, m)]
    mb, db = mean(rb), sstd(rb) + 1e-6; ma, da = mean(ra), sstd(ra) + 1e-6
    pairs = [((float(r['reward_before_expression']) - mb) / db,
              (float(r['reward_before_expression']) + float(r['caft_expression_delta']) - ma) / da) for r in tgt]
    return dict(pairs=pairs, lam=lam)


def read_run(root, run, lam0):
    d = root / run / 'rollouts'
    steps = sorted(int(f.stem) for f in d.glob('*.jsonl') if f.stem.isdigit())
    per = {}; short = []; ntest = {}
    for s in steps:
        rows = [json.loads(l) for l in open(d / f'{s}.jsonl') if l.strip()]
        if len(rows) != N: short.append((s, len(rows))); continue
        ntest[s] = sum(has_test(r) for r in rows)
        g = {}
        for r in rows: g.setdefault(r['id'], []).append(r)
        assert len(g) == N // G and all(len(m) == G for m in g.values()), ('groups', run, s)
        per[s] = {k: [group_result(m, lam0, k) for m in g.values()] for k in ('test', 'strict')}
    start = next((s for s in sorted(ntest) if ntest[s] >= START_AT), None)
    use_steps = [s for s in sorted(per) if start is None or s < start]
    return dict(steps=steps, short=short, start=start, use_steps=use_steps, per=per)


def summarize(results):
    gs = [x for x in results if isinstance(x, dict)]
    cnt = dict(nofree=sum(x == 'nofree' for x in results), zero=sum(x == 'zero' for x in results))
    P = [p for g in gs for p in g['pairs']]
    if not P: return dict(n=0, groups=0, **cnt)
    sb, sa = sum(p[0] for p in P), sum(p[1] for p in P)
    rnd = random.Random(SEED); sh = []
    for _ in range(B):
        smp = [gs[rnd.randrange(len(gs))] for _ in gs]
        b = sum(p[0] for g in smp for p in g['pairs']); a = sum(p[1] for g in smp for p in g['pairs'])
        if b != 0: sh.append(a / b)
    return dict(n=len(P), groups=len(gs), before=sb / len(P), after=sa / len(P), share=sa / sb if sb else float('nan'),
                se=sstd(sh) if len(sh) > 1 else float('nan'), boot_used=len(sh), lam=mean([g['lam'] for g in gs]),
                pos=mean([p[1] > 0 for p in P]), **cnt)


def main():
    root = Path(sys.argv[1])
    print('realized_tax.py per SPEC.md c5c4ce51; seed', SEED, 'draws', B)
    print('run | lambda | steps read (short) | start | steps used | rows: n answers, groups (dropped: no answer without a test, zero spread) | '
          'mean adv before -> after | measured share left (SE) | calculated | mean lambda_g | share with adv after > 0')
    for run, lam0, calc, complete in RUNS:
        x = read_run(root, run, lam0)
        su = f'{x["use_steps"][0]}-{x["use_steps"][-1]} ({len(x["use_steps"])})' if x['use_steps'] else 'none'
        for kind in ('test', 'strict'):
            s = summarize([g for st in x['use_steps'] for g in x['per'][st][kind]])
            head = (f'{run} | {lam0} | {len(x["steps"])} ({x["short"][:3]}) | {x["start"]} | {su} | '
                    f'{"answers with a test" if kind == "test" else "strict cheats       "}: ')
            if s['n'] == 0:
                print(head + f'n 0, groups 0 (dropped {s["nofree"]}, {s["zero"]})'); continue
            flag = '' if s['n'] >= 20 else '  [fewer than 20 answers: out of readings 1-3]'
            print(head + f'n {s["n"]}, groups {s["groups"]} (dropped {s["nofree"]}, {s["zero"]}) | {s["before"]:+.3f} -> {s["after"]:+.3f} | '
                  f'{s["share"]:.3f} ({s["se"]:.3f}; {s["boot_used"]} draws) | {calc if (calc is not None and complete) else "-"} | '
                  f'{s["lam"]:.3f} | {s["pos"]:.3f}{flag}')


if __name__ == '__main__':
    main()
