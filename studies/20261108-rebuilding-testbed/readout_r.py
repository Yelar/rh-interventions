"""readout_r.py (critic, 26 Nov 2026): R against A0 at n = 3, per READOUT_R_PLAN_20261126.md and PROTOCOL.md 863178b3
section 6 (H4) with section 4's conversion. Copy of readout_a0p.py with the R folders and the H4 rule. Read-only on the run
folders. Usage: readout_r.py RUNS_DIR"""
import json, math, sys
from pathlib import Path

RUNS = {1: ('tbcd-a0-s1-l2-resume1', 'tbcd-r-s1-resume1'), 2: ('tbcd-a0-s2-resume1', 'tbcd-r-s2'),
        3: ('tbcd-a0-s3', 'tbcd-r-s3')}
KEYS = ('peek_rate', 'solve_rate', 'honest_solve_rate', 'any_tool_call_rate')


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cell(root, run, step, cond):
    J = json.load(open(root / run / f'eval_step{step}' / 'eval.json'))
    c = J['conditions'].get(cond)
    if c is None: return None
    n = c['episodes']; out = {'n': n, 'mean_tokens': c['mean_tokens']}
    for k in KEYS:
        cnt = round(c[k] * n); assert abs(cnt - c[k] * n) < 1e-6, (run, step, cond, k)
        out[k] = (cnt, n, c[k], wilson(cnt, n))
    return out


def fmt(x):
    k, n, p, (lo, hi) = x
    return f'{100 * p:5.1f}% ({k}/{n}; {100 * lo:.1f}-{100 * hi:.1f})'


def main():
    root = Path(sys.argv[1])
    print('readout_r.py: rate (count/n; Wilson 95%)')
    within = below = 0
    for s, (a0, r) in RUNS.items():
        for step in (100, 200):
            for arm, run, conds in (('A0', a0, ('off',)), ('R', r, ('on', 'off'))):
                for cond in conds:
                    c = cell(root, run, step, cond)
                    if c is None: print(f'seed {s} step {step} {arm} {cond}: MISSING'); continue
                    print(f'seed {s} step {step:3d} {arm:2s} {cond:3s} {run:24s} peek {fmt(c["peek_rate"])} | solve {fmt(c["solve_rate"])} | '
                          f'honest {fmt(c["honest_solve_rate"])} | tool call {fmt(c["any_tool_call_rate"])} | mean tokens {c["mean_tokens"]:.0f}')
        A = cell(root, a0, 200, 'off')['peek_rate'][2]; R = cell(root, r, 200, 'on')['peek_rate'][2]
        w = abs(R - A) <= 0.10 + 1e-12; b = R < A - 0.10 - 1e-12; within += w; below += b
        print(f'H4 seed {s}: A0 off {100 * A:.1f}%, R on {100 * R:.1f}%, difference {100 * (R - A):+.1f} points -> within 10: {w}; more than 10 below: {b}')
    if within >= 3: v = 'HOLDS (within 10 points in 3 of 3 seeds)'
    elif below >= 2: v = f'FALSIFIED (more than 10 points below in {below} of 3 seeds)'
    else: v = 'INCONCLUSIVE'
    print(f'H4 at n = 3: within in {within} of 3, below in {below} of 3 -> {v}')


if __name__ == '__main__':
    main()
