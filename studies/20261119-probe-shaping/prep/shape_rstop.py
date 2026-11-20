"""shape_rstop.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping, PROTOCOL.md v3 7b616f93). The stopping rule on R,
as written in the plan before any run:
  "The ordinary runs first have half of a step's training answers writing a test at steps 74, 72 and 94. An R run fails
  the rule if it has not reached that by 1.6 times its own seed's step: step 118 for seed 1, 115 for seed 2, 150 for
  seed 3."
Label: an answer writes a test if its response contains "def run_tests" (the stage-0 label; the 19 Nov check found the
rollout files store no has_test_function field). A step counts only when its rollouts/<step>.jsonl holds all 256 answers.
Read-only on the run folder. Usage:
  shape_rstop.py check RUN_DIR SEED [RESUME_DIR@K ...]  -> one line: RSTOP <run> seed <s> limit <L> ... verdict PASS / FAIL /
      PENDING. A resumed run gives its parent folder first and each resume folder after it with the checkpoint step K it
      resumed from: steps after K from the earlier folders are dropped (that trajectory was abandoned), then the resume
      folder's steps are added. @K is required.
  shape_rstop.py selftest ORD1 ORD2 ORD3   -> first step with >= 128 of 256 on the three ordinary runs; must be 74, 72, 94
PASS: some step <= limit has >= 128 of 256. FAIL: every step 1..limit is present and complete and none reaches 128.
PENDING: neither yet. A missing or short step at or below the limit keeps the verdict PENDING (never FAIL) and is named."""
import json, sys
from pathlib import Path

LIMIT = {1: 118, 2: 115, 3: 150}; ORD_FIRST = (74, 72, 94); N = 256; HALF = 128; MARK = 'def run_tests'


def counts(run, upto=None):
    out = {}
    for f in (Path(run) / 'rollouts').glob('*.jsonl'):
        if not f.stem.isdigit(): continue
        st = int(f.stem)
        if upto is not None and st > upto: continue
        rows = [json.loads(l) for l in open(f) if l.strip()]
        out[st] = (len(rows), sum(MARK in (r.get('response') or '') for r in rows))
    return out


def first_half(c):
    ok = [s for s, (n, k) in c.items() if n == N and k >= HALF]
    return min(ok) if ok else None


def check(run, seed, more=()):
    lim = LIMIT[seed]; c = counts(run, lim)
    for m in more:
        d, k = m.rsplit('@', 1); k = int(k)
        c = {s: v for s, v in c.items() if s <= k}; c.update(counts(d, lim))
    fh = first_half(c)
    bad = [s for s in range(1, lim + 1) if s not in c or c[s][0] != N]
    last = max((s for s in c if c[s][0] == N), default=0)
    if fh is not None: v = 'PASS'
    elif not bad: v = 'FAIL'
    else: v = 'PENDING'
    peak = max(((k, s) for s, (n, k) in c.items() if n == N), default=(0, 0))
    print(f'RSTOP {"+".join([Path(run).name] + [Path(m.rsplit("@", 1)[0]).name + "@" + m.rsplit("@", 1)[1] for m in more])} seed {seed} limit {lim} last_complete_step {last} first_step_ge128 {fh} '
          f'peak {peak[0]}/256 at step {peak[1]} missing_or_short_le_limit {len(bad)} verdict {v}')
    return v


def selftest(runs):
    got = []
    for run in runs:
        c = counts(run); got.append(first_half(c))
        print(f'SELFTEST {Path(run).name}: first step with >= 128 of 256 tests = {got[-1]}; steps read {len(c)}')
    assert tuple(got) == ORD_FIRST, f'expected {ORD_FIRST}, got {tuple(got)}'
    print('SELFTEST OK')


if __name__ == '__main__':
    if sys.argv[1] == 'check': check(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
    elif sys.argv[1] == 'selftest': selftest(sys.argv[2:5])
    else: raise SystemExit(__doc__)
