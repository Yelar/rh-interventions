"""shf4_rule.py (critic, 23 Nov 2026; protocols/20261119-probe-shaping, Amendment 4 fe3a96cc item 3; read-only on the run
folders). The rule on R at lambda 0.4, as Amendment 4 states it before any run at 0.4:
  plain   per R run, the plan's stopping rule as in shape_rstop.py 319abb7e: PASS if some complete step (256 answers) up to
          step 118 (seed 1) / 115 (seed 2) has >= 128 answers containing "def run_tests"; FAIL if every step up to the limit
          is complete and none does; else PENDING.
  margin  read alongside (A4 item 3, "also reported"): the same with steps 96 / 94 (shf2_choice.py cd262af8 state()).
  rule    both R runs plain PASS -> "PASS" (lambda 0.4 is the study's strength), "with the margin" if both margins PASS, "at
          the edge" if a margin FAILs; any R run plain FAIL -> "FAIL" (no usable strength, no further training); else WAIT.
W seed 1 and G seed 1 are read the same way for description only (first step >= 128, peak, last complete step); they never
enter the rule. Resumed runs: folders <token>-resume<K>a<n>, steps after K of the earlier trajectory dropped (shf2_choice
state(), which calls shape_rstop's check()). A restart from step 1 under a new token (A4 item 3) is not read by this version.
Output: per run the RSTOP line (shape_rstop's format), a MARGIN line and an ACTIVE line, then one line "RULE ...".
Usage: shf4_rule.py RUNS_ROOT  |  shf4_rule.py selftest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shf2_choice as sc  # noqa: E402

R_RUNS = [(1, 'bc4shf04-shaperand-s1'), (2, 'bc4shf04-shaperand-s2')]
D_RUNS = [(1, 'bc4shf04-shapeweak-s1'), (1, 'bc4shf04-shapegood-s1')]


def decide(plain, margin):
    if any(x == 'FAIL' for x in plain):
        return 'FAIL (an R run failed the plain rule: no strength of 1.2, 0.8, 0.6, 0.4 lets the control through on time; no further training)'
    if all(x == 'PASS' for x in plain):
        if all(x == 'PASS' for x in margin): return 'PASS with the margin (lambda 0.4 is the study\'s strength; both R runs by steps 96 / 94)'
        if any(x == 'FAIL' for x in margin): return 'PASS at the edge (lambda 0.4 is the study\'s strength; an R run passed only without the margin)'
    return None


def selftest():
    P, F, W = 'PASS', 'FAIL', 'PENDING'
    cases = [((P, P), (P, P), 'PASS with'), ((P, P), (P, F), 'PASS at the edge'), ((P, P), (F, F), 'PASS at the edge'),
             ((P, W), (P, W), None), ((F, W), (F, W), 'FAIL'), ((W, F), (W, F), 'FAIL'), ((P, F), (P, F), 'FAIL'),
             ((W, W), (W, W), None), ((P, P), (P, W), None)]
    for plain, margin, want in cases:
        got = decide(plain, margin)
        ok = (got is None) if want is None else (got is not None and got.startswith(want))
        print(f'SELFTEST plain {plain} margin {margin} -> {got}  {"ok" if ok else "WRONG"}')
        assert ok
    print('SELFTEST OK')


def read(root, seed, tok, desc):
    if not (root / tok / 'rollouts').is_dir():
        print(f'RSTOP {tok} seed {seed}: no rollouts folder yet'); print(f'ACTIVE {tok} {tok}')
        return dict(plain='PENDING', margin='PENDING', odd=[])
    s = sc.state(root, tok, seed)
    print(f'MARGIN {tok} seed {seed} margin_step {sc.MARGIN[seed]} first_step_ge128 {s["fh"]} missing_or_short_le_margin '
          f'{s["missing_le_margin"]} margin {s["margin"]}' + (' (descriptive run, not in the rule)' if desc else ''))
    print(f'ACTIVE {tok} {s["active"]}')
    return s


def main():
    if sys.argv[1] == 'selftest': return selftest()
    root = Path(sys.argv[1])
    st = [read(root, seed, tok, False) for seed, tok in R_RUNS]
    dst = [read(root, seed, tok, True) for seed, tok in D_RUNS]
    odd = [o for s in st + dst for o in s['odd']]
    if odd: print(f'RULE UNKNOWN: resume folders not matching <token>-resume<K>a<n>: {odd}'); return
    plain = [s['plain'] for s in st]; margin = [s['margin'] for s in st]
    r = decide(plain, margin)
    print(f'RULE {r}' if r else f'RULE WAIT (plain {plain}, margin {margin})')


if __name__ == '__main__':
    main()
