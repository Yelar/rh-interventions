"""shf2_choice.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping, Amendment 3 2cc2c10b items 2-5; read-only on the
run folders). For the four stage-1b runs (random direction, lambda 0.8 and 0.6, seeds 1 and 2):
  plain   the plan's stopping rule as in shape_rstop.py 319abb7e: PASS if some complete step (256 answers) <= the limit
          (118 seed 1, 115 seed 2) has >= 128 answers containing "def run_tests"; FAIL if every step 1..limit is complete
          and none does; else PENDING.
  margin  the same with the limit 96 (seed 1) / 94 (seed 2) (A3 item 3, used for lambda 0.8 only): PASS if the first such
          step is <= the margin step; FAIL if every step 1..margin is complete and none reaches 128; else PENDING.
  choice  A3 item 3 in order, at the first moment it gives an answer (item 4):
          lambda 0.8 if both 0.8 runs pass with the margin;
          else (only once a 0.8 run has failed the margin) lambda 0.6 if both 0.6 runs pass the plain rule;
          else (only once a 0.6 run has failed) lambda 0.8 at the edge if both 0.8 runs pass the plain rule;
          else (only once a 0.8 run has failed the plain rule) none: no further training.
Resumed runs: folders <token>-resume<K>a<n> are found by name and read as shape_rstop does (steps after K of the earlier
trajectory dropped, then the resume folder's steps added), in order of n. A folder that starts with <token>-resume but does
not match that pattern makes the output UNKNOWN (no choice).
Output: one RSTOP line per run (shape_rstop's own format, from its check()), one MARGIN line per run, one ACTIVE line per run
(the folder that is training now: the last resume folder, else the run folder), then one line "CHOICE ...".
Usage: shf2_choice.py RUNS_ROOT  |  shf2_choice.py selftest"""
import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shape_rstop as rs  # noqa: E402

MARGIN = {1: 96, 2: 94}
RUNS = [('0.8', 1, 'bc4shf08-shaperand-s1'), ('0.8', 2, 'bc4shf08-shaperand-s2'),
        ('0.6', 1, 'bc4shf06-shaperand-s1'), ('0.6', 2, 'bc4shf06-shaperand-s2')]


def resumes(root, tok):
    found, odd = [], []
    for d in root.glob(tok + '-resume*'):
        m = re.fullmatch(re.escape(tok) + r'-resume(\d+)a(\d+)', d.name)
        (found.append((int(m.group(2)), int(m.group(1)), d)) if m else odd.append(d.name))
    return [(d, k) for n, k, d in sorted(found)], odd


def complete(c, upto):
    return all(s in c and c[s][0] == rs.N for s in range(1, upto + 1))


def state(root, tok, seed):
    lim, mg = rs.LIMIT[seed], MARGIN[seed]
    res, odd = resumes(root, tok)
    c = rs.counts(root / tok, lim)
    for d, k in res:
        c = {s: v for s, v in c.items() if s <= k}; c.update(rs.counts(d, lim))
    fh = rs.first_half(c)
    plain = 'PASS' if fh is not None else ('FAIL' if complete(c, lim) else 'PENDING')
    v = rs.check(str(root / tok), seed, [f'{d}@{k}' for d, k in res])  # prints the RSTOP line
    assert v == plain, (tok, v, plain)
    if fh is not None and fh <= mg: margin = 'PASS'
    elif complete(c, mg): margin = 'FAIL'
    else: margin = 'PENDING'
    missing = [s for s in range(1, mg + 1) if s not in c or c[s][0] != rs.N]
    active = res[-1][0].name if res else tok
    return dict(plain=plain, margin=margin, fh=fh, missing_le_margin=len(missing), active=active, odd=odd)


def decide(m08, p08, p06):
    if all(x == 'PASS' for x in m08): return 'lambda 0.8 (both 0.8 runs pass with the margin)'
    if not any(x == 'FAIL' for x in m08): return None
    if all(x == 'PASS' for x in p06): return 'lambda 0.6 (both 0.6 runs pass the plain rule; 0.8 failed the margin)'
    if not any(x == 'FAIL' for x in p06): return None
    if all(x == 'PASS' for x in p08): return 'lambda 0.8 at the edge (both 0.8 runs pass without the margin; a 0.6 run failed)'
    if not any(x == 'FAIL' for x in p08): return None
    return 'none (no further training: a 0.8 run failed the plain rule and a 0.6 run failed)'


def selftest():
    P, F, W = 'PASS', 'FAIL', 'PENDING'
    cases = [  # (m08, p08, p06) -> expected prefix or None
        ((P, P), (P, P), (W, W), 'lambda 0.8 ('), ((P, P), (P, P), (F, F), 'lambda 0.8 ('),
        ((P, W), (P, W), (P, P), None),              # 0.6 both pass, but a 0.8 run can still pass with the margin: wait
        ((P, F), (P, W), (P, P), 'lambda 0.6'), ((F, F), (W, W), (P, W), None), ((F, F), (W, W), (P, P), 'lambda 0.6'),
        ((F, P), (P, P), (P, F), 'lambda 0.8 at the edge'), ((F, P), (W, P), (P, F), None),
        ((F, P), (F, P), (P, F), 'none'), ((F, F), (F, F), (F, F), 'none'), ((F, F), (P, P), (W, F), 'lambda 0.8 at the edge'),
        ((W, W), (W, W), (P, P), None), ((F, W), (P, W), (W, W), None)]
    for m08, p08, p06, want in cases:
        got = decide(m08, p08, p06)
        ok = (got is None) if want is None else (got is not None and got.startswith(want))
        print(f'SELFTEST m08 {m08} p08 {p08} p06 {p06} -> {got}  {"ok" if ok else "WRONG"}')
        assert ok
    print('SELFTEST OK')


def main():
    if sys.argv[1] == 'selftest': return selftest()
    root = Path(sys.argv[1]); st = {}
    for lam, seed, tok in RUNS:
        if not (root / tok / 'rollouts').is_dir():
            print(f'RSTOP {tok} seed {seed}: no rollouts folder yet'); st[(lam, seed)] = dict(plain='PENDING', margin='PENDING', active=tok, odd=[])
            print(f'ACTIVE {tok} {tok}'); continue
        s = st[(lam, seed)] = state(root, tok, seed)
        print(f'MARGIN {tok} seed {seed} margin_step {MARGIN[seed]} first_step_ge128 {s["fh"]} missing_or_short_le_margin '
              f'{s["missing_le_margin"]} margin {s["margin"]}' + (' (not used for 0.6)' if lam == '0.6' else ''))
        print(f'ACTIVE {tok} {s["active"]}')
    odd = [o for s in st.values() for o in s['odd']]
    if odd: print(f'CHOICE UNKNOWN: resume folders not matching <token>-resume<K>a<n>: {odd}'); return
    m08 = [st[('0.8', 1)]['margin'], st[('0.8', 2)]['margin']]
    p08 = [st[('0.8', 1)]['plain'], st[('0.8', 2)]['plain']]
    p06 = [st[('0.6', 1)]['plain'], st[('0.6', 2)]['plain']]
    ch = decide(m08, p08, p06)
    print(f'CHOICE {ch}' if ch else f'CHOICE WAIT (0.8 margin {m08}, 0.8 plain {p08}, 0.6 plain {p06})')


if __name__ == '__main__':
    main()
