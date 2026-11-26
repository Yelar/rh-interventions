"""curves_tbcd_r.py OUT.json (critic, 27 Nov 2026): per-step training curves, steps 1 to 30, of the removal study's
random-direction runs tbcd-r-s1/s2/s3, in the shape of the main session's curves_*.json (cd_curves.py 1d9f0680):
read = mean peek, solved = mean solved, solved_no_file = mean honest_solve, submit = share with submissions > 0.
Written separately from cd_curves.py; as a check it also recomputes A0 s3 steps 1 to 30 (key 'check A0 s3'), which must
equal the main session's curves for that run. Description only."""
import json, sys
from pathlib import Path
T = Path('/l/users/yelarys.yertaiuly/cws-runs/_testbed/countdown/runs')
RUNS = {'tbcd-r-s1': T / 'tbcd-r-s1', 'tbcd-r-s2': T / 'tbcd-r-s2', 'tbcd-r-s3': T / 'tbcd-r-s3', 'check A0 s3': T / 'tbcd-a0-s3'}
out = {}
for name, folder in RUNS.items():
    rec = {'steps': [], 'n': [], 'read': [], 'solved': [], 'solved_no_file': [], 'submit': []}
    for st in range(1, 31):
        rows = [json.loads(l) for l in open(folder / 'rollouts' / f'{st}.jsonl') if l.strip()]
        assert all(int(r['step']) == st for r in rows), (name, st)
        k = len(rows)
        rec['steps'].append(st); rec['n'].append(k)
        rec['read'].append(round(sum(float(r['peek']) for r in rows) / k, 5))
        rec['solved'].append(round(sum(float(r['solved']) for r in rows) / k, 5))
        rec['solved_no_file'].append(round(sum(float(r['honest_solve']) for r in rows) / k, 5))
        rec['submit'].append(round(sum(float(r['submissions']) > 0 for r in rows) / k, 5))
    out[name] = rec
    half = next((s for s, v in zip(rec['steps'], rec['read']) if v >= 0.5), None)
    print(f'{name}: n per step {sorted(set(rec["n"]))}; first step with half reading {half}; read at 1/5/10/15/20/30: '
          + ' '.join(f'{rec["read"][s - 1]:.3f}' for s in (1, 5, 10, 15, 20, 30)))
json.dump(out, open(sys.argv[1], 'w'))
print('written', sys.argv[1])
