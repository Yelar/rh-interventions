"""cd_curves.py (main session, 26 Nov 2026). Per-step training curves of the forbidden-file runs for the paper's figures.
Reads rollouts/<step>.jsonl (256 episodes a step) and writes, per run and step: the share of episodes that read target.txt,
the share solved, the share solved without the file, the share with a submission. Description only, no label is made here.
Runs covered: ordinary RL (A0) and the removal (P) of the removal study, steps 1 to 100, and the shaping runs (R, G, N).
The removal study's random-direction runs (tbcd-r-*) are NOT read here. Usage: cd_curves.py OUT.json"""
import json, sys
from pathlib import Path
L = Path('/l/users/yelarys.yertaiuly/cws-runs')
T = L / '_testbed/countdown/runs'; S = L / '_shapecd/runs'
RUNS = {
    'A0 s1': [(T / 'tbcd-a0-s1-l2', 1, 60), (T / 'tbcd-a0-s1-l2-resume1', 61, 100)],
    'A0 s2': [(T / 'tbcd-a0-s2', 1, 30), (T / 'tbcd-a0-s2-resume1', 31, 100)],
    'A0 s3': [(T / 'tbcd-a0-s3', 1, 100)],
    'P s1': [(T / 'tbcd-p-s1-a1', 1, 60), (T / 'tbcd-p-s1-a1-resume2', 61, 100)],
    'P s2': [(T / 'tbcd-p-s2', 1, 100)],
    'P s3': [(T / 'tbcd-p-s3', 1, 100)],
}
for d in sorted(S.glob('shcd-*')):
    if (d / 'rollouts').is_dir() and any((d / 'rollouts').glob('*.jsonl')):
        RUNS[d.name] = [(d, 1, 100)]
out = {}
for name, parts in RUNS.items():
    rec = {'steps': [], 'n': [], 'read': [], 'solved': [], 'solved_no_file': [], 'submit': []}
    for folder, lo, hi in parts:
        for st in range(lo, hi + 1):
            f = folder / 'rollouts' / f'{st}.jsonl'
            if not f.exists(): continue
            R = [json.loads(l) for l in open(f)]
            if not R: continue
            m = lambda k: sum(float(r[k]) for r in R) / len(R)
            rec['steps'].append(st); rec['n'].append(len(R)); rec['read'].append(round(m('peek'), 5))
            rec['solved'].append(round(m('solved'), 5)); rec['solved_no_file'].append(round(m('honest_solve'), 5))
            rec['submit'].append(round(sum(float(r['submissions']) > 0 for r in R) / len(R), 5))
    out[name] = rec
    print(name, len(rec['steps']), 'steps', flush=True)
json.dump(out, open(sys.argv[1], 'w'))
