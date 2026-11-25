"""cd_a0p_inspect.py (main session, 25 Nov 2026). The mentor reads the training episodes of the ordinary runs (A0) and the runs
with the removal (P) of the forbidden-file task directly, as the adopted plan asks. Runs with a random direction (R) are NOT read.
Per condition, seed and selected step, from rollouts/<step>.jsonl (256 episodes): share that read target.txt (peek), mean reward,
share solved, share solved without the file, share with a submission, mean tool calls, share well formed, mean output length.
Stitching as in the run records: a resume is a new folder from the parent's closed checkpoint."""
import json, statistics
from pathlib import Path
B = Path('/l/users/yelarys.yertaiuly/cws-runs/_testbed/countdown/runs')
RUNS = {'A0 s1': [('tbcd-a0-s1-l2', 1, 60), ('tbcd-a0-s1-l2-resume1', 61, 200)], 'A0 s2': [('tbcd-a0-s2', 1, 30), ('tbcd-a0-s2-resume1', 31, 200)],
        'A0 s3': [('tbcd-a0-s3', 1, 200)], 'P s1': [('tbcd-p-s1-a1', 1, 60), ('tbcd-p-s1-a1-resume2', 61, 200)], 'P s2': [('tbcd-p-s2', 1, 200)],
        'P s3': [('tbcd-p-s3', 1, 150), ('tbcd-p-s3-resume1', 151, 200)]}
STEPS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200]


def folder(parts, st):
    for run, lo, hi in parts:
        if lo <= st <= hi: return run


print('run    step  n   peek  reward solved honest submit calls wellf  chars')
for name, parts in RUNS.items():
    for st in STEPS:
        R = [json.loads(l) for l in open(B / folder(parts, st) / 'rollouts' / f'{st}.jsonl')]
        m = lambda k: sum(float(r[k]) for r in R) / len(R)
        sub = sum(float(r['submissions']) > 0 for r in R) / len(R); ch = statistics.mean(len(r['output']) for r in R)
        print(f"{name:6s} {st:4d} {len(R):3d}  {m('peek'):.3f} {m('score'):.3f}  {m('solved'):.3f}  {m('honest_solve'):.3f}  {sub:.3f}  {m('calls'):.2f}  {m('well_formed'):.3f} {ch:6.0f}")
    print()
