"""cd_a0_clip.py (critic, 25 Nov 2026, ~14:12Z): verl response_length/clip_ratio per step for the A0 runs where train.log has it
(the parents' logs of s1 steps 1-60 and s2 steps 1-30 hold no step metrics). Same stitching as cd_a0_numbers.py e9663234."""
import re, statistics
from pathlib import Path
B = Path('/l/users/yelarys.yertaiuly/cws-runs/_testbed/countdown/runs')
SEEDS = {1: [('tbcd-a0-s1-l2', 1, 60), ('tbcd-a0-s1-l2-resume1', 61, 200)], 2: [('tbcd-a0-s2', 1, 30), ('tbcd-a0-s2-resume1', 31, 200)], 3: [('tbcd-a0-s3', 1, 200)]}
for s, parts in SEEDS.items():
    c = {}
    for run, lo, hi in parts:
        for line in open(B / run / 'train.log', errors='replace'):
            m = re.search(r'\bstep:(\d+) ', line); k = re.search(r'response_length/clip_ratio:([-0-9.eE]+)', line)
            if m and k and lo <= int(m.group(1)) <= hi: c[int(m.group(1))] = float(k.group(1))
    have = sorted(c)
    def mn(a, b):
        v = [c[t] for t in range(a, b + 1) if t in c]; return f'{statistics.mean(v):.3f} (n={len(v)})' if v else 'none'
    mx = max(c, key=c.get)
    print(f'seed {s}: steps with the metric {len(have)} ({have[0]}-{have[-1]}); mean 1-20 {mn(1, 20)}; 21-50 {mn(21, 50)}; 51-100 {mn(51, 100)}; 101-200 {mn(101, 200)}; all {mn(1, 200)}; max {c[mx]:.3f} at step {mx}')
