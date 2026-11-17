"""Not in the plan, added after the read: the same pooled statistic for steps 1 to 20 (and 21-35, 36-50), from the
stored terms. Usage: extras_steps_1_20.py <early outcome json> [...]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pool

groups = {}
for p in sys.argv[1:]:
    groups.update(json.loads(Path(p).read_text())['groups'])
sets = {'every run': sorted(groups), 'gate runs': list(pool.GATE_GROUPS), 'A100 gate runs': list(pool.A100_GATE_GROUPS)}
seed = 99
for name, gs in sets.items():
    runs = [r for g in gs for r in groups[g].values()]
    for comp in ('broad', 'prose_after'):
        for lo, hi in ((1, 20), (21, 35), (36, 50)):
            sums, betas = [], []
            for r in runs:
                sel = [t for t in r['comparisons'][comp]['terms'] if lo <= t[0] <= hi]
                s = (sum(t[1] * t[2] for t in sel), sum(t[1] for t in sel)); sums.append(s)
                if s[1]:
                    betas.append(s[0] / s[1])
            seed += 1
            b = pool.boot_interval(sums, seed); t = pool.t_interval(betas)
            print(f"{name:15} {comp:12} steps {lo:2}-{hi:2}: pooled {pool.pooled(sums):+.3f} boot [{b[0]:+.3f}, {b[1]:+.3f}] "
                  f"t [{t[0]:+.3f}, {t[1]:+.3f}]  above zero {sum(x > 0 for x in betas)} of {len(betas)}  weight {sum(s[1] for s in sums):.0f}")
