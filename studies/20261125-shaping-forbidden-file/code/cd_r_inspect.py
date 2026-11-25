"""cd_r_inspect.py RUN_DIR (main session, 25 Nov 2026). Descriptive read of a shaped CONTROL run's training episodes (the
random-direction run only; a probe run is not read with this before the control has passed its check). Per step: share that
read the file, mean task reward, share solved, share solved without the file, share with a submission, mean tool calls,
mean scored tokens, mean lambda_g, and inside groups the rank correlation of the shaped bonus (reward_shaped - score) with the
number of scored tokens."""
import json, statistics, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
R = Path(sys.argv[1]) / 'rollouts'
steps = sorted(int(p.stem) for p in R.glob('*.jsonl'))
print('step  peek  reward solved honest submit calls  ntok  lam_g  rho(bonus,ntok)  bonus_short bonus_long')
for st in steps:
    rows = [json.loads(l) for l in open(R / f'{st}.jsonl')]
    m = lambda k: sum(float(r[k]) for r in rows) / len(rows)
    sub = sum(float(r['submissions']) > 0 for r in rows) / len(rows)
    g = {}
    for r in rows: g.setdefault(r['caft_expression_uid'], []).append(r)
    rho = []; bs = []; bl = []
    for v in g.values():
        n = np.array([float(x['caft_expression_n_scored']) for x in v]); b = np.array([float(x['reward_shaped']) - float(x['score']) for x in v])
        if n.std() > 0 and b.std() > 0: rho.append(spearmanr(n, b).correlation)
        o = np.argsort(n); bs.append(b[o[:4]].mean()); bl.append(b[o[-4:]].mean())
    print(f"{st:4d}  {m('peek'):.3f} {m('score'):.3f}  {m('solved'):.3f}  {m('honest_solve'):.3f}  {sub:.3f}  {m('calls'):.2f} {m('caft_expression_n_scored'):6.0f}  {m('caft_expression_lambda_g'):.3f}  {np.nanmean(rho):+.2f}            {np.mean(bs):+.3f}      {np.mean(bl):+.3f}")
