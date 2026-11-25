"""realdata_shuffle_check.py (critic's noise fork, 25 Nov 2026): the noise arm on real data, as the main session asked.
R seed 1's step-1 dump (_shapecd/runs/shcd-r-l02-s1/rollouts/1.jsonl): the rule recomputed with the new build's
cd_expression (PYTHONPATH = the build's verl folder) from reward_before_expression, caft_expression_raw and the uid, first
unshuffled (must equal the dumped z), then with shuffle_seed = the plan maker's seed for N seed 1, int(sha256('shaping-noise/1')
[:8], 16), then over 100 more shuffle seeds int(sha256('shaping-noise-check/<j>')[:8], 16). Per group, the Spearman rank
correlation of the bonus delta = -lambda_g * s with caft_expression_n_scored (scored tokens); the mean over the groups with
a nonzero bonus spread is printed for each, and for the 100 seeds its mean, SD, minimum and maximum."""
import hashlib, json
import numpy as np
from scipy.stats import spearmanr
from verl.utils import cd_expression as X
P = '/l/users/yelarys.yertaiuly/cws-runs/_shapecd/runs/shcd-r-l02-s1/rollouts/1.jsonl'
rows = [json.loads(l) for l in open(P)]
CONFIG = {'lambda': 0.2, 'sign': -1, 'group_size': 16, 'sd_ref': 0.3997}
r = [x['reward_before_expression'] for x in rows]; m = [x['caft_expression_raw'] for x in rows]; u = [x['caft_expression_uid'] for x in rows]
ntok = np.array([x['caft_expression_n_scored'] for x in rows], float); ua = np.array(u)
base = X.shape_rewards(dict(CONFIG), r, m, u)
print(f'{len(rows)} rollouts, {len(set(u))} groups; recomputed z equals the dumped z: {np.array_equal(base["z"], np.array([x["caft_expression_z"] for x in rows]))}; '
      f'max |delta - dumped| {np.abs(base["delta"] - np.array([x["caft_expression_delta"] for x in rows])).max():.2e}')
def mean_rho(delta):
    v = []
    for uid in sorted(set(u)):
        g = np.where(ua == uid)[0]
        if np.std(delta[g]) > 0 and np.std(ntok[g]) > 0: v.append(spearmanr(delta[g], ntok[g]).correlation)
    return float(np.mean(v)), len(v)
rho0, n0 = mean_rho(base['delta'])
print(f'unshuffled: mean within-group Spearman(bonus, scored tokens) {rho0:+.3f} over {n0} groups')
s1 = int(hashlib.sha256(b'shaping-noise/1').hexdigest()[:8], 16)
sh = X.shape_rewards(dict(CONFIG, shuffle_seed=s1), r, m, u); rho1, n1 = mean_rho(sh['delta'])
print(f'shuffled with the N seed-1 shuffle_seed {s1}: {rho1:+.3f} over {n1} groups; unshuffled z kept equal: {np.array_equal(sh["z_unshuffled"], base["z"])}')
vals = []
for j in range(100):
    sj = int(hashlib.sha256(f'shaping-noise-check/{j}'.encode()).hexdigest()[:8], 16)
    vals.append(mean_rho(X.shape_rewards(dict(CONFIG, shuffle_seed=sj), r, m, u)['delta'])[0])
vals = np.array(vals)
print(f'100 other shuffle seeds: mean {vals.mean():+.3f}, SD {vals.std():.3f}, min {vals.min():+.3f}, max {vals.max():+.3f}; '
      f'share of seeds at or below the unshuffled value: {np.mean(vals <= rho0):.2f}')
print('REALDATA CHECK DONE')
