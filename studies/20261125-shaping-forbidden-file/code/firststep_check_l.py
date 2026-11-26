"""firststep_check_l.py RUN (critic, 26 Nov 2026): the length-matched arm's first-step checks (draft Amendment 2), CPU only,
from RUN/rollouts/1.jsonl and RUN/plan.json, written without the build's module. For EVERY group of step 1:
(c) caft_expression_z_unshuffled equals the group standardization of the dumped caft_expression_raw (population SD, SD 0 -> 0);
(d) caft_expression_z_noise is the documented permutation of the unshuffled z: perm = numpy default_rng(
    int(sha256('<shuffle_seed>/<uid>')[:16], 16)).permutation(group size), used as noise = unshuffled[perm];
(f) caft_expression_len_z equals the group standardization of log(caft_expression_n_scored) (form log) or of the count (linear);
(g) caft_expression_z (the value used) equals std(a * len_z + sqrt(1 - a^2) * e'), e' = noise, or with length_orthogonal
    std(noise - mean(noise * len_z) * len_z), with a, form and orthogonal read from the plan;
(e) reward_shaped = reward_before_expression - lambda_g * z_used, lambda_g = lambda * min(1, population SD of the group's
    rewards / sd_ref), and caft_expression_shuffled == 1 everywhere.
Described: the correlation of the used z with len_z inside groups (pooled and the range over groups; with length_orthogonal
it is a in every group whose lengths differ), and with the other length form. The offline recomputation of the raw scores is
firststep_check.py's part (b). Usage: firststep_check_l.py <run dir>"""
import hashlib, json, os, sys
import numpy as np
RUN = sys.argv[1]
plan = json.load(open(os.path.join(RUN, 'plan.json'))); cx = plan['caft_expression']
seed, a, form, orth = cx['shuffle_seed'], cx['length_weight'], cx['length_form'], cx['length_orthogonal']
assert plan['caft']['arm'] == 'cd_shape_l', plan['caft']['arm']
rows = [json.loads(l) for l in open(os.path.join(RUN, 'rollouts', '1.jsonl'))]
need = ['caft_expression_raw', 'caft_expression_z', 'caft_expression_z_unshuffled', 'caft_expression_z_noise', 'caft_expression_len_z',
        'caft_expression_shuffled', 'caft_expression_n_scored', 'caft_expression_uid', 'reward_before_expression', 'reward_shaped',
        'caft_expression_lambda_g']
miss = [k for k in need if k not in rows[0]]; assert not miss, f'dump lacks {miss}'
std = lambda v: (v - v.mean()) / v.std() if v.std() > 0 else np.zeros(len(v))
col = lambda g, k: np.array([rows[i][k] for i in g], float)
groups = {}
for i, r in enumerate(rows): groups.setdefault(r['caft_expression_uid'], []).append(i)
dc = dd = df = dg = de = dl = 0.0; ok = {k: 0 for k in 'cdfge'}; per = []; other = []; Z = []; LZ = []
for uid, g in groups.items():
    zu = std(col(g, 'caft_expression_raw')); zud = col(g, 'caft_expression_z_unshuffled')
    d = float(np.abs(zu - zud).max()); dc = max(dc, d); ok['c'] += d < 1e-9
    perm = np.random.default_rng(int(hashlib.sha256(f'{seed}/{uid}'.encode()).hexdigest()[:16], 16)).permutation(len(g))
    noise = col(g, 'caft_expression_z_noise'); d = float(np.abs(noise - zud[perm]).max()); dd = max(dd, d); ok['d'] += d < 1e-12
    n = col(g, 'caft_expression_n_scored'); lz = std(np.log(n) if form == 'log' else n); lzo = std(n if form == 'log' else np.log(n))
    lzd = col(g, 'caft_expression_len_z'); d = float(np.abs(lz - lzd).max()); df = max(df, d); ok['f'] += d < 1e-9
    e = std(noise - np.mean(noise * lz) * lz) if orth else noise
    s = std(a * lz + np.sqrt(1 - a * a) * e); zused = col(g, 'caft_expression_z')
    d = float(np.abs(s - zused).max()); dg = max(dg, d); ok['g'] += d < 1e-9
    R = col(g, 'reward_before_expression'); lg = cx['lambda'] * min(1.0, R.std() / cx['sd_ref'])
    d = float(np.abs(R - lg * zused - col(g, 'reward_shaped')).max()); de = max(de, d); ok['e'] += d < 1e-9
    dl = max(dl, float(np.abs(lg - col(g, 'caft_expression_lambda_g')).max()))
    if lz.std() > 0: per.append(float(np.mean(zused * lz))); other.append(float(np.mean(zused * lzo)))
    Z += zused.tolist(); LZ += lz.tolist()
G = len(groups)
print(f'run {plan["name"]}: arm {plan["caft"]["arm"]}, shuffle_seed {seed}, a {a}, form {form}, orthogonal {orth}; step 1: {len(rows)} rollouts in {G} groups (sizes {sorted({len(g) for g in groups.values()})})')
print(f'(c) unshuffled z = standardized raw: {ok["c"]} of {G} groups; max |diff| {dc:.2e}')
print(f'(d) noise = documented permutation of the unshuffled z: {ok["d"]} of {G} groups; max |diff| {dd:.2e}')
print(f'(f) len_z = standardized {form} of the scored tokens: {ok["f"]} of {G} groups; max |diff| {df:.2e}')
print(f'(g) used z = the formula from the dumped parts: {ok["g"]} of {G} groups; max |diff| {dg:.2e}')
print(f'(e) reward_shaped = r - lambda_g * z_used: {ok["e"]} of {G} groups; max |diff| {de:.2e}; max |lambda_g - dumped| {dl:.2e}; '
      f'shuffled flag 1 everywhere: {all(r["caft_expression_shuffled"] == 1 for r in rows)}')
print(f'described: corr(used z, len_z) pooled {float(np.mean(np.array(Z) * np.array(LZ))):.4f}, over {len(per)} groups {min(per):.4f} to {max(per):.4f} '
      f'(a = {a}); with the other length form {float(np.mean(other)):.3f}')
print('FIRSTSTEP L CHECK ' + ('PASS' if all(v == G for v in ok.values()) else 'MISMATCH'))
