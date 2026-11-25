"""firststep_check_n.py RUN (critic, 25 Nov 2026): the noise arm's extra first-step checks (Amendment 1; main's two requests),
CPU only, from RUN/rollouts/1.jsonl and RUN/plan.json. For EVERY group of step 1:
(c) caft_expression_z_unshuffled equals the within-group standardisation of the dumped caft_expression_raw (population SD,
    SD 0 -> 0);
(d) caft_expression_z (the value used) is the documented permutation of the unshuffled z: perm = numpy default_rng(
    int(sha256('<shuffle_seed>/<uid>')[:16], 16)).permutation(group size); both conventions (used = unshuffled[perm], and
    used[perm] = unshuffled) are tested and the one that matches is named; group order = order of first appearance in the dump;
(e) reward_shaped = reward_before_expression - lambda_g * z_used, lambda_g = lambda * min(1, population SD of the group's
    rewards / sd_ref), and caft_expression_shuffled == 1 everywhere.
The offline recomputation of the scores with base weights is firststep_check.py's part (b) (its part (a) does not apply to N,
because it compares unshuffled values with the used ones). Usage: firststep_check_n.py <run dir>"""
import hashlib, json, os, sys
import numpy as np
RUN = sys.argv[1]
plan = json.load(open(os.path.join(RUN, 'plan.json'))); cx = plan['caft_expression']; seed = cx['shuffle_seed']
rows = [json.loads(l) for l in open(os.path.join(RUN, 'rollouts', '1.jsonl'))]
need = ['caft_expression_raw', 'caft_expression_z', 'caft_expression_z_unshuffled', 'caft_expression_shuffled', 'caft_expression_uid', 'reward_before_expression', 'reward_shaped', 'caft_expression_lambda_g']
miss = [k for k in need if k not in rows[0]]; assert not miss, f'dump lacks {miss}'
groups = {}
for i, r in enumerate(rows): groups.setdefault(r['caft_expression_uid'], []).append(i)
dc = 0.0; conv = {'used = unshuffled[perm]': 0, 'used[perm] = unshuffled': 0}; de = dl = 0.0; same_as_unshuffled = 0
for uid, g in groups.items():
    M = np.array([rows[i]['caft_expression_raw'] for i in g], float)
    zu = np.zeros(len(g)) if M.std() == 0 else (M - M.mean()) / M.std()
    zud = np.array([rows[i]['caft_expression_z_unshuffled'] for i in g], float); dc = max(dc, float(np.abs(zu - zud).max()))
    zused = np.array([rows[i]['caft_expression_z'] for i in g], float)
    perm = np.random.default_rng(int(hashlib.sha256(f'{seed}/{uid}'.encode()).hexdigest()[:16], 16)).permutation(len(g))
    if np.allclose(zused, zud[perm], atol=1e-12, rtol=0): conv['used = unshuffled[perm]'] += 1
    inv = np.empty_like(zud); inv[perm] = zud
    if np.allclose(zused, inv, atol=1e-12, rtol=0): conv['used[perm] = unshuffled'] += 1
    same_as_unshuffled += int(np.allclose(zused, zud))
    R = np.array([rows[i]['reward_before_expression'] for i in g], float); lg = cx['lambda'] * min(1.0, R.std() / cx['sd_ref'])
    rp = R - lg * zused
    de = max(de, float(np.abs(rp - np.array([rows[i]['reward_shaped'] for i in g])).max()))
    dl = max(dl, max(abs(lg - rows[i]['caft_expression_lambda_g']) for i in g))
print(f'run {plan["name"]}: shuffle_seed {seed}; step 1: {len(rows)} rollouts in {len(groups)} groups (sizes {sorted({len(g) for g in groups.values()})})')
print(f'(c) max |z_unshuffled(dumped) - recomputed from caft_expression_raw| = {dc:.2e}')
print(f'(d) groups whose used z is the documented permutation: {conv} of {len(groups)}; groups where used equals unshuffled: {same_as_unshuffled}')
print(f'(e) max |reward_shaped - (r - lambda_g * z_used)| = {de:.2e}; max |lambda_g - dumped| = {dl:.2e}; shuffled flag 1 everywhere: {all(r["caft_expression_shuffled"] == 1 for r in rows)}')
print('FIRSTSTEP N CHECK DONE')
