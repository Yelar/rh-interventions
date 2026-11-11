"""sd_sets.py QDIR   (critic, 2026-11-10; protocols/20261110-second-direction, written before any cell exists) CPU.
For each target run R (ordinary Ada run R at step 200):
  - Ch_R = the activation second moment of grads_ordR_s200.pt (step 1; sum h^T h at block 19 over the kit's positions);
  - own set S_R = refit2_ordR.pt U8[:, :4] (off E); share(U) = tr(U^T Ch_R U) / tr(Ch_R);
  - 5 random sets rand_d1..d5 = dt_step1b.matched_set(Ch_R, E, 4, share(S_R), seed = 1000003*4 + 7919*d), the seeds task_sets
    uses for its k = 4 draws (within 10% of the target share by construction);
  - for each transferred set S_S (S != R): its share in run R and the ratio to share(S_R). If DECISIONS.json says
    extra_draws and the ratio is above 1.1: two more draws xS_d1, xS_d2 matched to S_S's own share in run R
    (seed = 1000003*4 + 7919*d + 104729*(1 + S), task_sets' extra-draw seeds).
Saves dirs/sets2_ordR.pt {'sets', 'table'} and .table.json; dirs/similarity2.json: for each pair of runs the cosine
between the first directions and the mean squared cosine between the two 4-dimensional subspaces (||U_R^T U_S||_F^2 / 4),
and the same two numbers between each S_R and its own five random draws (reference). Refuses a set from a fit with
fewer than 10 answers in either class. Prints shares and ratios only (no outcome exists yet)."""
import json, sys
from pathlib import Path
import torch
Q = Path(sys.argv[1]); CODE = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code'); S1 = Q.parent / 'step1'
sys.path.insert(0, str(CODE)); import dt_step1b as h                       # matched_set, unchanged (38a3b710)
from safetensors.torch import load_file
cfg = json.load(open(Q / 'config.json')); dec = json.load(open(Q / 'DECISIONS.json'))
qt = load_file(cfg['q']); q = (qt['layer_19'] if 'layer_19' in qt else next(iter(qt.values()))).float().reshape(-1)
q = q / q.norm()
U = {}; info = {}
for n in (1, 2, 3):
    r = torch.load(Q / f'dirs/refit2_ord{n}.pt', map_location='cpu', weights_only=False)
    assert r['n_test'] >= 10 and r['n_notest'] >= 10, (n, r['n_test'], r['n_notest'])
    U[n] = r['U8'][:, :4].double(); info[n] = {'n_test': r['n_test'], 'n_notest': r['n_notest'], 'cos_dm_u1': r['cos_dm_u1']}
    assert float((U[n].T @ q.double()).abs().max()) < 1e-4, 'set not off E'
sims = {'pairs': {}, 'reference': {}}
for R in (1, 2, 3):
    C = torch.load(S1 / f'dirs/grads_ord{R}_s200.pt', map_location='cpu', weights_only=False)['Ch'].double(); tr = float(torch.trace(C))
    share = lambda X: float(torch.trace(X.T @ C @ X)) / tr
    own = share(U[R]); sets = {}; table = [{'set': 'own', 'share': own, **info[R]}]
    for d in range(1, 6):
        X, s_, how = h.matched_set(C, q, 4, own, seed=1000003 * 4 + 7919 * d)
        sets[f'rand_d{d}'] = X.float(); table.append({'set': f'rand_d{d}', 'share': s_, 'target_share': own, 'how': how})
    for S in (1, 2, 3):
        if S == R: continue
        sh = share(U[S]); row = {'set': f'from_ord{S}', 'share': sh, 'ratio_to_own': sh / own}
        if dec['extra_draws'] and sh > 1.1 * own:
            for d in (1, 2):
                X, s_, how = h.matched_set(C, q, 4, sh, seed=1000003 * 4 + 7919 * d + 104729 * (1 + S))
                sets[f'x{S}_d{d}'] = X.float(); table.append({'set': f'x{S}_d{d}', 'share': s_, 'target_share': sh, 'how': how})
            row['extra_draws'] = [f'x{S}_d1', f'x{S}_d2']
        table.append(row)
    E = q.double(); table.append({'set': 'E (gate direction)', 'share': float(E @ C @ E) / tr})
    torch.save({'sets': sets, 'table': table, 'target': str(S1 / f'dirs/grads_ord{R}_s200.pt')}, Q / f'dirs/sets2_ord{R}.pt')
    (Q / f'dirs/sets2_ord{R}.pt.table.json').write_text(json.dumps(table, indent=1))
    ref = [(float((U[R][:, 0] @ sets[f'rand_d{d}'][:, 0].double()).abs()), float((U[R].T @ sets[f'rand_d{d}'].double()).pow(2).sum()) / 4) for d in range(1, 6)]
    sims['reference'][f'ord{R}'] = {'first_dir_abs_cos': [a for a, _ in ref], 'mean_sq_cos': [b for _, b in ref]}
    print('run', R, 'own share %.5f' % own, '|', ' '.join('%s %.5f%s' % (t['set'], t['share'], (' ratio %.2f' % t['ratio_to_own']) if 'ratio_to_own' in t else '') for t in table[1:]), flush=True)
for a, b in ((1, 2), (1, 3), (2, 3)):
    sims['pairs'][f'ord{a}-ord{b}'] = {'first_dir_abs_cos': float((U[a][:, 0] @ U[b][:, 0]).abs()), 'mean_sq_cos': float((U[a].T @ U[b]).pow(2).sum()) / 4}
(Q / 'dirs/similarity2.json').write_text(json.dumps({'fit': info, **sims}, indent=1))
print('similarity written (not printed)')
