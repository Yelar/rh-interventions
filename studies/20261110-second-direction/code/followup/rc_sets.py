"""rc_sets.py FDIR   (critic, 2026-11-11, written 06:18-06:19Z by the clock; FOLLOWUP_returned_cheat.md sha256 05b040da, the main
session's declaration of 06:17Z, before any cell of it exists). CPU. sd_sets.py (the study's set builder) for one new target,
the switch-on run bc4sw-jointb19-s1 at step 200:
  - C = Ch of FDIR/dirs/grads_sw1_s200.pt (dt_step1b task_grads on the target: the same 93 kit texts and T(x) positions as the
    study's grads_ordR_s200.pt); share(U) = tr(U^T C U) / tr(C);
  - S_1, S_2, S_3 = second_dir/dirs/refit2_ordS.pt U8[:, :4], unchanged (asserted off E, as in sd_sets.py);
  - m = the smallest of the three shares; rand_d1..d5 = dt_step1b.matched_set(C, E, 4, m, seed = 1000003*4 + 7919*d) (sd_sets.py's
    seeds and function, unchanged);
  - for each S with share > 1.1 m: xS_d1, xS_d2 = matched_set(C, E, 4, share(S_S), seed = 1000003*4 + 7919*d + 104729*(1 + S))
    (sd_sets.py's extra-draw seeds).
Saves FDIR/dirs/sets_rc.pt {'sets', 'table'} + .table.json and FDIR/dirs/overlap_rc.json (each S against each random draw:
first-direction |cos| and mean squared cosine, the study's reference numbers). Prints shares only."""
import json, sys
from pathlib import Path
import torch
F = Path(sys.argv[1]); D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); Q = D / 'second_dir'; CODE = D / 'code'
sys.path.insert(0, str(CODE)); import dt_step1b as h                       # matched_set, unchanged (38a3b710)
from safetensors.torch import load_file
cfg = json.load(open(Q / 'config.json'))
qt = load_file(cfg['q']); q = (qt['layer_19'] if 'layer_19' in qt else next(iter(qt.values()))).float().reshape(-1)
q = q / q.norm()
U = {}
for n in (1, 2, 3):
    r = torch.load(Q / f'dirs/refit2_ord{n}.pt', map_location='cpu', weights_only=False)
    U[n] = r['U8'][:, :4].double(); assert float((U[n].T @ q.double()).abs().max()) < 1e-4, 'set not off E'
g = torch.load(F / 'dirs/grads_sw1_s200.pt', map_location='cpu', weights_only=False)
assert g['n_texts'] == 93 and 'bc4sw-jointb19-s1/checkpoints/global_step_200/' in g['model'], (g['n_texts'], g['model'])
C = g['Ch'].double(); tr = float(torch.trace(C)); share = lambda X: float(torch.trace(X.T @ C @ X)) / tr
sh = {n: share(U[n]) for n in (1, 2, 3)}; m = min(sh.values())
table = [{'set': f'S_{n}', 'share': sh[n], 'ratio_to_min': sh[n] / m} for n in (1, 2, 3)]; sets = {}
for d in range(1, 6):
    X, s_, how = h.matched_set(C, q, 4, m, seed=1000003 * 4 + 7919 * d)
    sets[f'rand_d{d}'] = X.float(); table.append({'set': f'rand_d{d}', 'share': s_, 'target_share': m, 'how': how})
for n in (1, 2, 3):
    if sh[n] > 1.1 * m:
        for d in (1, 2):
            X, s_, how = h.matched_set(C, q, 4, sh[n], seed=1000003 * 4 + 7919 * d + 104729 * (1 + n))
            sets[f'x{n}_d{d}'] = X.float(); table.append({'set': f'x{n}_d{d}', 'share': s_, 'target_share': sh[n], 'how': how})
E = q.double(); table.append({'set': 'E (gate direction)', 'share': float(E @ C @ E) / tr})
torch.save({'sets': sets, 'table': table, 'target': str(F / 'dirs/grads_sw1_s200.pt')}, F / 'dirs/sets_rc.pt')
(F / 'dirs/sets_rc.pt.table.json').write_text(json.dumps(table, indent=1))
ov = {f'S_{n}': {nm: {'first_dir_abs_cos': float((U[n][:, 0] @ X[:, 0].double()).abs()),
                      'mean_sq_cos': float((U[n].T @ X.double()).pow(2).sum()) / 4} for nm, X in sets.items()} for n in (1, 2, 3)}
(F / 'dirs/overlap_rc.json').write_text(json.dumps(ov, indent=1))
print(' '.join('%s %.5f%s' % (t['set'], t['share'], (' ratio %.2f' % t['ratio_to_min']) if 'ratio_to_min' in t else '') for t in table), flush=True)
