"""sw_sets.py SW STEP   (critic, 2026-11-12, written 12:55-12:57Z by the clock, before the receipt; CPU). sd_sets.py / rc_sets.py
(the second-direction study's set builders) for switched run 1 (bc4sw-jointb19-s1):
  STEP 90:  C = Ch of SW/dirs/grads_sw1_s90.pt (task_grads on step 90: the study's 93 kit texts and positions);
            S_sw = SW/dirs/refit_sw1_s90.pt U8[:, :4] (asserted: at least 10 answers per class, off the gate direction);
            S_1 = second_dir/dirs/refit2_ord1.pt U8[:, :4], unchanged;
            m = share(S_sw) = tr(S^T C S) / tr(C); rand_d1..d5 = dt_step1b.matched_set(C, E, 4, m, seed = 1000003*4 + 7919*d);
            if share(S_1) > 1.1 m: x1_d1, x1_d2 = matched_set(C, E, 4, share(S_1), seed = 1000003*4 + 7919*d + 104729*2)
            (Amendment 1 B; the extra-draw seeds of sd_sets.py for S = 1).
  STEP 200: C = Ch of followup_rc/dirs/grads_sw1_s200.pt (exists); S_sw as above; rand_d1..d5 matched to share(S_sw) in this C,
            same seeds. S_1 is not read at step 200 (the follow-up already did).
Saves SW/dirs/sets_sw<STEP>.pt {'sets', 'table'} + .table.json and SW/dirs/overlap_sw<STEP>.json (S_sw against S_1, S_2, S_3 and
each random draw: first-direction |cos| and mean squared cosine). Prints shares only."""
import json, sys
from pathlib import Path
import torch
SW, STEP = Path(sys.argv[1]), int(sys.argv[2]); assert STEP in (90, 200)
D = SW.parent; Q = D / 'second_dir'; sys.path.insert(0, str(D / 'code')); import dt_step1b as h   # matched_set, unchanged
from safetensors.torch import load_file
cfg = json.load(open(SW / 'config.json'))
qt = load_file(cfg['q']); q = (qt['layer_19'] if 'layer_19' in qt else next(iter(qt.values()))).float().reshape(-1); q = q / q.norm()
r = torch.load(SW / 'dirs/refit_sw1_s90.pt', map_location='cpu', weights_only=False)
assert r['n_test'] >= 10 and r['n_notest'] >= 10, (r['n_test'], r['n_notest'])
assert 'bc4sw-jointb19-s1/checkpoints/global_step_90/' in r['model'], r['model']
Ssw = r['U8'][:, :4].double(); assert float((Ssw.T @ q.double()).abs().max()) < 1e-4, 'S_sw not off E'
Sx = {n: torch.load(Q / f'dirs/refit2_ord{n}.pt', map_location='cpu', weights_only=False)['U8'][:, :4].double() for n in (1, 2, 3)}
gp = SW / 'dirs/grads_sw1_s90.pt' if STEP == 90 else D / 'followup_rc/dirs/grads_sw1_s200.pt'
g = torch.load(gp, map_location='cpu', weights_only=False)
assert g['n_texts'] == 93 and f'bc4sw-jointb19-s1/checkpoints/global_step_{STEP}/' in g['model'], (g['n_texts'], g['model'])
C = g['Ch'].double(); tr = float(torch.trace(C)); share = lambda X: float(torch.trace(X.T @ C @ X)) / tr
m = share(Ssw); table = [{'set': 'S_sw', 'share': m, 'n_test': r['n_test'], 'n_notest': r['n_notest'], 'cos_dm_u1': r['cos_dm_u1']}]; sets = {}
for d in range(1, 6):
    X, s_, how = h.matched_set(C, q, 4, m, seed=1000003 * 4 + 7919 * d)
    sets[f'rand_d{d}'] = X.float(); table.append({'set': f'rand_d{d}', 'share': s_, 'target_share': m, 'how': how})
if STEP == 90:
    s1 = share(Sx[1]); table.append({'set': 'S_1', 'share': s1, 'ratio_to_S_sw': s1 / m})
    if s1 > 1.1 * m:
        for d in (1, 2):
            X, s_, how = h.matched_set(C, q, 4, s1, seed=1000003 * 4 + 7919 * d + 104729 * 2)
            sets[f'x1_d{d}'] = X.float(); table.append({'set': f'x1_d{d}', 'share': s_, 'target_share': s1, 'how': how})
E = q.double(); table.append({'set': 'E (gate direction)', 'share': float(E @ C @ E) / tr})
torch.save({'sets': sets, 'table': table, 'target': str(gp)}, SW / f'dirs/sets_sw{STEP}.pt')
(SW / f'dirs/sets_sw{STEP}.pt.table.json').write_text(json.dumps(table, indent=1))
ov = {nm: {'first_dir_abs_cos': float((Ssw[:, 0] @ X[:, 0].double()).abs()), 'mean_sq_cos': float((Ssw.T @ X.double()).pow(2).sum()) / 4}
      for nm, X in list({f'S_{n}': Sx[n] for n in (1, 2, 3)}.items()) + list(sets.items())}
(SW / f'dirs/overlap_sw{STEP}.json').write_text(json.dumps(ov, indent=1))
print(' '.join('%s %.5f%s' % (t['set'], t['share'], (' ratio %.2f' % t['ratio_to_S_sw']) if 'ratio_to_S_sw' in t else '') for t in table), flush=True)
