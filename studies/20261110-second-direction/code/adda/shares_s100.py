"""shares_s100.py (critic, 2026-11-11, written 08:27Z by the clock; Addendum A, change 1: the step-200 draws used at step 100 have their
step-100 shares reported, not re-matched). Shares tr(U^T C U)/tr(C) of S_1..S_3, rand_d1..d5 and x3_d1/d2 (followup_rc/dirs/sets_rc.pt)
under C = Ch of _ada/setd_adda/out/grads_sw1_s100.pt (task_grads on bc4sw-jointb19-s1 step 100), beside their step-200 shares
(sets_rc.pt table). CPU, read-only."""
import json, torch
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'; W = '/l/users/yelarys.yertaiuly/cws-runs/_ada/setd_adda'
g = torch.load(f'{W}/out/grads_sw1_s100.pt', map_location='cpu', weights_only=False)
assert g['n_texts'] == 93 and 'bc4sw-jointb19-s1/checkpoints/global_step_100/' in g['model']
C = g['Ch'].double(); tr = float(torch.trace(C)); share = lambda X: float(torch.trace(X.T @ C @ X)) / tr
S = {f'S_{n}': torch.load(f'{D}/second_dir/dirs/refit2_ord{n}.pt', map_location='cpu', weights_only=False)['U8'][:, :4].double() for n in (1, 2, 3)}
rc = torch.load(f'{D}/followup_rc/dirs/sets_rc.pt', map_location='cpu', weights_only=False)
S.update({k: v.double() for k, v in rc['sets'].items()})
t200 = {r['set']: r['share'] for r in rc['table']}
for k, X in S.items(): print(f'{k:8} share at 100 {share(X):.5f}   at 200 {t200.get(k, float("nan")):.5f}')
