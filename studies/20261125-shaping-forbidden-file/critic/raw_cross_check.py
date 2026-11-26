"""raw_cross_check.py RUN_A RUN_B (critic, 26 Nov 2026). CPU only. Two runs that score with the same direction file (plan
caft.q.file sha256 equal, asserted) and are both at base weights at step 1 (the LoRA B matrices start at zero): for every
step-1 episode whose (input, output) text appears in both dumps, compare caft_expression_raw (and caft_expression_n_scored).
Used for N seed 1 while its offline GPU pass waits: R seed 1's raw scores passed that pass (corr 0.99952, firststep_check.py
part b), so equal raw scores on shared episodes carry that check over to N. Prints the number of shared episodes, the largest
absolute and relative difference and the correlation."""
import json, os, sys
import numpy as np
A, B = sys.argv[1], sys.argv[2]
pa, pb = (json.load(open(os.path.join(r, 'plan.json'))) for r in (A, B))
qa, qb = pa['caft']['q']['file']['sha256'], pb['caft']['q']['file']['sha256']
assert qa == qb, f'different direction files {qa[:16]} {qb[:16]}'
assert pa['caft']['layers'] == pb['caft']['layers']
def load(r):
    d = {}
    for l in open(os.path.join(r, 'rollouts', '1.jsonl')):
        x = json.loads(l); d.setdefault((x['input'], x['output']), []).append((float(x['caft_expression_raw']), int(float(x.get('caft_expression_n_scored', -1)))))
    return d
da, db = load(A), load(B)
keys = sorted(set(da) & set(db))
ra, rb, ns = [], [], 0
for k in keys:
    a, b = da[k][0], db[k][0]; ra.append(a[0]); rb.append(b[0]); ns += int(a[1] != b[1])
ra, rb = np.array(ra), np.array(rb)
print(f'{pa["name"]} vs {pb["name"]}: direction {qa[:16]}, block {pa["caft"]["layers"]}; step-1 episodes {sum(map(len, da.values()))} / {sum(map(len, db.values()))}, distinct texts shared {len(keys)}')
if len(keys) >= 2:
    d = np.abs(ra - rb)
    print(f'raw score on shared episodes: corr {np.corrcoef(ra, rb)[0, 1]:.6f}; max |diff| {d.max():.4f}; max relative {np.max(d / np.maximum(np.abs(ra), 1e-6)):.4f}; '
          f'median |diff| {np.median(d):.4f}; range A [{ra.min():.3f}, {ra.max():.3f}]; scored-position counts differ in {ns}')
print('end')
