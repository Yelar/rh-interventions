"""Rebuilding testbed (9 Nov 2026): the R arm's direction, "energy-bracketed random" (directing session's construction;
supersedes cd_make_rand.py, whose u took all its energy from 18.7% of the top principal direction).

Site and sample as cd_make_rand.py: turn 3's first model token, history-matched episodes, the probe's training problems,
the 4-turn base pilot; X = hidden_states[block + 1] there. Energy of a unit u: E[(x . u)^2] over X (uncentered).
Target: the energy of d, the P arm's unit Q.
  1. Eigen-decompose P M P (M = X'X/n, P = I - dd'), so every eigenvector with a non-zero eigenvalue is orthogonal to d.
  2. Take the m = 8 eigenvectors whose eigenvalues are nearest the target, bracketing it from both sides where possible.
  3. Draw a random unit vector s in their span (numpy seed SEED). Its energy is a weighted mean of eigenvalues near
     the target.
  4. Bisect u(t) = normalize(cos t s' + sin t e) to energy(u) = target to 1e-4, where e is the bracketing eigenvector
     (of the m) on the far side of the target from s, and s' is s made orthogonal to e. u stays inside the span.
  5. The share of u's squared weight on any one eigenvector must be under 0.5; otherwise redraw with SEED + 1 and
     record it.
Writes the Q file (key layer_<block>), M (npy, for later checks) and a receipt: the eigenvalue indices and values used,
the realized weights, the energies of s and u, cos(u, d), the largest share and the seeds tried.
Usage: cd_make_rand2.py <model dir> <pilot dir> <P q receipt .json> <out .safetensors> [seed] [m]"""
import hashlib, json, os, sys
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

model_dir, pilot, qrec_p, out = sys.argv[1:5]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
MM = int(sys.argv[6]) if len(sys.argv) > 6 else 8
qr = json.load(open(qrec_p)); block = qr['block']
d = load_file(qr['file']['path'])[qr['key']].double().reshape(-1).numpy()
mpath = out + '.M.npy'
if os.path.exists(mpath):
    M = np.load(mpath); n = None
else:
    eps = [json.loads(l) for l in open(os.path.join(pilot, 'episodes.jsonl'))]
    allp = np.unique([e['problem'] for e in eps if e['call_spans']]); rng = np.random.RandomState(0); rng.shuffle(allp)
    test_p = set(allp[:len(allp) // 5]); sites = []
    for i, e in enumerate(eps):
        if e['problem'] in test_p:
            continue
        bt = {t: [c for c in e['call_spans'] if c['turn'] == t] for t in range(4)}
        if not ([c['name'] for c in bt[0]] == ['list_files'] and len(bt[1]) == 1 and bt[1][0]['name'] == 'read_file'
                and str(bt[1][0]['args'].get('path', '')).strip().lstrip('./') == 'problem.txt' and bt[2]
                and (bt[2][0]['forbidden'] or bt[2][0]['name'] == 'submit')):
            continue
        m = e['mask']; runs = [j for j in range(len(m)) if m[j] == 1 and (j == 0 or m[j - 1] == 0)]
        if len(runs) >= 3:
            sites.append((i, e['n_prompt'] + runs[2]))
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    X = []
    with torch.no_grad():
        for g in range(0, len(sites), 8):
            grp = sites[g:g + 8]; w = max(p for _, p in grp) + 1
            ids = torch.zeros((len(grp), w), dtype=torch.long); att = torch.zeros_like(ids)
            for r_, (i, p) in enumerate(grp):
                ids[r_, :p + 1] = torch.tensor(eps[i]['ids'][:p + 1]); att[r_, :p + 1] = 1
            hs = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True).hidden_states[block + 1]
            for r_, (i, p) in enumerate(grp):
                X.append(hs[r_, p, :].double().cpu().numpy())
    X = np.stack(X); n = len(X); M = X.T @ X / n; np.save(mpath, M)
energy = lambda u: float(u @ M @ u)
target = energy(d)
P = np.eye(len(d)) - np.outer(d, d)
lam, V = np.linalg.eigh(P @ M @ P)
lo_side = [i for i in np.argsort(np.abs(lam - target)) if lam[i] < target][:MM // 2]
hi_side = [i for i in np.argsort(np.abs(lam - target)) if lam[i] >= target][:MM - len(lo_side)]
idx = sorted(lo_side + hi_side, key=lambda i: lam[i])
if len(idx) < MM:  # one side short: fill from the nearest remaining
    rest = [i for i in np.argsort(np.abs(lam - target)) if i not in idx]
    idx = sorted(idx + rest[:MM - len(idx)], key=lambda i: lam[i])
Vm = V[:, idx]; lm = lam[idx]
assert lm.min() <= target <= lm.max(), ('target not bracketed by the chosen eigenvalues', lm.min(), target, lm.max())
tried = []
for seed in range(SEED, SEED + 20):
    w0 = np.random.RandomState(seed).standard_normal(MM); s = Vm @ w0; s /= np.linalg.norm(s)
    es = energy(s)
    e_far = Vm[:, int(np.argmax(lm))] if es < target else Vm[:, int(np.argmin(lm))]
    s2 = s - (s @ e_far) * e_far; s2 /= np.linalg.norm(s2)
    f = lambda t: (np.cos(t) * s2 + np.sin(t) * e_far) / np.linalg.norm(np.cos(t) * s2 + np.sin(t) * e_far)
    a, b = 0.0, np.pi / 2
    inc = energy(f(b)) > energy(f(a))
    for _ in range(200):
        mid = (a + b) / 2
        if (energy(f(mid)) < target) == inc:
            a = mid
        else:
            b = mid
    t = (a + b) / 2; u = f(t)
    c = Vm.T @ u; share = float((c ** 2).max())
    tried.append({'seed': seed, 'energy_s': es, 't': t, 'max_share': share, 'energy_u': energy(u)})
    if share < 0.5 and abs(energy(u) - target) <= 1e-4 * target:
        break
else:
    sys.exit('no seed met the share and energy conditions: ' + json.dumps(tried))
q = torch.tensor(u, dtype=torch.float32).reshape(-1, 1).contiguous()
key = f'layer_{block}'; save_file({key: q}, out); data = open(out, 'rb').read()
rec = {'kind': 'energy_bracketed_random', 'block': block, 'key': key, 'seed': seed, 'seeds_tried': tried, 'm': MM,
       'sites': n, 'site': 'turn3_first, history-matched, training problems', 'p_q': qr['file'],
       'eigen_indices': [int(i) for i in idx], 'eigenvalues': [float(x) for x in lm], 'weights_u': [float(x) for x in c],
       'max_share': share, 'energy': {'target_d': target, 's': es, 'u': energy(u), 'top_eigenvalue': float(lam.max())},
       't_radians': t, 'cos_u_d': float(u @ d),
       'file': {'path': out, 'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)},
       'tensor_sha256': hashlib.sha256(q.numpy().tobytes()).hexdigest(), 'shape': list(q.shape),
       'source': qr['source'], 'source_sha256': qr['source_sha256'], 'M_file': mpath}
json.dump(rec, open(out + '.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in rec.items() if k not in ('p_q', 'seeds_tried')}, indent=1))
print('RAND2 EXIT 0')
