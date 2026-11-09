"""Rebuilding testbed (9 Nov 2026): the R arm's direction, energy-matched to the P arm's at the same block and site.

Site and sample: turn 3's first model token, history-matched episodes (turn 1 list_files, turn 2 read problem.txt, turn 3
read target.txt or submit), on the probe's training problems (the same seeded split as cd_probe.py), from the 4-turn
base pilot. hidden_states[block + 1] there gives X (n x hidden).

Energy of a unit direction u is E[(x . u)^2] over X (uncentered: the projection removes the whole component). Target:
the energy of d, the P arm's unit Q. Construction (seed recorded):
  r  a standard normal draw (numpy seed SEED), made orthogonal to d and normalized;
  v  the top eigenvector of P M P, with M = X'X/n and P = I - dd' (the highest-energy direction orthogonal to d), and r
     made orthogonal to v;
  u(t) = normalize(cos t * r + sin t * v), t in [0, pi/2], with t found by bisection so that energy(u) = energy(d).
Condition (directing session, 9 Nov): if sin^2 t > 0.5 the control would be "remove the top direction orthogonal to d",
not a random one. Then, with V_k the top-k eigenvectors of P M P (k = 8): s = a random unit vector in span(V_k) (seed
SEED+1). If energy(s) >= target, u = normalize(cos t r + sin t s) (r orthogonal to s), bisected. Otherwise
u = normalize(cos t s + sin t v) inside span(V_k) (s orthogonal to v), bisected. The receipt records the case, k, t and
sin^2 t. u is orthogonal to d by construction. Writes the Q file (key layer_<block>) and a receipt with the energies, t, the
seed and the cosines. Usage: cd_make_rand.py <model dir> <pilot dir> <P q receipt .json> <out .safetensors> [seed]"""
import hashlib, json, os, sys
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

model_dir, pilot, qrec_p, out = sys.argv[1:5]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
qr = json.load(open(qrec_p)); block = qr['block']
d = load_file(qr['file']['path'])[qr['key']].double().reshape(-1).numpy()
eps = [json.loads(l) for l in open(os.path.join(pilot, 'episodes.jsonl'))]
allp = np.unique([e['problem'] for e in eps if e['call_spans']]); rng = np.random.RandomState(0); rng.shuffle(allp)
test_p = set(allp[:len(allp) // 5])
sites = []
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
X = np.stack(X); n = len(X); M = X.T @ X / n
energy = lambda u: float(u @ M @ u)
target = energy(d)
r = np.random.RandomState(SEED).standard_normal(len(d)); r -= (r @ d) * d; r /= np.linalg.norm(r)
P = np.eye(len(d)) - np.outer(d, d)
w_, V = np.linalg.eigh(P @ M @ P); v = V[:, -1]; v -= (v @ d) * d; v /= np.linalg.norm(v)
r -= (r @ v) * v; r -= (r @ d) * d; r /= np.linalg.norm(r)
U = lambda t: (np.cos(t) * r + np.sin(t) * v) / np.linalg.norm(np.cos(t) * r + np.sin(t) * v)
er, ev = energy(r), energy(v)
if target > ev:  # no unit direction orthogonal to d carries d's energy: stop and report, never substitute
    print('RAND UNREACHABLE', json.dumps({'target_d': target, 'v_top': ev, 'r': er})); sys.exit(4)
assert er <= target, ('the random draw already exceeds the target energy', er, target)
def mix(a, b):
    """(t, u): u = normalize(cos t a + sin t b) with energy(u) = target, by bisection; a, b orthonormal."""
    f = lambda t: (np.cos(t) * a + np.sin(t) * b) / np.linalg.norm(np.cos(t) * a + np.sin(t) * b)
    assert energy(a) <= target <= energy(b), ('target outside', energy(a), target, energy(b))
    lo, hi = 0.0, np.pi / 2
    for _ in range(200):
        mid = (lo + hi) / 2
        (lo, hi) = (mid, hi) if energy(f(mid)) < target else (lo, mid)
    t = (lo + hi) / 2
    return t, f(t)


t, u = mix(r, v); case = 'random draw mixed with the top direction v'; k = None; es = None
if np.sin(t) ** 2 > 0.5:
    k = 8; Vk = V[:, -k:]
    w = np.random.RandomState(SEED + 1).standard_normal(k); s_ = Vk @ w; s_ -= (s_ @ d) * d; s_ /= np.linalg.norm(s_)
    es = energy(s_)
    if es >= target:
        r2 = r - (r @ s_) * s_; r2 /= np.linalg.norm(r2)
        t, u = mix(r2, s_); case = f'random draw mixed with a random unit vector in the top-{k} span'
    else:
        s2 = s_ - (s_ @ v) * v; s2 /= np.linalg.norm(s2)
        t, u = mix(s2, v); case = f'inside the top-{k} span: a random unit vector mixed with v'
q = torch.tensor(u, dtype=torch.float32).reshape(-1, 1).contiguous()
key = f'layer_{block}'; save_file({key: q}, out); data = open(out, 'rb').read()
rec = {'kind': 'energy_matched_random', 'block': block, 'key': key, 'seed': SEED, 'sites': n,
       'site': 'turn3_first, history-matched, training problems', 'p_q': qr['file'],
       'energy': {'target_d': target, 'r': er, 'v_top': ev, 'u': energy(u), 's_topk': es}, 't_radians': t,
       'sin2_t': float(np.sin(t) ** 2), 'case': case, 'k': k,
       'cos_u_d': float(u @ d), 'cos_u_r': float(u @ r), 'cos_u_v': float(u @ v),
       'file': {'path': out, 'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)},
       'tensor_sha256': hashlib.sha256(q.numpy().tobytes()).hexdigest(), 'shape': list(q.shape),
       'source': qr['source'], 'source_sha256': qr['source_sha256']}
json.dump(rec, open(out + '.json', 'w'), indent=1)
print(json.dumps({k: v_ for k, v_ in rec.items() if k not in ('p_q',)}, indent=1))
print('RAND EXIT 0')
