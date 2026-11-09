"""Rebuilding testbed (9 Nov 2026): the R arm's direction, "two-part matched random" (directing session's ruling,
about 02:15Z; supersedes cd_make_rand2.py, whose energy match forced 95.7% of u's energy onto M's top eigenvector).

M = X'X/n: the uncentered second moment at the P arm's site (turn 3's first model token, history-matched episodes, the
probe's training problems, the 4-turn base pilot, hidden_states[block + 1]), saved by cd_make_rand2.py (M.npy; its
sha256 goes in the receipt). e1 = M's top eigenvector (lambda1). d = the P arm's unit Q, written d = a e1 + b f with
f a unit vector orthogonal to e1 (b > 0).
D's energy splits in two parts: a^2 lambda1 (the top-eigenvector slice) and b^2 f'Mf (the rest).
u must satisfy:
  1. u orthogonal to d;
  2. (u . e1)^2 = a^2 exactly: c = u . e1 = a;
  3. u's rest energy = D's rest energy, so energy(u) = energy(d).
By 1 and 2, u . f = q = -a^2 / b; the remaining weight r^2 = 1 - c^2 - q^2 goes on a unit z orthogonal to e1 and f:
  u = c e1 + q f + r z,  energy(u) = c^2 lambda1 + q^2 f'Mf + r^2 z'Mz + 2 q r f'Mz
(the e1 cross terms vanish: e1 is an eigenvector of M and f, z are orthogonal to it).
z is drawn at random: with P2 the projector off span(e1, f), take the m = 8 eigenvectors of P2 M P2 whose eigenvalues
are nearest the z-energy that would meet 3 without the cross term, bracketing it from both sides where possible; s =
a random unit vector in their span (numpy seed SEED); bisect z(t) = normalize(cos t s' + sin t g) on the exact
energy(u) = energy(d) to 1e-4 relative, where g is the bracketing eigenvector on the far side of the target from s and
s' is s made orthogonal to g. z's largest squared weight on one of the m eigenvectors must be under 0.5; otherwise
redraw with SEED + 1 and record it.
The receipt carries cd_make_rand2's fields plus, for d and u, the two energy parts and their shares, and the spectrum
(M's top eigenvalues).
Usage: cd_make_rand3.py <M .npy> <P q receipt .json> <R2 receipt .json (sites and site text)> <out .safetensors> [seed] [m]"""
import hashlib, json, sys
import numpy as np
import torch
from safetensors.torch import load_file, save_file

mpath, qrec_p, r2_p, out = sys.argv[1:5]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
MM = int(sys.argv[6]) if len(sys.argv) > 6 else 8
qr = json.load(open(qrec_p)); r2 = json.load(open(r2_p)); block = qr['block']
d = load_file(qr['file']['path'])[qr['key']].double().reshape(-1).numpy(); d /= np.linalg.norm(d)
M = np.load(mpath); M = (M + M.T) / 2
energy = lambda x: float(x @ M @ x)
lam, V = np.linalg.eigh(M); lam1, e1 = float(lam[-1]), V[:, -1]
a = float(d @ e1)
if a < 0:  # fix the sign of e1 so that d's top coordinate is positive (u and -u are the same projection)
    e1, a = -e1, -a
f = d - a * e1; b = float(np.linalg.norm(f)); f /= b
Ef = energy(f); target = energy(d)
parts_d = {'top': a * a * lam1, 'rest': b * b * Ef}
c, q = a, -a * a / b
r2w = 1 - c * c - q * q; r = float(np.sqrt(r2w))
assert r2w > 0
B = np.stack([e1, f], 1); P2 = np.eye(len(d)) - B @ B.T
lz, Vz = np.linalg.eigh(P2 @ M @ P2)
U = lambda z: c * e1 + q * f + r * z
zt = (target - c * c * lam1 - q * q * Ef) / r2w  # z energy that meets 3 if the cross term were 0
null = set(np.argsort(np.abs(lz))[:2])  # P2 M P2 has two zero eigenvalues on span(e1, f)
cand = [i for i in np.argsort(np.abs(lz - zt)) if i not in null]
lo_side = [i for i in cand if lz[i] < zt][:MM // 2]
hi_side = [i for i in cand if lz[i] >= zt][:MM - len(lo_side)]
idx = sorted(lo_side + hi_side, key=lambda i: lz[i])
if len(idx) < MM:
    rest = [i for i in cand if i not in idx]
    idx = sorted(idx + rest[:MM - len(idx)], key=lambda i: lz[i])
Vm = Vz[:, idx]; lm = lz[idx]
assert lm.min() <= zt <= lm.max(), ('z target not bracketed', lm.min(), zt, lm.max())
tried = []
for seed in range(SEED, SEED + 20):
    w0 = np.random.RandomState(seed).standard_normal(MM); s = Vm @ w0; s /= np.linalg.norm(s)
    es = energy(U(s))
    g = Vm[:, int(np.argmax(lm))] if es < target else Vm[:, int(np.argmin(lm))]
    s2 = s - (s @ g) * g; s2 /= np.linalg.norm(s2)
    zf = lambda t: (np.cos(t) * s2 + np.sin(t) * g) / np.linalg.norm(np.cos(t) * s2 + np.sin(t) * g)
    E = lambda t: energy(U(zf(t)))
    lo, hi = 0.0, np.pi / 2
    if (E(lo) - target) * (E(hi) - target) > 0:
        tried.append({'seed': seed, 'reason': 'target not crossed on [0, pi/2]', 'E0': E(lo), 'E1': E(hi)}); continue
    inc = E(hi) > E(lo)
    for _ in range(200):
        mid = (lo + hi) / 2
        if (E(mid) < target) == inc:
            lo = mid
        else:
            hi = mid
    t = (lo + hi) / 2; z = zf(t); u = U(z)
    cz = Vm.T @ z; share = float((cz ** 2).max())
    tried.append({'seed': seed, 'energy_u_at_s': es, 't': t, 'max_share_z': share, 'energy_u': energy(u)})
    if share < 0.5 and abs(energy(u) - target) <= 1e-4 * target:
        break
else:
    sys.exit('no seed met the share and energy conditions: ' + json.dumps(tried))
u /= np.linalg.norm(u)
cu = float(u @ e1)
parts_u = {'top': cu * cu * lam1, 'rest': energy(u) - cu * cu * lam1}
qt = torch.tensor(u, dtype=torch.float32).reshape(-1, 1).contiguous()
key = f'layer_{block}'; save_file({key: qt}, out); data = open(out, 'rb').read()
sh = lambda p, tot: {k: {'energy': v, 'share': v / tot} for k, v in p.items()}
rec = {'kind': 'two_part_matched_random', 'block': block, 'key': key, 'seed': seed, 'seeds_tried': tried, 'm': MM,
       'sites': r2['sites'], 'site': r2['site'], 'p_q': qr['file'],
       'M_file': {'path': mpath, 'sha256': hashlib.sha256(open(mpath, 'rb').read()).hexdigest()},
       'spectrum_M_top5': [float(x) for x in lam[-5:][::-1]],
       'd': {'energy': target, 'sq_weight_top': a * a, 'parts': sh(parts_d, target)},
       'u': {'energy': energy(u), 'sq_weight_top': cu * cu, 'parts': sh(parts_u, energy(u)), 'cos_u_f': float(u @ f)},
       'z': {'energy': energy(z), 'target_without_cross_term': zt, 'eigen_indices': [int(i) for i in idx],
             'eigenvalues': [float(x) for x in lm], 'weights': [float(x) for x in cz], 'max_share': share,
             't_radians': t, 'weight_r2': r2w},
       'cos_u_d': float(u @ d), 'norm_u': float(np.linalg.norm(u)),
       'file': {'path': out, 'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)},
       'tensor_sha256': hashlib.sha256(qt.numpy().tobytes()).hexdigest(), 'shape': list(qt.shape),
       'source': qr['source'], 'source_sha256': qr['source_sha256'],
       'supersedes': ['q_R_b23_seed0 (cd_make_rand.py)', 'q_R2_b23 (cd_make_rand2.py)']}
assert abs(rec['cos_u_d']) < 1e-6 and abs(rec['u']['sq_weight_top'] - a * a) < 1e-6, (rec['cos_u_d'], rec['u']['sq_weight_top'], a * a)
json.dump(rec, open(out + '.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in rec.items() if k not in ('p_q', 'seeds_tried')}, indent=1))
print('RAND3 EXIT 0')
