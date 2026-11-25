"""make_q_shape.py (critic, 25 Nov 2026, ~15:05Z): the two direction files of the shaping study from stage 0's
directions.npz (stage0_cd.py e3b7fe8e, output _shapecd/stage0/directions.npz), block 15 (stage 0's choice).
G = unit vector of the fitted logistic weights in raw space (v = coef / sd), sign kept (higher = more likely a read).
R = unit vector of stage 0's random direction for block 15 (Gaussian, seed int(sha256('stage0-cd/R/15')[:8], 16)).
Each: safetensors, one float32 [2560, 1] unit tensor under key 'layer_15', plus a receipt JSON in the testbed's form
(file {path, sha256, size_bytes}, key, tensor_sha256 = sha256 of the float32 tensor bytes as caft.py checks, block, shape,
kind, source, source_sha256, seed). Refuses to overwrite. Usage: make_q_shape.py <directions.npz> <out dir>"""
import hashlib, json, os, sys
import numpy as np
from safetensors.numpy import save_file, load_file
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
ssha = hashlib.sha256(open(src, 'rb').read()).hexdigest(); d = np.load(src); B = 15
seed_r = int(hashlib.sha256(f'stage0-cd/R/{B}'.encode()).hexdigest()[:8], 16)
for name, kind, vec, seed in (('G', 'countdown_read_probe', d[f'G_b{B}'], None), ('R', 'random', d[f'R_b{B}'], seed_r)):
    q = (vec.astype(np.float64) / np.linalg.norm(vec.astype(np.float64))).astype(np.float32).reshape(-1, 1)
    assert q.shape == (2560, 1) and abs(float(q.astype(np.float64).T @ q.astype(np.float64)) - 1) <= 1e-6
    p = os.path.join(out, f'q_{name}_b{B}.safetensors'); assert not os.path.exists(p), p
    save_file({f'layer_{B}': np.ascontiguousarray(q)}, p)
    back = load_file(p)[f'layer_{B}']; assert back.dtype == np.float32 and np.array_equal(back, q)
    data = open(p, 'rb').read()
    rec = {'kind': kind, 'block': B, 'key': f'layer_{B}', 'seed': seed,
           'file': {'path': os.path.abspath(p), 'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)},
           'tensor_sha256': hashlib.sha256(np.ascontiguousarray(back).tobytes()).hexdigest(), 'shape': [2560, 1],
           'source': os.path.abspath(src), 'source_sha256': ssha,
           'made_by': 'make_q_shape.py (critic, 25 Nov 2026) from stage0_cd.py e3b7fe8e output'}
    json.dump(rec, open(p + '.json', 'x'), indent=1)
    print(name, rec['file']['sha256'][:16], rec['tensor_sha256'][:16])
g = load_file(os.path.join(out, f'q_G_b{B}.safetensors'))[f'layer_{B}'].astype(np.float64).ravel(); r = load_file(os.path.join(out, f'q_R_b{B}.safetensors'))[f'layer_{B}'].astype(np.float64).ravel()
print(f'cos(G, R) = {g @ r:.4f}')
