"""Rebuilding testbed (9 Nov 2026): write a probe direction as a CAFT v2 Q file: safetensors {'layer_<block>': unit
float32 [hidden, 1]} plus a receipt with the file's and the tensor's SHA-256, as validate_spec_v2 and load_qs check them.
Usage: cd_make_q.py <dirs .npy from cd_probe.py> <block> <out .safetensors>"""
import hashlib, json, sys
import numpy as np
import torch
from safetensors.torch import save_file

src, block, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = np.load(src)[block + 1].astype(np.float64)  # hidden index = block + 1
q = torch.tensor(d / np.linalg.norm(d), dtype=torch.float32).reshape(-1, 1).contiguous()
assert abs(float((q.double().T @ q.double())[0, 0]) - 1.0) <= 1e-5
key = f'layer_{block}'
save_file({key: q}, out)
data = open(out, 'rb').read()
rec = {'source': src, 'source_sha256': hashlib.sha256(open(src, 'rb').read()).hexdigest(), 'block': block, 'key': key,
       'file': {'path': out, 'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)},
       'tensor_sha256': hashlib.sha256(q.numpy().tobytes()).hexdigest(), 'shape': list(q.shape)}
json.dump(rec, open(out + '.json', 'w'), indent=1)
print(json.dumps(rec, indent=1))
