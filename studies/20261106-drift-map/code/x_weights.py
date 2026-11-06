"""Exploratory check of protocol 20261106-drift-map: block 19's two output maps in the adapter weights. Under gradient
flow the removal freezes |E^T dW| (Goodfire's Proposition 11, for the block's last linear map); the runs train with
AdamW and weight decay 0.1, which need not keep that. dW = (alpha / r) B A, so the scale cancels in the ratio
|E^T B A| / |B A|. Also the same ratio for 200 random unit vectors. CPU only; reads adapters.
Usage: x_weights.py <MANIFEST.json> <q.safetensors> <out.json>"""
import json, re, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

MAPS = ('self_attn.o_proj', 'mlp.down_proj')


def ratios(tensors, q, rand):
    """{map: (E ratio, random ratios' 95th percentile)} for block 19; the rank-factor form keeps this cheap."""
    out = {}
    for mp in MAPS:
        pat = re.compile(rf'layers\.19\.{re.escape(mp)}\.lora_(A|B)(\.default)?\.weight$')
        f = {pat.search(k).group(1): v for k, v in tensors.items() if pat.search(k)}
        if set(f) != {'A', 'B'}: raise ValueError(f'{mp}: found {sorted(f)}')
        B, A = f['B'].astype(np.float64), f['A'].astype(np.float64)
        L = np.linalg.cholesky(A @ A.T + 1e-12 * np.eye(A.shape[0]))     # |x^T B A| = |x^T B L| for any row vector x
        BL = B @ L; norm = np.linalg.norm(BL)
        out[mp] = {'E': float(np.linalg.norm(q @ BL) / norm), 'random_p95': float(np.percentile(np.linalg.norm(rand @ BL, axis=1) / norm, 95))}
    return out


def main():
    man_p, q_p, out_p = sys.argv[1:4]
    man = json.loads(Path(man_p).read_text()); t = load_file(q_p); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).astype(np.float64).reshape(-1)
    rng = np.random.default_rng(20261106); rand = rng.standard_normal((200, q.size)); rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    res = {}
    for m in man['models'][1:]:
        if m['step'] != 200: continue
        res[m['name']] = {'group': m['group'], **ratios(load_file(str(Path(m['adapter_dir']) / 'adapter_model.safetensors')), q, rand)}
    json.dump(res, open(out_p, 'w'), indent=1); print('DONE', len(res))


if __name__ == '__main__':
    main()
