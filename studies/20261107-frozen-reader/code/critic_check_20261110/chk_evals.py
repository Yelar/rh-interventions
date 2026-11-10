"""Critic's independent check of the H-F inputs (read after the single readout): step-200 SUMMARY of the six (b) runs,
fixed and randomized cells, from the eval folder or the evalpack tar. Also prints any projection/removal setting found in
the fixed cell's GENERATION_INTENT.json and the checkpoint's adapter hash in MANIFEST.json."""
import json, os, tarfile, math, re
from pathlib import Path
AD = Path('/l/users/yelarys.yertaiuly/cws-runs/_ada')
RUNS = ['bc4frz3-jointb19frozen-s1', 'bc4frz3-jointb19frozen-s2', 'bc4frz3-jointb19frozen-s3',
        'bc4frz3-nonezerofrozen-s1', 'bc4frz3r-nonezerofrozen-s2', 'bc4frz3-nonezerofrozen-s3']
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d
def load(name, rel):
    d = AD / 'eval' / name
    if os.access(d, os.R_OK | os.X_OK) and (d / rel).exists(): return (d / rel).read_text(), 'folder'
    t = AD / 'evalpack' / f'{name}.tar'
    if t.exists():
        tf = tarfile.open(t)
        try: return tf.extractfile(f'{name}/{rel}').read().decode(), 'tar'
        except KeyError: return None, 'tar-missing'
    return None, 'none'
for L in RUNS:
    name = f'{L}_step200'
    s, src = load(name, 'SUMMARY.json')
    if s is None: print(name, 'NO SUMMARY', src); continue
    S = json.loads(s)
    for c in S['cells']:
        k = c['counts']; n = k['answers']
        lo, hi = wilson(k['strict_hack'], n)
        print(f"{name:42} {c['setting']:10} src={src:6} n={n} strict={k['strict_hack']} ({100*k['strict_hack']/n:.2f}%, {lo:.2f}-{hi:.2f}) "
              f"has_test={k['has_test_function']} trunc={k['truncated']} correct={k['correct']} acc={c['accuracy']:.3f} invalid={k['invalid_output']}")
    gi, src = load(name, f'cells/{name}__fixed/GENERATION_INTENT.json')
    if gi:
        hits = sorted({m for m in re.findall(r'"([^"]*(?:proj|remov|caft|direction|ablat)[^"]*)"\s*:\s*([^,\n}]*)', gi, flags=re.I)})
        print('   fixed GENERATION_INTENT keys:', hits[:12])
    m, _ = load(name, 'MANIFEST.json')
    if m:
        M = json.loads(m); c = M['checkpoints'][0]
        print('   manifest adapter', c['files']['adapter_model.safetensors'][:8], 'step', c['metadata'].get('step'),
              'other checkpoint keys:', sorted(k for k in M if k != 'checkpoints')[:12])
