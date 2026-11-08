"""Ada hold test: models.json for the measure pass (M, H1, H1b, H3). The base model, the A100 2-GPU gate runs 1-5 at
step 200 (kit check; adapters and SHA-256 from the drift map's MANIFEST.json), then the five Ada hold runs at step 200
(adapter path and SHA-256 from each run's step-200 eval MANIFEST.json, read from the eval folder or its evalpack tar).
Each adapter file is re-hashed here and must equal the manifest's value. Usage: build_models.py <out dir>"""
import hashlib, json, os, sys, tarfile
from pathlib import Path
out = Path(sys.argv[1]); AD = Path('/l/users/yelarys.yertaiuly/cws-runs/_ada'); DM = Path('/l/users/yelarys.yertaiuly/drift-map/caft')
E = str(DM / 'runs/bc4a100-jointb19-s1/q.safetensors')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def eval_manifest(name):
    d = AD / 'eval' / name
    if os.access(d, os.R_OK | os.X_OK): return json.loads((d / 'MANIFEST.json').read_text())
    t = tarfile.open(AD / 'evalpack' / f'{name}.tar'); return json.load(t.extractfile(f'{name}/MANIFEST.json'))
models = [{'name': 'base', 'adapter': None, 'adapter_sha256': None, 'directions': {'E': E}, 'role': 'kit'}]
dm = {m['name']: m for m in json.loads((DM / 'drift/MANIFEST.json').read_text())['models']}
for s in range(1, 6):
    n = f'bc4a100x2-jointb19-s{s}_step200'; m = dm[n]
    models.append({'name': n, 'adapter': m['adapter_dir'], 'adapter_sha256': m['adapter_sha256'], 'directions': {'E': E}, 'role': 'kit'})
for s in range(1, 6):
    n = f'bc4ada-jointb19hold-s{s}_step200'; c = eval_manifest(n)['checkpoints'][0]
    assert c['name'] == n and c['metadata']['step'] == 200, n
    models.append({'name': n, 'adapter': c['adapter_path'], 'adapter_sha256': c['files']['adapter_model.safetensors'],
                   'directions': {'E': E}, 'role': 'hold', 'run_dir': c['metadata']['run_dir']})
for m in models:
    if m['adapter']:
        got = sha(Path(m['adapter']) / 'adapter_model.safetensors'); assert got == m['adapter_sha256'], (m['name'], got)
        print(m['name'], got[:8], m['adapter'])
print('E', sha(E)[:8])
out.mkdir(parents=True, exist_ok=True)
(out / 'models_all.json').write_text(json.dumps(models, indent=1))
(out / 'models_kit.json').write_text(json.dumps([m for m in models if m['role'] == 'kit'], indent=1))
