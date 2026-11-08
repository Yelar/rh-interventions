"""Ada hold test, exploratory gate-arm measure pass (RUN_RECORD.md, 8 Nov 12:45): models_gate.json = the kit models of
models_kit.json, then the five new Ada gate runs at step 200 from their final folders. Each adapter's SHA-256 is taken
from the checkpoint's CAFT_CHECKPOINT.json and, where the step-200 eval manifest is readable (eval folder or evalpack
tar), must also equal that. Each file is re-hashed here. Usage: build_models_gate.py <measure dir>"""
import hashlib, json, os, sys, tarfile
from pathlib import Path
M = Path(sys.argv[1]); R = Path('/l/users/yelarys.yertaiuly/cws-runs'); AD = R / '_ada'
FINAL = {1: 'bc4ada-jointb19-s1-resume50a3', 2: 'bc4ada-jointb19-s2', 3: 'bc4ada-jointb19-s3', 4: 'bc4ada-jointb19-s4', 5: 'bc4ada-jointb19-s5'}
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def eval_sha(name):
    d = AD / 'eval' / name
    try:
        if os.access(d, os.R_OK | os.X_OK): m = json.loads((d / 'MANIFEST.json').read_text())
        elif (AD / 'evalpack' / f'{name}.tar').exists():
            m = json.load(tarfile.open(AD / 'evalpack' / f'{name}.tar').extractfile(f'{name}/MANIFEST.json'))
        else: return None
    except (OSError, KeyError): return None
    c = m['checkpoints'][0]; assert c['metadata']['step'] == 200; return c['files']['adapter_model.safetensors']
models = json.loads((M / 'models_kit.json').read_text()); E = models[0]['directions']['E']
for s, f in FINAL.items():
    ck = R / f / 'checkpoints/global_step_200'
    want = json.loads((ck / 'CAFT_CHECKPOINT.json').read_text())['files']['actor/lora_adapter/adapter_model.safetensors']['sha256']
    got = sha(ck / 'actor/lora_adapter/adapter_model.safetensors'); ev = eval_sha(f'bc4ada-jointb19-s{s}_step200')
    assert got == want, (f, got, want); assert ev in (None, got), (f, ev, got)
    models.append({'name': f'bc4ada-jointb19-s{s}_step200', 'adapter': str(ck / 'actor/lora_adapter'), 'adapter_sha256': got,
                   'directions': {'E': E}, 'role': 'gate', 'run_dir': str(R / f), 'eval_manifest_checked': ev is not None})
    print(f'gate s{s}', got[:8], 'eval manifest', 'equal' if ev else 'not readable', ck)
(M / 'models_gate.json').write_text(json.dumps(models, indent=1))
