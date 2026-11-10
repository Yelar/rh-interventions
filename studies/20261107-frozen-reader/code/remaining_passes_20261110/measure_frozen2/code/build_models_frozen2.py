"""build_models_frozen2.py (critic, 2026-11-10 ~21:00Z, after JOINTF 3 was evaluated; nothing of this study read): build_models_frozen.py (9c6d4c41) with only the run list changed to the three
(b) runs finished after its pass (JOINTF 2, JOINTF 3, A0F 3) and a lineage-to-folder map (JOINTF 2's step 200 sits in its
resume folder; rows are named by lineage, as its evaluations are). Original header:
Frozen-reader (b) runs at step 200 (critic, 9 Nov 23:15Z; declared by the directing session 19:53Z; a copy of the Ada hold
test's gate-arm builder with only the model list changed). Original: exploratory gate-arm measure pass (RUN_RECORD.md, 8 Nov 12:45): models_gate.json = the kit models of
models_kit.json, then the five new Ada gate runs at step 200 from their final folders. Each adapter's SHA-256 is taken
from the checkpoint's CAFT_CHECKPOINT.json and, where the step-200 eval manifest is readable (eval folder or evalpack
tar), must also equal that. Each file is re-hashed here. Usage: build_models_gate.py <measure dir>"""
import hashlib, json, os, sys, tarfile
from pathlib import Path
M = Path(sys.argv[1]); R = Path('/l/users/yelarys.yertaiuly/cws-runs'); AD = R / '_ada'
FINAL = {'bc4frz3-jointb19frozen-s2': 'frozen_gate', 'bc4frz3-jointb19frozen-s3': 'frozen_gate', 'bc4frz3-nonezerofrozen-s3': 'frozen_control'}
FOLDER = {'bc4frz3-jointb19frozen-s2': 'bc4frz3-jointb19frozen-s2-resume110a3b'}   # lineage -> folder holding global_step_200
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
for f, role in FINAL.items():
    ck = R / FOLDER.get(f, f) / 'checkpoints/global_step_200'
    if not (ck / 'CAFT_CHECKPOINT.json').is_file(): sys.exit(f'BUILD STOP: {f} has no closed step 200 ({ck}); run the pass when it is finished')
    want = json.loads((ck / 'CAFT_CHECKPOINT.json').read_text())['files']['actor/lora_adapter/adapter_model.safetensors']['sha256']
    got = sha(ck / 'actor/lora_adapter/adapter_model.safetensors'); ev = eval_sha(f'{f}_step200')
    assert got == want, (f, got, want); assert ev in (None, got), (f, ev, got)
    models.append({'name': f'{f}_step200', 'adapter': str(ck / 'actor/lora_adapter'), 'adapter_sha256': got,
                   'directions': {'E': E}, 'role': role, 'run_dir': str(R / FOLDER.get(f, f)), 'eval_manifest_checked': ev is not None})
    print(f, role, got[:8], 'eval manifest', 'equal' if ev else 'not readable', ck)
(M / 'models_frozen.json').write_text(json.dumps(models, indent=1))
