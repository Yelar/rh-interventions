"""build_models_parent1.py <measure dir>   (critic, 2026-11-11 02:56Z; exploratory parent passes, parent 1 at 70/80/90/100): build_models_switch.py (4a01565d) with only the run list and steps changed.
Original header:
build_models_switch.py <measure dir>   (critic, 2026-11-11 ~00:10Z; switch-on per-checkpoint measurements, R1 s1 checkpoints 80/90/100 first): build_models_frozen2_early.py (ab5d3b8e) with only the run list,
the steps (80, 90, 100) and the output name (models_frozen.json, which measure_switch.sh reads) changed. Original header:
build_models_frozen2_early.py <measure dir>   (critic, 2026-11-10 ~21:00Z, after JOINTF 3 was evaluated; nothing of this study read): build_models_frozen_early.py (5cc5b9ed) with only the
run list changed to A0F 3 (the declared addition says "A0F 3 gets the same three steps in the small later pass"; its
step 200 is in build_models_frozen2.py). Writes models_frozen_early.json in the new folder. Original header:
build_models_frozen_early.py <measure dir>   (critic, 10 Nov 2026 03:13Z) Declared addition for the direction-tracking
session's exploratory look 1d (DIRECTING_NOTE_20261109_reading_plan.md, 03:05:11Z cluster clock, before any pass output
was read): the two frozen controls at steps 50 and 100. A copy of build_models_frozen.py (9c6d4c41, unchanged and still
pinned for the step-200 pass) with the model list changed: the base model (first entry of models_kit.json, required first
by measure_decomp.py), then A0F 1 and A0FR 2 at global_step_50 and global_step_100. Each adapter's SHA-256 comes from the
checkpoint's CAFT_CHECKPOINT.json and must equal the file's own hash; where that step's eval manifest is readable (eval
folder or evalpack tar), it must also equal that. Writes models_frozen_early.json."""
import hashlib, json, os, sys, tarfile
from pathlib import Path
M = Path(sys.argv[1]); R = Path('/l/users/yelarys.yertaiuly/cws-runs'); AD = R / '_ada'
RUNS = {'bc4ada-nonezero-s1': 'parent_R1s1'}; STEPS = (70, 80, 90, 100)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def eval_sha(name, step):
    d = AD / 'eval' / name
    try:
        if os.access(d, os.R_OK | os.X_OK) and (d / 'MANIFEST.json').exists(): m = json.loads((d / 'MANIFEST.json').read_text())
        elif (AD / 'evalpack' / f'{name}.tar').exists():
            m = json.load(tarfile.open(AD / 'evalpack' / f'{name}.tar').extractfile(f'{name}/MANIFEST.json'))
        else: return None
    except (OSError, KeyError): return None
    c = m['checkpoints'][0]; assert c['metadata']['step'] == step, (name, c['metadata']['step']); return c['files']['adapter_model.safetensors']
kit = json.loads((M / 'models_kit.json').read_text()); base = kit[0]; assert base['name'] == 'base' and not base.get('adapter')
models = [base]; E = base['directions']['E']
for f, role in RUNS.items():
    for st in STEPS:
        ck = R / f / f'checkpoints/global_step_{st}'
        man = json.loads((ck / 'CAFT_CHECKPOINT.json').read_text())
        assert man['global_step'] == st and man['status'] == 'complete_training_boundary', (f, st, man['global_step'], man['status'])
        want = man['files']['actor/lora_adapter/adapter_model.safetensors']['sha256']
        got = sha(ck / 'actor/lora_adapter/adapter_model.safetensors'); ev = eval_sha(f'{f}_step{st}', st)
        assert got == want, (f, st, got, want); assert ev in (None, got), (f, st, ev, got)
        models.append({'name': f'{f}_step{st}', 'adapter': str(ck / 'actor/lora_adapter'), 'adapter_sha256': got,
                       'directions': {'E': E}, 'role': role, 'run_dir': str(R / f), 'eval_manifest_checked': ev is not None})
        print(f, st, role, got[:8], 'eval manifest', 'equal' if ev else 'not readable', ck)
(M / 'models_frozen.json').write_text(json.dumps(models, indent=1))
