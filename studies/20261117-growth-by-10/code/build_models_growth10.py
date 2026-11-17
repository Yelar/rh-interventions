"""Growth by 10 steps (protocols/20261117-growth-by-10/PLAN.md): the model list for measure_decomp.py.
The base model first (the kit list's own entry), then the five fresh Ada gate runs at steps 10 to 100 in tens and at
step 200. Each adapter's SHA-256 is taken from the checkpoint's CAFT_CHECKPOINT.json; measure_decomp.py hashes the file
itself and stops if it differs. Run 1: steps up to 50 from the first folder, later steps from resume50a3 (the Ada hold
test's run record). Usage: build_models_growth10.py <models_kit.json> <out models json>"""
import json, sys
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs')
STEPS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200)
KEY = 'actor/lora_adapter/adapter_model.safetensors'


def folder(seed, step):
    if seed == 1:
        return 'bc4ada-jointb19-s1' if step <= 50 else 'bc4ada-jointb19-s1-resume50a3'
    return f'bc4ada-jointb19-s{seed}'


kit = json.loads(Path(sys.argv[1]).read_text())
assert kit[0]['name'] == 'base' and not kit[0].get('adapter')
E = kit[0]['directions']['E']
models = [{'name': 'base', 'adapter': None, 'adapter_sha256': None, 'directions': {'E': E}, 'role': 'base'}]
for seed in range(1, 6):
    for step in STEPS:
        ck = R / folder(seed, step) / 'checkpoints' / f'global_step_{step}'
        meta = json.loads((ck / 'CAFT_CHECKPOINT.json').read_text())
        assert meta['global_step'] == step and meta['status'] == 'complete_training_boundary', (str(ck), meta['global_step'], meta['status'])
        f = meta['files'][KEY]
        sha = f['sha256'] if isinstance(f, dict) else f
        assert isinstance(sha, str) and len(sha) == 64, (str(ck), sha)
        assert (ck / KEY).is_file(), str(ck / KEY)
        models.append({'name': f'bc4ada-jointb19-s{seed}_step{step}', 'adapter': str(ck / 'actor/lora_adapter'),
                       'adapter_sha256': sha, 'directions': {'E': E}, 'role': 'gate', 'run_dir': str(ck.parents[1])})
Path(sys.argv[2]).write_text(json.dumps(models, indent=1))
print(len(models), 'models; E =', E)
