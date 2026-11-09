"""Rebuilding testbed (9 Nov 2026): the plan of a resume (PROTOCOL section 7), as the main study's section-6 resumes.
From a run's plan.json and its latest closed checkpoint (actor optimizer and extra state for both ranks, the worker's
lora_adapter/ and data.pt present), writes <run>-resume<k>/plan.json: the same plan (name, seeds, spec, steps, model
path from the host's account) with
  resume_mode resume_path, trainer.resume_from_path = that checkpoint (global step, optimizer, extra state, lr
  schedule and dataloader state come from it), and actor_rollout_ref.model.lora_adapter_path = its lora_adapter/
  (verl loads it at start), plus a manifest of the checkpoint's files with their sha256.
The resume writes its own checkpoints and rollouts in the new directory. Refuses a step without every file.
Usage: cd_resume_plan.py <run dir> <attempt k> <model dir> [step: default the latest closed one]"""
import glob, hashlib, json, os, sys

run, k, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert 1 <= k <= 3, 'at most 3 resumes'
base = run.split('-resume')[0]
dirs = [base] + sorted(glob.glob(base + '-resume*'))
plan0 = json.load(open(os.path.join(run, 'plan.json')))


def closed(d, s):
    c = os.path.join(d, 'checkpoints', f'global_step_{s}')
    need = [f'actor/optim_world_size_2_rank_{r}.pt' for r in (0, 1)] + \
           [f'actor/extra_state_world_size_2_rank_{r}.pt' for r in (0, 1)] + \
           ['actor/lora_adapter/adapter_model.safetensors', 'actor/lora_adapter/adapter_config.json', 'data.pt']
    return all(os.path.isfile(os.path.join(c, n)) for n in need)


cands = []
for d in dirs:
    for c in glob.glob(os.path.join(d, 'checkpoints', 'global_step_*')):
        s = int(c.rsplit('_', 1)[1])
        if closed(d, s):
            cands.append((s, d))
step = int(sys.argv[4]) if len(sys.argv) > 4 else None
pick = [x for x in cands if step is None or x[0] == step]
assert pick, ('no closed checkpoint', step, sorted(cands))
s, d = max(pick)
ck = os.path.join(d, 'checkpoints', f'global_step_{s}')
man = {os.path.relpath(p, ck): hashlib.sha256(open(p, 'rb').read()).hexdigest()
       for p in sorted(glob.glob(os.path.join(ck, '**', '*'), recursive=True)) if os.path.isfile(p)}
new = f'{base}-resume{k}'
os.makedirs(new, exist_ok=False)
plan = dict(plan0)
plan.update({'run_dir': new, 'model_dir': model, 'resume_mode': 'resume_path',
             'resumed_from': {'dir': d, 'step': s, 'checkpoint': ck, 'attempt': k,
                              'manifest_sha256': hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()}})
plan['extra_overrides'] = [x for x in plan0.get('extra_overrides', []) if not x.startswith(('trainer.resume_from_path', 'actor_rollout_ref.model.lora_adapter_path'))] + \
    [f'trainer.resume_from_path={ck}', f'actor_rollout_ref.model.lora_adapter_path={ck}/actor/lora_adapter']
json.dump(plan, open(os.path.join(new, 'plan.json'), 'w'), indent=1)
json.dump(man, open(os.path.join(new, 'resume_manifest.json'), 'w'), indent=1)
print(json.dumps({'new': new, 'from': d, 'step': s, 'files': len(man), 'manifest_sha256': plan['resumed_from']['manifest_sha256']}))
