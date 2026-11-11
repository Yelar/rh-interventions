"""make_sw2_post.py (critic, 2026-11-11, written 09:08Z by the clock; protocols/20261110-switch-on measurement order item 1 for seed 2, and
Addendum B of the second-direction follow-up). A new step-1-harness queue _dirtrack/sw2_post (config.json of step1, dt_step1b 38a3b710
unchanged) for the rz7+as7 holds after SW 2's evaluations:
  a0_sw2_c200_gate / a0_sw2_c200_none   gen at bc4sw-jointb19-s2 step 200, 119 held-out problems x 2, seed 1000, prompts_fixed.jsonl
                                        (gate removed = the locked primary 'as trained' cell; nothing removed beside it)
  a1_score_sw2_c200                     shell: dt_score3.sh into _dirtrack/switch_s200_s2/score once both gens exist
  b_addb_own                            shell: _ada/setd_adda/code/run_own.sh (Addendum B), blocked on _ada/setd_adda/own/READY
Outputs in the new folder _dirtrack/switch_s200_s2. Checks the checkpoint is closed. Refuses to overwrite. File names equal task ids."""
import json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); Q = D / 'sw2_post'; S = D / 'switch_s200_s2'; AD = Path('/l/users/yelarys.yertaiuly/cws-runs/_ada')
CK = Path('/l/users/yelarys.yertaiuly/cws-runs/bc4sw-jointb19-s2/checkpoints/global_step_200')
c = json.loads((CK / 'CAFT_CHECKPOINT.json').read_text()); assert c['status'] == 'complete_training_boundary' and c['global_step'] == 200, c
print('adapter sha256', c['files']['actor/lora_adapter/adapter_model.safetensors'])
assert not Q.exists() and not S.exists(), (Q, S)
for sub in ('tasks', 'claimed', 'done', 'logs'): (Q / sub).mkdir(parents=True)
for sub in ('gen', 'score'): (S / sub).mkdir(parents=True)
(Q / 'config.json').write_text((D / 'step1/config.json').read_text())
model = str(CK / 'actor/lora_adapter'); PROMPTS = str(D / 'inputs/prompts_fixed.jsonl'); T = {}; gens = []
for rem in ('gate', 'none'):
    out = str(S / f'gen/m1_s2_c200_{rem}.jsonl'); gens.append(out)
    T[f'a0_sw2_c200_{rem}'] = {'kind': 'gen', 'model': model, 'removal': {'kind': rem}, 'prompts': PROMPTS, 'samples': 2, 'seed': 1000, 'out': out}
T['a1_score_sw2_c200'] = {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(S / 'score')] + gens, 'out': str(S / 'score/score.done.json'), 'needs': gens}
T['b_addb_own'] = {'kind': 'shell', 'cmd': ['bash', str(AD / 'setd_adda/code/run_own.sh')], 'out': str(AD / 'setd_adda/own/out/own.done.json'),
                   'needs': [str(AD / 'setd_adda/own/READY')]}
for name, t in T.items():
    tmp = Q / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, Q / 'tasks' / f'{name}.json')
print('queue', Q, sorted(p.name for p in (Q / 'tasks').glob('*.json')))
