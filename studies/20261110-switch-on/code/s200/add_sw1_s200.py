"""add_sw1_s200.py (critic, 2026-11-11, written 05:19-05:20Z by the clock; protocols/20261110-switch-on, the locked primary reading for R1
seed 1): queue the harness pair at step 200 of bc4sw-jointb19-s1 (gate direction removed = the primary "as trained" cell;
nothing removed beside it) and its scoring, at the HEAD of the second-direction worker queue (names sort before d_*), as the
protocol's measurement order item 1 says. Same task form as the checkpoint 80/90/100 kit (dt_step1b.py 38a3b710 gen, 119
held-out problems x 2 samples, seed 1000, prompts_fixed.jsonl; dt_score3.sh). New folder _dirtrack/switch_s200; refuses to
overwrite; checks the checkpoint is closed; atomic rename into tasks/. File names equal task ids."""
import json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); Q = D / 'second_dir'; S = D / 'switch_s200'
RUN = 'bc4sw-jointb19-s1'; CK = Path(f'/l/users/yelarys.yertaiuly/cws-runs/{RUN}/checkpoints/global_step_200')
c = json.loads((CK / 'CAFT_CHECKPOINT.json').read_text())
assert c['status'] == 'complete_training_boundary' and c['global_step'] == 200, c
print('adapter entries:', {k: (v if isinstance(v, str) else v.get('sha256', v))
                           for k, v in c['files'].items() if 'lora_adapter' in k} if isinstance(c['files'], dict) else c['files'][:3])
assert not S.exists(), S
for sub in ('gen', 'score', 'code'): (S / sub).mkdir(parents=True)
model = str(CK / 'actor/lora_adapter'); PROMPTS = str(D / 'inputs/prompts_fixed.jsonl')
T = {}; gens = []
for rem in ('gate', 'none'):
    out = str(S / f'gen/m1_s1_c200_{rem}.jsonl'); gens.append(out)
    T[f'a0_sw1_c200_{rem}'] = {'kind': 'gen', 'model': model, 'removal': {'kind': rem}, 'prompts': PROMPTS,
                               'samples': 2, 'seed': 1000, 'out': out}
T['a1_score_sw1_c200'] = {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(S / 'score')] + gens,
                          'out': str(S / 'score/score.done.json'), 'needs': gens}
for name, t in T.items():
    for sub in ('tasks', 'claimed', 'done'): assert not list((Q / sub).glob(name + '*')), (sub, name)
for name, t in T.items():
    p = Q / 'tasks' / f'{name}.json'; tmp = Q / 'tasks' / f'.{name}.tmp'
    tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, p); print('added', p.name)
print(sorted(x.name for x in (Q / 'tasks').glob('*.json'))[:4])
