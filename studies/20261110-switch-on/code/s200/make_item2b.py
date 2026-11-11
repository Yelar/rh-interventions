"""make_item2b.py (critic, 2026-11-11, written 19:44Z by the clock). Adds the parent-1 step-70 pair to item 2's queues, lowest priority
(the main session's go at about 19:43Z: "yes to the parent-1 step-70 pair only, after item 2's cells, lowest priority"). Exploratory.
  gens, item2_q (claimed after every a* task by sorted name): b0_p1_c70_none, b0_p1_c70_gate
      p1 = bc4ada-nonezero-s1 at step 70, the checkpoint seed 1 was switched from; 119 held-out problems x 2, seed 1000, prompts_fixed.jsonl
  score, item2_sq (claimed after every s_* task): t_p1_c70, dt_score3.sh into _dirtrack/item2/score_p1_c70, needs both gens
Same task layout as make_item2.py (142873e3). Checks the checkpoint is closed. Refuses to overwrite."""
import json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); R = Path('/l/users/yelarys.yertaiuly/cws-runs')
Q = D / 'item2_q'; SQ = D / 'item2_sq'; S = D / 'item2'
run, step, tag = 'bc4ada-nonezero-s1', 70, 'p1_c70'
assert (Q / 'tasks').is_dir() and (SQ / 'tasks').is_dir() and (S / 'gen').is_dir()
c = json.loads((R / run / f'checkpoints/global_step_{step}/CAFT_CHECKPOINT.json').read_text())
assert c['status'] == 'complete_training_boundary' and c['global_step'] == step, (c['status'], c['global_step'])
model = R / run / f'checkpoints/global_step_{step}/actor/lora_adapter'; assert model.is_dir(), model
names = [f'b0_{tag}_none', f'b0_{tag}_gate', f't_{tag}']
for q, n in ((Q, names[0]), (Q, names[1]), (SQ, names[2])):
    for sub in ('tasks', 'claimed', 'done'):
        assert not list((q / sub).glob(f'{n}*')), (q, sub, n)
for rem in ('none', 'gate'):
    assert not (S / f'gen/{tag}_{rem}.jsonl').exists()
assert not (S / f'score_{tag}').exists()
PROMPTS = str(D / 'inputs/prompts_fixed.jsonl')
def put(q, name, t):
    tmp = q / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, q / 'tasks' / f'{name}.json')
gens = []
for rem in ('none', 'gate'):
    out = str(S / f'gen/{tag}_{rem}.jsonl'); gens.append(out)
    put(Q, f'b0_{tag}_{rem}', {'kind': 'gen', 'model': str(model), 'removal': {'kind': rem}, 'prompts': PROMPTS, 'samples': 2, 'seed': 1000, 'out': out})
put(SQ, f't_{tag}', {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(S / f'score_{tag}')] + gens,
                     'out': str(S / f'score_{tag}/score.done.json'), 'needs': gens})
print('gen queue', sorted(p.name for p in (Q / 'tasks').glob('*.json')))
print('score queue', sorted(p.name for p in (SQ / 'tasks').glob('*.json')))
