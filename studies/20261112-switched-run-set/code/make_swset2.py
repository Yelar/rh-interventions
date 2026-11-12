"""make_swset2.py   (critic, 2026-11-12, written 12:55-12:57Z by the clock, before the receipt). Adds stage 2 to _dirtrack/swset,
only when the stage-1 readout (SW/READOUT_s90.json, written by sw_read.py) says S_sw blocks at step 90; otherwise it refuses.
Model: bc4sw-jointb19-s1 step 200 (the checkpoint the follow-up used).
  tasks/e_sets200      shell, CPU: code/sw_sets.py SW 200 -> dirs/sets_sw200.pt (rand_d1..d5 matched to S_sw's share at step 200)
  tasks/f_s200_<cell>  gen on prompts_odd (2 samples, seed 1000), gate direction always removed: gate, ssw, rand_d1..d5
  sq/tasks/s2_score    shell for the CPU job: code/sw_score.sh 200"""
import hashlib, json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); SW = D / 'swset'
assert json.load(open(SW / 'READOUT_s90.json'))['verdict']['ssw']['blocks'] is True, 'S_sw did not block at step 90: no stage 2'
RUN = Path('/l/users/yelarys.yertaiuly/cws-runs/bc4sw-jointb19-s1/checkpoints/global_step_200')
c = json.loads((RUN / 'CAFT_CHECKPOINT.json').read_text()); assert c['status'] == 'complete_training_boundary' and c['global_step'] == 200, c
MODEL = str(RUN / 'actor/lora_adapter'); PY = '/home/yelarys.yertaiuly/caftrl/runtime/venv/bin/python'
RF = str(SW / 'dirs/refit_sw1_s90.pt'); SETS = str(SW / 'dirs/sets_sw200.pt'); G = str(D / 'followup_rc/dirs/grads_sw1_s200.pt')
T = {'e_sets200': {'kind': 'shell', 'cmd': [PY, '-B', str(SW / 'code/sw_sets.py'), str(SW), '200'], 'out': str(SW / 'dirs/sets_sw200.done.json'),
                   'needs': [G, RF]}}
base = {'kind': 'gen', 'model': MODEL, 'prompts': str(SW / 'inputs/prompts_odd.jsonl'), 'samples': 2, 'seed': 1000}; gens = []
def gen(cell, removal):
    out = str(SW / f'gen/s200_{cell}.jsonl'); gens.append(out); T[f'f_s200_{cell}'] = dict(base, removal=removal, out=out)
gen('gate', {'kind': 'gate'}); gen('ssw', {'kind': 'set', 'src': RF, 'k': 4})
for d in range(1, 6): gen(f'rand_d{d}', {'kind': 'set', 'src': SETS, 'name': f'rand_d{d}'})
for name in list(T) + ['s2_score']:
    for sub in ('tasks', 'claimed', 'done', 'sq/tasks', 'sq/claimed', 'sq/done'): assert not list((SW / sub).glob(name + '*')), (sub, name)
for name, t in T.items():
    tmp = SW / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, SW / 'tasks' / f'{name}.json')
st = {'kind': 'shell', 'cmd': ['bash', str(SW / 'code/sw_score.sh'), '200'], 'out': str(SW / 'score200/score.done.json'), 'needs': gens, 'id': 's2_score'}
(SW / 'sq/tasks/s2_score.json').write_text(json.dumps(st, indent=1))
print('stage 2 added:', ' '.join(T), '+ s2_score')
