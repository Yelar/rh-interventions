"""make_item2.py (critic, 2026-11-11, written 17:36Z by the clock). protocols/20261110-switch-on measurement order item 2 (the main session's
go at about 17:32Z: "run measurement item 2 at low priority" on our own account), plus four exploratory cells for the main session's
question (4) (a held-out removal-off baseline at the switch checkpoint of seed 3).
Gen queue _dirtrack/item2_q (config.json of step1, dt_step1b 38a3b710 unchanged), claimed in sorted name order:
  exploratory, first: a00_p3_c90_none, a00_sw3_c100_none, a01_p3_c90_gate, a01_sw3_c100_gate
      (p3 = bc4ada-nonezero-s3 at step 90, the checkpoint seed 3 was switched from; sw3 = bc4sw-jointb19-s3 at step 100)
  item 2 (PROTOCOL change of 22:09Z: the pair at steps 100 (110 for seed 3) and 150; seed 1 at 100 exists in switch_meas):
      a1_sw1_c150_{gate,none}, a1_sw2_c100_{gate,none}, a1_sw2_c150_{gate,none}, a1_sw3_c110_{gate,none}, a1_sw3_c150_{gate,none}
  every gen: 119 held-out problems x 2 samples, seed 1000, prompts_fixed.jsonl; gate = gate direction removed, none = nothing removed.
Score queue _dirtrack/item2_sq: one dt_score3.sh task per pair, needing both gens, output _dirtrack/item2/score_<tag>; run by a worker
pinned to a node where this account's /scratch/cws-bw works. Checks every checkpoint is closed. Refuses to overwrite."""
import json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); R = Path('/l/users/yelarys.yertaiuly/cws-runs')
Q = D / 'item2_q'; SQ = D / 'item2_sq'; S = D / 'item2'
CK = {'p3_c90': ('bc4ada-nonezero-s3', 90), 'sw3_c100': ('bc4sw-jointb19-s3', 100),
      'sw1_c150': ('bc4sw-jointb19-s1', 150), 'sw2_c100': ('bc4sw-jointb19-s2', 100), 'sw2_c150': ('bc4sw-jointb19-s2', 150),
      'sw3_c110': ('bc4sw-jointb19-s3', 110), 'sw3_c150': ('bc4sw-jointb19-s3', 150)}
PRE = {'p3_c90': ('a00', 'a01'), 'sw3_c100': ('a00', 'a01')}
assert not Q.exists() and not SQ.exists() and not S.exists(), (Q, SQ, S)
for tag, (run, step) in CK.items():
    c = json.loads((R / run / f'checkpoints/global_step_{step}/CAFT_CHECKPOINT.json').read_text())
    assert c['status'] == 'complete_training_boundary' and c['global_step'] == step, (tag, c['status'], c['global_step'])
for q in (Q, SQ):
    for sub in ('tasks', 'claimed', 'done', 'logs'): (q / sub).mkdir(parents=True)
(S / 'gen').mkdir(parents=True)
cfg = (D / 'step1/config.json').read_text(); (Q / 'config.json').write_text(cfg); (SQ / 'config.json').write_text(cfg)
PROMPTS = str(D / 'inputs/prompts_fixed.jsonl')
def put(q, name, t):
    tmp = q / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, q / 'tasks' / f'{name}.json')
for tag, (run, step) in CK.items():
    model = str(R / run / f'checkpoints/global_step_{step}/actor/lora_adapter'); gens = []
    for rem in ('none', 'gate'):
        out = str(S / f'gen/{tag}_{rem}.jsonl'); gens.append(out)
        pre = PRE.get(tag, ('a1', 'a1'))[0 if rem == 'none' else 1]
        put(Q, f'{pre}_{tag}_{rem}', {'kind': 'gen', 'model': model, 'removal': {'kind': rem}, 'prompts': PROMPTS, 'samples': 2, 'seed': 1000, 'out': out})
    put(SQ, f's_{tag}', {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(S / f'score_{tag}')] + gens,
                         'out': str(S / f'score_{tag}/score.done.json'), 'needs': gens})
print('gen queue', Q, sorted(p.name for p in (Q / 'tasks').glob('*.json')))
print('score queue', SQ, sorted(p.name for p in (SQ / 'tasks').glob('*.json')))
