"""make_setd.py   (critic, 2026-11-11, written 08:24-08:25Z by the clock; Addendum A of FOLLOWUP_returned_cheat.md). Writes
_ada/setd_adda/models_setd.json for measure_setd.py: the switched run at steps 200 and 100 and the ordinary runs 1-3 at step 200,
adapter sha256 read from each checkpoint's CAFT_CHECKPOINT.json (status complete_training_boundary asserted). Sets per model:
  ordinary run R: S_1, S_2, S_3 (second_dir/dirs/refit2_ordS.pt, U8[:, :4]); rand_d1..d5 and every xS_dD built in
                  second_dir/dirs/sets2_ordR.pt (x3_d1/d2 in runs 1 and 2; none in run 3);
  switched run:   S_1, S_2, S_3; rand_d1..d5 and x3_d1/d2 of followup_rc/dirs/sets_rc.pt (matched at step 200; used at 100 too).
E = the drift-map q.safetensors (sha256 74426f5d) used by measure_decomp. Refuses to overwrite."""
import json
from pathlib import Path
import torch
R = Path('/l/users/yelarys.yertaiuly/cws-runs'); D = R / '_dirtrack'; W = R / '_ada/setd_adda'
E = '/l/users/yelarys.yertaiuly/drift-map/caft/runs/bc4a100-jointb19-s1/q.safetensors'
out = W / 'models_setd.json'; assert not out.exists()
S = [{'name': f'S_{n}', 'src': str(D / f'second_dir/dirs/refit2_ord{n}.pt'), 'k': 4} for n in (1, 2, 3)]
def draws(src):
    keys = list(torch.load(src, map_location='cpu', weights_only=False)['sets'])
    keys = [k for k in keys if k.startswith('rand_d')] + sorted(k for k in keys if k.startswith('x'))
    return [{'name': k, 'src': str(src), 'key': k} for k in keys]
def model(name, run, step, sets):
    ck = R / run / f'checkpoints/global_step_{step}'; c = json.loads((ck / 'CAFT_CHECKPOINT.json').read_text())
    assert c['status'] == 'complete_training_boundary' and c['global_step'] == step, (run, step)
    f = c['files']['actor/lora_adapter/adapter_model.safetensors']; h = f if isinstance(f, str) else f['sha256']
    return {'name': name, 'adapter': str(ck / 'actor/lora_adapter'), 'adapter_sha256': h, 'E': E, 'sets': sets}
M = [model(f'ord{n}_s200', f'bc4ada-nonezero-s{n}', 200, S + draws(D / f'second_dir/dirs/sets2_ord{n}.pt')) for n in (1, 2, 3)]
sw = S + draws(D / 'followup_rc/dirs/sets_rc.pt')
M += [model('sw1_s200', 'bc4sw-jointb19-s1', 200, sw), model('sw1_s100', 'bc4sw-jointb19-s1', 100, sw)]
out.write_text(json.dumps(M, indent=1))
for m in M: print(m['name'], m['adapter_sha256'][:8], ' '.join(s['name'] for s in m['sets']))
