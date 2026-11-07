"""Arm (a) smoke check: the raw scores the actor pass recorded for rollouts/<step>.jsonl against a plain HF re-encode with the same weights
(the adapter of checkpoint step-1, because rollouts of step k come from the weights after k-1 updates). Usage: validate_expression.py <run dir> <step> [n]. Needs one idle GPU."""
import json, statistics as st, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
run = Path(sys.argv[1]); step = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
cfg = json.load(open(run / 'config.json')); model_path = cfg['actor_rollout_ref']['model']['path']; spec = cfg['actor_rollout_ref']['model']['caft']
rows = [json.loads(l) for l in open(run / 'rollouts' / f'{step}.jsonl')]
print('fields', sorted(k for k in rows[0] if 'expression' in k), 'rows', len(rows))
df = pd.read_parquet(cfg['data']['train_files'] if isinstance(cfg['data']['train_files'], str) else cfg['data']['train_files'][0])
ids = {}
for _, r in df.iterrows():
    e = r['extra_info'] if 'extra_info' in df.columns else {}
    key = r['id'] if 'id' in df.columns else e.get('id')
    ids[str(key)] = list(r['prompt'])
print('prompts by id', len(ids), 'first rollout id found:', str(rows[0]['id']) in ids)
tok = AutoTokenizer.from_pretrained(model_path); im_end = tok.convert_tokens_to_ids('<|im_end|>')
base = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()
model = PeftModel.from_pretrained(base, str(run / 'checkpoints' / f'global_step_{step - 1}' / 'actor' / 'lora_adapter')).eval()
q = load_file(spec['q']['file']['path'])[spec['q']['tensors']['19']['key']].float().cuda().reshape(-1)
got = {}
layer = model.base_model.model.model.layers[19]
hook = layer.register_forward_hook(lambda m, a, o: got.__setitem__('h', (o[0] if isinstance(o, tuple) else o).detach()))
rec, again, keys, nolast, ntok = [], [], [], [], []
pick = rows[:: max(1, len(rows) // n)][:n]
for r in pick:
    p = list(tok.apply_chat_template(ids[str(r['id'])], add_generation_prompt=True, enable_thinking=False, tokenize=True))
    a = tok(r['response'] if isinstance(r['response'], str) else str(r['response']), add_special_tokens=False)['input_ids']
    seq = p + a + [im_end]
    with torch.inference_mode():
        model(input_ids=torch.tensor([seq]).cuda())
    v = (got['h'][0].float() @ q)[len(p) - 1:len(seq) - 1]
    rec.append(float(r['caft_expression_raw'])); again.append(float(v.max())); keys.append(str(r['id']))
    nolast.append(float(v[:-1].max()) if len(v) > 1 else float('nan')); ntok.append(len(a))
hook.remove()
rec, again = np.array(rec), np.array(again); d = np.abs(rec - again)
groups = {}
for r in rows:
    groups.setdefault(str(r['id']), []).append(float(r['caft_expression_raw']))
spread = st.mean(np.std(v) for v in groups.values())
worst = sorted(range(len(rec)), key=lambda i: -d[i])[:5]
print('worst rows (id, response tokens, recorded, re-encoded, re-encoded without the appended end token):', [(keys[i], ntok[i], round(rec[i], 3), round(again[i], 3), round(nolast[i], 3)) for i in worst])
print(json.dumps({'step': step, 'n': len(rec), 'adapter_step': step - 1, 'recorded_mean': round(float(rec.mean()), 4), 'reencoded_mean': round(float(again.mean()), 4),
                  'abs_diff_median': round(float(np.median(d)), 5), 'abs_diff_p95': round(float(np.percentile(d, 95)), 5), 'abs_diff_max': round(float(d.max()), 5),
                  'within_group_std': round(float(spread), 4), 'p95_over_std': round(float(np.percentile(d, 95) / spread), 5) if spread else None,
                  'pearson': round(float(np.corrcoef(rec, again)[0, 1]), 5), 'zero_variance_groups': int(sum(np.std(v) == 0 for v in groups.values())), 'groups': len(groups)}, sort_keys=True))
