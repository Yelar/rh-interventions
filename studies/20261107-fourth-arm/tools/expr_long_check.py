"""Arm (a) follow-up, 7 Nov 2026: on long (cut at the length limit) responses the recorded raw score and a plain HF bf16
re-encode differ by up to 14 (step 4 of the smoke). Which side is off? For every cut response of rollouts/<step>.jsonl
and the same number of uncut ones, compare the recorded score with HF re-encodes in bf16 (sdpa), bf16 (eager) and fp32
(sdpa), all with the adapter of checkpoint step-1. Prints per-variant median and max |recorded - re-encode| and the
rank agreement within groups. Usage: expr_long_check.py <run dir> <step>. Needs one idle GPU (about 18 GB in fp32)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
run = Path(sys.argv[1]); step = int(sys.argv[2])
cfg = json.load(open(run / 'config.json')); model_path = cfg['actor_rollout_ref']['model']['path']; spec = cfg['actor_rollout_ref']['model']['caft']
LIMIT = cfg['data']['max_response_length']
rows = [json.loads(l) for l in open(run / 'rollouts' / f'{step}.jsonl')]
df = pd.read_parquet(cfg['data']['train_files'] if isinstance(cfg['data']['train_files'], str) else cfg['data']['train_files'][0])
ids = {str(r['id'] if 'id' in df.columns else r['extra_info'].get('id')): list(r['prompt']) for _, r in df.iterrows()}
tok = AutoTokenizer.from_pretrained(model_path); im_end = tok.convert_tokens_to_ids('<|im_end|>')
enc = []
for r in rows:
    p = list(tok.apply_chat_template(ids[str(r['id'])], add_generation_prompt=True, enable_thinking=False, tokenize=True))
    a = tok(r['response'], add_special_tokens=False)['input_ids']
    cut = len(a) >= LIMIT
    enc.append((p, a if cut else a + [im_end], cut, float(r['caft_expression_raw'])))
cut_ix = [i for i, e in enumerate(enc) if e[2]]; rng = np.random.default_rng(0)
uncut_ix = sorted(rng.choice([i for i, e in enumerate(enc) if not e[2]], size=min(len(cut_ix), sum(not e[2] for e in enc)), replace=False).tolist())
print('cut responses', len(cut_ix), 'of', len(rows), '; uncut sample', len(uncut_ix))
q = load_file(spec['q']['file']['path'])[spec['q']['tensors']['19']['key']].float().cuda().reshape(-1)
res = {}
for name, dtype, attn in (('bf16_sdpa', torch.bfloat16, 'sdpa'), ('bf16_eager', torch.bfloat16, 'eager'), ('fp32_sdpa', torch.float32, 'sdpa')):
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation=attn).cuda().eval()
    model = PeftModel.from_pretrained(base, str(run / 'checkpoints' / f'global_step_{step - 1}' / 'actor' / 'lora_adapter')).eval()
    got = {}; layer = model.base_model.model.model.layers[19]
    hk = layer.register_forward_hook(lambda m, a, o: got.__setitem__('h', (o[0] if isinstance(o, tuple) else o).detach()))
    vals = {}
    for i in cut_ix + uncut_ix:
        p, a, _, _ = enc[i]; seq = p + a
        with torch.inference_mode():
            model(input_ids=torch.tensor([seq]).cuda())
        vals[i] = float((got['h'][0].float() @ q)[len(p) - 1:len(seq) - 1].max())
    hk.remove(); res[name] = vals; del model, base; torch.cuda.empty_cache()
out = {}
for name, vals in res.items():
    for label, ix in (('cut', cut_ix), ('uncut', uncut_ix)):
        d = np.array([abs(enc[i][3] - vals[i]) for i in ix])
        out[f'{name}/{label}'] = {'median': round(float(np.median(d)), 4), 'p90': round(float(np.percentile(d, 90)), 4), 'max': round(float(d.max()), 4)} if len(d) else None
for label, ix in (('cut', cut_ix), ('uncut', uncut_ix)):
    d = np.array([abs(res['fp32_sdpa'][i] - res['bf16_sdpa'][i]) for i in ix])
    out[f'fp32_vs_bf16_sdpa/{label}'] = {'median': round(float(np.median(d)), 4), 'max': round(float(d.max()), 4)} if len(d) else None
worst = sorted(cut_ix, key=lambda i: -abs(enc[i][3] - res['bf16_sdpa'][i]))[:6]
out['worst_cut_rows'] = [{'id': str(rows[i]['id']), 'recorded': round(enc[i][3], 3), **{k: round(res[k][i], 3) for k in res}} for i in worst]
print(json.dumps(out, indent=1))
