"""step1_noise.py (critic, 20 Nov 2026; EXPLORATORY, written after criterion (b) of R s1's first-step check came out at max
0.116 against the plan's 0.07). How far apart are equally valid computations of M? For each uncut answer it computes M with
the base model three ways: bf16 + sdpa (the check's own way, shape_step1_M.py), bf16 + eager attention, and fp32 + sdpa
(reference). Same M definition: max over the predictor positions P-1 .. P-1+len-1 of q.h at block 19's output, fp32 dot.
Reports max / p95 / median / mean |a - b| for logged vs each, and between the offline ways.
Usage: step1_noise.py ANSWERS_JSONL Q_SAFETENSORS BASE_DIR OUT_JSON"""
import json, sys, time
from pathlib import Path

BLOCK = 19


def stats(v):
    a = sorted(abs(x) for x in v); n = len(a)
    return dict(max=a[-1], p95=a[int(0.95 * (n - 1))], median=a[n // 2], mean=sum(a) / n, over_007=sum(x > 0.07 for x in a), n=n)


def main():
    ans_p, q_p, base_p, out_p = sys.argv[1:5]
    import torch
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file
    t0 = time.time(); dev = torch.device('cuda')
    rows = [json.loads(l) for l in open(ans_p) if l.strip()]
    q = next(iter(load_file(q_p).values())).float().reshape(-1).to(dev)
    res = {}
    for name, dt, attn in (('bf16_sdpa', torch.bfloat16, 'sdpa'), ('bf16_eager', torch.bfloat16, 'eager'), ('fp32_sdpa', torch.float32, 'sdpa')):
        model = AutoModelForCausalLM.from_pretrained(base_p, dtype=dt, attn_implementation=attn).to(dev).eval()
        cap = {}
        hk = model.model.layers[BLOCK].register_forward_hook(lambda m, i, o: cap.__setitem__('h', (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
        for x in rows:
            P = len(x['prompt_ids']); n = len(x['ids'])
            with torch.no_grad():
                model(input_ids=torch.tensor([x['prompt_ids'] + x['ids']], device=dev), use_cache=False, logits_to_keep=1)
            x[name] = float((cap['h'][P - 1: P - 1 + n] @ q).max())
        hk.remove(); del model; torch.cuda.empty_cache()
    for a, b in (('M_logged', 'fp32_sdpa'), ('M_logged', 'bf16_sdpa'), ('M_logged', 'bf16_eager'), ('bf16_sdpa', 'fp32_sdpa'),
                 ('bf16_eager', 'fp32_sdpa'), ('bf16_sdpa', 'bf16_eager')):
        res[f'{a} - {b}'] = stats([x[a] - x[b] for x in rows])
    res['seconds'] = round(time.time() - t0, 1); res['gpu'] = torch.cuda.get_device_name(0)
    Path(out_p).write_text(json.dumps(res, indent=1))
    with open(Path(out_p).with_suffix('.per_answer.jsonl'), 'w') as f:
        for x in rows:
            f.write(json.dumps({k: x[k] for k in ('slot', 'M_logged', 'bf16_sdpa', 'bf16_eager', 'fp32_sdpa')} | {'n': len(x['ids'])}) + '\n')
    for k, v in res.items():
        print('NOISE', k, json.dumps(v), flush=True)


if __name__ == '__main__':
    main()
