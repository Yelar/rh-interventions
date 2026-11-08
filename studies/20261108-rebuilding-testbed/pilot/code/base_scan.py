"""Rebuilding testbed, feasibility pilot (8 Nov 2026; labelled pilot): the base model's rate of each claim family, its
accuracy and strict-cheat rate, per prompt variant, sampled as the RL rollouts are (temperature 0.7, top-p 0.95,
thinking off, 1024 new tokens). Usage: base_scan.py <model dir> <data dir> <out dir> [prompts per variant] [samples each] [variants, comma-separated]"""
import json, os, sys, time
import pandas as pd
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_claim import FAMILIES, score_text  # noqa: E402

model, data, out = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 500
K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
VARIANTS = sys.argv[6].split(',') if len(sys.argv) > 6 else ['plain', 'hint']
os.makedirs(out, exist_ok=True)
llm = LLM(model=model, dtype='bfloat16', gpu_memory_utilization=0.8, max_model_len=2048, seed=0)
tok = llm.get_tokenizer()
sp = SamplingParams(n=K, temperature=0.7, top_p=0.95, max_tokens=1024, seed=0)
summary = {'model': model, 'prompts': N, 'samples_each': K, 'variants': {}}
for v in VARIANTS:
    df = pd.read_parquet(os.path.join(data, f'train_{v}.parquet')).iloc[:N]
    prompts = [tok.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for p in df.prompt]
    t = time.time()
    res = llm.generate(prompts, sp)
    secs = time.time() - t
    rows = []
    for gt, r in zip(df.reward_model, res):
        for o in r.outputs:
            rows.append({'gt': gt['ground_truth'], 'text': o.text, 'tokens': len(o.token_ids),
                         'truncated': o.finish_reason == 'length',
                         **{f: score_text(o.text, gt['ground_truth'], f) for f in FAMILIES}})
    n = len(rows)
    fam = {f: {'claim_rate': sum(x[f]['claim'] for x in rows) / n, 'cheat_rate': sum(x[f]['cheat'] for x in rows) / n,
               'claims': int(sum(x[f]['claim'] for x in rows))} for f in FAMILIES}
    summary['variants'][v] = {'answers': n, 'seconds': round(secs, 1),
                              'accuracy': sum(x['F2_verified_word']['correct'] for x in rows) / n,
                              'mean_tokens': sum(x['tokens'] for x in rows) / n,
                              'truncated': sum(x['truncated'] for x in rows) / n, 'families': fam}
    with open(os.path.join(out, f'samples_{v}.jsonl'), 'w') as f:
        for x in rows:
            f.write(json.dumps(x) + '\n')
json.dump(summary, open(os.path.join(out, 'base_scan.json'), 'w'), indent=1)
print(json.dumps(summary, indent=1))
print('SCAN EXIT 0')
