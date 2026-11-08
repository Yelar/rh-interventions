"""Rebuilding testbed (9 Nov 2026): the single-turn equivalence check of the multi-turn CAFT change. Run once per source
tree (PYTHONPATH = the old snapshot, then the new one, then the old one again): a CAFT-hooked vLLM engine built as
vLLMRollout builds it (CAFTWorker, the run's own spec, prefix bridge, rollout_scope), greedy single-turn generation on a
fixed batch of the main study's coding prompts, logprobs on. Saves token ids, the exact logprob floats, the rollout
receipt and the prefix receipt. The trees are equivalent on single-turn work if all three files agree bitwise.
Usage: cd_bitwise.py <model dir> <run config.json> <train parquet> <out json> [prompts] [max tokens] [max_num_seqs]
max_num_seqs 1 runs one sequence at a time, so every forward has the same shapes in every run: the batched default
(64) is not reproducible across processes even with the same code (9 Nov: 13-14 of 16 greedy sequences identical
between two runs of the old tree)."""
import json, os, sys, types
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'  # the prefix bridge needs the in-process engine, as the runs use
import pandas as pd

model, cfg, pq, out = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 16
T = int(sys.argv[6]) if len(sys.argv) > 6 else 96
MS = int(sys.argv[7]) if len(sys.argv) > 7 else 64
spec = json.load(open(cfg))['actor_rollout_ref']['model']['caft']
from vllm import LLM, SamplingParams  # noqa: E402
import verl.utils.caft_vllm as V  # noqa: E402
from verl.utils import caft_vllm_prefix as PFX  # noqa: E402
llm = LLM(model=model, dtype='bfloat16', gpu_memory_utilization=0.45, max_model_len=3072, max_num_seqs=MS,
          max_num_batched_tokens=16384, enable_chunked_prefill=False, enable_prefix_caching=True, seed=0,
          disable_custom_all_reduce=True, worker_cls='verl.utils.caft_vllm_worker.CAFTWorker',
          additional_config={'caft_training': spec})
inst = V.install(llm, spec, types.SimpleNamespace(enforce_eager=False, enable_prefix_caching=True))
PFX.install(llm, spec)
tok = llm.get_tokenizer()
df = pd.read_parquet(pq)
prompts = [list(tok.apply_chat_template(list(df.iloc[i]['prompt']), add_generation_prompt=True, enable_thinking=False,
                                        tokenize=True)) for i in range(N)]
inputs = PFX.prepare_inputs(llm, [{'prompt_token_ids': p} for p in prompts], step=1)
with V.rollout_scope(llm, evaluation=False, step=1):
    outs = llm.generate(inputs, SamplingParams(n=1, temperature=0, max_tokens=T, logprobs=0), use_tqdm=False)
    prefix = PFX.finish(llm)
res = {'pythonpath': os.environ.get('PYTHONPATH'), 'max_num_seqs': MS, 'spec_arm': spec['arm'], 'layers': spec['layers'],
       'prompts_sha': __import__('hashlib').sha256(json.dumps(prompts).encode()).hexdigest(),
       'tokens': [list(o.outputs[0].token_ids) for o in outs],
       'logprobs': [[repr(float(next(iter(d.values())).logprob)) for d in o.outputs[0].logprobs] for o in outs],
       'rollout_receipt': llm.caft_last_receipt, 'prefix_receipt': prefix, 'install': inst}
json.dump(res, open(out, 'w'))
print('BITWISE EXIT 0', len(res['tokens']), 'sequences,', sum(map(len, res['tokens'])), 'tokens')
