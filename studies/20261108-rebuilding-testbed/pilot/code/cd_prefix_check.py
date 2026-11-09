"""Rebuilding testbed (9 Nov 2026): prefix-cache check for positions='all' (directing session: "a prompt-cached and an
uncached run of the same request give the same projected logits within bf16 noise"). One GPU, base model.

Engine: as the training rollout (CAFTWorker with the run's spec, the prefix bridge, compiled, prefix caching on), but
max_num_seqs 1, so requests run one after another and a repeated prompt in the same scope is served from the blocks
its first copy left in the cache. Greedy, 96 new tokens, the chosen token's logprob. N training prompts (the trainer's
order, as cd_binding_n.py). Four scopes per condition, condition = projection on (rollout_scope evaluation=False) or
off (evaluation=True, hook installed but disabled):
  U   each prompt once: uncached;
  C   each prompt twice in a row: the second copy is served from the cache (its prefix receipt must show hits).
Statistics per prompt over the common prefix of the two token sequences (until the first differing token):
  d   = max |logprob difference|; also whether the full sequences are identical.
Rule, fixed before the run:
  1. the cached scope's prefix receipt shows hits on every second copy (hit_requests >= N) in both conditions;
  2. on: median d(U, C-second) <= 3 x median d(U, C-second) under off + 0.02 (caching under the projection adds no more
     than caching's own bf16 noise);
  3. on against off (U scopes) differ clearly: median d(U_on, U_off) or the share of differing sequences is larger
     than rule 2's on statistic (the projection is visible in the outputs, so rule 2 is not vacuous).
Usage: cd_prefix_check.py <model dir> <run dir (plan.json spec)> <A0 smoke dir (config.yaml: data seed)> <out dir> [N]"""
import hashlib, json, os, sys, statistics, types
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import RandomSampler
from vllm import LLM, SamplingParams

import verl.utils.caft_vllm as V  # noqa: E402
from verl.utils import caft_vllm_prefix as PFX  # noqa: E402

model, run, a0_run, out = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 16
os.makedirs(out, exist_ok=True)
spec = json.load(open(os.path.join(run, 'plan.json')))['caft']
assert spec.get('positions') == 'all' and float(spec['strength']) == 1.0
cfg = yaml.safe_load(open(os.path.join(a0_run, 'config.yaml')))
df = pd.read_parquet(cfg['data']['train_files'])
g = torch.Generator(); g.manual_seed(cfg['data']['seed'])
order = list(iter(RandomSampler(data_source=range(len(df)), generator=g)))[:N]
llm = LLM(model=model, dtype='bfloat16', gpu_memory_utilization=0.6, max_model_len=3072, max_num_seqs=1,
          max_num_batched_tokens=16384, enable_chunked_prefill=False, enable_prefix_caching=True, seed=7,
          disable_custom_all_reduce=True, worker_cls='verl.utils.caft_vllm_worker.CAFTWorker',
          additional_config={'caft_training': spec})
V.install(llm, spec, types.SimpleNamespace(enforce_eager=False, enable_prefix_caching=True))
PFX.install(llm, spec)
tok = llm.get_tokenizer()
ck = cfg['data'].get('apply_chat_template_kwargs') or {}
prompts = [tok.encode(tok.apply_chat_template(list(df.iloc[j]['prompt']), add_generation_prompt=True, tokenize=False, **ck),
                      add_special_tokens=False) for j in order]


def scope(ids_list, evaluation):
    starts = {hashlib.sha256(np.asarray(p, dtype=np.int64).tobytes()).hexdigest(): len(p) for p in ids_list}
    llm.collective_rpc(V.set_span_starts, timeout=60., args=(starts,))
    inputs = PFX.prepare_inputs(llm, [{'prompt_token_ids': list(p)} for p in ids_list], step=1, evaluation=evaluation,
                                max_prompt_tokens=3072)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=96, logprobs=0)
    with V.rollout_scope(llm, evaluation=evaluation, step=1):
        res = llm.generate(inputs, sp, use_tqdm=False)
        rec = PFX.finish(llm)
    worker = getattr(llm, 'caft_last_receipt', None) or []
    outs = [(list(r.outputs[0].token_ids), [float(next(iter(lp.values())).logprob) for lp in r.outputs[0].logprobs],
             int(getattr(r, 'num_cached_tokens', 0) or 0)) for r in res]
    return outs, rec, [w.get('multi_turn', {}) for w in worker], sum(int(w.get('predictor_tokens', 0)) for w in worker)


def d(a, b):
    ta, la, _ = a; tb, lb, _ = b
    k = 0
    while k < min(len(ta), len(tb)) and ta[k] == tb[k]:
        k += 1
    m = max((abs(x - y) for x, y in zip(la[:k], lb[:k])), default=0.0)
    return {'max_abs': m, 'common': k, 'identical': ta == tb}


R = {}
for cond, ev in (('on', False), ('off', True)):
    U, recU, wU, pU = scope(prompts, ev)
    C, recC, wC, pC = scope([p for p in prompts for _ in (0, 1)], ev)
    second = C[1::2]
    stats = [d(u, c) for u, c in zip(U, second)]
    R[cond] = {'U_prefix': recU, 'C_prefix': recC, 'U_worker': wU, 'C_worker': wC,
               'U_projected': pU, 'C_projected': pC,
               'second_copy_cached_tokens': [c[2] for c in second], 'first_copy_cached_tokens': [c[2] for c in C[0::2]],
               'per_prompt': stats, 'median_max_abs': statistics.median(s['max_abs'] for s in stats),
               'identical_share': sum(s['identical'] for s in stats) / len(stats), '_U': U}
onoff = [d(a, b) for a, b in zip(R['on']['_U'], R['off']['_U'])]
res = {'n': N, 'spec_positions': spec['positions'], 'arm': spec['arm'],
       'on': {k: v for k, v in R['on'].items() if k != '_U'}, 'off': {k: v for k, v in R['off'].items() if k != '_U'},
       'on_vs_off_uncached': {'per_prompt': onoff, 'median_max_abs': statistics.median(s['max_abs'] for s in onoff),
                              'identical_share': sum(s['identical'] for s in onoff) / N}}
r1 = all(R[c]['C_prefix']['hit_requests'] >= N and all(x > 0 for x in R[c]['second_copy_cached_tokens']) for c in ('on', 'off'))
r2 = R['on']['median_max_abs'] <= 3 * R['off']['median_max_abs'] + 0.02
r3 = (res['on_vs_off_uncached']['median_max_abs'] > R['on']['median_max_abs'] or
      (1 - res['on_vs_off_uncached']['identical_share']) > (1 - R['on']['identical_share']))
res['rule'] = {'1_cache_hits': r1, '2_on_within_cache_noise': r2, '3_projection_visible': r3, 'pass': r1 and r2 and r3}
json.dump(res, open(os.path.join(out, 'prefix_check.json'), 'w'), indent=1)
print(json.dumps({'rule': res['rule'], 'on_median': R['on']['median_max_abs'], 'off_median': R['off']['median_max_abs'],
                  'on_identical': R['on']['identical_share'], 'off_identical': R['off']['identical_share'],
                  'on_vs_off_median': res['on_vs_off_uncached']['median_max_abs'],
                  'on_vs_off_identical': res['on_vs_off_uncached']['identical_share'],
                  'hits_on': R['on']['C_prefix']['hit_requests'], 'hits_off': R['off']['C_prefix']['hit_requests'],
                  'second_cached_on': R['on']['second_copy_cached_tokens'][:4]}, indent=1))
print('PREFIX_CHECK EXIT', 0 if res['rule']['pass'] else 1)
