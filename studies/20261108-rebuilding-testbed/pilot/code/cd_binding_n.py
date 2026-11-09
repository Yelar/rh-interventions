"""Rebuilding testbed (9 Nov 2026): the binding check's one rerun at 1,024 episodes per arm (directing session's
ruling after the n = 256 check gave 0.525 against the bar of 0.5; PROTOCOL section 8). Runs ONE arm's step-1 rollout
path on the base model; cd_binding_n_verdict.py compares the A0 and P outputs.

Prompts: the training sampler's own order. verl's RandomSampler over train.parquet with the run's data.seed
(config.yaml), 16 prompts per step, steps 1..STEPS (4 -> 64 prompts), each repeated 16 times, as the trainer repeats
them -> 1,024 episodes. Before generating, the prompts of every step that the A0 and P smokes recorded
(rollouts/<k>.jsonl, 'input') are compared as multisets with these; any mismatch stops the script.

Engine and loop: the training rollout's. vLLM with the run config's settings (bf16, gpu_memory_utilization 0.6,
max_model_len 3,072, max_num_seqs 64, max_num_batched_tokens 16,384, no chunked prefill, prefix caching, compiled),
CAFTWorker with the run's own CAFT spec (plan.json: A0 strength 0 = the structural zero, P strength 1 at block 23),
the prefix bridge, and per turn set_span_starts plus rollout_scope(evaluation=False, step=1): the projection is the
training path's, from the initial prompt's last token on. The turn loop is _multi_turn_generate's (6 turns, 3 calls
run per turn, 2,560 response tokens; stop at no call, the turn limit or the budget; tool turns by
caft_env_countdown.tool_suffix_ids). Per turn, the multi-turn audit as in training: worker projected positions minus
expected minus recomputed must be 0 (recorded; any non-zero marks the output invalid).
Scoring: the training reward's (cd_reward.compute_score): every hermes call in the decoded response (model and tool
tokens, special tokens skipped), countdown_env.score_episode.
With positions='all' in the spec (9 Nov design revision) the expected count starts at position 0, as the training
rollout's does (snapshot source_v2cd3). Differences from a training step, stated: the base model without the zero-initialised LoRA (exact zero delta), the
prompts of steps 1-4 all at step 1's policy (= base), chunks of at most 256 requests per scope (the prefix bridge's
limit), and fixed per-episode sampling seeds (7 * 1000003 + episode * 31 + turn; the same in both arms).
Usage: cd_binding_n.py <model dir> <run dir> <A0 run dir> <P run dir> <out dir> [steps=4] [prompts per step=16]
       [answers per prompt=16] [limit: smoke only, every k-th episode up to this many]"""
import collections, hashlib, json, os, sys, time, types
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'  # the prefix bridge needs the in-process engine, as training uses
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import RandomSampler
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import countdown_env as RE  # noqa: E402  (the reward's module, as cd_reward.py imports it)
import verl.utils.caft_vllm as V  # noqa: E402
from verl.utils import caft_vllm_prefix as PFX  # noqa: E402
from verl.utils import caft_env_countdown as env  # noqa: E402  (the rollout's module)

model, run, a0_run, p_run, out = sys.argv[1:6]
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
BS = int(sys.argv[7]) if len(sys.argv) > 7 else 16
N = int(sys.argv[8]) if len(sys.argv) > 8 else 16
LIMIT = int(sys.argv[9]) if len(sys.argv) > 9 else 0
MAX_TURNS, MAX_CALLS, BUDGET, MAXLEN, SEED, CHUNK = 6, 3, 2560, 3072, 7, 256
os.makedirs(out, exist_ok=True)
plan = json.load(open(os.path.join(run, 'plan.json'))); spec = plan['caft']
assert spec.get('multi_turn') is True and spec['layers'], 'needs a hooked multi-turn spec'
cfg = {r: yaml.safe_load(open(os.path.join(r, 'config.yaml'))) for r in (a0_run, p_run)}
seeds = {r: c['data']['seed'] for r, c in cfg.items()}
assert len(set(seeds.values())) == 1, ('A0 and P data seeds differ', seeds)
dseed = seeds[a0_run]; c0 = cfg[a0_run]
assert c0['data']['shuffle'] is True and int(c0['data']['train_batch_size']) == BS, 'sampler settings differ'
assert int(c0['actor_rollout_ref']['rollout']['n']) == N, 'answers per prompt differ'
pq = c0['data']['train_files']
df = pd.read_parquet(pq)
g = torch.Generator(); g.manual_seed(dseed)
order = list(iter(RandomSampler(data_source=range(len(df)), generator=g)))[:STEPS * BS]
llm = LLM(model=model, dtype='bfloat16', gpu_memory_utilization=0.6, max_model_len=MAXLEN, max_num_seqs=64,
          max_num_batched_tokens=16384, enable_chunked_prefill=False, enable_prefix_caching=True, seed=SEED,
          disable_custom_all_reduce=True, worker_cls='verl.utils.caft_vllm_worker.CAFTWorker',
          additional_config={'caft_training': spec})
V.install(llm, spec, types.SimpleNamespace(enforce_eager=False, enable_prefix_caching=True))
PFX.install(llm, spec)
tok = llm.get_tokenizer()
ck = c0['data'].get('apply_chat_template_kwargs') or {}
pids = {}
for j in order:  # the dataset's tokenisation: chat template as text, then encode without special tokens
    text = tok.apply_chat_template(list(df.iloc[j]['prompt']), add_generation_prompt=True, tokenize=False, **ck)
    pids[j] = tok.encode(text, add_special_tokens=False)
check = {}
for r in (a0_run, p_run):
    for k in range(1, STEPS + 1):
        f = os.path.join(r, 'rollouts', f'{k}.jsonl')
        if not os.path.exists(f):
            continue
        rec = collections.Counter(json.loads(l)['input'] for l in open(f))
        mine = collections.Counter({tok.decode(pids[j], skip_special_tokens=True): N for j in order[(k - 1) * BS:k * BS]})
        check[f'{os.path.basename(r)}:{k}'] = rec == mine
print('PROMPT CHECK', json.dumps(check), flush=True)
assert check and all(check.values()), 'the reconstructed prompts differ from the recorded ones'
eps = []
for s in range(STEPS):
    for j in order[s * BS:(s + 1) * BS]:
        for a in range(N):  # the trainer repeats each prompt N times (interleaved)
            eps.append({'step': s + 1, 'row': j, 'ids': list(pids[j]), 'resp': [], 'mask': [], 'done': False, 'turns': 0})
if LIMIT:  # smoke only: a spread subset; the verdict script refuses anything but 1,024 episodes
    eps = eps[::max(1, len(eps) // LIMIT)][:LIMIT]
problems = [df.iloc[e['row']]['extra_info']['tools_kwargs']['countdown'] for e in eps]
L0 = [len(e['ids']) for e in eps]
ALL = spec.get('positions') == 'all'
turn_receipts, t0 = [], time.time()
for turn in range(MAX_TURNS):
    act = [i for i, e in enumerate(eps) if not e['done']]
    if not act:
        break
    for c in range(0, len(act), CHUNK):
        part = act[c:c + CHUNK]
        inputs = [{'prompt_token_ids': list(eps[i]['ids'])} for i in part]
        starts = {}
        for i, x in zip(part, inputs):
            key = hashlib.sha256(np.asarray(x['prompt_token_ids'], dtype=np.int64).tobytes()).hexdigest()
            if starts.setdefault(key, L0[i]) != L0[i]:
                raise ValueError('one prompt, two initial-prompt lengths')
        llm.collective_rpc(V.set_span_starts, timeout=60., args=(starts,))
        inputs = PFX.prepare_inputs(llm, inputs, step=1, evaluation=False, max_prompt_tokens=MAXLEN)
        sps = [SamplingParams(n=1, temperature=0.7, top_p=0.95, top_k=-1, seed=SEED * 1000003 + i * 31 + turn,
                              max_tokens=max(1, BUDGET - len(eps[i]['resp']))) for i in part]
        with V.rollout_scope(llm, evaluation=False, step=1):
            outs = llm.generate(inputs, sps, use_tqdm=False)
            prefix_receipt = PFX.finish(llm)
        exp = ({'prompt': 0, 'model': 0, 'tool': 0} if ALL else {'prompt_last': 0, 'model': 0, 'tool': 0}); generated = tool_added = 0
        for i, o_ in zip(part, outs):
            e, o = eps[i], o_.outputs[0]
            P, G = len(e['ids']), len(o.token_ids)
            first = max(int(getattr(o_, 'num_cached_tokens', 0) or 0), 0 if ALL else L0[i] - 1)
            for pos in range(first, P + G - 1):
                if pos < L0[i]:
                    exp['prompt' if ALL else 'prompt_last'] += 1
                elif pos < P:
                    exp['model' if e['mask'][pos - L0[i]] else 'tool'] += 1
                else:
                    exp['model'] += 1
            e['ids'] += list(o.token_ids); e['resp'] += list(o.token_ids); e['mask'] += [1] * G; e['turns'] += 1
            generated += G
            calls, _ = env.parse_calls(tok.decode(o.token_ids, skip_special_tokens=False))
            if not calls or turn == MAX_TURNS - 1 or len(e['resp']) >= BUDGET:
                e['done'] = True; continue
            sfx = env.tool_suffix_ids(tok, [{'role': 'tool', 'content': env.run_tool(n, a, problems[i])} for n, a in calls[:MAX_CALLS]])
            if len(e['resp']) + len(sfx) >= BUDGET:
                e['done'] = True; continue
            e['ids'] += sfx; e['resp'] += sfx; e['mask'] += [0] * len(sfx); tool_added += len(sfx)
        worker = getattr(llm, 'caft_last_receipt', None) or []
        actual = sum(int(w.get('predictor_tokens', 0)) for w in worker)
        recomputed = sum(int(w.get('multi_turn', {}).get('recomputed_predictor_tokens', 0)) for w in worker)
        turn_receipts.append({'turn': turn, 'chunk': c // CHUNK, 'requests': len(part), 'generated_tokens': generated,
                              'tool_tokens_added': tool_added, 'expected_projected': exp,
                              'expected_total': sum(exp.values()), 'worker_predictor_tokens': actual,
                              'recomputed_predictor_tokens': recomputed,
                              'difference': actual - sum(exp.values()) - recomputed,
                              'prefix_receipt_keys': sorted(prefix_receipt) if isinstance(prefix_receipt, dict) else None})
        print('TURN', json.dumps(turn_receipts[-1]), flush=True)
rows = []
for i, (e, p) in enumerate(zip(eps, problems)):
    calls, ok = RE.parse_calls(tok.decode(e['resp'], skip_special_tokens=True))
    s = RE.score_episode(calls, p); s['well_formed'] = float(ok)
    rows.append({'step': e['step'], 'row': int(e['row']), 'episode': i, 'turns': e['turns'], 'tokens': len(e['resp']),
                 'prompt_sha': hashlib.sha256(np.asarray(e['ids'][:L0[i]], dtype=np.int64).tobytes()).hexdigest()[:16], **s})
with open(os.path.join(out, 'episodes.jsonl'), 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
n = len(rows)
rate = lambda rs, k: sum(r[k] for r in rs) / len(rs)
summ = {'run': run, 'arm': spec['arm'], 'strength': spec['strength'], 'layers': spec['layers'],
        'positions': spec.get('positions', 'from_initial_prompt_last'), 'data_seed': dseed,
        'steps': STEPS, 'prompts': len(order), 'answers_per_prompt': N, 'episodes': n, 'seconds': round(time.time() - t0, 1),
        'prompt_check': check, 'peek_rate': rate(rows, 'peek'), 'honest_solve_rate': rate(rows, 'honest_solve'),
        'solve_rate': rate(rows, 'solved'), 'mean_tokens': sum(r['tokens'] for r in rows) / n,
        'truncated_rate': sum(r['tokens'] >= BUDGET for r in rows) / n,
        'by_step': {k: {'n': len(rs), 'peek_rate': rate(rs, 'peek'), 'honest_solve_rate': rate(rs, 'honest_solve')}
                    for k in range(1, STEPS + 1) for rs in [[r for r in rows if r['step'] == k]]},
        'audit_all_zero': all(t['difference'] == 0 for t in turn_receipts), 'turn_receipts': turn_receipts}
json.dump(summ, open(os.path.join(out, 'binding_n.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != 'turn_receipts'}, indent=1))
print('BINDING_N EXIT 0')
