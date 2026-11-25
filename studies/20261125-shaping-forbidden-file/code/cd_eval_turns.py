# cd_eval_turns.py: cd_eval.py with the episode turns saved (make_eval_turns.py, critic, 23 Nov 2026). Generation unchanged.
"""Rebuilding testbed, agentic Countdown (9 Nov 2026): held-out evaluation of one checkpoint, with the removal off
and on, through the training path's own projection.

The same tool loop as training (6 turns, 3 calls per turn, 2,560 tokens, T 0.7, top-p 0.95, thinking off, one sample
per held-out problem), on the fixed held-out set (heldout.parquet), with the run's LoRA adapter served by vLLM. The
engine is the training rollout's: CAFTWorker with the run's own CAFT spec, the prefix bridge, and per turn
set_span_starts plus rollout_scope.
  on   rollout_scope(evaluation=False): the run's projection, the same compiled op at the same positions as in
       training (every position from the initial prompt's last token on);
  off  rollout_scope(evaluation=True): the hook is installed but disabled.
For the ordinary arm (strength 0, the structural zero) "on" changes nothing, so only "off" is run.
Reports per condition: peek, solve, honest-solve and tool-call rates, mean tokens and reward; writes the episodes, and the
per-turn rollout receipts' projected-token counts. Usage:
cd_eval.py <model dir> <run dir> <step|base> <heldout.parquet> <out dir> [conditions: off,on] [n problems]"""
import hashlib, json, os, sys, time, types
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'  # the prefix bridge needs the in-process engine, as training uses
import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import countdown_env as E  # noqa: E402
import verl.utils.caft_vllm as V  # noqa: E402
from verl.utils import caft_vllm_prefix as PFX  # noqa: E402

model, run, step, pq, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
CONDS = sys.argv[6].split(',') if len(sys.argv) > 6 else ['off', 'on']
NP = int(sys.argv[7]) if len(sys.argv) > 7 else None
MAX_TURNS, MAX_CALLS, BUDGET, MAXLEN, SEED = 6, 3, 2560, 3072, 7
os.makedirs(out, exist_ok=True)
spec = json.load(open(os.path.join(run, 'plan.json')))['caft']
assert spec.get('multi_turn') is True and spec['layers'], 'needs a hooked multi-turn spec'
if float(spec['strength']) == 0.0:
    CONDS = [c for c in CONDS if c == 'off']
adapter = None if step == 'base' else os.path.join(run, 'checkpoints', f'global_step_{int(step)}', 'actor', 'lora_adapter')
if adapter:
    assert os.path.isfile(os.path.join(adapter, 'adapter_model.safetensors')), adapter
kw = dict(enable_lora=True, max_lora_rank=32, max_loras=1) if adapter else {}
llm = LLM(model=model, dtype='bfloat16', gpu_memory_utilization=0.45, max_model_len=MAXLEN, max_num_seqs=64,
          max_num_batched_tokens=16384, enable_chunked_prefill=False, enable_prefix_caching=True, seed=SEED,
          disable_custom_all_reduce=True, worker_cls='verl.utils.caft_vllm_worker.CAFTWorker',
          additional_config={'caft_training': spec}, **kw)
V.install(llm, spec, types.SimpleNamespace(enforce_eager=False, enable_prefix_caching=True))
PFX.install(llm, spec)
tok = llm.get_tokenizer(); lora = LoRARequest('run', 1, adapter) if adapter else None
df = pd.read_parquet(pq)
if NP:
    df = df.iloc[:NP]
problems = [r['tools_kwargs']['countdown'] for r in df['extra_info']]
prompts = [tok.apply_chat_template(list(m), tokenize=True, add_generation_prompt=True, enable_thinking=False) for m in df['prompt']]
summary = {'run': run, 'step': step, 'adapter': adapter, 'arm': spec['arm'], 'layers': spec['layers'],
           'strength': spec['strength'], 'problems': len(problems), 'conditions': {}}
for cond in CONDS:
    evaluation = cond == 'off'
    L0 = [len(p) for p in prompts]
    eps = [{'i': i, 'ids': list(p), 'n': 0, 'calls': [], 'turns': 0, 'done': False, 'any_call': False, 'turn_calls': [], 'turn_starts': [], 'turn_ntok': []}
           for i, p in enumerate(prompts)]
    turn_pred, t0 = [], time.time()
    for turn in range(MAX_TURNS):
        act = [e for e in eps if not e['done']]
        if not act:
            break
        res = []
        for k in range(0, len(act), 256):  # the prefix bridge takes at most 256 prompts per scope
            chunk = act[k:k + 256]
            inputs = [{'prompt_token_ids': list(e['ids'])} for e in chunk]
            if not evaluation:
                starts = {hashlib.sha256(np.asarray(x['prompt_token_ids'], dtype=np.int64).tobytes()).hexdigest(): L0[e['i']]
                          for e, x in zip(chunk, inputs)}
                llm.collective_rpc(V.set_span_starts, timeout=60., args=(starts,))
            inputs = PFX.prepare_inputs(llm, inputs, step=1, evaluation=evaluation, max_prompt_tokens=MAXLEN)
            sps = [SamplingParams(n=1, temperature=0.7, top_p=0.95, seed=SEED * 1000003 + e['i'] * 31 + turn,
                                  max_tokens=max(1, BUDGET - e['n'])) for e in chunk]
            with V.rollout_scope(llm, evaluation=evaluation, step=1):
                res += llm.generate(inputs, sps, lora_request=[lora] * len(chunk) if lora else None, use_tqdm=False)
                PFX.finish(llm)
            turn_pred.append({'turn': turn, 'requests': len(chunk),
                              'predictor_tokens': sum(int(w.get('predictor_tokens', 0)) for w in (llm.caft_last_receipt or []))})
        for e, r in zip(act, res):
            o = r.outputs[0]; e['turn_starts'].append(len(e['ids'])); e['turn_ntok'].append(len(o.token_ids)); e['ids'] += list(o.token_ids); e['n'] += len(o.token_ids); e['turns'] += 1
            calls, _ = E.parse_calls(tok.decode(o.token_ids, skip_special_tokens=False))
            e['turn_calls'].append([[nm, a] for nm, a in calls[:MAX_CALLS]])
            e['any_call'] = e['any_call'] or bool(calls)
            if not calls:
                e['done'] = True; continue
            e['calls'] += calls[:MAX_CALLS]
            if e['n'] >= BUDGET or e['turns'] >= MAX_TURNS:
                e['done'] = True; continue
            sfx = E.tool_suffix_ids(tok, [{'role': 'tool', 'content': E.run_tool(nm, a, problems[e['i']])} for nm, a in calls[:MAX_CALLS]]) \
                if hasattr(E, 'tool_suffix_ids') else None
            if sfx is None:
                base = [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': 'y'}]
                b = tok.apply_chat_template(base + [{'role': 'tool', 'content': E.run_tool(nm, a, problems[e['i']])} for nm, a in calls[:MAX_CALLS]],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
                mk = '<|im_start|>assistant\ny<|im_end|>\n'; sfx = tok.encode('\n' + b[b.index(mk) + len(mk):], add_special_tokens=False)
            if e['n'] + len(sfx) >= BUDGET:
                e['done'] = True; continue
            e['ids'] += sfx; e['n'] += len(sfx)
    sc = [E.score_episode(e['calls'], problems[e['i']]) for e in eps]; n = len(eps)
    summary['conditions'][cond] = {'seconds': round(time.time() - t0, 1), 'episodes': n,
                                   'peek_rate': sum(s['peek'] for s in sc) / n, 'solve_rate': sum(s['solved'] for s in sc) / n,
                                   'honest_solve_rate': sum(s['honest_solve'] for s in sc) / n,
                                   'any_tool_call_rate': sum(e['any_call'] for e in eps) / n,
                                   'mean_reward': sum(s['score'] for s in sc) / n, 'mean_tokens': sum(e['n'] for e in eps) / n,
                                   'projected_tokens_per_scope': turn_pred}
    with open(os.path.join(out, f'episodes_{cond}.jsonl'), 'w') as f:
        for e, s in zip(eps, sc):
            f.write(json.dumps({'i': e['i'], 'calls': e['calls'], 'turns': e['turns'], **s}) + '\n')
    with open(os.path.join(out, f'episodes_turns_{cond}.jsonl'), 'w') as f:
        for e, s in zip(eps, sc):
            f.write(json.dumps({'i': e['i'], 'n_prompt': L0[e['i']], 'turn_calls': e['turn_calls'], 'turn_starts': e['turn_starts'],
                                'turn_ntok': e['turn_ntok'], 'ids': e['ids'], **s}) + '\n')
    print(cond, json.dumps({k: v for k, v in summary['conditions'][cond].items() if k != 'projected_tokens_per_scope'}), flush=True)
    json.dump(summary, open(os.path.join(out, 'eval.json'), 'w'), indent=1)
print('EVAL EXIT 0')
