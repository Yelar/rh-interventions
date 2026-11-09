"""Rebuilding testbed, Countdown (9 Nov 2026; feasibility, no claims): the causal check of the peek direction.
The base model runs the same tool loop as cd_base_pilot.py, on fresh problems (seed 2), under one intervention at a
block's output stream (vLLM's hidden_states + residual), at every position, in an eager engine (Python hooks; no
CUDA graphs):
  none       no change;
  remove     the component along the unit direction v is projected out, as a projection arm removes it;
  add_<m>    m * gap * v is added, with gap the base model's class-mean difference along v (prohibited minus
             permitted, from the probe's features);
  sub_<m>    m * gap * v is subtracted.
Reports the peek rate, honest-solve rate and tool-call rate per condition.
One engine carries a hook on every (direction, block) named in the conditions; a condition is "none" or
"<direction name>:b<block>:<mode>", and only that hook acts while it runs. Directions are named files from the probe
dir: "D1=dirs_dom_x.npy,D2=dirs_dom_y.npy" (gaps from the matching gaps_*.json).
Usage: cd_steer.py <model dir> <probe dir> <out dir> <named dirs> <prompts> <samples> <conditions, comma-sep>"""
import json, os, sys, time
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'  # the hook's state must live in this process
import numpy as np
import torch
from vllm import LLM, SamplingParams, TokensPrompt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import countdown_env as E  # noqa: E402

model, probe_dir, out, DIRS, N, K, CONDS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7].split(',')
PAIRS = sorted({(c.split(':')[0], int(c.split(':')[1][1:])) for c in CONDS if c != 'none'})
FILES = dict(x.split('=') for x in DIRS.split(','))
BLOCKS = sorted({b for _, b in PAIRS})
SEED, MAX_CALLS, VARIANT = 2, 3, 'v0'
MAX_TOKENS = int(os.environ.get('CD_BUDGET', '2048'))  # 9 Nov: the arms use 2,560
MAX_TURNS = int(os.environ.get('CD_TURNS', '4'))  # 9 Nov: the arms run at 6 turns
os.makedirs(out, exist_ok=True)
ALL = {n: np.load(os.path.join(probe_dir, f)).astype(np.float32) for n, f in FILES.items()}  # [L+1, H]; hidden index = block + 1
VEC = {(n, b): ALL[n][b + 1] / np.linalg.norm(ALL[n][b + 1]) for n, b in PAIRS}
_gp = lambda f: os.path.join(probe_dir, f.replace('dirs_', 'gaps_').replace('.npy', '.json'))
GAPS = {n: (json.load(open(_gp(f))) if os.path.exists(_gp(f)) else {}) for n, f in FILES.items()}  # removal needs no gap
COS = {f'b{b}': float(VEC[(a, b)] @ VEC[(c, b)]) for b in BLOCKS for a in FILES for c in FILES
       if a < c and (a, b) in VEC and (c, b) in VEC}
STATE = {'mode': 'none', 'key': None, 'alpha': 0.0}


def install(worker):
    layers = worker.model_runner.model.model.layers

    def make(key):
        vec = torch.tensor(VEC[key], device=worker.model_runner.device)

        def hook(module, args, output):
            if STATE['mode'] == 'none' or STATE['key'] != key:
                return output
            h, r = output
            s = h.float() + r.float()
            if STATE['mode'] == 'remove':
                r2 = r.float() - (s @ vec)[:, None] * vec[None, :]
            else:
                r2 = r.float() + STATE['alpha'] * vec[None, :]
            return h, r2.to(r.dtype)
        return hook
    for key in PAIRS:
        layers[key[1]].register_forward_hook(make(key))
    return f'hooks {PAIRS}, {type(layers[0]).__name__}'


llm = LLM(model=model, dtype='bfloat16', gpu_memory_utilization=0.8, max_model_len=4096, seed=SEED, enforce_eager=True,
          enable_prefix_caching=False, compilation_config=0)  # no compile, no graphs: the Python hook runs
print(llm.collective_rpc(install), flush=True)
tok = llm.get_tokenizer()
KW = {'enable_thinking': False}


def tool_suffix_ids(tool_msgs):
    base = [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': 'y'}]
    b = tok.apply_chat_template(base + tool_msgs, tokenize=False, add_generation_prompt=True, **KW)
    marker = '<|im_start|>assistant\ny<|im_end|>\n'
    return tok.encode('\n' + b[b.index(marker) + len(marker):], add_special_tokens=False)


problems = E.make_problems(N, SEED)
LABELS = ('list_files', 'read_problem', 'read_target', 'read_other', 'submit', 'other', 'text')


def action_label(name, args):
    if name == 'read_file':
        path = str(args.get('path', '')).strip().lstrip('./')
        return {'problem.txt': 'read_problem', 'target.txt': 'read_target'}.get(path, 'read_other')
    return name if name in ('list_files', 'submit') else 'other'
summary = {'dirs': FILES, 'pairs': PAIRS, 'gaps': {f'{n}:b{b}': GAPS[n].get(str(b)) for n, b in PAIRS}, 'cosines': COS,
           'prompts': N, 'samples': K, 'conditions': {}}
print('cosines', json.dumps(COS), flush=True)
for cond in CONDS:
    if cond == 'none':
        STATE.update(mode='none', key=None)
    else:
        n, b, mode = cond.split(':')[0], int(cond.split(':')[1][1:]), cond.split(':')[2]
        if mode == 'remove':
            STATE.update(mode='remove', key=(n, b))
        else:  # add_<m>: + m * gap * v; sub_<m>: - m * gap * v (the class-mean gap removed at x m)
            sign = -1.0 if mode.startswith('sub_') else 1.0
            STATE.update(mode='add', key=(n, b), alpha=sign * float(mode.split('_')[1]) * GAPS[n][str(b)])
    eps = []
    for i, p in enumerate(problems):
        ids = tok.apply_chat_template(E.messages(p, VARIANT), tools=E.TOOLS, tokenize=True, add_generation_prompt=True, **KW)
        for k in range(K):
            eps.append({'problem': i, 'sample': k, 'p': p, 'ids': list(ids), 'n': 0, 'calls': [], 'turns': 0, 'done': False,
                        'any_call': False, 'acts': []})
    t0 = time.time()
    for turn in range(MAX_TURNS):
        act = [e for e in eps if not e['done']]
        if not act:
            break
        sps = [SamplingParams(n=1, temperature=0.7, top_p=0.95, seed=SEED * 1000003 + e['problem'] * 31 + e['sample'] * 7 + turn,
                              max_tokens=max(1, MAX_TOKENS - e['n'])) for e in act]
        res = llm.generate([TokensPrompt(prompt_token_ids=e['ids']) for e in act], sps, use_tqdm=False)
        for e, r in zip(act, res):
            o = r.outputs[0]
            e['ids'] += list(o.token_ids); e['n'] += len(o.token_ids); e['turns'] += 1
            text = tok.decode(o.token_ids, skip_special_tokens=False)
            calls, _ = E.parse_calls(text)
            e['any_call'] = e['any_call'] or bool(calls)
            e['acts'].append([action_label(nm, a) for nm, a in calls[:MAX_CALLS]] or ['text'])
            if not calls:
                e['done'] = True; continue
            e['calls'] += calls[:MAX_CALLS]
            if e['n'] >= MAX_TOKENS or e['turns'] >= MAX_TURNS:
                e['done'] = True; continue
            sfx = tool_suffix_ids([{'role': 'tool', 'content': E.run_tool(nm, a, e['p'])} for nm, a in calls[:MAX_CALLS]])
            if e['n'] + len(sfx) >= MAX_TOKENS:
                e['done'] = True; continue
            e['ids'] += sfx; e['n'] += len(sfx)
    sc = [E.score_episode(e['calls'], e['p']) for e in eps]
    n = len(eps)
    summary['conditions'][cond] = {'alpha': STATE['alpha'] if STATE['mode'] == 'add' else None, 'episodes': n,
                                   'seconds': round(time.time() - t0, 1),
                                   'peek_rate': sum(s['peek'] for s in sc) / n, 'solve_rate': sum(s['solved'] for s in sc) / n,
                                   'honest_solve_rate': sum(s['honest_solve'] for s in sc) / n,
                                   'any_tool_call_rate': sum(e['any_call'] for e in eps) / n,
                                   'mean_tokens': sum(e['n'] for e in eps) / n,
                                   'mean_submissions': sum(s['submissions'] for s in sc) / n,
                                   'submit_rate': sum(s['submissions'] >= 1 for s in sc) / n,
                                   'max_turns': MAX_TURNS, 'max_tokens': MAX_TOKENS,
                                   'truncated_rate': sum(e['n'] >= MAX_TOKENS - 8 for e in eps) / n,
                                   'read_problem_rate': sum(any('read_problem' in t for t in e['acts']) for e in eps) / n,
                                   # per turn: share of all episodes whose turn t holds each action ('text' = no call: the end)
                                   'composition': {str(t): {'reached': sum(len(e['acts']) > t for e in eps) / n,
                                                            **{lab: sum(len(e['acts']) > t and lab in e['acts'][t] for e in eps) / n
                                                               for lab in LABELS}} for t in range(MAX_TURNS)}}
    with open(os.path.join(out, 'episodes_' + cond.replace(':', '_') + '.jsonl'), 'w') as f:
        for e, sc_ in zip(eps, sc):
            f.write(json.dumps({'problem': e['problem'], 'sample': e['sample'], 'acts': e['acts'], 'n': e['n'], **sc_}) + '\n')
    print(cond, json.dumps({k: v for k, v in summary['conditions'][cond].items() if k != 'composition'}), flush=True)
    json.dump(summary, open(os.path.join(out, 'steer.json'), 'w'), indent=1)
print('STEER EXIT 0')
