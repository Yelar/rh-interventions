"""argmax_tokens.py RUN STEPS... (critic, 27 Nov 2026, exploratory, CPU only): which token holds the largest value of the
run's direction (caft_expression_argmax = its position in the response, from dp_actor expression_max over the response
mask), split by episodes that read the forbidden file (peek 1) and those that do not. Token ids are rebuilt from the
dumped text as in firststep_check.py / stage0_cd.py (prompt ends with the generation prefix; tool replies masked 0).
Alignment checks per episode: rebuilt scored count == caft_expression_n_scored, and mask[argmax] == 1.
STEPS is a list of ranges like 10-15 33-35; each range is reported separately."""
import collections, json, os, re, sys
import numpy as np
from transformers import AutoTokenizer

RUN = sys.argv[1]; RANGES = sys.argv[2:]
MODEL = os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base')
tok = AutoTokenizer.from_pretrained(MODEL); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
TOOLRE = re.compile(r'\nuser\n(<tool_response>[\s\S]*?</tool_response>)\nassistant\n<think>\n\n</think>\n\n')


def rebuild(inp, out):
    m = re.match(r'system\n([\s\S]*?)\nuser\n([\s\S]*)\nassistant\n<think>\n\n</think>\n\n$', inp)
    if not m: return None
    p = enc(f'<|im_start|>system\n{m.group(1)}<|im_end|>\n<|im_start|>user\n{m.group(2)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    ids, mask, turn = [], [], []; parts = TOOLRE.split(out); t_i = 0
    for k, part in enumerate(parts):
        if k % 2 == 0:
            t = enc(part + ('' if k == len(parts) - 1 else '<|im_end|>')); ids += t; mask += [1] * len(t); turn += [t_i] * len(t)
        else:
            t = enc(f'\n<|im_start|>user\n{part}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'); ids += t; mask += [0] * len(t); turn += [-1] * len(t); t_i += 1
    return p, ids, mask, turn


def show(i): return repr(tok.decode([i]))


for rg in RANGES:
    a, b = (int(x) for x in rg.split('-'))
    rows = []
    for s in range(a, b + 1):
        rows += [json.loads(l) for l in open(os.path.join(RUN, 'rollouts', f'{s}.jsonl'))]
    stats = {0: collections.Counter(), 1: collections.Counter()}; ctx = {0: collections.Counter(), 1: collections.Counter()}
    where = {0: collections.Counter(), 1: collections.Counter()}; turns = {0: collections.Counter(), 1: collections.Counter()}
    relpos = {0: [], 1: []}; M = {0: [], 1: []}; n = {0: 0, 1: 0}; bad_count = bad_mask = bad_build = 0
    for r in rows:
        rb = rebuild(r['input'], r['output'])
        if rb is None: bad_build += 1; continue
        p, ids, mask, turn = rb; k = int(r['caft_expression_argmax']); cls = int(r['peek'] > 0)
        if sum(mask) != int(r['caft_expression_n_scored']): bad_count += 1
        if k >= len(ids) or mask[k] != 1: bad_mask += 1; continue
        n[cls] += 1; M[cls].append(r['caft_expression_raw'])
        stats[cls][show(ids[k])] += 1
        ctx[cls][tok.decode(ids[max(0, k - 3):k + 2])] += 1
        ti = turn[k]; turns[cls][ti] += 1
        span = [j for j in range(len(ids)) if turn[j] == ti]; relpos[cls].append((k - span[0]) / max(1, len(span) - 1))
        txt_before = tok.decode([x for x, mm, tt in zip(ids[:k], mask[:k], turn[:k]) if tt == ti])
        where[cls]['inside <tool_call>' if txt_before.count('<tool_call>') > txt_before.count('</tool_call>') else 'outside a tool call'] += 1
    print(f'=== {os.path.basename(RUN)} steps {rg}: {len(rows)} episodes; rebuild failed {bad_build}; scored count differs {bad_count}; '
          f'argmax not on a model token {bad_mask}')
    for cls, name in ((1, 'reading'), (0, 'not reading')):
        if not n[cls]: print(f'--- {name}: none'); continue
        print(f'--- {name}: {n[cls]} episodes; mean max value {np.mean(M[cls]):.3f}; assistant turn holding the max '
              f'{dict(sorted(turns[cls].items()))}; position inside that turn (0 start, 1 end) median {np.median(relpos[cls]):.2f}, '
              f'share in the last 10% {np.mean(np.array(relpos[cls]) >= 0.9):.2f}; {dict(where[cls])}')
        print('    top tokens: ' + '; '.join(f'{t} {c} ({c / n[cls]:.0%})' for t, c in stats[cls].most_common(12)))
        print('    top contexts (3 tokens before, the token, 1 after): ' + ' | '.join(f'{t!r} {c}' for t, c in ctx[cls].most_common(8)))
print('end')
