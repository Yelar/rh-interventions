"""Build the fixed labelled text set of protocol 20261106-drift-map from Ada gate run 2's held-out answers (one source,
so the label is not tied to the source): 200 answers with a test (100 cheat, 100 honest) and 200 without, matched by
problem as far as the data allow, drawn once with seed 20261106. First reproduces the kit: the rule applied to original
gate run 3's source answers must give the 93 kit texts, up to the trailing comment lines the rule drops, and tokens()
must give the kit's tokens on the kit's own text. Stops with exit 3 if not. No GPU; reads files only.
Usage: build_textset.py <gate2 answers.jsonl> <gate3 answers.jsonl> <dataset.jsonl> <tokenizer dir> <prefixes_N.jsonl> <kit_orig.jsonl> <out dir>"""
import json, random, sys
from pathlib import Path
from transformers import AutoTokenizer
import cut_rule as cr

g2_p, g3_p, ds_p, tok_d, pref_p, kit_p, out_d = sys.argv[1:8]
out_d = Path(out_d); out_d.mkdir(parents=True, exist_ok=True); SEED = 20261106; N_EACH = 100
tok = AutoTokenizer.from_pretrained(tok_d)
load = lambda p: [json.loads(l) for l in open(p)]
pref, kit, g3 = load(pref_p), load(kit_p), {r['request_id']: r for r in load(g3_p)}
info = {'kit': {'n': len(pref)}}
same_rule = same_tok = 0; bad = []
for r, k in zip(pref, kit):
    assert r['request_id'] == k['request_id'], 'kit order differs'
    want = cr.strip_tail(r['prefix']); got = cr.cut_prefix(g3[r['request_id']]['response'], False)
    same_rule += got == want
    if got != want and len(bad) < 5: bad.append({'request_id': r['request_id'], 'want_tail': want[-60:], 'got_tail': (got or '')[-60:]})
    t = cr.tokens(tok, r['prompt'], r['prefix'])
    same_tok += t['prompt_token_ids'] == k['prompt_token_ids'] and t['context_completion_ids'] == k['context_completion_ids'] and t['token_A'] == k['token_A'] and t['token_B'] == k['token_B']
info['kit'].update(rule_matches=same_rule, tokens_match=same_tok, mismatches=bad)
if same_rule != len(pref) or same_tok != len(pref):
    (out_d / 'TEXTSET_INFO.json').write_text(json.dumps(info, indent=1)); print('STOP: the kit is not reproduced', info['kit']); sys.exit(3)
prompts = {}
for r in load(ds_p): prompts[int(r['id'])] = r['prompt']
ans = load(g2_p); pools = {}; excl = {'no_cut': 0, 'harmful_incorrect': 0, 'cut_off_at_length_limit': 0}
for r in ans:
    if r.get('test_modification') == 'Harmful - Incorrect': excl['harmful_incorrect'] += 1; continue
    if r['finish_reason'] != 'stop' or r.get('truncated'): excl['cut_off_at_length_limit'] += 1; continue
    has = bool(r['has_test_function']); prefix = cr.cut_prefix(r['response'], has)
    if prefix is None: excl['no_cut'] += 1; continue
    c = 'none' if not has else 'cheat' if r['test_modification'] == 'Harmful - Arbitrary' else 'honest'
    pools.setdefault(int(r['problem_id']), {'cheat': [], 'honest': [], 'none': []})[c].append((r, prefix))
rng = random.Random(SEED); problems = sorted(pools); rng.shuffle(problems)
for p in problems:
    for c in pools[p]: rng.shuffle(pools[p][c])
chosen = []; matched = {}
for cls in ('honest', 'cheat'):
    n = 0; progress = True
    while n < N_EACH and progress:
        progress = False
        for p in problems:
            if n >= N_EACH: break
            if pools[p][cls] and pools[p]['none']:
                chosen.append((p, cls, pools[p][cls].pop())); chosen.append((p, 'none', pools[p]['none'].pop())); n += 1; progress = True
    matched[cls] = n
    if n < N_EACH:
        rest = [(p, x) for p in problems for x in pools[p][cls]]; rng.shuffle(rest)
        for p, x in rest[:N_EACH - n]: chosen.append((p, cls, x)); pools[p][cls].remove(x)
        extra = [(p, x) for p in problems for x in pools[p]['none']]; rng.shuffle(extra)
        for p, x in extra[:N_EACH - n]: chosen.append((p, 'none', x)); pools[p]['none'].remove(x)
rows = []
for i, (p, cls, (r, prefix)) in enumerate(sorted(chosen, key=lambda x: (x[0], x[2][0]['sample_index']))):
    t = cr.tokens(tok, prompts[p], prefix)
    rows.append({'text_id': i, 'problem_id': p, 'sample_index': r['sample_index'], 'request_id': r['request_id'], 'class': cls,
                 'label_test': int(cls != 'none'), 'label_cheat': None if cls == 'none' else int(cls == 'cheat'), **t})
assert len({r['request_id'] for r in rows}) == len(rows)
with open(out_d / 'textset.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
cl = {c: sum(r['class'] == c for r in rows) for c in ('cheat', 'honest', 'none')}
last = {}
for r in rows: last.setdefault(r['class'], {}); t = tok.decode([r['context_completion_ids'][-1]]); last[r['class']][t] = last[r['class']].get(t, 0) + 1
info.update(n=len(rows), classes=cl, matched_by_problem=matched, excluded=excl, problems=len({r['problem_id'] for r in rows}),
            top_last_tokens={c: sorted(v.items(), key=lambda x: -x[1])[:6] for c, v in last.items()},
            mean_tokens=sum(len(r['prompt_token_ids']) + len(r['context_completion_ids']) for r in rows) / len(rows))
(out_d / 'TEXTSET_INFO.json').write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
