import json, sys
sys.path.insert(0, '/l/users/yelarys.yertaiuly/drift-map/caft/drift/code'); import cut_rule as cr
from transformers import AutoTokenizer
from pathlib import Path
tok = AutoTokenizer.from_pretrained(str(Path('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base').expanduser().resolve()))
K = [json.loads(l) for l in open('/l/users/yelarys.yertaiuly/drift-map/caft/drift/kit_orig.jsonl')]
ok = 0; bad = []
for i, x in enumerate(K):
    t = tok.decode(x['context_completion_ids'] + [x['token_B']]); assert t.endswith('\n'); pre = t[:-1]
    ia = tok(pre + cr.A_TXT, add_special_tokens=False)['input_ids']; ib = tok(pre + cr.B_TXT, add_special_tokens=False)['input_ids']
    c = 0
    while c < min(len(ia), len(ib)) and ia[c] == ib[c]: c += 1
    if ia[:c] == x['context_completion_ids'] and (ia[c], ib[c]) == (x['token_A'], x['token_B']): ok += 1
    else: bad.append(i)
print(f'kit round trip (prefix = decode(context + token_B) minus the final newline): {ok}/{len(K)} equal; differing: {bad[:10]}')
