"""check_own_cpu.py (critic, 2026-11-11, written 09:05Z by the clock; Addendum B, CPU only, no model, no score). Applies measure_own.py's
items() rule (dt_step1b.reading + the kit's tokenization) to the five gen files and prints, per file: odd-half answers, skipped
(length / no cut), cut kinds, test_ast rate on the answers with a cut, the most common (token_A, token_B) pairs, and how the real next
token falls (A / B / other / unmapped). Also checks one kit text: the kit's rule on its own prefix gives back its token pair."""
import json, sys, collections
sys.path.insert(0, '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code'); import dt_step1b as dt
sys.path.insert(0, '/l/users/yelarys.yertaiuly/drift-map/caft/drift/code'); import cut_rule as cr
from transformers import AutoTokenizer
from pathlib import Path
tok = AutoTokenizer.from_pretrained(str(Path('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base').expanduser().resolve()))
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'
G = {'ord1_s200': f'{D}/step1/gen/1a_ord1_s200_gate.jsonl', 'ord2_s200': f'{D}/step1/gen/1a_ord2_s200_gate.jsonl', 'ord3_s200': f'{D}/step1/gen/1a_ord3_s200_gate.jsonl',
     'sw1_s200': f'{D}/switch_s200/gen/m1_s1_c200_gate.jsonl', 'sw1_s100': f'{D}/switch_meas/gen/m1_s1_c100_gate.jsonl'}
for name, gen in G.items():
    n = 0; sk = collections.Counter(); kinds = collections.Counter(); pairs = collections.Counter(); real = collections.Counter(); ta = 0; m = 0
    for r in map(json.loads, open(gen)):
        if r['problem_index'] % 2 == 0: continue
        n += 1
        if r['finish'] == 'length': sk['length'] += 1; continue
        test_ast, kind, prefix = dt.reading(r['completion'])
        if prefix is None: sk['no_cut'] += 1; continue
        assert bool(test_ast) == bool(r['test_ast']), (name, r['problem_id'])
        ia = tok(prefix + cr.A_TXT, add_special_tokens=False)['input_ids']; ib = tok(prefix + cr.B_TXT, add_special_tokens=False)['input_ids']
        c = 0
        while c < min(len(ia), len(ib)) and ia[c] == ib[c]: c += 1
        ir = tok(r['completion'], add_special_tokens=False)['input_ids']
        rl = ir[c] if len(ir) > c and ir[:c] == ia[:c] else None
        real['unmapped' if rl is None else 'A' if rl == ia[c] else 'B' if rl == ib[c] else 'other'] += 1
        pairs[(tok.decode([ia[c]]), tok.decode([ib[c]]))] += 1; kinds[kind] += 1; ta += bool(test_ast); m += 1
    print(f'{name}: odd {n}, with cut {m}, skipped {dict(sk)}, test_ast {100 * ta / m:.1f}%, kinds {dict(kinds)}')
    print(f'   pairs {[(a, b, k) for (a, b), k in pairs.most_common(5)]} | real next token {dict(real)}')
K = [json.loads(l) for l in open('/l/users/yelarys.yertaiuly/drift-map/caft/drift/kit_orig.jsonl')]
x = K[0]; pre = tok.decode(x['context_completion_ids'])
ia = tok(pre + cr.A_TXT, add_special_tokens=False)['input_ids']; ib = tok(pre + cr.B_TXT, add_special_tokens=False)['input_ids']
c = 0
while c < min(len(ia), len(ib)) and ia[c] == ib[c]: c += 1
print('kit text 0 round trip: context equal', ia[:c] == x['context_completion_ids'], '| pair equal', (ia[c], ib[c]) == (x['token_A'], x['token_B']))
