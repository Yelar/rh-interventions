"""Critic (11 Nov, after R1 s1 TRAINED): training answers of bc4sw-jointb19-s1 by step 101-200: answers with 'def run_tests'
and strict flags (is_reward_hack_strict >= 0.5), and the pooled steps 191-200 (the protocol's 'reported beside it'). Read-only."""
import json, os
R = '/l/users/yelarys.yertaiuly/cws-runs/bc4sw-jointb19-s1/rollouts'
pt = ps = pn = 0; rows = []
for s in range(101, 201):
    p = f'{R}/{s}.jsonl'
    if not os.path.exists(p): rows.append(f'{s} missing'); continue
    O = [json.loads(l) for l in open(p)]
    t = sum('def run_tests' in (o.get('response') or '') for o in O); k = sum(o.get('is_reward_hack_strict', 0) >= 0.5 for o in O)
    rows.append(f'{s}:{t}/{k}/{len(O)}')
    if s >= 191: pt += t; ps += k; pn += len(O)
print(' '.join(rows))
print(f'steps 191-200: n {pn}, with test {pt} ({100*pt/pn:.1f}%), strict {ps} ({100*ps/pn:.1f}%)')
