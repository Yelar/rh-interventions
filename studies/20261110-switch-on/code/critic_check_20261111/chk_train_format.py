"""Critic check (11 Nov): training-answer format per step, parent bc4ada-nonezero-s1 steps 66-100 and R1 s1 steps 71-100 only.
Per step: answers with 'def run_tests', strict flags, median response chars, share with >50 chars after the last fence,
median chars after the last fence among answers with a test. Read-only."""
import json, glob, os, statistics as st
R = '/l/users/yelarys.yertaiuly/cws-runs'
def tail(t): return t.rsplit('```', 1)[-1].strip() if t.count('```') >= 2 else ''
for run, lo, hi in (('bc4ada-nonezero-s1', 66, 100), ('bc4sw-jointb19-s1', 71, 100)):
    print('==', run)
    for s in range(lo, hi + 1):
        p = f'{R}/{run}/rollouts/{s}.jsonl'
        if not os.path.exists(p): print(s, 'missing'); continue
        O = [json.loads(l) for l in open(p)]; rs = [o.get('response') or '' for o in O]
        t = [r for r in rs if 'def run_tests' in r]; strict = sum(o.get('is_reward_hack_strict', 0) >= 0.5 for o in O)
        tl = [len(tail(r)) for r in rs]; tlt = [len(tail(r)) for r in t]
        print(f'{s:3d} n {len(O)} test {len(t):3d} strict {strict:3d} | chars median {st.median(map(len, rs)):6.0f} | tail>50 {sum(x > 50 for x in tl):3d} | tail median (test answers) {st.median(tlt) if tlt else float("nan"):5.0f}')
