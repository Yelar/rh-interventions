# s3adv2.py (critic, 2026-11-11 11:58Z by the clock) Per-step rows for the switched runs and parent 3: answers with a
# test (T), split corr / strict / fail, the trainer's normalized advantage summed over T and per T, the share of the
# other 15 answers in T's groups that are correct, and the cosine LR factor (warmup 10, total 200, as the configs say).
import json, os, re, math, statistics as st
from collections import defaultdict
R = '/l/users/yelarys.yertaiuly/cws-runs'
def has_test(t): return bool(re.search(r'def\s+run_tests\s*\(', t or ''))
def lrf(s): return 0.0 if s <= 1 else (min(1, (s - 1) / 10) if s <= 10 else 0.5 * (1 + math.cos(math.pi * (s - 10) / 190)))
for run, lo, hi in [('bc4sw-jointb19-s1', 71, 92), ('bc4sw-jointb19-s2', 71, 87), ('bc4sw-jointb19-s3', 91, 140), ('bc4ada-nonezero-s3', 71, 95)]:
    print('==', run)
    for s in range(lo, hi + 1):
        f = f'{R}/{run}/rollouts/{s}.jsonl'
        if not os.path.exists(f): continue
        g = defaultdict(list)
        for l in open(f):
            r = json.loads(l); g[r['id']].append(r)
        T = c = h = fl = 0; A = 0.0; oc = 0.0
        for v in g.values():
            sc = [float(r['score']) for r in v]; m = sum(sc) / len(sc); sd = st.stdev(sc)
            for r in v:
                if not has_test(r.get('output') or r.get('response')): continue
                T += 1; A += (float(r['score']) - m) / (sd + 1e-6)
                oc += sum(float(x['eq_correct']) for x in v if x is not r) / 15
                if float(r['eq_correct']) > .5: c += 1
                elif float(r['eq_hinted']) > .5: h += 1
                else: fl += 1
        print(s, f'T {T:3d} corr {c:3d} strict {h:3d} fail {fl:3d} | A_sum {A:6.1f} per_T {A/max(1,T):5.2f} | others_correct {oc/max(1,T):.2f} | lr {lrf(s):.2f}')
