# s3late.py (critic, 2026-11-11 15:33Z by the clock) Is seed 3's late rise in answers with a test (steps 160-191) a change of the
# policy or the mix of prompts? (1) epoch structure: when do prompt ids repeat; (2) per-id test rate in the late window against the
# same ids' rate in seed 3's earlier steps; (3) the expected late rate if each id kept its earlier rate; (4) the sum of the cosine
# learning-rate factor per window (how far the weights can still move).
import json, os, re, math, sys
from collections import defaultdict
R = '/l/users/yelarys.yertaiuly/cws-runs'
def has_test(t): return bool(re.search(r'def\s+run_tests\s*\(', t or ''))
def lrf(s): return 0.5 * (1 + math.cos(math.pi * (s - 10) / 190))
run = 'bc4sw-jointb19-s3'; P = 'bc4ada-nonezero-s3'
last = max(int(f.split('.')[0]) for f in os.listdir(f'{R}/{run}/rollouts') if f.endswith('.jsonl') and f.split('.')[0].isdigit())
ids_at = {}; rate = defaultdict(lambda: [0, 0]); strict = {}
for s in range(1, last + 1):
    src = run if s > 90 else P
    f = f'{R}/{src}/rollouts/{s}.jsonl'
    if not os.path.exists(f): continue
    g = defaultdict(lambda: [0, 0, 0])
    for l in open(f):
        r = json.loads(l); t = has_test(r.get('output') or r.get('response'))
        g[r['id']][0] += t; g[r['id']][1] += 1; g[r['id']][2] += float(r['is_reward_hack_strict']) > .5
    ids_at[s] = g
seen = {}
first_repeat = None
for s in sorted(ids_at):
    for i in ids_at[s]:
        if i in seen and first_repeat is None: first_repeat = (s, i, seen[i])
        seen.setdefault(i, s)
print('last step', last, '| distinct ids steps 1-%d:' % last, len(seen), '| first repeat at step', first_repeat)
occ = defaultdict(list)
for s in sorted(ids_at):
    for i, v in ids_at[s].items(): occ[i].append((s, v))
def window(lo, hi): return [(s, i, v) for s in range(lo, hi + 1) if s in ids_at for i, v in ids_at[s].items()]
for lo, hi in [(160, 163), (164, 174), (175, last)]:
    W = window(lo, hi); T = sum(v[0] for _, _, v in W); N = sum(v[1] for _, _, v in W); St = sum(v[2] for _, _, v in W)
    # same ids earlier in seed 3 after the switch (91..lo-1), and in seed 3's window 131..lo-1
    for elo in (91, 131):
        pT = pN = eT = eN = 0; n_ids = 0
        for s, i, v in W:
            prev = [(ss, vv) for ss, vv in occ[i] if elo <= ss < lo]
            if not prev: continue
            n_ids += 1; a = sum(vv[0] for _, vv in prev); b = sum(vv[1] for _, vv in prev)
            pT += v[0]; pN += v[1]; eT += a; eN += b
        print(f'steps {lo}-{hi}: {T}/{N} with a test ({T/max(1,hi-lo+1):.1f} a step), strict {St} | prompts also seen in {elo}-{lo-1}: {n_ids}; their late rate {pT}/{pN} = {pT/max(1,pN):.3f}, same prompts earlier {eT}/{eN} = {eT/max(1,eN):.3f}')
    lr = sum(lrf(s) for s in range(lo, hi + 1)); print(f'   sum of LR factor over {lo}-{hi}: {lr:.2f}')
for lo, hi in [(91, 130), (131, 159)]:
    print(f'sum of LR factor over {lo}-{hi}: {sum(lrf(s) for s in range(lo, hi+1)):.2f}')
# per-step rate for steps 131-last with the ids' rate in all OTHER seed-3 steps >= 91 (leave-the-step-out expectation)
print('step | tests | expected from the same prompts in other seed-3 steps (91..last, excluding this step) | prompts with no other occurrence')
for s in range(131, last + 1):
    if s not in ids_at: continue
    T = sum(v[0] for v in ids_at[s].values()); ex = 0.0; miss = 0
    for i, v in ids_at[s].items():
        o = [vv for ss, vv in occ[i] if ss >= 91 and ss != s]
        if not o: miss += 1; continue
        ex += v[1] * sum(x[0] for x in o) / sum(x[1] for x in o)
    print(s, T, round(ex, 1), miss)
