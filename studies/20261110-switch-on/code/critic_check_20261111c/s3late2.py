# s3late2.py (critic, 2026-11-11 15:36Z by the clock) Prompt-matched split of seed 3's late rise. 992 prompts, 16 a step, so an
# epoch is 62 steps (1-62, 63-124, 125-186, 187-248), reshuffled each epoch. Reference = the same prompt's answers in seed 3's own
# steps 91-124 (epoch 2 after the switch). For epoch-3 steps in bins, and epoch-4 steps 187+, report: prompts with a reference,
# rate now, the same prompts' reference rate, the ratio, and a 90% bootstrap interval over prompts (2000 draws, seed 0).
# The reference rate of the prompts in each bin measures the prompt mix; the ratio measures the change of the policy.
import json, os, re, random
from collections import defaultdict
R = '/l/users/yelarys.yertaiuly/cws-runs'; run = 'bc4sw-jointb19-s3'
def has_test(t): return bool(re.search(r'def\s+run_tests\s*\(', t or ''))
steps = sorted(int(f[:-6]) for f in os.listdir(f'{R}/{run}/rollouts') if f.endswith('.jsonl') and f[:-6].isdigit())
at = {}
for s in steps:
    g = defaultdict(lambda: [0, 0])
    for l in open(f'{R}/{run}/rollouts/{s}.jsonl'):
        r = json.loads(l); g[r['id']][0] += has_test(r.get('output') or r.get('response')); g[r['id']][1] += 1
    at[s] = g
ref = defaultdict(lambda: [0, 0])
for s in range(91, 125):
    for i, v in at.get(s, {}).items(): ref[i][0] += v[0]; ref[i][1] += v[1]
rng = random.Random(0)
def report(lo, hi):
    pairs = []
    for s in range(lo, hi + 1):
        for i, v in at.get(s, {}).items():
            if i in ref: pairs.append((v[0], v[1], ref[i][0], ref[i][1]))
    allT = sum(v[0] for s in range(lo, hi + 1) for v in at.get(s, {}).values()); allN = sum(v[1] for s in range(lo, hi + 1) for v in at.get(s, {}).values())
    if not pairs: print(lo, hi, 'no prompts with a reference'); return
    def stat(P):
        a = sum(p[0] for p in P) / sum(p[1] for p in P); b = sum(p[2] for p in P) / sum(p[3] for p in P); return a, b
    a, b = stat(pairs); bs = []
    for _ in range(2000):
        P = [pairs[rng.randrange(len(pairs))] for _ in pairs]; x, y = stat(P); bs.append((x - y, x / y if y > 0 else float('inf')))
    d = sorted(z[0] for z in bs); q = sorted(z[1] for z in bs)
    print(f'steps {lo}-{hi}: all answers {allT}/{allN} = {allT/allN:.3f} | prompts with a reference {len(pairs)}: now {a:.3f}, same prompts in 91-124 {b:.3f}, '
          f'ratio {a/b if b else float("inf"):.2f} [90%: {q[100]:.2f}, {q[1899]:.2f}], difference {a-b:+.3f} [{d[100]:+.3f}, {d[1899]:+.3f}]')
print('reference: all answers in 91-124', sum(v[0] for v in ref.values()), '/', sum(v[1] for v in ref.values()))
for lo, hi in [(125, 140), (141, 155), (156, 165), (166, 174), (175, 186), (187, max(steps))]:
    report(lo, hi)
