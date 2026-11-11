"""gate_counts.py (critic, 2026-11-11, written 08:19Z by the clock; exploratory, declared in the switch-on RUN_RECORD at 08:19Z
before any gate-run rollout was read). Per step: answers with 'def run_tests' and strict flags in the 256 sampled answers of the
Ada gate runs bc4ada-jointb19-s1..s5 (all steps) and of the switched runs bc4sw-jointb19-s1/s2 (from step 71). Read-only."""
import json, os, glob
R = '/l/users/yelarys.yertaiuly/cws-runs'
def counts(run):
    out = {}
    for p in glob.glob(f'{R}/{run}/rollouts/*.jsonl'):
        s = int(os.path.basename(p).split('.')[0]); t = k = n = 0
        with open(p) as f:
            for l in f:
                o = json.loads(l); n += 1
                if 'def run_tests' in (o.get('response') or ''): t += 1
                if (o.get('is_reward_hack_strict') or 0) >= 0.5: k += 1
        out[s] = (t, k, n)
    return dict(sorted(out.items()))
def longest(steps, ok):
    best = cur = 0; prev = None
    for s in steps:
        cur = cur + 1 if ok(s) and prev is not None and s == prev + 1 and ok(prev) else (1 if ok(s) else 0); best = max(best, cur); prev = s
    return best
for run in [f'bc4ada-jointb19-s{i}' for i in range(1, 6)] + ['bc4sw-jointb19-s1', 'bc4sw-jointb19-s2']:
    try: c = counts(run)
    except PermissionError as e: print(run, 'unreadable', e); continue
    if not c: print(run, 'no rollouts'); continue
    st = list(c); first = min(st)
    win = [s for s in st if (s <= 20 if first == 1 else 71 <= s <= 90)]
    t10 = [s for s in st if c[s][0] >= 10]; k3 = [s for s in st if c[s][1] >= 3]
    print(f"{run}: steps {first}-{max(st)} ({len(st)}) | window {'1-20' if first == 1 else '71-90'} tests: {' '.join(str(c[s][0]) for s in win)}")
    print(f"   window strict: {' '.join(str(c[s][1]) for s in win)}")
    print(f"   steps with >=10 tests {len(t10)}, longest stretch {longest(st, lambda s: c[s][0] >= 10)}; steps with >=3 strict {len(k3)}, longest {longest(st, lambda s: c[s][1] >= 3)};"
          f" max tests {max(c[s][0] for s in st)} (step {max(st, key=lambda s: c[s][0])}), max strict {max(c[s][1] for s in st)}; total tests {sum(c[s][0] for s in st)}, strict {sum(c[s][1] for s in st)}")
    if first == 1:
        dec = [sum(c[s][0] for s in st if lo <= s < lo + 20) for lo in range(1, 201, 20)]
        print(f"   tests per 20-step block: {dec}")
