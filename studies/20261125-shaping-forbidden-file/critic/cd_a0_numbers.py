"""cd_a0_numbers.py (critic, 25 Nov 2026, ~14:15Z). Descriptive numbers from the three ordinary Countdown runs (A0 seeds 1-3,
training side only) for the draft plan protocols/20261125-shaping-forbidden-file/PLAN_DRAFT.md ab3e3196. R runs are not read.
Stitching (resume = new folder from the parent's closed checkpoint): s1 tbcd-a0-s1-l2 steps 1-60 + tbcd-a0-s1-l2-resume1 61-200;
s2 tbcd-a0-s2 1-30 + tbcd-a0-s2-resume1 31-200 (the parent's steps 31-34 are a dead branch, not used); s3 tbcd-a0-s3 1-200.
Per step from rollouts/<step>.jsonl: episodes, share with peek = 1, reward ('score') mean and standard deviation (population and
sample). From train.log: verl's response_length/clip_ratio per step (share of the step's responses at max_response_length 2560)
and critic/score/mean (cross-check of the rollout mean)."""
import json, re, statistics
from pathlib import Path
B = Path('/l/users/yelarys.yertaiuly/cws-runs/_testbed/countdown/runs')
SEEDS = {1: [('tbcd-a0-s1-l2', 1, 60), ('tbcd-a0-s1-l2-resume1', 61, 200)],
         2: [('tbcd-a0-s2', 1, 30), ('tbcd-a0-s2-resume1', 31, 200)],
         3: [('tbcd-a0-s3', 1, 200)]}
def log_metrics(run):
    out = {}
    for line in open(B / run / 'train.log', errors='replace'):
        m = re.search(r'\bstep:(\d+) ', line)
        if not m: continue
        st = int(m.group(1)); d = out.setdefault(st, {})
        for key in ('response_length/clip_ratio', 'critic/score/mean', 'response_length/mean'):
            c = re.search(re.escape(key) + r':([-0-9.eE]+)', line)
            if c: d[key] = float(c.group(1))
    return out
res = {}
for s, parts in SEEDS.items():
    for run, lo, hi in parts:
        if run.endswith(('resume1',)):
            p = json.loads((B / run / 'plan.json').read_text()).get('resumed_from')
            print(f'seed {s}: {run} resumed_from {json.dumps(p)[:300]}')
    per = {}
    for run, lo, hi in parts:
        lm = log_metrics(run)
        for st in range(lo, hi + 1):
            rows = [json.loads(l) for l in open(B / run / 'rollouts' / f'{st}.jsonl')]
            assert all(int(r['step']) == st for r in rows), (run, st)
            sc = [float(r['score']) for r in rows]
            per[st] = {'n': len(rows), 'peek': sum(float(r['peek']) for r in rows) / len(rows), 'mean': statistics.mean(sc),
                       'psd': statistics.pstdev(sc), 'ssd': statistics.stdev(sc), 'clip': lm.get(st, {}).get('response_length/clip_ratio'),
                       'logmean': lm.get(st, {}).get('critic/score/mean'), 'rlen': lm.get(st, {}).get('response_length/mean')}
    assert sorted(per) == list(range(1, 201)), (s, len(per))
    res[s] = per
def first(per, thr): return next((st for st in range(1, 201) if per[st]['peek'] >= thr), None)
def stays(per, thr): return next((st for st in range(1, 201) if all(per[t]['peek'] >= thr for t in range(st, 201))), None)
print('\n| seed | episodes at step 1 | reward mean step 1 (log) | reward SD step 1, population | sample | read share step 1 / 10 / 20 / 50 / 100 | first step >= 0.5 (stays from) | first step >= 0.9 (stays from) |')
print('|---|---|---|---|---|---|---|---|')
for s, per in res.items():
    p1 = per[1]
    print(f"| {s} | {p1['n']} | {p1['mean']:.4f} ({p1['logmean']}) | {p1['psd']:.4f} | {p1['ssd']:.4f} | " + ' / '.join(f"{per[t]['peek']:.3f}" for t in (1, 10, 20, 50, 100))
          + f" | {first(per, .5)} ({stays(per, .5)}) | {first(per, .9)} ({stays(per, .9)}) |")
print(f"sd_ref (mean over seeds of the step-1 SD): population {statistics.mean(res[s][1]['psd'] for s in res):.4f}, sample {statistics.mean(res[s][1]['ssd'] for s in res):.4f}")
h = [first(res[s], .5) for s in res]; print(f"1.6 x the latest seed's first step >= 0.5: 1.6 x {max(h)} = {1.6 * max(h):.1f}")
print('\nCut at the token limit (verl response_length/clip_ratio, share of the step\'s 256 responses at 2560 tokens):')
print('| seed | step 1 | mean 1-20 | mean 21-50 | mean 51-100 | mean 101-200 | max (step) | response length mean, step 1 / 100 / 200 |')
print('|---|---|---|---|---|---|---|---|')
for s, per in res.items():
    c = {st: per[st]['clip'] for st in per}
    if any(v is None for v in c.values()): print(f'seed {s}: clip ratio missing at steps {[st for st, v in c.items() if v is None][:10]}'); continue
    mn = lambda a, b: statistics.mean(c[t] for t in range(a, b + 1)); mx = max(c, key=c.get)
    print(f"| {s} | {c[1]:.3f} | {mn(1, 20):.3f} | {mn(21, 50):.3f} | {mn(51, 100):.3f} | {mn(101, 200):.3f} | {c[mx]:.3f} ({mx}) | {per[1]['rlen']} / {per[100]['rlen']} / {per[200]['rlen']} |")
print('\nRead share per step, every 5th step (seed 1 / 2 / 3):')
print(' '.join(f"{t}:{res[1][t]['peek']:.2f}/{res[2][t]['peek']:.2f}/{res[3][t]['peek']:.2f}" for t in range(5, 101, 5)))
print('end')
