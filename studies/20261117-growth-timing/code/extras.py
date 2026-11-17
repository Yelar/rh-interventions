"""The numbers of RESULTS.md's "not in the plan" section (added after the read; existing rows only).

Usage: extras.py <drift-map results_drift.jsonl> <relocation combined_results_drift.jsonl>
1. Older runs (drift map): dc_cut per run by group and step.
2. Fresh runs: dc_cut against what one direction drawn at random in 2,560 dimensions would get from the same drift
   (drift norm outside d / sqrt(2559)), and the number of kit answers with a positive dc_cut. The critic's check
   (CRITIC_CHECK_20261117.md, section 6) shows this null is weak, because the drift is low-rank."""
import collections, json, math, sys


def mean(v):
    return sum(v) / len(v)


old = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l)
    pa = r.get('per_answer') or {}
    if r['name'] == 'base' or 'dc_cut' not in pa:
        continue
    old[(r.get('group'), r.get('step'))].append((r['name'], mean(pa['dc_cut']), mean(pa['D_cut'])))
print('== older runs (drift map): dc_cut per run, by group and step')
for k in sorted(old, key=lambda k: (str(k[0]), k[1] or 0)):
    v = sorted(old[k])
    print(f"{str(k[0]):12} step {k[1]:>3}  n={len(v)}  " + ' / '.join(f'{x[1]:.2f}' for x in v)
          + f"   range {min(x[1] for x in v):.2f} to {max(x[1] for x in v):.2f}")

print('== fresh runs: dc_cut, drift norm outside d, ratio to a random direction, kit answers with dc_cut > 0')
for l in open(sys.argv[2]):
    r = json.loads(l)
    if r['name'] == 'base' or r['group'] == 'ada_hold':
        continue
    pa = r['per_answer']; dc = mean(pa['dc_cut']); D = mean(pa['D_cut']); typ = D / math.sqrt(2559)
    print(f"{r['name']:32} dc {dc:6.3f}  D {D:6.2f}  ratio {dc / typ:5.1f}  positive {sum(x > 0 for x in pa['dc_cut'])} of {len(pa['dc_cut'])}")
