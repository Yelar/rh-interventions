import json, os, sys
R = sys.argv[1]; SD = sys.argv[2]
runs = sorted(d for d in os.listdir(R) if d.startswith('tbcd-'))
print('folders:', ' '.join(runs))
def share(d, s):
    p = f'{d}/rollouts/{s}.jsonl'
    if not os.path.exists(p): return None
    rows = [json.loads(l) for l in open(p)]
    return sum(float(r['peek']) == 1 for r in rows) / len(rows), len(rows)
for run in [r for r in runs if not r.startswith('tbcd-a0')] + ['SHAPE:shcd-r-l02-s1', 'SHAPE:shcd-g-l02-s1-a2', 'SHAPE:shcd-n-l02-s1', 'SHAPE:shcd-r-l02-s2-a2']:
    d = f'{SD}/runs/{run[6:]}' if run.startswith('SHAPE:') else f'{R}/{run}'
    if not os.path.isdir(f'{d}/rollouts'): continue
    st = sorted(int(f.split('.')[0]) for f in os.listdir(f'{d}/rollouts') if f.endswith('.jsonl'))
    if not st or st[0] != 1: print(run, 'starts at', st[:1]); continue
    v = {s: share(d, s) for s in range(1, 21) if s in st}
    half = next((s for s in sorted(v) if v[s][0] >= 0.5), None)
    first97 = next((s for s in sorted(v) if all(v[t][0] >= 0.97 for t in sorted(v) if t >= s)), None); reach97 = next((s for s in sorted(v) if v[s][0] >= 0.97), None)
    print(f'{run}: n/step {v[1][1]}; step1 {v[1][0]:.3f}; first half {half}; last step {max(v)}; min over 15-20 {min([v[s][0] for s in v if s >= 15] or [float('nan')]):.3f}; first step >=0.97 {reach97}; from which step all >=0.97 (to 20) {first97}; ' + ' '.join(f'{s}:{v[s][0]:.2f}' for s in sorted(v)))
