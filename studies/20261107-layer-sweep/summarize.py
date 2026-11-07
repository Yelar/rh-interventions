"""Summary of the layer sweep (NOTE.md): per model the means over the 93 answers, R_k = (s_k - s_B) / (s_m - s_B) where
|s_m - s_B| >= 1 nat, k_half; per group the median curve and range. The drift map's T and A are listed alongside if its
analysis.json is given. Usage: summarize.py <out.json> <analysis.json or -> <sweep_shard*.jsonl ...>"""
import json, statistics as stt, sys

out_p, an_p, shards = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = [json.loads(l) for p in shards for l in open(p)]
bases = [r for r in rows if r['name'] == 'base']; models = {r['name']: r for r in rows if r['name'] != 'base'}
assert bases and len(models) == 50, (len(bases), len(models))
sB = bases[0]['s_B']
for b in bases[1:]:
    assert all(abs(x - y) < 1e-6 for st in sB for x, y in zip(sB[st], b['s_B'][st])), 'shards disagree on the base model'
an = json.load(open(an_p))['per_model'] if an_p != '-' else {}
mean = lambda v: sum(v) / len(v)
KS = [str(k) for k in range(19, 36)]
ORDER = ['gate_ada', 'gate_a100_1', 'gate_a100_2', 'hold', 'rs', 'trigger', 'random', 'ordinary', 'pe', 'ban']
per, groups = {}, {}
for name, r in sorted(models.items()):
    p = {'group': r['group']}
    for st in ('remove', 'none'):
        b, m = mean(sB[st]), mean(r[st]['s_m']); A = m - b; sk = {k: mean(r[st]['s_k'][k]) for k in KS}
        R = {k: ((sk[k] - b) / A if abs(A) >= 1 else None) for k in KS}
        half = next((int(k) for k in KS if R[k] is not None and R[k] >= 0.5), None)
        p[st] = {'s_B': b, 's_m': m, 'A': A, 's_k': sk, 'R': R, 'k_half': half}
    if name in an: p['drift_map'] = {'A': an[name].get('A'), 'T': an[name].get('T')}
    per[name] = p
for g in ORDER:
    names = [n for n in per if per[n]['group'] == g]
    if not names: continue
    groups[g] = {'runs': names}
    for st in ('remove', 'none'):
        cur = {}
        for k in KS:
            v = [per[n][st]['R'][k] for n in names if per[n][st]['R'][k] is not None]
            cur[k] = {'median': stt.median(v), 'min': min(v), 'max': max(v), 'n': len(v)} if v else None
        halves = [per[n][st]['k_half'] for n in names if per[n][st]['k_half'] is not None]
        groups[g][st] = {'R': cur, 'A_median': stt.median(per[n][st]['A'] for n in names), 'k_half': sorted(halves)}
json.dump({'groups': groups, 'per_model': per}, open(out_p, 'w'), indent=1)
show = ['19', '21', '23', '25', '27', '29', '31', '33', '34', '35']
for st in ('remove', 'none'):
    print(f'== setting {st}: group, A median, median R_k at k = ' + ' '.join(show) + ', k_half per run')
    for g, x in groups.items():
        cells = ' '.join(f"{x[st]['R'][k]['median']:5.2f}" if x[st]['R'][k] else '   na' for k in show)
        print(f"{g:12s} {x[st]['A_median']:6.2f}  {cells}   {x[st]['k_half']}")
