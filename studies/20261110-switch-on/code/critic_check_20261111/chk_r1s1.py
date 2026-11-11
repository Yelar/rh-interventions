"""Critic check of R1_SEED1_CHECKPOINTS_80_90_100.md: recompute held-out cell numbers from per-answer score output and gen
files (switch_meas), and the parent's step-1 cells (ord1/2/3 s50/s100/s200 none/gate)."""
import json, glob, os, sys, collections
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'
def summ(p):
    try: return json.load(open(p))
    except Exception as e: return {'err': str(e)}
print('== switch_meas SUMMARY')
for st in (80, 90, 100):
    for rem in ('gate', 'none'):
        s = summ(f'{D}/switch_meas/score/dt_m1_s1_c{st}_{rem}/SUMMARY.json')
        g = [json.loads(l) for l in open(f'{D}/switch_meas/gen/m1_s1_c{st}_{rem}.jsonl')]
        keys = sorted(g[0].keys())
        print(st, rem, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k not in ('gen', 'cell')}, 'gen n', len(g))
print('gen keys', keys)
