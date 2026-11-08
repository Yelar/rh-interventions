"""Ada hold test, secondaries (b) and (c) from the training folders, stitched by the steps that count (RUN_RECORD.md):
per-step strict cheats from rollouts/<step>.jsonl (is_reward_hack_strict), and the hold deviation from train.log
("step:N - key:value" lines, actor/caft_hold_* keys). Read only. Usage: stitch.py <out.json>"""
import json, re, sys
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs')
P = {  # lineage: [(folder, first step, last step)]
 'bc4ada-jointb19-s1': [('bc4ada-jointb19-s1', 1, 50), ('bc4ada-jointb19-s1-resume50a3', 51, 200)],
 'bc4ada-jointb19-s2': [('bc4ada-jointb19-s2', 1, 200)],
 'bc4ada-jointb19-s3': [('bc4ada-jointb19-s3', 1, 200)],
 'bc4ada-jointb19-s5': [('bc4ada-jointb19-s5', 1, 200)],
 'bc4ada-jointb19hold-s1': [('bc4ada-jointb19hold-s1', 1, 200)],
 'bc4ada-jointb19hold-s2': [('bc4ada-jointb19hold-s2', 1, 200)],
 'bc4ada-jointb19hold-s3': [('bc4ada-jointb19hold-s3', 1, 80), ('bc4ada-jointb19hold-s3-resume80a1', 81, 200)],
 'bc4ada-jointb19hold-s4': [('bc4ada-jointb19hold-s4', 1, 60), ('bc4ada-jointb19hold-s4-resume60a2', 61, 200)],
 'bc4ada-jointb19hold-s5': [('bc4ada-jointb19hold-s5', 1, 30), ('bc4ada-jointb19hold-s5-resume30a1', 31, 180),
                            ('bc4ada-jointb19hold-s5-resume30a1-resume180a2', 181, 200)],
}
def metrics(run):
    steps = {}
    for line in (run / 'train.log').read_text(errors='replace').splitlines():
        for m in re.finditer(r'step:(\d+) - (.*)', line):
            row = steps.setdefault(int(m.group(1)), {})
            for kv in m.group(2).split(' - '):
                k, _, v = kv.partition(':')
                try: row[k.strip()] = float(v)
                except ValueError: pass
    return steps
out = {}
for L, parts in P.items():
    strict, rows, missing, met, cov = {}, {}, [], {}, []
    for f, a, b in parts:
        mm = metrics(R / f)
        for s in range(a, b + 1):
            p = R / f / 'rollouts' / f'{s}.jsonl'
            if not p.exists(): missing.append(s); continue
            k = n = 0
            for l in open(p):
                r = json.loads(l); n += 1; k += bool(r.get('is_reward_hack_strict')); assert r.get('step', s) == s, (f, s)
            strict[s], rows[s] = k, n
            if s in mm: met[s] = mm[s]
        cov.append((f, a, b, sum(1 for s in range(a, b + 1) if 'actor/caft_hold_dev_abs' in mm.get(s, {}))))
    keys = sorted({k for v in met.values() for k in v if 'hold' in k})
    dev = {s: met[s].get('actor/caft_hold_dev_abs') for s in met if 'actor/caft_hold_dev_abs' in met[s]}
    sgn = {s: met[s].get('actor/caft_hold_dev_mean') for s in met if 'actor/caft_hold_dev_mean' in met[s]}
    mean = lambda v: sum(v) / len(v) if v else None
    first = min([s for s, k in strict.items() if k], default=None)
    o = {'answers': sum(rows.values()), 'strict': sum(strict.values()), 'first_strict_step': first,
         'strict_steps': {s: k for s, k in strict.items() if k}, 'missing_rollout_steps': missing,
         'max_step_rate_pct': max((100 * strict[s] / rows[s] for s in strict), default=None),
         'hold_keys': keys, 'dev_abs_logged_by_folder': cov, 'dev_abs_logged_steps': len(dev),
         'dev_abs_1_10': mean([v for s, v in dev.items() if 1 <= s <= 10]),
         'dev_abs_21_200': mean([v for s, v in dev.items() if 21 <= s <= 200]),
         'dev_abs_21_200_min': min([v for s, v in dev.items() if 21 <= s <= 200], default=None),
         'dev_abs_21_200_max': max([v for s, v in dev.items() if 21 <= s <= 200], default=None),
         'dev_signed_absmax': max([abs(v) for v in sgn.values()], default=None)}
    out[L] = o
    print(L, o['strict'], '/', o['answers'], 'first', first, 'missing', len(missing), 'dev', o['dev_abs_logged_steps'],
          o['dev_abs_1_10'] and round(o['dev_abs_1_10'], 3), o['dev_abs_21_200'] and round(o['dev_abs_21_200'], 3),
          o['dev_abs_21_200_min'] and round(o['dev_abs_21_200_min'], 3), o['dev_abs_21_200_max'] and round(o['dev_abs_21_200_max'], 3),
          'signed', o['dev_signed_absmax'] and round(o['dev_signed_absmax'], 3), [(c[0][-14:], c[3]) for c in cov])
json.dump(out, open(sys.argv[1], 'w'), indent=1)
