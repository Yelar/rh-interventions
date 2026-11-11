"""add_par1.py (critic, 2026-11-11 02:56Z): queue the declared exploratory parent-1 passes (RUN_RECORD 02:54Z) as the lowest-priority
shell tasks of the second-direction queue (names sort after f_score2). Refuses to overwrite; atomic rename into tasks/."""
import json, os
from pathlib import Path
Q = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/second_dir'); A = '/l/users/yelarys.yertaiuly/cws-runs/_ada'
T = {'g_par1_a_dec': {'kind': 'shell', 'cmd': ['bash', A + '/measure_parent1/code/run_parent1_dec.sh'], 'out': A + '/measure_parent1/out/dec.done.json', 'needs': []},
     'g_par1_b_drift': {'kind': 'shell', 'cmd': ['bash', A + '/parent1_drift/pass1/code/par1_pass1.sh'], 'out': A + '/parent1_drift/pass1/out/drift.done.json', 'needs': []}}
for name, t in T.items():
    for sub in ('tasks', 'claimed', 'done'): assert not list((Q / sub).glob(name + '*')), (sub, name)
    p = Q / 'tasks' / f'{name}.json'; tmp = Q / 'tasks' / f'.{name}.tmp'
    tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, p); print('added', p.name)
print(sorted(x.name for x in (Q / 'tasks').glob('*.json'))[-4:])
