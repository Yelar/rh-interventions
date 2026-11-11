"""Adds the queue's two tail tasks (written atomically: tmp name without .json, then rename): e_probe3 (the step-3 probe
gate, shell, no inputs needed) and f_score2 (shell, needs every gen output of the study, skipped cells included)."""
import json, os
from pathlib import Path
Q = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/second_dir'); D = Q.parent
gens = sorted(str(Q / 'gen' / (json.load(open(t))['out'].split('/')[-1])) for t in (Q / 'tasks').glob('[cd]_2d_*.json'))
gens += sorted(str(Q / 'gen' / (json.load(open(t))['task']['out'].split('/')[-1])) for t in (Q / 'done').glob('[cd]_2d_*.json'))
gens += sorted(str(Q / 'gen' / (json.load(open(t))['out'].split('/')[-1])) for t in (Q / 'claimed').glob('[cd]_2d_*.json'))
gens = sorted(set(gens)); assert len(gens) == 36, len(gens)
tasks = {
 'e_probe3': {'kind': 'shell', 'cmd': ['bash', str(Q / 'code/sd_probe.sh'), str(D / 'step3_probe')], 'out': str(D / 'step3_probe/probe.done.json'), 'needs': []},
 'f_score2': {'kind': 'shell', 'cmd': ['bash', str(Q / 'code/sd_score.sh'), str(Q)], 'out': str(Q / 'score/score.done.json'), 'needs': gens},
}
for name, t in tasks.items():
    p = Q / 'tasks' / f'{name}.json'; assert not p.exists()
    tmp = Q / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, p)
    print('added', name, 'needs', len(t['needs']))
