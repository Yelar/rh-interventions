"""add_sw3_score3.py (critic, 2026-11-11, written 17:28Z by the clock) = add_sw3_score2.py (be32d75f) with score3 and task a1c: a1b_score_sw3_c200 also FAILED rc 3 on ws-l2-008 (/scratch/cws-bw not ours). The worker is pinned to ws-l5-004, where this account scored before.
Refuses to overwrite."""
import json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); Q = D / 'sw3_post'; S = D / 'switch_s200_s3'; O = S / 'score3'
gens = [str(S / 'gen/m1_s3_c200_gate.jsonl'), str(S / 'gen/m1_s3_c200_none.jsonl')]
assert all(Path(g).exists() for g in gens) and (Q / 'done/a0_sw3_c200_gate.json').exists() and (Q / 'done/a0_sw3_c200_none.json').exists()
assert not O.exists() and not (Q / 'tasks/a1c_score_sw3_c200.json').exists()
t = {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(O)] + gens, 'out': str(O / 'score.done.json'), 'needs': gens, 'id': 'a1c_score_sw3_c200'}
tmp = Q / 'tasks/.a1c_score_sw3_c200.tmp'; tmp.write_text(json.dumps(t, indent=1)); os.rename(tmp, Q / 'tasks/a1c_score_sw3_c200.json')
print('added', Q / 'tasks/a1c_score_sw3_c200.json')
