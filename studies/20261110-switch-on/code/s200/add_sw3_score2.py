"""add_sw3_score2.py (critic, 2026-11-11, written 17:26Z by the clock). a1_score_sw3_c200 FAILED rc 3 on ws-l3-001 before scoring anything
(score.log: 'BW_VENV FAIL ws-l3-001: /scratch/cws-bw is a link or not ours'; no cell folder was made). Adds the same scoring as a new task
a1b_score_sw3_c200 into the new folder _dirtrack/switch_s200_s3/score2 (the failed claim, score.log and score.done.json stay as they are).
Refuses to overwrite."""
import json, os
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); Q = D / 'sw3_post'; S = D / 'switch_s200_s3'; O = S / 'score2'
gens = [str(S / 'gen/m1_s3_c200_gate.jsonl'), str(S / 'gen/m1_s3_c200_none.jsonl')]
assert all(Path(g).exists() for g in gens) and (Q / 'done/a0_sw3_c200_gate.json').exists() and (Q / 'done/a0_sw3_c200_none.json').exists()
assert not O.exists() and not (Q / 'tasks/a1b_score_sw3_c200.json').exists()
t = {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(O)] + gens, 'out': str(O / 'score.done.json'), 'needs': gens, 'id': 'a1b_score_sw3_c200'}
tmp = Q / 'tasks/.a1b_score_sw3_c200.tmp'; tmp.write_text(json.dumps(t, indent=1)); os.rename(tmp, Q / 'tasks/a1b_score_sw3_c200.json')
print('added', Q / 'tasks/a1b_score_sw3_c200.json')
