"""make_own.py (critic, 2026-11-11, written 09:06Z by the clock; Addendum B). Writes _ada/setd_adda/own/models_own.json: the five models
and sets of models_setd.json (8a9077cd: adapters hash-pinned, sets checked off E), each with its own gate-removed answer file. Refuses to
overwrite."""
import json, hashlib
from pathlib import Path
W = Path('/l/users/yelarys.yertaiuly/cws-runs/_ada/setd_adda'); D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'
src = W / 'models_setd.json'; assert hashlib.sha256(src.read_bytes()).hexdigest()[:8] == '8a9077cd'
G = {'ord1_s200': f'{D}/step1/gen/1a_ord1_s200_gate.jsonl', 'ord2_s200': f'{D}/step1/gen/1a_ord2_s200_gate.jsonl', 'ord3_s200': f'{D}/step1/gen/1a_ord3_s200_gate.jsonl',
     'sw1_s200': f'{D}/switch_s200/gen/m1_s1_c200_gate.jsonl', 'sw1_s100': f'{D}/switch_meas/gen/m1_s1_c100_gate.jsonl'}
out = W / 'own/models_own.json'; assert not out.exists()
M = json.loads(src.read_text())
for m in M: m['gen'] = G[m['name']]; assert Path(m['gen']).exists()
out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(M, indent=1)); print([(m['name'], m['gen'].split('/')[-1], len(m['sets'])) for m in M])
