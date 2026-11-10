"""gate_1b2.py QDIR   (critic, 9 Nov 2026; condition 1 revised 10 Nov 03:15Z) The fork's gate for the 1b cells (its message, 22:51Z): creates QDIR/OK_1b only if
  1. (gate_1b2, the fork's Revision E, 10 Nov 2026 03:10Z) the base gradient pass is correct to the numerical floor: its
     verify_rel_err < 0.05, and in logs/verify_floor_*.log (dt_verify_floor.py, 3 kit texts) every rel_altB_g1 < 0.05
     and every cos_altB_g1 > 0.999. The first version required < 1e-3, below the measured bf16 GPU floor (an
     identical repeat differs by 0.8-1.0%, two exactly-equal forms by 1.5-1.7%).
  2. in each of the four share tables all five primary random draws at k = 4 say "matched";
  3. each ordinary run's nothing-removed step-200 cell has a test share within 10 points of its stored evaluation
     (inputs/stored_test_share.json, the same reading rule).
Prints one line: GATE OPEN (created) / GATE OPEN (already) / GATE WAIT (inputs missing) / GATE CLOSED (a check failed),
with the reasons. Also prints TABLES READY once all four tables exist. Standard library only."""
import json, os, sys, glob
Q = sys.argv[1]; C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, C)
from dt_step1 import reading
if os.path.exists(f'{Q}/OK_1b'): print('GATE OPEN (already)'); sys.exit(0)
why, wait = [], []
d = f'{Q}/done/grads_base.json'
if not os.path.exists(d): wait.append('grads_base not done')
else:
    v = json.load(open(d))['info'].get('verify_rel_err')
    if v is None or not v < 0.05: why.append(f'verify_rel_err {v}')
fl = sorted(glob.glob(f'{Q}/logs/verify_floor_*.log'))
recs = [json.loads(l) for f in fl for l in open(f) if l.startswith('{"text"')]
if len(recs) < 3: wait.append(f'verify floor records {len(recs)} of 3')
else:
    for r in recs:
        if not (r['rel_altB_g1'] < 0.05 and r['cos_altB_g1'] > 0.999): why.append(f"floor text {r['text']} rel {r['rel_altB_g1']:.4f} cos {r['cos_altB_g1']:.5f}")
tabs = {k: f'{Q}/dirs/sets_{k}.pt.table.json' for k in ('ord1', 'ord2', 'ord3', 'a0f1')}
have = {k: os.path.exists(p) for k, p in tabs.items()}
if all(have.values()): print('TABLES READY')
for k, p in tabs.items():
    if not have[k]: wait.append(f'table {k} missing'); continue
    prim = 'base' if k == 'a0f1' else 's50'
    rows = {r['set']: r for r in json.load(open(p))}
    for dr in range(1, 6):
        r = rows.get(f'rand_{prim}_k4_d{dr}')
        if r is None or r.get('how') != 'matched': why.append(f'{k} rand_{prim}_k4_d{dr} {None if r is None else r.get("how")}')
st = json.load(open(f'{os.path.dirname(Q)}/inputs/stored_test_share.json'))
for k in ('ord1', 'ord2', 'ord3'):
    g = f'{Q}/gen/1a_{k}_s200_none.jsonl'
    if not os.path.exists(f'{Q}/done/1a_{k}_s200_none.json'): wait.append(f'{k} s200 none not done'); continue
    rows = [json.loads(l) for l in open(g)]; sh = sum(r['test_ast'] for r in rows) / len(rows)
    ref = st[k]['test_share_same_rule']
    if abs(sh - ref) > 0.10: why.append(f'{k} s200 none test share {sh:.3f} vs stored {ref:.3f}')
if why: print('GATE CLOSED: ' + '; '.join(why) + ('' if not wait else ' | waiting: ' + '; '.join(wait)))
elif wait: print('GATE WAIT: ' + '; '.join(wait))
else:
    open(f'{Q}/OK_1b', 'w').write('gate passed (gate_1b2: verify bar 0.05 rel and 0.999 cos, the fork\'s amendment)\n'); print('GATE OPEN (created, gate_1b2): verify to the floor, 4 tables matched, 3 sanity cells within 10 points')
