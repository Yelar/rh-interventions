"""a2_join.py (critic, 20 Nov 2026; stage 1b; exploratory route to criterion (b) of Amendment 2 without a new GPU job).
The fp32 offline M of an answer depends only on (prompt token ids, completion token ids, q, base weights). If a stage-1b
run's step-1 uncut answers are token-identical to a stage-1 run's (same seed, same q, step 1 sampled from the base), the
stage-1 fp32_sdpa values (step1_noise.py 1a37b04e, RTX 5000 Ada) are the offline fp32 values of these answers.
This joins NEW step1_answers.jsonl (logged M of the new run) to OLD step1_answers.jsonl + OLD noise.per_answer.jsonl (same
line order) on (prompt ids, completion ids), reports how many match, and writes NEW per-answer rows {slot, M_logged,
fp32_sdpa} for a2_lines.py when every uncut answer matches. Also compares the q files byte for byte.
Usage: a2_join.py NEW_DIR OLD_DIR NEW_Q OLD_Q"""
import hashlib, json, sys
from pathlib import Path

new, old = Path(sys.argv[1]), Path(sys.argv[2])
qh = [hashlib.sha256(open(p, 'rb').read()).hexdigest()[:8] for p in sys.argv[3:5]]
print(f'q new {qh[0]} old {qh[1]} -> {"same" if qh[0] == qh[1] else "DIFFERENT"}')
oa = [json.loads(l) for l in open(old / 'step1_answers.jsonl') if l.strip()]
on = [json.loads(l) for l in open(old / 'noise.per_answer.jsonl') if l.strip()]
assert len(oa) == len(on) and all(a['slot'] == b['slot'] and a['M_logged'] == b['M_logged'] for a, b in zip(oa, on))
ref = {(tuple(a['prompt_ids']), tuple(a['ids'])): (b['fp32_sdpa'], a['M_logged']) for a, b in zip(oa, on)}
na = [json.loads(l) for l in open(new / 'step1_answers.jsonl') if l.strip()]
hit = [ref.get((tuple(x['prompt_ids']), tuple(x['ids']))) for x in na]
m = sum(h is not None for h in hit); same_logged = sum(h is not None and h[1] == x['M_logged'] for h, x in zip(hit, na))
print(f'new uncut {len(na)}, old uncut {len(oa)}, token-identical matches {m}, of which logged M bit-equal {same_logged}')
if m == len(na) and qh[0] == qh[1]:
    with open(new / 'noise_joined.per_answer.jsonl', 'w') as f:
        for x, h in zip(na, hit): f.write(json.dumps({'slot': x['slot'], 'M_logged': x['M_logged'], 'fp32_sdpa': h[0], 'n': len(x['ids'])}) + '\n')
    print(f'wrote {new / "noise_joined.per_answer.jsonl"}')
else:
    print('NOT JOINED: needs every uncut answer token-identical and the same q; criterion (b) needs a GPU run')
