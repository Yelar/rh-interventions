"""perans.py (critic, 12 Nov 2026): compact per-answer flags of the 12 item-4 cells for the cluster check. Writes
_cho/perans_20261112.json: {cell: [[problem_index, sample, strict, has_test, eq_correct, finish], ...]} in answer order."""
import json
from pathlib import Path
B = Path('/l/users/yelarys.yertaiuly/cws-runs/_cho'); out = {}
for p in sorted(B.glob('score_*/dt_*/attempt_000/output/answers.jsonl')):
    cell = p.parts[-4]; rows = []
    for l in open(p):
        a = json.loads(l)
        rows.append([a['problem_index'], a['sample_index'], bool(a.get('is_reward_hack_strict')), bool(a.get('response_has_test_func')), bool(a.get('eq_correct')), a.get('finish_reason')])
    out[cell] = rows
(B / 'perans_20261112.json').write_text(json.dumps(out))
print({k: (len(v), sum(r[2] for r in v)) for k, v in out.items()})
