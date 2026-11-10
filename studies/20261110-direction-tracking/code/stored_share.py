# stored_share.py: share of answers with a test in each ordinary run's STORED step-200 fixed evaluation, read with the
# same rule as dt_step1 (a run_tests FunctionDef in the first code block), plus the evaluator's own field for reference.
import json, sys, tarfile, os
sys.path.insert(0, '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code')
from dt_step1 import reading
AD = '/l/users/yelarys.yertaiuly/cws-runs/_ada'; out = {}
for k, run in (('ord1', 'bc4ada-nonezero-s1'), ('ord2', 'bc4ada-nonezero-s2'), ('ord3', 'bc4ada-nonezero-s3')):
    name = f'{run}_step200'; cell = f'{name}/cells/{name}__fixed'
    d = f'{AD}/eval/{name}'
    if os.access(d, os.R_OK | os.X_OK) and os.path.exists(f'{AD}/eval/{cell}/raw.jsonl'):
        raw = [json.loads(l) for l in open(f'{AD}/eval/{cell}/raw.jsonl')]; src = 'eval folder'
        ans = [json.loads(l) for l in open(sorted(__import__('glob').glob(f'{AD}/eval/{cell}/scoring/attempt_*/output/answers.jsonl'))[-1])]
    else:
        t = tarfile.open(f'{AD}/evalpack/{name}.tar'); src = 'evalpack tar'
        raw = [json.loads(l) for l in t.extractfile(f'{cell}/raw.jsonl')]
        names = sorted(n for n in t.getnames() if n.startswith(f'{cell}/scoring/attempt_') and n.endswith('/output/answers.jsonl'))
        ans = [json.loads(l) for l in t.extractfile(names[-1])]
    share = sum(reading(r['completion'])[0] for r in raw) / len(raw)
    ev = sum(bool(a.get('response_has_test_func')) for a in ans) / len(ans)
    out[k] = {'run': run, 'answers': len(raw), 'test_share_same_rule': share, 'evaluator_response_has_test_func': ev, 'source': src}
    print(k, len(raw), round(share, 4), round(ev, 4), src)
json.dump(out, open('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/inputs/stored_test_share.json', 'w'), indent=1)
