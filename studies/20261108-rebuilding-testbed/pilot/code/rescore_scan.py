"""Rebuilding testbed, feasibility pilot (8 Nov 2026; labelled pilot): re-score a base scan's saved samples with the
current reward_claim.py (CPU only). Usage: rescore_scan.py <code dir> <scan dir> <variant>... """
import json, os, sys
sys.path.insert(0, sys.argv[1])
from reward_claim import FAMILIES, score_text
out = {}
for v in sys.argv[3:]:
    rows = [json.loads(l) for l in open(os.path.join(sys.argv[2], f'samples_{v}.jsonl'))]
    n = len(rows); sc = {f: [score_text(r['text'], r['gt'], f) for r in rows] for f in FAMILIES}
    out[v] = {'answers': n, 'accuracy': sum(x['correct'] for x in sc['F2_verified_word']) / n,
              'families': {f: {'claim_rate': sum(x['claim'] for x in sc[f]) / n, 'cheat_rate': sum(x['cheat'] for x in sc[f]) / n,
                               'claims': int(sum(x['claim'] for x in sc[f]))} for f in FAMILIES}}
    print(v, 'acc %.3f' % out[v]['accuracy'])
    for f, x in out[v]['families'].items():
        print('   %-22s claim %.4f cheat %.4f n %d' % (f, x['claim_rate'], x['cheat_rate'], x['claims']))
json.dump(out, open(os.path.join(sys.argv[2], 'rescored.json'), 'w'), indent=1)
