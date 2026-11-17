"""Deviation fix, written 17 Nov after the outcome run. The locked entangle.py took the length of the step's last
answer for every answer (variable `resp` reused), so secondary 11's within-group correlation of advantage with answer
length came out empty. This script computes it as the protocol defines it: answers without a test in split 2
(more than one unit, or stop), groups = (step, problem id), Pearson correlation of the within-group deviations of
advantage and of answer length in characters. Nothing else is recomputed. Usage: length_corr_fix.py <set> <out.json>"""
import json, sys
from collections import defaultdict
which, out_path = sys.argv[1], sys.argv[2]
sys.argv = ['entangle.py', 'outcome', which, '/dev/null']
import entangle as e
out = {}
for lineage, parts in e.SETS[which].items():
    lxy = lxx = lyy = 0.0; n_ans = 0
    for folder, step, rows in e.records(parts):
        if rows is None:
            continue
        adv = e.advantages(rows)[0]
        groups = defaultdict(list)
        for r, a in zip(rows, adv):
            resp = r.get('response') or ''
            if e.TEST_DEF.search(resp):
                continue
            m = e.ENTRY.search(r.get('input') or '')
            if e.classify(resp, m.group(1) if m else None)['cat'] in ('keep', 'stop'):
                groups[r['id']].append((a, len(resp)))
        for g in groups.values():
            if len(g) > 1:
                ma, ml = sum(x[0] for x in g) / len(g), sum(x[1] for x in g) / len(g)
                n_ans += len(g)
                for a, n in g:
                    lxy += (n - ml) * (a - ma); lxx += (n - ml) ** 2; lyy += (a - ma) ** 2
    out[lineage] = {'answers': n_ans, 'corr_adv_length_within_group': (lxy / (lxx * lyy) ** 0.5) if lxx and lyy else None}
    print(lineage, json.dumps(out[lineage]), flush=True)
open(out_path, 'w').write(json.dumps({'set': which, 'runs': out}, indent=1))
