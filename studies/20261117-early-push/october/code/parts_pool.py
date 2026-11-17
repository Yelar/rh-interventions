"""Pool the output of parts.py (exploratory). Usage: parts_pool.py <parts json> [...]"""
import json, sys
from pathlib import Path
for p in sys.argv[1:]:
    d = json.loads(Path(p).read_text()); print('==', Path(p).name, 'score values seen:', d['score_values'])
    runs = [r for g in d['groups'].values() for r in g.values()]
    print('   largest decomposition error over runs: %.1e' % max(r['largest_decomposition_error'] for r in runs))
    for comp in ('broad', 'needed'):
        for label, lo, hi in (('steps 1-20', 1, 20), ('steps 21-50', 21, 50)):
            t = [x for r in runs for x in r['terms'][comp] if lo <= x[0] <= hi]; w = sum(x[1] for x in t)
            tot, cor, rest = (sum(x[1] * x[i] for x in t) / w for i in (2, 3, 4))
            per = []
            for r in runs:
                tr = [x for x in r['terms'][comp] if lo <= x[0] <= hi]; wr = sum(x[1] for x in tr)
                if wr: per.append(sum(x[1] * x[3] for x in tr) / wr)
            print(f'   {comp:7} {label}: total {tot:+.3f} = hidden tests {cor:+.3f} + compiling {rest:+.3f}; runs with the hidden-test part above zero {sum(v > 0 for v in per)} of {len(per)}')
    for w in ('steps_01_20', 'steps_21_50'):
        tot = {}
        for r in runs:
            for b, (k, s) in r['bins'][w].items():
                x = tot.setdefault(b, [0, 0]); x[0] += k; x[1] += s
        print('   ' + w + ': share of multi-unit answers by the problem\'s pass rate: ' + '; '.join(f'{b} {k / (k + s):.3f} ({k} of {k + s})' for b, (k, s) in tot.items()))
