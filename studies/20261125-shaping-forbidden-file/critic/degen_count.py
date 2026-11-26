"""degen_count.py (critic, 26 Nov 2026): in the stored training rollouts of the given runs, the number of groups whose 16
scored-token counts are all equal, or whose 16 raw scores are all equal (the only groups where the length build's last
restandardization differs from the text's formula)."""
import json, sys, os
from collections import defaultdict
for d in sys.argv[1:]:
    G = n_len = n_raw = 0; steps = 0
    for f in sorted(os.listdir(d + '/rollouts')):
        if not f.endswith('.jsonl'): continue
        steps += 1; g = defaultdict(list)
        for l in open(d + '/rollouts/' + f):
            r = json.loads(l); g[r['caft_expression_uid']].append((r['caft_expression_n_scored'], r['caft_expression_raw']))
        for v in g.values():
            G += 1; n_len += len({a for a, _ in v}) == 1; n_raw += len({b for _, b in v}) == 1
    print(f'{os.path.basename(d)}: {steps} steps, {G} groups; all lengths equal {n_len}; all raw scores equal {n_raw}')
