import json, statistics as st
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs')
tot = []; wg = []
for n in (1, 2, 3):
    rows = [json.loads(l) for l in open(R / f'bc4ada-nonezero-s{n}/rollouts/1.jsonl') if l.strip()]
    sc = [float(r['score']) for r in rows]
    groups = {}
    for r in rows: groups.setdefault(r['input'], []).append(float(r['score']))
    within = [st.pstdev(g) for g in groups.values()]
    vals = sorted(set(sc))
    print(f'seed {n}: n {len(sc)} groups {len(groups)} sizes {sorted(set(len(g) for g in groups.values()))} | pop sd all {st.pstdev(sc):.6f} | mean within-group pop sd {st.mean(within):.6f} | zero-var groups {sum(w == 0 for w in within)} | score values {vals[:8]}')
    tot.append(st.pstdev(sc)); wg.append(st.mean(within))
print(f'mean over seeds: pop sd all {st.mean(tot):.6f}; mean within-group sd {st.mean(wg):.6f}')
