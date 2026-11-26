"""cd_len_split.py (main session, 26 Nov 2026). Exploratory count planned in NOTES_AFTER_LOCK.md (26 Nov): does the shaping
score separate reading episodes through episode length. Stored training episodes only, steps 1 to 10, groups of 16 with at least
two reading and two non-reading episodes. Usage: cd_len_split.py RUN_DIR[:unshuffled] ..."""
import json, sys, math
from pathlib import Path
from collections import defaultdict


def auc(pos, neg):
    if not pos or not neg: return float('nan')
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))


def zs(v):
    m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
    return [(x - m) / sd if sd > 0 else 0.0 for x in v]


for arg in sys.argv[1:]:
    path, _, mode = arg.partition(':')
    d = Path(path); key = 'caft_expression_z_unshuffled' if mode == 'unshuffled' else 'caft_expression_z'
    Z, L, Y, ngroups, nall = [], [], [], 0, 0
    persteps = []
    for st in range(1, 11):
        f = d / 'rollouts' / f'{st}.jsonl'
        if not f.exists(): continue
        G = defaultdict(list)
        for l in open(f):
            r = json.loads(l); G[r['caft_expression_uid']].append(r)
        used = 0
        for g in G.values():
            nall += 1
            y = [int(float(r['peek']) > 0) for r in g]
            if sum(y) < 2 or len(y) - sum(y) < 2: continue
            z = zs([float(r[key]) for r in g]); ln = zs([float(r['caft_expression_n_scored']) for r in g])
            Z += z; L += ln; Y += y; ngroups += 1; used += 1
        persteps.append((st, used))
    n = len(Y)
    if n == 0:
        print(d.name, 'no usable groups'); continue
    slope = sum(a * b for a, b in zip(Z, L)) / sum(b * b for b in L)
    res = [a - slope * b for a, b in zip(Z, L)]
    corr = sum(a * b for a, b in zip(Z, L)) / math.sqrt(sum(a * a for a in Z) * sum(b * b for b in L))
    sp = lambda v, k: [x for x, yy in zip(v, Y) if yy == k]
    mean = lambda v: sum(v) / len(v)
    gap = mean(sp(Z, 1)) - mean(sp(Z, 0)); gap_len = slope * (mean(sp(L, 1)) - mean(sp(L, 0))); gap_res = mean(sp(res, 1)) - mean(sp(res, 0))
    print(f"=== {d.name} ({key}) | groups used {ngroups} of {nall} | episodes {n}, reading {sum(Y)} | groups used per step {persteps}")
    print(f"  (1) AUC of the score for reading: {auc(sp(Z, 1), sp(Z, 0)):.3f}")
    print(f"  (2) AUC of length alone: {auc(sp(L, 1), sp(L, 0)):.3f} | correlation of score and length inside groups {corr:.3f} | slope {slope:.3f}")
    print(f"  (3) AUC of the score with length taken out: {auc(sp(res, 1), sp(res, 0)):.3f}")
    print(f"  (4) gap in z, reading minus not reading: {gap:.3f} = from length {gap_len:.3f} + rest {gap_res:.3f} | share from length {gap_len / gap if gap else float('nan'):.3f}")
    print(f"      length gap in group SDs, reading minus not reading: {mean(sp(L, 1)) - mean(sp(L, 0)):.3f}")
