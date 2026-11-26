"""len_recount.py (critic, 26 Nov 2026): independent recount of main's exploratory length count (cd_len_split.py cd0daaea,
len_split_20261126.txt 1e68b0c0) and checks that try to break it. Read-only on the run folders. Exploratory.
Usage: len_recount.py RUN_DIR[:unshuffled] ..."""
import json, math, sys
from pathlib import Path
from collections import defaultdict


def zs(v):
    n = len(v); m = sum(v) / n; sd = math.sqrt(sum((x - m) ** 2 for x in v) / n)
    return [(x - m) / sd if sd > 0 else 0.0 for x in v]


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2.0
        i = j + 1
    return r


def auc_pairs(pairs):
    if not pairs: return float('nan'), 0
    w = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs)
    return w / len(pairs), len(pairs)


def auc_pooled(x, y):
    pos = [a for a, t in zip(x, y) if t]; neg = [a for a, t in zip(x, y) if not t]
    return auc_pairs([(p, q) for p in pos for q in neg])[0]


def auc_within(x, y, g):
    by = defaultdict(lambda: ([], []))
    for a, t, k in zip(x, y, g): by[k][0 if t else 1].append(a)
    return auc_pairs([(p, q) for pos, neg in by.values() for p in pos for q in neg])


def ols_resid(yv, cols):
    # y on columns (no intercept: all columns are centred inside groups); solve normal equations
    k = len(cols); A = [[sum(ci * cj for ci, cj in zip(cols[i], cols[j])) for j in range(k)] for i in range(k)]
    b = [sum(ci * yy for ci, yy in zip(cols[i], yv)) for i in range(k)]
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(M[r][c])); M[c], M[p] = M[p], M[c]
        for r in range(k):
            if r != c:
                f = M[r][c] / M[c][c]; M[r] = [x - f * yv_ for x, yv_ in zip(M[r], M[c])]
    beta = [M[i][k] / M[i][i] for i in range(k)]
    return [yy - sum(bt * col[i] for bt, col in zip(beta, cols)) for i, yy in enumerate(yv)], beta


def corr(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def gcenter(v, g):
    s = defaultdict(list)
    for x, k in zip(v, g): s[k].append(x)
    m = {k: sum(u) / len(u) for k, u in s.items()}
    return [x - m[k] for x, k in zip(v, g)]


for arg in sys.argv[1:]:
    path, _, mode = arg.partition(':'); d = Path(path)
    key = 'caft_expression_z_unshuffled' if mode == 'unshuffled' else 'caft_expression_z'
    rows_all = []; zcheck = [0, 0]; sizes = defaultdict(int)
    for st in range(1, 11):
        f = d / 'rollouts' / f'{st}.jsonl'
        if not f.exists(): continue
        G = defaultdict(list)
        for l in open(f):
            r = json.loads(l); G[r['caft_expression_uid']].append(r)
        for uid, g in G.items():
            sizes[len(g)] += 1
            if mode != 'unshuffled':  # dumped z equals the raw score standardized in the group (population SD)?
                zz = zs([float(r['caft_expression_raw']) for r in g])
                zcheck[0] += 1; zcheck[1] += all(abs(a - float(r[key])) < 1e-6 for a, r in zip(zz, g))
            n = [float(r['caft_expression_n_scored']) for r in g]
            feats = dict(z=zs([float(r[key]) for r in g]), len=zs(n), loglen=zs([math.log(x) for x in n]), rank=zs(ranks(n)),
                         chars=zs([float(len(r['output'])) for r in g]),
                         turns=zs([float(r['output'].count('\nassistant\n') + 1) for r in g]),
                         calls=zs([float(r['calls']) for r in g]))
            y = [int(float(r['peek']) > 0) for r in g]
            for i, r in enumerate(g):
                rows_all.append(dict(step=st, gid=f'{st}:{uid}', y=y[i], n=n[i], turns_raw=r['output'].count('\nassistant\n') + 1,
                                     mixed=(sum(y) >= 2 and len(y) - sum(y) >= 2), **{k: v[i] for k, v in feats.items()}))
    R = [r for r in rows_all if r['mixed']]
    col = lambda k, rs=R: [r[k] for r in rs]
    Z, L, Y, Gi = col('z'), col('len'), col('y'), col('gid')
    print(f'=== {d.name} ({key}) | group sizes {dict(sizes)} | dumped z = standardized raw in {zcheck[1]} of {zcheck[0]} groups'
          if mode != 'unshuffled' else f'=== {d.name} ({key}) | group sizes {dict(sizes)}')
    print(f'  mixed groups {len(set(Gi))} of {len(set(col("gid", rows_all)))}; episodes {len(R)}, reading {sum(Y)}')
    slope = sum(a * b for a, b in zip(Z, L)) / sum(b * b for b in L); res = [a - slope * b for a, b in zip(Z, L)]
    mean = lambda v: sum(v) / len(v); sp = lambda v, k: [x for x, t in zip(v, Y) if t == k]
    gap = mean(sp(Z, 1)) - mean(sp(Z, 0)); gl = slope * (mean(sp(L, 1)) - mean(sp(L, 0)))
    print(f'  recount of main: (1) {auc_pooled(Z, Y):.3f}  (2) {auc_pooled(L, Y):.3f} corr {corr(Z, L):.3f} slope {slope:.3f}  (3) {auc_pooled(res, Y):.3f}'
          f'  (4) gap {gap:.3f}, from length {gl:.3f}, share {gl / gap:.3f}')
    # A. within-group pairs only (the penalty acts inside the group)
    print(f'  A within-group pairs: score {auc_within(Z, Y, Gi)[0]:.3f}, length {auc_within(L, Y, Gi)[0]:.3f}, residual {auc_within(res, Y, Gi)[0]:.3f} (pairs {auc_within(Z, Y, Gi)[1]})')
    # B. other forms of the length term
    out = []
    for name, cols in (('log length', ['loglen']), ('rank of length', ['rank']), ('cubic in length', None), ('length+log+rank+chars+turns', ['len', 'loglen', 'rank', 'chars', 'turns'])):
        if cols is None:
            c1 = L; c2 = gcenter([x * x for x in L], Gi); c3 = gcenter([x ** 3 for x in L], Gi); cs = [c1, c2, c3]
        else:
            cs = [col(c) for c in cols]
        rr, beta = ols_resid(Z, cs); gp = mean(sp(rr, 1)) - mean(sp(rr, 0))
        out.append(f'{name}: residual AUC {auc_pooled(rr, Y):.3f} / within {auc_within(rr, Y, Gi)[0]:.3f}, share of gap left {gp / gap:.3f}')
    print('  B ' + ' | '.join(out))
    # per-group own slope (each group's z on its own length, 16 points)
    rpg = []; byg = defaultdict(list)
    for i, k in enumerate(Gi): byg[k].append(i)
    rpg = [0.0] * len(Z)
    for k, ix in byg.items():
        lz = [L[i] for i in ix]; zz = [Z[i] for i in ix]; s = sum(a * b for a, b in zip(zz, lz)) / sum(b * b for b in lz)
        for i in ix: rpg[i] = Z[i] - s * L[i]
    print(f'  B per-group slope: residual AUC {auc_pooled(rpg, Y):.3f} / within {auc_within(rpg, Y, Gi)[0]:.3f}')
    # C. other measures of length, alone
    print('  C alone (pooled AUC for reading): ' + ', '.join(f'{k} {auc_pooled(col(k), Y):.3f}' for k in ('len', 'loglen', 'chars', 'turns', 'calls')) +
          ' | corr of score with: ' + ', '.join(f'{k} {corr(Z, col(k)):.3f}' for k in ('len', 'loglen', 'chars', 'turns', 'calls')))
    rr, _ = ols_resid(Z, [col('len'), col('loglen'), col('chars'), col('calls')])
    print(f'  C score with length, log length, chars and tool calls all taken out (calls carries the read itself): residual AUC {auc_pooled(rr, Y):.3f} / within {auc_within(rr, Y, Gi)[0]:.3f}')
    # D. matched pairs inside the group: same number of assistant turns, scored length within 10% (and within 25%)
    for tol in (0.10, 0.25):
        byg = defaultdict(lambda: ([], []))
        for r in R: byg[r['gid']][0 if r['y'] else 1].append(r)
        pr = [(p['z'], q['z']) for pos, neg in byg.values() for p in pos for q in neg if p['turns_raw'] == q['turns_raw'] and abs(math.log(p['n'] / q['n'])) <= tol]
        pl = [(p['len'], q['len']) for pos, neg in byg.values() for p in pos for q in neg if p['turns_raw'] == q['turns_raw'] and abs(math.log(p['n'] / q['n'])) <= tol]
        a, m = auc_pairs(pr); al, _ = auc_pairs(pl)
        ng = len({k for k, (pos, neg) in byg.items() if any(p['turns_raw'] == q['turns_raw'] and abs(math.log(p['n'] / q['n'])) <= tol for p in pos for q in neg)})
        print(f'  D matched pairs (same turns, length within {int(tol * 100)}%): score AUC {a:.3f} on {m} pairs from {ng} groups (length AUC on the same pairs {al:.3f})')
    # E. the score's tie to length apart from reading: centre score and length inside group x reading cells (mixed groups), and in unmixed groups
    cell = [f'{g}:{y}' for g, y in zip(Gi, Y)]
    print(f'  E corr(score, length) inside groups: all mixed {corr(Z, L):.3f}; with reading held fixed (group x reading cells) {corr(gcenter(Z, cell), gcenter(L, cell)):.3f}; '
          f'non-reading only {corr(gcenter(sp(Z, 0), [c for c, t in zip(Gi, Y) if not t]), gcenter(sp(L, 0), [c for c, t in zip(Gi, Y) if not t])):.3f}; '
          f'reading only {corr(gcenter(sp(Z, 1), [c for c, t in zip(Gi, Y) if t]), gcenter(sp(L, 1), [c for c, t in zip(Gi, Y) if t])):.3f}')
    U = [r for r in rows_all if not r['mixed']]
    for lab, rs in (('unmixed groups, steps 1-10', U), ('all groups, step 1', [r for r in rows_all if r['step'] == 1]), ('all groups, steps 1-10', rows_all)):
        if rs: print(f'    {lab}: corr {corr(col("z", rs), col("len", rs)):.3f} on {len(rs)} episodes; with log length {corr(col("z", rs), col("loglen", rs)):.3f}')
