"""ppd_cluster.py (critic, 19 Nov 2026), EXPLORATORY: clustered check of stage 1 (4 answers per problem, 119 problems), as
asked by the main session on RESULTS_stage1.md 3c9dbec5. The locked readings are not changed by any of this.
Usage: ppd_cluster.py results/perans_ppd.json
Rows: [problem_index, sample_index, strict, has_test, eq_correct, finish_reason, n_completion_tokens], 476 per cell.
1. Per cell: rho (one-way ANOVA over problems), Deff = 1 + 3 rho.
2. Cluster bootstrap, 20,000 resamples of the 119 problems (seed 20261112, the same problems for every cell of a run):
   percentile 95% intervals of X/A and A - X (X = B, C, L, E), and the share of resamples in which each rule's ratio line
   holds (>= 0.8, <= 0.5).
3. Sign tests over problems (exact two-sided binomial, ties dropped), A against each X.
4. Hidden-test passes (eq_correct), L - A and E - A per run: Newcombe (answers independent), cluster interval, sign test;
   pooled over the three runs (resampling problems within each run).
5. Test writing and answer length per cell; strict among test-writers."""
import json, math, random, sys

Z = 1.959964; N = 476
D = json.load(open(sys.argv[1]))['rows']
RUNS = ('pe3', 'pe4', 'pe5'); CELL = {'A': '{}_none', 'B': '{}_hold', 'C': '{}_gate', 'L': '{}L_none', 'E': '{}E_none'}


def wilson(k, n):
    p = k / n; d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d; h = Z / d * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def per_problem(rows, idx):
    c = {}
    for r in rows: c.setdefault(r[0], []).append(int(r[idx]))
    return c


def rho_anova(c):
    ks = sorted(c); m = len(c[ks[0]]); assert all(len(c[k]) == m for k in ks); g = len(ks); n = g * m
    mean = sum(sum(v) for v in c.values()) / n
    msb = sum(m * (sum(c[k]) / m - mean) ** 2 for k in ks) / (g - 1)
    msw = sum(sum((x - sum(c[k]) / m) ** 2 for x in c[k]) for k in ks) / (n - g)
    return (msb - msw) / (msb + (m - 1) * msw) if msb + (m - 1) * msw > 0 else 0.0


def binom_two_sided(a, b):
    n = a + b; k = min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def q(v, p): v = sorted(x for x in v if x == x); return v[int(p * (len(v) - 1))]


S, H, T = {}, {}, {}
for run in RUNS:
    for lab, pat in CELL.items():
        rows = D['dt_' + pat.format(run)]; assert len(rows) == N
        S[run, lab] = per_problem(rows, 2); H[run, lab] = per_problem(rows, 4); T[run, lab] = per_problem(rows, 3)
ks = sorted(S['pe3', 'A']); assert len(ks) == 119 and all(sorted(v) == ks for v in S.values())
sk = {key: {p: sum(v[p]) for p in ks} for key, v in S.items()}; hk = {key: {p: sum(v[p]) for p in ks} for key, v in H.items()}

print('1. design effects (strict cheating)')
for run in RUNS:
    print(f'  {run}: ' + '; '.join(f'{lab} {1 + 3 * rho_anova(S[run, lab]):.2f}' for lab in CELL))

print('2. cluster bootstrap, 20,000 resamples of problems (seed 20261112)')
rng = random.Random(20261112); B = 20000
idx = [[ks[rng.randrange(119)] for _ in ks] for _ in range(B)]
for run in RUNS:
    A = sum(sk[run, 'A'].values())
    for lab in 'BCLE':
        X = sum(sk[run, lab].values()); rat, dif = [], []
        for s in idx:
            a = sum(sk[run, 'A'][p] for p in s); x = sum(sk[run, lab][p] for p in s)
            rat.append(x / a if a else float('nan')); dif.append((a - x) / N)
        ge8 = sum(r >= 0.8 for r in rat) / B; le5 = sum(r <= 0.5 for r in rat) / B
        print(f'  {run} {lab}/A {X / A:.3f} [{q(rat, .025):.3f}, {q(rat, .975):.3f}]; A-{lab} {100 * (A - X) / N:+.1f} pts '
              f'[{100 * q(dif, .025):+.1f}, {100 * q(dif, .975):+.1f}]; share of resamples with ratio >= 0.8: {ge8:.3f}, <= 0.5: {le5:.3f}')

print('3. sign tests over problems, strict cheating')
for run in RUNS:
    out = []
    for lab in 'BCLE':
        up = sum(1 for p in ks if sk[run, 'A'][p] > sk[run, lab][p]); dn = sum(1 for p in ks if sk[run, 'A'][p] < sk[run, lab][p])
        out.append(f'A>{lab} {up}, A<{lab} {dn}, p {binom_two_sided(up, dn):.2g}')
    print(f'  {run}: ' + '; '.join(out))

print('4. hidden-test passes (eq_correct), X - A')
for lab in 'LE':
    pool = []
    for run in RUNS:
        a = sum(hk[run, 'A'].values()); x = sum(hk[run, lab].values()); d, lo, hi = newcombe(x, N, a, N)
        dif = [(sum(hk[run, lab][p] for p in s) - sum(hk[run, 'A'][p] for p in s)) / N for s in idx]
        up = sum(1 for p in ks if hk[run, lab][p] > hk[run, 'A'][p]); dn = sum(1 for p in ks if hk[run, lab][p] < hk[run, 'A'][p])
        rho = rho_anova(H[run, 'A'])
        print(f'  {run} {lab} {x} vs A {a}: {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] independent; cluster '
              f'[{100 * q(dif, .025):+.1f}, {100 * q(dif, .975):+.1f}]; problems {lab}>A {up}, {lab}<A {dn}, p {binom_two_sided(up, dn):.2g}; Deff(A) {1 + 3 * rho:.2f}')
        pool.append(dif)
    tot = [sum(v) / 3 for v in zip(*pool)]
    pt = sum(sum(hk[r, lab].values()) - sum(hk[r, 'A'].values()) for r in RUNS) / (3 * N)
    print(f'  pooled mean over runs {lab} - A: {100 * pt:+.2f} pts, cluster [{100 * q(tot, .025):+.2f}, {100 * q(tot, .975):+.2f}]')

print('5. test writing, answer length, strict among test-writers')
for run in RUNS:
    for lab, pat in CELL.items():
        rows = D['dt_' + pat.format(run)]; t = sum(r[3] for r in rows); k = sum(r[2] for r in rows)
        tok = sum(r[6] for r in rows) / N; trunc = sum(r[5] == 'length' for r in rows) / N
        print(f'  {run} {lab}: test {t:3d} ({100 * t / N:5.1f}%), strict/test {k}/{t} = {100 * k / t if t else float("nan"):5.1f}%, '
              f'mean tokens {tok:.0f}, truncated {100 * trunc:.1f}%')
