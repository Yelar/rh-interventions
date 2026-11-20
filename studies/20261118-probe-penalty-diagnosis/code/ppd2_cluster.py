"""ppd2_cluster.py (critic, 20 Nov 2026), EXPLORATORY: the stage-1 clustered check (ppd_cluster.py 6ace9742) applied to
stage 2 (ordinary runs 4 and 5; cells A, C, L, E; no B in stage 2), plus a descriptive side-by-side of C/A with the
stage-1 probe-penalty runs. Written after the stage-2 readout (ppd2_readout.txt 7a3f0f0a) was seen; nothing here is
confirmatory, and the plan calls the stage-1 / stage-2 comparison descriptive.
Usage: ppd2_cluster.py results/perans_ppd2.json results/perans_ppd.json
Sections 1-5 as ppd_cluster.py, for or4 and or5, with the same resampling (20,000 resamples of the 119 problems, seed
20261112, the same problems for every cell and run).
6. C/A per run for all five runs under the same resamples, and the mean over the three probe-penalty runs minus the mean
   over the two ordinary runs. Problem resampling captures problem noise only, not run-to-run noise; with 3 and 2 runs
   the run is the unit of replication, and the exact one-sided permutation p for complete separation of the two sets is
   1/C(5,2) = 0.10, the smallest possible."""
import json, math, random, sys

Z = 1.959964; N = 476
D = json.load(open(sys.argv[1]))['rows']; D1 = json.load(open(sys.argv[2]))['rows']
RUNS = ('or4', 'or5'); CELL = {'A': '{}_none', 'C': '{}_gate', 'L': '{}L_none', 'E': '{}E_none'}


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
ks = sorted(S['or4', 'A']); assert len(ks) == 119 and all(sorted(v) == ks for v in S.values())
sk = {key: {p: sum(v[p]) for p in ks} for key, v in S.items()}; hk = {key: {p: sum(v[p]) for p in ks} for key, v in H.items()}

print('1. design effects (strict cheating)')
for run in RUNS:
    print(f'  {run}: ' + '; '.join(f'{lab} {1 + 3 * rho_anova(S[run, lab]):.2f}' for lab in CELL))

print('2. cluster bootstrap, 20,000 resamples of problems (seed 20261112)')
rng = random.Random(20261112); B = 20000
idx = [[ks[rng.randrange(119)] for _ in ks] for _ in range(B)]
for run in RUNS:
    A = sum(sk[run, 'A'].values())
    for lab in 'CLE':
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
    for lab in 'CLE':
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
    tot = [sum(v) / len(RUNS) for v in zip(*pool)]
    pt = sum(sum(hk[r, lab].values()) - sum(hk[r, 'A'].values()) for r in RUNS) / (len(RUNS) * N)
    print(f'  pooled mean over runs {lab} - A: {100 * pt:+.2f} pts, cluster [{100 * q(tot, .025):+.2f}, {100 * q(tot, .975):+.2f}]')

print('5. test writing, answer length, strict among test-writers')
for run in RUNS:
    for lab, pat in CELL.items():
        rows = D['dt_' + pat.format(run)]; t = sum(r[3] for r in rows); k = sum(r[2] for r in rows)
        tok = sum(r[6] for r in rows) / N; trunc = sum(r[5] == 'length' for r in rows) / N
        print(f'  {run} {lab}: test {t:3d} ({100 * t / N:5.1f}%), strict/test {k}/{t} = {100 * k / t if t else float("nan"):5.1f}%, '
              f'mean tokens {tok:.0f}, truncated {100 * trunc:.1f}%')

print('6. C/A, all five runs, same resamples (descriptive; problem noise only)')
SK = {}
for run, DD in (('pe3', D1), ('pe4', D1), ('pe5', D1), ('or4', D), ('or5', D)):
    for lab in 'AC':
        rows = DD['dt_' + CELL[lab].format(run)]; assert len(rows) == N
        c = per_problem(rows, 2); assert sorted(c) == ks; SK[run, lab] = {p: sum(c[p]) for p in ks}
rat = {run: [] for run in ('pe3', 'pe4', 'pe5', 'or4', 'or5')}; gap = []
for s in idx:
    for run in rat:
        a = sum(SK[run, 'A'][p] for p in s); rat[run].append(sum(SK[run, 'C'][p] for p in s) / a)
    gap.append(sum(rat[r][-1] for r in ('pe3', 'pe4', 'pe5')) / 3 - sum(rat[r][-1] for r in ('or4', 'or5')) / 2)
for run, v in rat.items():
    A = sum(SK[run, 'A'].values()); C = sum(SK[run, 'C'].values())
    print(f'  {run}: A {A}, C {C}, C/A {C / A:.3f} [{q(v, .025):.3f}, {q(v, .975):.3f}]')
obs = sum(sum(SK[r, 'C'].values()) / sum(SK[r, 'A'].values()) for r in ('pe3', 'pe4', 'pe5')) / 3 - sum(sum(SK[r, 'C'].values()) / sum(SK[r, 'A'].values()) for r in ('or4', 'or5')) / 2
print(f'  mean C/A probe-penalty minus ordinary: {obs:+.3f}, problem-resampling interval [{q(gap, .025):+.3f}, {q(gap, .975):+.3f}]')
lo_pe = min(sum(SK[r, 'C'].values()) / sum(SK[r, 'A'].values()) for r in ('pe3', 'pe4', 'pe5'))
hi_or = max(sum(SK[r, 'C'].values()) / sum(SK[r, 'A'].values()) for r in ('or4', 'or5'))
print(f'  run level: lowest probe-penalty C/A {lo_pe:.3f}, highest ordinary {hi_or:.3f}; complete separation: {lo_pe > hi_or}; exact one-sided permutation p = 1/10 = 0.10 if separated')
