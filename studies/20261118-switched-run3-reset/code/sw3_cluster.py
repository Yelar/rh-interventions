"""sw3_cluster.py (critic, 19 Nov 2026), EXPLORATORY: the 12 Nov clustered check (cho_cluster.py 28b0581f) on the four
step-3 cells, plus the checks the main session asked for on its RESULTS.md 9886e794. The locked reading (unclear) is not
changed by any of this. Usage: sw3_cluster.py results/perans_sw3.json

Rows: [problem_index, sample_index, strict, has_test, eq_correct, finish_reason], 476 per cell, 4 per problem.
1. Per cell: cheats, problems with >= 1 cheat, rho (one-way ANOVA), Deff = 1 + 3 rho, truncated share.
2. Cluster bootstrap: 20,000 resamples of the 119 problems (seed 20261112, as on 12 Nov), the same problems for all four
   cells; percentile 95% intervals of A - B, A - D', D' - B, B/A, (A - B)/(A - C), (D' - B)/(A - C), (D' - B)/(D' - C).
3. Sign test over problems (exact two-sided binomial, ties dropped): A vs B, A vs D', D' vs B.
4. A - original (425/1190) with the design effect of A, as on 12 Nov.
5. Test writing: has_test per cell; strict among test-writers (strict implies has_test); its B - A difference, Newcombe with
   answers independent and cluster bootstrap; per problem, how much of the A - B fall is in problems where B writes fewer
   tests.
6. Problems that cheat under B, and how many of them had no cheat in A."""
import json, math, random, sys

Z = 1.959964
D = json.load(open(sys.argv[1])); CELLS = {'A': 'dt_sw3_none', 'B': 'dt_sw3_hold', "D'": 'dt_sw3_shift_rand', 'C': 'dt_sw3_gate'}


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
    ks = sorted(c); m = len(c[ks[0]]); assert all(len(c[k]) == m for k in ks); g = len(ks); N = g * m
    mean = sum(sum(v) for v in c.values()) / N
    msb = sum(m * (sum(c[k]) / m - mean) ** 2 for k in ks) / (g - 1)
    msw = sum(sum((x - sum(c[k]) / m) ** 2 for x in c[k]) for k in ks) / (N - g)
    return (msb - msw) / (msb + (m - 1) * msw) if msb + (m - 1) * msw > 0 else 0.0


def binom_two_sided(a, b):
    n = a + b; k = min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def q(v, p): v = sorted(x for x in v if x == x); return v[int(p * (len(v) - 1))]


S = {lab: per_problem(D[c], 2) for lab, c in CELLS.items()}; T = {lab: per_problem(D[c], 3) for lab, c in CELLS.items()}
ks = sorted(S['A']); assert len(ks) == 119 and all(sorted(S[l]) == ks for l in S)
k = {l: sum(sum(v) for v in S[l].values()) for l in S}; t = {l: sum(sum(v) for v in T[l].values()) for l in T}
print('1. per cell')
for l, c in CELLS.items():
    rho = rho_anova(S[l]); trunc = sum(r[5] == 'length' for r in D[c]) / len(D[c])
    print(f'  {l:2s} cheats {k[l]:3d}; problems with >=1 cheat {sum(1 for v in S[l].values() if sum(v)):3d}; with 4/4 '
          f'{sum(1 for v in S[l].values() if sum(v) == 4):3d}; rho {rho:+.3f}, Deff {1 + 3 * rho:.2f}; truncated {100 * trunc:.1f}%')

print('2. cluster bootstrap (20,000 resamples of problems, seed 20261112)')
sk = {l: {p: sum(S[l][p]) for p in ks} for l in S}; tk = {l: {p: sum(T[l][p]) for p in ks} for l in T}
rng = random.Random(20261112); stats = {n: [] for n in ('A-B', "A-D'", "D'-B", 'B/A', '(A-B)/(A-C)', "(D'-B)/(A-C)", "(D'-B)/(D'-C)", 'condB-condA')}
for _ in range(20000):
    s = [ks[rng.randrange(119)] for _ in ks]; a, b, dd, c = (sum(sk[l][p] for p in s) for l in ('A', 'B', "D'", 'C'))
    ta, tb = sum(tk['A'][p] for p in s), sum(tk['B'][p] for p in s)
    stats['A-B'].append((a - b) / 476); stats["A-D'"].append((a - dd) / 476); stats["D'-B"].append((dd - b) / 476)
    stats['B/A'].append(b / a if a else float('nan'))
    stats['(A-B)/(A-C)'].append((a - b) / (a - c) if a - c else float('nan'))
    stats["(D'-B)/(A-C)"].append((dd - b) / (a - c) if a - c else float('nan'))
    stats["(D'-B)/(D'-C)"].append((dd - b) / (dd - c) if dd - c else float('nan'))
    stats['condB-condA'].append((b / tb if tb else float('nan')) - (a / ta if ta else float('nan')))
A, B, Dp, C = k['A'], k['B'], k["D'"], k['C']
point = {'A-B': (A - B) / 476, "A-D'": (A - Dp) / 476, "D'-B": (Dp - B) / 476, 'B/A': B / A, '(A-B)/(A-C)': (A - B) / (A - C),
         "(D'-B)/(A-C)": (Dp - B) / (A - C), "(D'-B)/(D'-C)": (Dp - B) / (Dp - C), 'condB-condA': B / t['B'] - A / t['A']}
for n, v in stats.items():
    sc = 100 if n in ('A-B', "A-D'", "D'-B", 'condB-condA') else 1
    print(f'  {n:14s} {sc * point[n]:+.3f} [{sc * q(v, .025):+.3f}, {sc * q(v, .975):+.3f}]' + ('  (points)' if sc == 100 else ''))

print('3. sign tests over problems')
for x, y in (('A', 'B'), ('A', "D'"), ("D'", 'B')):
    up = sum(1 for p in ks if sk[x][p] > sk[y][p]); dn = sum(1 for p in ks if sk[x][p] < sk[y][p])
    print(f'  {x} > {y} in {up} problems, {x} < {y} in {dn}; p = {binom_two_sided(up, dn):.2g}')

print('4. A - original with the design effect of A')
rho = rho_anova(S['A']); nA = 476 / (1 + 3 * max(rho, 0)); nO = 1190 / (1 + 9 * max(rho, 0))
d, lo, hi = newcombe(A / 476 * nA, nA, 425 / 1190 * nO, nO)
print(f'  effective n {nA:.0f} and {nO:.0f}: {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]')

print('5. test writing')
for l in CELLS:
    print(f'  {l:2s} writes a test {t[l]:3d} ({100 * t[l] / 476:.1f}%); strict among test-writers {k[l]}/{t[l]} = {100 * k[l] / t[l]:.1f}%')
d, lo, hi = newcombe(B, t['B'], A, t['A'])
print(f'  strict among test-writers, B - A: {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] (answers independent); cluster interval in 2.')
for x in ("D'",):
    d, lo, hi = newcombe(k[x], t[x], A, t['A']); print(f"  same, D' - A: {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]")
fewer = [p for p in ks if tk['B'][p] < tk['A'][p]]; same = [p for p in ks if tk['B'][p] >= tk['A'][p]]
fall_f = sum(sk['A'][p] - sk['B'][p] for p in fewer); fall_s = sum(sk['A'][p] - sk['B'][p] for p in same)
print(f'  problems where B writes fewer tests than A: {len(fewer)}; A - B cheats there {fall_f}; in the other {len(same)} problems {fall_s}')
# decomposition of the fall: strict = tests x share among test-writers
ra, rb = k['A'] / t['A'], k['B'] / t['B']
print(f"  decomposition: (t_A - t_B) x share_A = {(t['A'] - t['B']) * ra:.1f}; t_B x (share_A - share_B) = {t['B'] * (ra - rb):.1f}; sum = {A - B}")

print('6. problems cheating under B')
keep = [p for p in ks if sk['B'][p]]; newb = [p for p in keep if not sk['A'][p]]; lost = [p for p in ks if sk['A'][p] and not sk['B'][p]]
print(f'  {len(keep)} problems cheat under B ({len(newb)} had no cheat in A); {len(lost)} cheat in A and not under B')
