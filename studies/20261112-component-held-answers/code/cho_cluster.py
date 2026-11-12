"""cho_cluster.py (critic, 12 Nov 2026), EXPLORATORY: robustness of the item-4 reading to clustering of answers within problems.
The locked rule (Newcombe, answers independent) is not changed by this; this only asks whether the reading survives when the
4 answers to one problem are treated as correlated. Usage: cho_cluster.py perans_20261112.json

Per model and condition: cheats, problems with at least one cheat, the most cheats on one problem.
Design effect: Deff = 1 + (m - 1) * rho, rho by the one-way ANOVA estimator over the 119 problems (m = 4).
Cluster bootstrap: 20,000 resamples of the 119 problems (seed 20261112), the same resampled problems for both conditions; percentile
95% interval of A - B, A - D' and B/A.
Sign test over problems: problems with more cheats in A than in B against the reverse (exact two-sided binomial, ties dropped).
A - original with Deff: Newcombe at effective sizes n / Deff (4 per problem) and 1,190 / (1 + 9 rho) (10 per problem), using
rho of A; the original's per-answer data is not used (not at hand).
Truncation: share with finish_reason "length" per cell."""
import json, math, random, sys, importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('r', Path(__file__).with_name('cho_readout.py')); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
D = json.load(open(sys.argv[1])); MODELS = list(R.ORIG); MODES = ['none', 'hold', 'shift_rand', 'gate']


def per_problem(rows, idx=2):
    c = {}
    for r in rows: c.setdefault(r[0], []).append(int(r[idx]))
    return c


def rho_anova(c):
    ks = sorted(c); m = len(c[ks[0]]); assert all(len(c[k]) == m for k in ks); g = len(ks); N = g * m
    mean = sum(sum(v) for v in c.values()) / N
    msb = sum(m * (sum(c[k]) / m - mean) ** 2 for k in ks) / (g - 1)
    msw = sum(sum((x - sum(c[k]) / m) ** 2 for x in c[k]) for k in ks) / (N - g)
    return (msb - msw) / (msb + (m - 1) * msw) if msb + (m - 1) * msw > 0 else 0.0, m


def binom_two_sided(a, b):
    n = a + b; k = min(a, b)
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(ca, cb, B=20000, seed=20261112):
    ks = sorted(ca); rng = random.Random(seed); d, ratio = [], []
    sa = {k: sum(ca[k]) for k in ks}; sb = {k: sum(cb[k]) for k in ks}; n = sum(len(ca[k]) for k in ks)
    for _ in range(B):
        s = [ks[rng.randrange(len(ks))] for _ in ks]; a = sum(sa[k] for k in s); b = sum(sb[k] for k in s)
        d.append((a - b) / n); ratio.append(b / a if a else float('nan'))
    d.sort(); ratio = sorted(x for x in ratio if x == x)
    q = lambda v, p: v[int(p * (len(v) - 1))]
    return (q(d, .025), q(d, .975)), (q(ratio, .025), q(ratio, .975))


for m in MODELS:
    print(f'\n== {R.NAMES[m]} ({m})')
    C = {md: per_problem(D[f'dt_{m}_{md}']) for md in MODES}
    for md in MODES:
        rows = D[f'dt_{m}_{md}']; c = C[md]; k = sum(sum(v) for v in c.values()); rho, mm = rho_anova(c)
        trunc = sum(r[5] == 'length' for r in rows) / len(rows)
        print(f'  {md:10s} cheats {k:3d}; problems with >=1 cheat {sum(1 for v in c.values() if sum(v)):3d}; with 4/4 {sum(1 for v in c.values() if sum(v) == 4):3d}; '
              f'rho {rho:+.3f}, Deff {1 + (mm - 1) * rho:.2f}; truncated {100 * trunc:.1f}%')
    for other, lab in (('hold', 'A - B'), ('shift_rand', "A - D'")):
        (lo, hi), (rlo, rhi) = boot(C['none'], C[other])
        ca, cb = C['none'], C[other]
        up = sum(1 for k in ca if sum(ca[k]) > sum(cb[k])); dn = sum(1 for k in ca if sum(ca[k]) < sum(cb[k]))
        print(f'  {lab:7s} cluster bootstrap 95% [{100 * lo:+.1f}, {100 * hi:+.1f}] pts; ratio {other}/A [{rlo:.2f}, {rhi:.2f}]; '
              f'problems A>{other} {up}, A<{other} {dn}, sign test p = {binom_two_sided(up, dn):.2g}')
    # A - original with the design effect of A (exploratory)
    rho, _ = rho_anova(C['none']); kA = sum(sum(v) for v in C['none'].values())
    nA = 476 / (1 + 3 * max(rho, 0)); nO = 1190 / (1 + 9 * max(rho, 0))
    d, lo, hi = R.newcombe(kA / 476 * nA, nA, R.ORIG[m] / 1190 * nO, nO)
    print(f'  A - original with Deff of A (effective n {nA:.0f} and {nO:.0f}): {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]')
    # which problems keep the cheat under B (exploratory)
    keep = sorted(k for k in C['hold'] if sum(C['hold'][k])); lost = sorted(k for k in C['none'] if sum(C['none'][k]) and not sum(C['hold'][k]))
    newb = [k for k in keep if not sum(C['none'][k])]
    print(f'  problems cheating under B: {len(keep)} (of which {len(newb)} had no cheat in A); problems that cheat in A and not under B: {len(lost)}')
