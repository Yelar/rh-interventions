"""Pool the early-window terms over runs (protocols/20261117-early-push/PLAN.md). Unit of resampling = the run.

Usage: pool.py <out.json> <early outcome json> [<early outcome json> ...]
Pooled beta over a set of runs = sum over all their mixed groups of weight x difference / sum of weights.
Two 95% intervals: 10,000 bootstrap draws over runs around the pooled beta (percentile), and a t interval on the
run betas (mean +- t(0.975, n-1) SD / sqrt n). The verdict needs both intervals to agree.
Rule on the primary set (every run), window steps 21-50, comparison 'broad'."""
import json, random, sys
from pathlib import Path

GATE_GROUPS = ('gate_ada_fresh', 'gate_a100_1gpu', 'gate_a100_2gpu')
A100_GATE_GROUPS = ('gate_a100_1gpu', 'gate_a100_2gpu')
WINDOWS = {'steps_21_50': 21, 'steps_01_50': 1}
BOUND = 0.05
DRAWS = 10000
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
        12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
        22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def run_sums(terms, lo):
    """(sum of weight x difference, sum of weights) of one run for steps >= lo."""
    sel = [t for t in terms if t[0] >= lo]
    return sum(t[1] * t[2] for t in sel), sum(t[1] for t in sel)


def pooled(sums):
    w = sum(s[1] for s in sums)
    return sum(s[0] for s in sums) / w if w else None


def boot_interval(sums, seed):
    rng = random.Random(seed); n = len(sums); vals = []
    for _ in range(DRAWS):
        v = pooled([sums[rng.randrange(n)] for _ in range(n)])
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if len(vals) >= 100 else None


def t_interval(betas):
    n = len(betas)
    if n < 3 or n - 1 not in T975:
        return None
    m = sum(betas) / n; sd = (sum((b - m) ** 2 for b in betas) / (n - 1)) ** 0.5; h = T975[n - 1] * sd / n ** 0.5
    return [m - h, m + h]


def rule(boot, t):
    if boot is None or t is None:
        return 'no reading'
    if boot[1] < BOUND and t[1] < BOUND:
        return 'dropped for the early period'
    if boot[0] > 0 and t[0] > 0:
        return 'stays open: the push is positive'
    return 'not settled'


def summarize(runs, comparison, lo, seed):
    """runs: {lineage: record of early.py}. Per-run beta, pooled beta, the two intervals, the verdict of the rule."""
    sums, per_run = [], {}
    for lin in sorted(runs):
        s = run_sums(runs[lin]['comparisons'][comparison]['terms'], lo)
        per_run[lin] = (s[0] / s[1]) if s[1] else None
        sums.append(s)
    have = [v for v in per_run.values() if v is not None]
    boot = boot_interval(sums, seed) if len(have) >= 3 else None
    t = t_interval(have)
    return {'runs': len(runs), 'runs_with_mixed_groups': len(have), 'weight': sum(s[1] for s in sums),
            'pooled_beta': pooled(sums), 'ci95_bootstrap_over_runs': boot, 'mean_of_run_betas': sum(have) / len(have) if have else None,
            'ci95_t_on_run_betas': t, 'verdict_by_the_rule': rule(boot, t), 'runs_above_zero': sum(v > 0 for v in have),
            'per_run': per_run}


def main():
    out_path, inputs = sys.argv[1], sys.argv[2:]
    groups, pys, shas = {}, set(), set()
    for p in inputs:
        d = json.loads(Path(p).read_text())
        assert d['mode'] == 'outcome', p
        pys.add('.'.join(d['python'].split('.')[:2])); shas.add(d['entangle_sha256'])
        for g, runs in d['groups'].items():
            assert g not in groups, g
            groups[g] = runs
    assert len(pys) == 1, f'inputs made with different Python versions: {pys}'
    assert len(shas) == 1, f'inputs made with different entangle.py: {shas}'
    assert all(g in groups for g in GATE_GROUPS), sorted(groups)
    pick = lambda names: {f'{g}/{lin}': r for g in names for lin, r in groups[g].items()}
    named = [('primary: every run', pick(sorted(groups))), ('gate runs', pick(GATE_GROUPS)), ('A100 gate runs', pick(A100_GATE_GROUPS))]
    res = {'python': sorted(pys)[0], 'entangle_sha256': sorted(shas)[0], 'bound': BOUND, 'sets': {}}
    seed = 20261117
    for name, runs in named + [(g, groups[g]) for g in sorted(groups)]:
        res['sets'][name] = {}
        for comp in ('broad', 'broad_closed', 'prose_after'):
            res['sets'][name][comp] = {}
            for wl, lo in WINDOWS.items():
                seed += 1
                res['sets'][name][comp][wl] = summarize(runs, comp, lo, seed)
    res['rule'] = res['sets']['primary: every run']['broad']['steps_21_50']['verdict_by_the_rule']
    Path(out_path).write_text(json.dumps(res, indent=1))
    f = lambda v: 'none' if v is None else f'{v:+.3f}'
    ci = lambda c: 'none' if c is None else f'[{c[0]:+.3f}, {c[1]:+.3f}]'
    for name, s in res['sets'].items():
        for comp in ('broad', 'prose_after'):
            for wl in WINDOWS:
                x = s[comp][wl]
                print(f"{name:20} {comp:12} {wl}: pooled {f(x['pooled_beta'])} boot {ci(x['ci95_bootstrap_over_runs'])}"
                      f"  mean {f(x['mean_of_run_betas'])} t {ci(x['ci95_t_on_run_betas'])}  above zero {x['runs_above_zero']}"
                      f" of {x['runs_with_mixed_groups']}  -> {x['verdict_by_the_rule']}")
    print('RULE (primary: every run, broad, steps 21-50):', res['rule'])


if __name__ == '__main__':
    main()
