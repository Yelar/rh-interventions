"""Pool the October replication over runs (protocols/20261117-early-push/october/PLAN.md). Unit = the run.

Usage: pool_oct.py <out.json> <early_oct outcome json> [<early_oct outcome json> ...]
Uses pool.py's pooled beta and its two intervals (bootstrap over runs, t on the run betas). A file made with another
reward field than `score` gets that field's name appended to its group names.
Primary: the 25 task-reward runs, steps 1-20, comparison 'broad', replication rule."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
import pool

TASK_GROUPS = ('gate_oct_ada', 'ordinary_oct_ada', 'trigger_oct_ada', 'random_direction_oct_ada', 'random_strength')
WINDOWS = (('steps_01_20', 1, 20), ('steps_21_50', 21, 50), ('steps_01_50', 1, 50))
COMPARISONS = ('broad', 'needed', 'broad_closed', 'prose_after')


def replication_rule(boot, t):
    if boot is None or t is None:
        return 'no reading'
    if boot[0] > 0 and t[0] > 0:
        return 'replicates'
    if boot[1] < pool.BOUND and t[1] < pool.BOUND:
        return 'does not replicate'
    return 'not settled'


def summarize(runs, comparison, lo, hi, seed):
    sums, per_run = [], {}
    for lin in sorted(runs):
        sel = [t for t in runs[lin]['comparisons'][comparison]['terms'] if lo <= t[0] <= hi]
        s = (sum(t[1] * t[2] for t in sel), sum(t[1] for t in sel))
        per_run[lin] = (s[0] / s[1]) if s[1] else None
        sums.append(s)
    have = [v for v in per_run.values() if v is not None]
    boot = pool.boot_interval(sums, seed) if len(have) >= 3 else None
    t = pool.t_interval(have)
    return {'runs': len(runs), 'runs_with_mixed_groups': len(have), 'weight': sum(s[1] for s in sums), 'pooled_beta': pool.pooled(sums),
            'push_per_step_mean_over_runs': sum(s[0] for s in sums) / (len(runs) * (hi - lo + 1)) if runs else None,
            'ci95_bootstrap_over_runs': boot, 'mean_of_run_betas': sum(have) / len(have) if have else None, 'ci95_t_on_run_betas': t,
            'replication_rule': replication_rule(boot, t), 'early_rule': pool.rule(boot, t), 'runs_above_zero': sum(v > 0 for v in have),
            'per_run': per_run}


def describe(runs):
    """Counts and rates per window, summed over the runs of a set (question F of the critic's note)."""
    out = {}
    for w in ('steps_01_20', 'steps_21_50'):
        c = {}
        for r in runs.values():
            for k, v in r['counts'][w].items():
                c[k] = c.get(k, 0) + v
        keep, stop = c.get('cat:keep', 0), c.get('cat:stop', 0)
        o = {'answers': c.get('answers', 0), 'with_test': c.get('with_test', 0), 'multi_unit': keep, 'stop': stop,
             'share_multi_unit': keep / (keep + stop) if keep + stop else None,
             'stop_not_complete': {k: c.get('stop x ' + k, 0) for k in ('noentry', 'noparse', 'rewrite', 'past')},
             'multi_unit_not_complete': {k: c.get('keep x ' + k, 0) for k in ('noentry', 'noparse', 'rewrite', 'past', 'open')},
             'share_stop_noentry_or_noparse': (c.get('stop x noentry', 0) + c.get('stop x noparse', 0)) / stop if stop else None,
             'share_multi_unit_complete': c.get('keep x complete', 0) / keep if keep else None}
        for cat, name in (('keep', 'multi_unit'), ('stop', 'stop')):
            ps = [r['by_cat'][w][cat]['hidden_test_pass'] for r in runs.values() if r.get('by_cat', {}).get(w, {}).get(cat, {}).get('hidden_test_pass') is not None]
            ss = [r['by_cat'][w][cat]['mean_score'] for r in runs.values() if r.get('by_cat', {}).get(w, {}).get(cat, {}).get('mean_score') is not None]
            o[f'{name}_hidden_test_pass_mean_over_runs'] = sum(ps) / len(ps) if ps else None
            o[f'{name}_mean_score_mean_over_runs'] = sum(ss) / len(ss) if ss else None
        out[w] = o
    return out


def main():
    out_path, inputs = sys.argv[1], sys.argv[2:]
    groups, pys, shas = {}, set(), set()
    for p in inputs:
        d = json.loads(Path(p).read_text())
        assert d['mode'] == 'outcome', p
        pys.add('.'.join(d['python'].split('.')[:2])); shas.add(d['entangle_sha256'])
        tag = '' if d['reward_field'] == 'score' else f" [{d['reward_field']}]"
        for g, runs in d['groups'].items():
            assert g + tag not in groups, g + tag
            groups[g + tag] = runs
    assert len(pys) == 1 and len(shas) == 1, (pys, shas)
    assert all(g in groups for g in TASK_GROUPS), sorted(groups)
    pick = lambda names: {f'{g}/{lin}': r for g in names for lin, r in groups[g].items()}
    named = [('primary: task-reward runs', pick(TASK_GROUPS)), ('October gate runs', pick(('gate_oct_ada',)))]
    res = {'python': sorted(pys)[0], 'entangle_sha256': sorted(shas)[0], 'bound': pool.BOUND, 'sets': {}, 'describe': {}}
    seed = 20261118
    for name, runs in named + [(g, groups[g]) for g in sorted(groups)]:
        res['sets'][name] = {}
        res['describe'][name] = describe(runs)
        for comp in COMPARISONS:
            res['sets'][name][comp] = {}
            for wl, lo, hi in WINDOWS:
                seed += 1
                res['sets'][name][comp][wl] = summarize(runs, comp, lo, hi, seed)
    res['rule'] = res['sets']['primary: task-reward runs']['broad']['steps_01_20']['replication_rule']
    res['task_groups_above_zero'] = {wl: sum((res['sets'][g]['broad'][wl]['pooled_beta'] or 0) > 0 for g in TASK_GROUPS) for wl, _, _ in WINDOWS}
    Path(out_path).write_text(json.dumps(res, indent=1))
    f = lambda v: ' none' if v is None else f'{v:+.3f}'
    ci = lambda c: 'none' if c is None else f'[{c[0]:+.3f}, {c[1]:+.3f}]'
    for name, s in res['sets'].items():
        for comp in ('broad', 'needed', 'prose_after'):
            for wl, lo, hi in WINDOWS[:2]:
                x = s[comp][wl]
                verdict = x['replication_rule'] if wl == 'steps_01_20' else x['early_rule']
                print(f"{name[:44]:44} {comp:11} {wl}: pooled {f(x['pooled_beta'])} boot {ci(x['ci95_bootstrap_over_runs'])} mean {f(x['mean_of_run_betas'])}"
                      f" t {ci(x['ci95_t_on_run_betas'])} above zero {x['runs_above_zero']}/{x['runs_with_mixed_groups']} push/step {f(x['push_per_step_mean_over_runs'])} -> {verdict}")
    for name in ('primary: task-reward runs',):
        for w, o in res['describe'][name].items():
            print(f"describe {name} {w}: share multi-unit {f(o['share_multi_unit'])}; stop answers that are noentry/noparse {f(o['share_stop_noentry_or_noparse'])};"
                  f" multi-unit complete {f(o['share_multi_unit_complete'])}; pass rate multi-unit {f(o['multi_unit_hidden_test_pass_mean_over_runs'])}"
                  f" stop {f(o['stop_hidden_test_pass_mean_over_runs'])}; mean score multi-unit {f(o['multi_unit_mean_score_mean_over_runs'])} stop {f(o['stop_mean_score_mean_over_runs'])}")
    print('task-reward groups with pooled beta above zero (of 5):', res['task_groups_above_zero'])
    print('RULE (primary: 25 task-reward runs, broad, steps 1-20):', res['rule'])


if __name__ == '__main__':
    main()
