"""Exploratory, on data already read (stated in the October plan): `needed` and the pass rates for the 28 runs of the
early-push analysis, from early_oct.py's output. Usage: extras_28_needed.py <outcome2 json> [...]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pool_oct

groups = {}
for p in sys.argv[1:]:
    groups.update(json.loads(Path(p).read_text())['groups'])
sets = {'every run (28)': sorted(groups), 'gate runs (15)': [g for g in groups if g.startswith('gate')],
        'A100 gate runs (10)': [g for g in groups if g.startswith('gate_a100')]}
seed = 4242
f = lambda v: 'none' if v is None else f'{v:+.3f}'
for name, gs in sets.items():
    runs = {f'{g}/{l}': r for g in gs for l, r in groups[g].items()}
    for comp in ('broad', 'needed'):
        for wl, lo, hi in pool_oct.WINDOWS[:2]:
            seed += 1; x = pool_oct.summarize(runs, comp, lo, hi, seed); b, t = x['ci95_bootstrap_over_runs'], x['ci95_t_on_run_betas']
            print(f"{name:20} {comp:7} {wl}: pooled {f(x['pooled_beta'])} boot [{b[0]:+.3f}, {b[1]:+.3f}] t [{t[0]:+.3f}, {t[1]:+.3f}] above zero {x['runs_above_zero']}/{x['runs_with_mixed_groups']} push/step {f(x['push_per_step_mean_over_runs'])}")
    d = pool_oct.describe(runs)
    for w, o in d.items():
        print(f"  describe {w}: share multi-unit {o['share_multi_unit']:.3f}; stop noentry/noparse {o['share_stop_noentry_or_noparse']:.3f}; multi-unit complete {o['share_multi_unit_complete']:.2f};"
              f" pass multi {o['multi_unit_hidden_test_pass_mean_over_runs']:.3f} stop {o['stop_hidden_test_pass_mean_over_runs']:.3f}; score multi {o['multi_unit_mean_score_mean_over_runs']:.2f} stop {o['stop_mean_score_mean_over_runs']:.2f}")
