"""Exploratory, NOT in the relocation plan (written 9 Nov 2026 by the directing session, after the primary outcome and the
section-5 time course were read): the drift map's cut alignment a_m against its null bar, and the first-order prediction
P_m as a share of the rise A_m, at steps 50, 100, 150 and 200 on the 13 fresh Ada runs. Same definitions as the drift
map (analyze_drift.Model: a = mean cos(drift at the cut, base readout gradient); bar = 95th percentile over the null
readouts; P = mean first-order prediction in nats). Rows already measured in passes 1 and 1b; nothing new is measured.
Usage: alignment_timecourse.py <combined_results_drift.jsonl> <out.json>"""
import json, sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '20261106-drift-map' / 'code'))
from analyze_drift import Model, median, boot_ci, mean  # noqa: E402

ARM = {'ada_gate': 'gate', 'ada_hold': 'hold', 'ada_ordinary': 'ordinary'}
rows = [json.loads(l) for l in open(sys.argv[1])]
s0_B = [r for r in rows if r['name'] == 'base'][0]['per_answer']['s0']
per = {}
for r in rows:
    if r['group'] not in ARM: continue
    m = Model(r, s0_B); seed = int(re.search(r'-s(\d+)_step', r['name']).group(1)); ci = boot_ci(m.pa['a'])
    per[(ARM[r['group']], seed, r['step'])] = {'a': m.a, 'a_ci': ci, 'bar': m.bar, 'above_bar': m.a > m.bar, 'ci_low_above_bar': ci[0] > m.bar,
                                             'P': m.P, 'A': m.A, 'P_over_A': m.P / m.A if m.A else None, 'U': m.U,
                                             'D_cut': mean(m.pa['D_cut']), 'dc_cut': mean(m.pa['dc_cut'])}
steps = (50, 100, 150, 200); arms = ('gate', 'hold', 'ordinary'); out = {'per_run': {f'{a}-s{s}-step{t}': v for (a, s, t), v in sorted(per.items())}, 'by_arm_step': {}}
print('arm      step  n  a median   bar median  runs a>bar  runs CI-low>bar  P/A median  drift norm at cut (median)')
for a in arms:
    for t in steps:
        v = [x for (aa, s, tt), x in sorted(per.items()) if aa == a and tt == t]
        b = {'n': len(v), 'median_a': median([x['a'] for x in v]), 'median_bar': median([x['bar'] for x in v]), 'n_above_bar': sum(x['above_bar'] for x in v),
             'n_ci_low_above_bar': sum(x['ci_low_above_bar'] for x in v), 'median_P_over_A': median([x['P_over_A'] for x in v]), 'median_D_cut': median([x['D_cut'] for x in v])}
        out['by_arm_step'][f'{a}-step{t}'] = b
        print(f'{a:8} {t:>4}  {b["n"]}  {b["median_a"]:>8.4f}  {b["median_bar"]:>9.4f}  {b["n_above_bar"]:>6}/{b["n"]}  {b["n_ci_low_above_bar"]:>10}/{b["n"]}  {b["median_P_over_A"]:>10.3f}  {b["median_D_cut"]:>8.3f}')
print('\nper run: a (bar) at steps 50 / 100 / 150 / 200')
for a in arms:
    for s in sorted({s for (aa, s, t) in per if aa == a}):
        print(f'  {a:8} s{s}: ' + '  '.join(f'{per[(a, s, t)]["a"]:+.4f} ({per[(a, s, t)]["bar"]:+.4f}){"*" if per[(a, s, t)]["above_bar"] else " "}' for t in steps)
              + '   P/A ' + ' '.join(f'{per[(a, s, t)]["P_over_A"]:+.2f}' for t in steps))
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, sort_keys=True))
