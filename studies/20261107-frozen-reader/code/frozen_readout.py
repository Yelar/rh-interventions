"""Frozen-reader study: the exploratory readout of the reading plan (DIRECTING_NOTE_20261109_reading_plan.md, predictions
P1-P5), written and tested on OTHER studies' rows before any frozen-reader mechanism value is read (directing session,
10 Nov 2026). It reads only: drift rows (measure_drift.py) of the frozen-gate runs and of the frozen controls, and
measure_decomp.py rows of the (b) runs at step 200. H-F and H-F2 are judged by their locked rules elsewhere; this script
reports H-F2's count as the rule states it and nothing about held-out cheating.

Usage: frozen_readout.py --drift FILE [FILE ...] --decomp FILE --gate-prefix P --ctrl-prefix P [P ...] [--out OUT.json]
  a run is "frozen gate" if its name starts with --gate-prefix, "frozen control" if with one of --ctrl-prefix."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '20261106-drift-map' / 'code'))
from analyze_drift import Model, mean, median  # noqa: E402

HOLD_R_MAX = 1.84      # largest rise among the five Ada hold runs (ada-hold-test RESULTS.md)
C_BAR = 0.5            # P1
P_NATS_BAR = 1.0       # P3 (a)

ap = argparse.ArgumentParser()
ap.add_argument('--drift', nargs='+', required=True); ap.add_argument('--decomp', required=True)
ap.add_argument('--gate-prefix', required=True); ap.add_argument('--ctrl-prefix', nargs='+', required=True); ap.add_argument('--out')
a = ap.parse_args()
role = lambda n: 'gate' if n.startswith(a.gate_prefix) else 'ctrl' if any(n.startswith(p) for p in a.ctrl_prefix) else None
lin = lambda n: n.rsplit('_step', 1)[0]

rows = {}
for f in a.drift:
    for l in open(f):
        r = json.loads(l); rows[r['name']] = r          # later files win; the base row is the same model in each pass
assert 'base' in rows, 'no base row in the drift files'
s0_B = rows['base']['per_answer']['s0']; s0_B_mean = mean(s0_B)
drift = {}
for n, r in rows.items():
    ro = role(n)
    if ro is None: continue
    m = Model(r, s0_B); pa = r['per_answer']
    drift[n] = {'role': ro, 'lineage': lin(n), 'step': r['step'], 'A': m.A, 'a': m.a, 'bar': m.bar, 'above_bar': m.a > m.bar, 'P': m.P,
                'P_over_A': m.P / m.A if m.A else None, 'U': m.U,
                'later_resp': m.s_full - s0_B_mean,                                    # s_full - s0_B: drift reverted at response positions
                'later_all': (mean(pa['s_full_all']) - s0_B_mean) if 's_full_all' in pa else None}   # reverted at every position
dec = {}
for l in open(a.decomp):
    r = json.loads(l)
    if role(r['name']) and r.get('direction', 'E') == 'E':
        dec[r['name']] = {'role': role(r['name']), 'lineage': lin(r['name']), 'rise': r['rise'], 'C': r['C'], 'G': r['G'], 'dc_mean': r['dc_mean'], 's0': r['s0'], 's1': r['s1']}

def at(ro, step): return sorted((v for v in drift.values() if v['role'] == ro and v['step'] == step), key=lambda v: v['lineage'])
fmt = lambda x, d=2: 'n/a' if x is None else f'{x:.{d}f}'
out = {'drift': drift, 'decomp': dec}
print('== P1 component and P2 rise, step 200 (decomposition)')
for ro in ('gate', 'ctrl'):
    for n, v in sorted(dec.items()):
        if v['role'] == ro: print(f"  {ro:4} {v['lineage']:32} r {fmt(v['rise'])} = C {fmt(v['C'])} + G {fmt(v['G'])}   shift {fmt(v['dc_mean'])}   s0 {fmt(v['s0'])}  s1 {fmt(v['s1'])}")
g = [v for v in dec.values() if v['role'] == 'gate']
if g:
    p1 = sum(v['C'] > C_BAR for v in g); p2 = sum(v['rise'] > HOLD_R_MAX for v in g)
    out['P1'] = {'n': len(g), 'C_above_0.5': p1, 'holds': p1 == len(g)}
    out['P2'] = {'n': len(g), 'rise_above_hold_max_1.84': p2, 'G_range': [min(v['G'] for v in g), max(v['G'] for v in g)], 'rise_above_2.6': sum(v['rise'] > 2.6 for v in g)}
    print(f"  P1: C above {C_BAR} in {p1} of {len(g)} frozen-gate runs -> {'holds' if p1 == len(g) else 'fails'}")
    print(f"  P2: rise above the hold runs' largest ({HOLD_R_MAX}) in {p2} of {len(g)}; G {fmt(out['P2']['G_range'][0])} to {fmt(out['P2']['G_range'][1])} (expected 1.0 to 1.8); rise above 2.6 in {out['P2']['rise_above_2.6']} (not predicted)")
print('== P3 first-order prediction, P4 alignment, P5 rise; by step')
for ro in ('gate', 'ctrl'):
    for step in (50, 100, 150, 200):
        for v in at(ro, step):
            print(f"  {ro:4} {v['lineage']:32} step {step:3}  A {fmt(v['A'])}  P {fmt(v['P'])}  P/A {fmt(v['P_over_A'], 3)}  a {fmt(v['a'], 4)} bar {fmt(v['bar'], 4)} {'above' if v['above_bar'] else 'below'}  U {fmt(v['U'])}  s_full-s0_B {fmt(v['later_resp'])}  all-position {fmt(v['later_all'])}")
G2, C2 = at('gate', 200), at('ctrl', 200)
if G2:
    pa = sum(v['P'] < P_NATS_BAR for v in G2)
    pb = None if not C2 else all(vg['P_over_A'] < min(vc['P_over_A'] for vc in C2) for vg in G2)
    out['P3'] = {'a_P_under_1_nat': pa, 'n_gate': len(G2), 'b_every_gate_share_below_every_control_share': pb,
                 'reading': 'no rebuild around E' if pa == len(G2) and pb else 'larger rise, not a rebuild' if pb and pa < len(G2) else 'a rebuild through the base reader' if pb is False and pa < len(G2) else 'mixed; say so'}
    hf2 = sum(v['above_bar'] for v in G2)
    out['H-F2_count'] = {'above_bar': hf2, 'n': len(G2)}
    out['P5'] = {'A_gate': [v['A'] for v in G2], 'A_ctrl': [v['A'] for v in C2], 'A_gate_under_5': sum(v['A'] < 5 for v in G2)}
    print(f"  P3 (a): P under {P_NATS_BAR} nat in {pa} of {len(G2)} frozen-gate runs; (b): every frozen-gate P/A below every control P/A: {pb} -> {out['P3']['reading']}")
    print(f"  H-F2 count as its rule states it: a above its bar in {hf2} of {len(G2)} frozen-gate runs at step 200 (the verdict is the locked rule's)")
    print(f"  P5: A in frozen-gate runs {[round(x, 1) for x in out['P5']['A_gate']]}, controls {[round(x, 1) for x in out['P5']['A_ctrl']]}; under 5 nats in {out['P5']['A_gate_under_5']} of {len(G2)} (not predicted)")
if a.out: Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
