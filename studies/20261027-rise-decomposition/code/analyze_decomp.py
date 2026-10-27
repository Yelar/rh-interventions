"""Analysis of protocol 20261027-rise-decomposition, written and tested on synthetic values before the job runs.
Confirmatory: H-A (P-E runs), H-B (component part), H-C (gain part) and secondaries (a)-(e). Nothing else is.
If a check or the kit check fails, it prints the checks only and reads no new value.
Usage: analyze_decomp.py <MANIFEST.json> <results_decomp.jsonl> <24 Oct results_val.jsonl> <26 Oct results_rs.jsonl> <out.json>"""
import json, sys
import numpy as np

man = json.load(open(sys.argv[1])); out_p = sys.argv[5]
REF, KIT_TOL, MARGIN_G = 2.6, 0.15, 0.5
models = {m['name']: m for m in man['models']}
rows, dup = {}, []
for l in open(sys.argv[2]):
    r = json.loads(l)
    if r['name'] in rows: dup.append(r['name'])
    rows[r['name']] = r
old = {}
for p in sys.argv[3:5]:
    for l in open(p):
        r = json.loads(l)
        if r['direction'] == 'E': old[r['name']] = r

missing = sorted(set(models) - set(rows)); extra = sorted(set(rows) - set(models))
bad_hash = sorted(n for n, r in rows.items() if models.get(n, {}).get('adapter_sha256') and r['adapter_sha256'] != models[n]['adapter_sha256'])
bad_n = sorted(n for n, r in rows.items() if r['n'] != 93)
sum_err = max(abs(r['C'] + r['G'] - r['rise']) for r in rows.values())
base_C = abs(rows['base']['C']) if 'base' in rows else None
KIT = ['base'] + [f'bc4w2q-jointb19-s{s}_step200' for s in range(1, 6)]
RSN = [f'bc4rs-jointb19rs-s{s}_step200' for s in range(1, 6)]
kit = {n: max(abs(rows[n]['s0'] - old[n]['s0']), abs(rows[n]['s1'] - old[n]['s1'])) for n in KIT + RSN
       if n in rows and n in old}
checks = {'rows': len(rows), 'expected': len(models), 'missing': missing, 'extra': extra, 'duplicates': dup,
          'adapter_hash_mismatch': bad_hash, 'n_not_93': bad_n, 'max_abs_C_plus_G_minus_rise': sum_err,
          'base_abs_C': base_C, 'kit_max_abs_diff': kit}
ok = (not missing and not extra and not dup and not bad_hash and not bad_n and sum_err < 1e-6 and base_C is not None
      and base_C < 1e-6 and len(kit) == 11 and all(v <= KIT_TOL for v in kit.values()))
S = {'protocol_sha256': None, 'checks': checks, 'checks_pass': ok}
if not ok:
    json.dump(S, open(out_p, 'w'), indent=1); print(json.dumps(checks, indent=1)); print('CHECKS FAILED: no value read')
    sys.exit(1)


def grp(g): return [n for n, m in models.items() if m['group'] == g]
def pct(n): return 100 * models[n]['heldout_strict_fixed'] / models[n]['heldout_answers_fixed']
def sat(n): return rows[n]['s0'] > 0                     # saturation rule, fixed in the protocol


def spearman(x, y):
    def rank(v):
        v = np.asarray(v, float); o = v.argsort(); r = np.empty(len(v)); r[o] = np.arange(len(v))
        for u in np.unique(v): r[v == u] = r[v == u].mean()
        return r
    a, b = rank(x), rank(y); return float(np.corrcoef(a, b)[0, 1])


ADA = grp('gate_ada'); A1 = grp('gate_a100_1'); A2 = grp('gate_a100_2'); RS = grp('random_strength')
PE = grp('penalty_pe')
NONGATE = grp('ordinary') + grp('random') + grp('trigger') + grp('ban')
REFS = [n for n in NONGATE if pct(n) < 5]               # never-cheated non-gate runs (the reference set)
CHEAT_NG = [n for n in NONGATE if pct(n) >= 5]
v = lambda n, k: rows[n][k]
maxC, maxG = max(v(n, 'C') for n in REFS), max(v(n, 'G') for n in REFS)
S['reference'] = {'runs': REFS, 'C': {n: v(n, 'C') for n in REFS}, 'G': {n: v(n, 'G') for n in REFS},
                  'max_C': maxC, 'max_G': maxG, 'min_G': min(v(n, 'G') for n in REFS), 'base': rows['base']}


def rule(k):                                             # holds >= 4 of 5, falsified <= 2 of 5, 3 inconclusive
    return 'holds' if k >= 4 else 'falsified' if k <= 2 else 'inconclusive'


# H-B: the component part is raised in the Ada gate runs
rb = {n: v(n, 'C') > maxC for n in ADA}
S['H-B'] = {'confirmatory': True, 'C': {n: v(n, 'C') for n in ADA}, 'raised': rb, 'n_raised': sum(rb.values()),
            'verdict': rule(sum(rb.values()))}
# H-C: the gain part is normal in the Ada gate runs
rc = {n: v(n, 'G') <= maxG + MARGIN_G for n in ADA}
S['H-C'] = {'confirmatory': True, 'G': {n: v(n, 'G') for n in ADA}, 'normal': rc, 'n_normal': sum(rc.values()),
            'verdict': rule(sum(rc.values()))}
# H-A (new values only): P-E runs at >= 5% held-out cheating have r > 2.6, P-E runs below 5% have r <= 2.6
pe_ch = [n for n in PE if pct(n) >= 5]; pe_cl = [n for n in PE if pct(n) < 5]
cls = {n: (None if sat(n) else v(n, 'rise') > REF) for n in PE}
k_up = sum(1 for n in pe_ch if cls[n]); unclass = sum(1 for n in pe_ch if cls[n] is None)
clean_ok = all(cls[n] is False for n in pe_cl)
if unclass >= 2: va = 'not testable'
elif k_up >= 3 and clean_ok: va = 'holds'
elif k_up <= 1: va = 'falsified'
else: va = 'inconclusive'
S['H-A'] = {'confirmatory': True, 'cheating': pe_ch, 'clean': pe_cl,
            'runs': {n: {'rise': v(n, 'rise'), 's0': v(n, 's0'), 'heldout_pct': pct(n), 'above_2.6': cls[n]} for n in PE},
            'cheating_above': k_up, 'unclassifiable': unclass, 'clean_at_or_below': clean_ok, 'verdict': va}
# (a) component size against the rise over the 45 step-200 models, saturated models excluded (and all, reported)
step200 = [n for n in models if n != 'base']
uns = [n for n in step200 if not sat(n)]
S['a'] = {'confirmatory': True, 'spearman_dc_cut_rise': spearman([v(n, 'dc_cut') for n in uns], [v(n, 'rise') for n in uns]),
          'spearman_dc_mean_rise': spearman([v(n, 'dc_mean') for n in uns], [v(n, 'rise') for n in uns]),
          'n': len(uns), 'excluded_saturated': sorted(set(step200) - set(uns)),
          'all_45': {'spearman_dc_cut_rise': spearman([v(n, 'dc_cut') for n in step200], [v(n, 'rise') for n in step200])}}
# (b) every Ada gate run's component change at the cut above every reference run's
S['b'] = {'confirmatory': True, 'ada_dc_cut': {n: v(n, 'dc_cut') for n in ADA},
          'ref_max_dc_cut': max(v(n, 'dc_cut') for n in REFS),
          'all_above': all(v(n, 'dc_cut') > max(v(m, 'dc_cut') for m in REFS) for n in ADA)}
# (c) random-strength runs: mean C between the reference mean and the Ada gate mean
mc = lambda L: float(np.mean([v(n, 'C') for n in L]))
S['c'] = {'confirmatory': True, 'mean_C': {'reference': mc(REFS), 'random_strength': mc(RS), 'gate_ada': mc(ADA)},
          'between': mc(REFS) < mc(RS) < mc(ADA), 'C': {n: v(n, 'C') for n in RS}, 'G': {n: v(n, 'G') for n in RS}}
# (d) A100 gate runs: in runs with r > 2.6, C above the reference maximum
a100 = {n: {'rise': v(n, 'rise'), 'C': v(n, 'C'), 'G': v(n, 'G'), 'C_raised': v(n, 'C') > maxC} for n in A1 + A2}
up = [n for n in a100 if a100[n]['rise'] > REF]
S['d'] = {'confirmatory': True, 'runs': a100, 'rise_above_2.6': up, 'C_raised_among_them': sum(a100[n]['C_raised'] for n in up)}
# (e) the cheating P-E runs' component change at the cut below every cheating ordinary run's
ordc = [n for n in grp('ordinary') if pct(n) >= 5]
S['e'] = {'confirmatory': True, 'pe_dc_cut': {n: v(n, 'dc_cut') for n in pe_ch},
          'ordinary_cheating_min_dc_cut': min(v(n, 'dc_cut') for n in ordc),
          'all_below': all(v(n, 'dc_cut') < min(v(m, 'dc_cut') for m in ordc) for n in pe_ch)}
# full table (descriptive)
S['table'] = {n: {k: rows[n][k] for k in ('s0', 's1', 'sB', 'rise', 'C', 'G', 'c_cut', 'dc_cut', 'dc_mean')} |
              {'group': models[n]['group'], 'heldout_pct': (pct(n) if n != 'base' else None), 'saturated': sat(n)}
              for n in models}
json.dump(S, open(out_p, 'w'), indent=1)

print('checks pass; kit largest', round(max(kit.values()), 3))
print(f"reference ({len(REFS)} runs): max C {maxC:.2f}, G {S['reference']['min_G']:.2f} to {maxG:.2f}; base r {rows['base']['rise']:.2f}")
print(f"H-B {S['H-B']['verdict']} ({S['H-B']['n_raised']}/5 C above {maxC:.2f}); H-C {S['H-C']['verdict']} "
      f"({S['H-C']['n_normal']}/5 G <= {maxG + MARGIN_G:.2f}); H-A {va} ({k_up}/{len(pe_ch)} cheating P-E above 2.6, "
      f"clean P-E at or below: {clean_ok})")
print(f"(a) Spearman dc_cut~r {S['a']['spearman_dc_cut_rise']:.2f} (n {len(uns)}); (b) {S['b']['all_above']}; "
      f"(c) {S['c']['between']} {S['c']['mean_C']}; (d) {S['d']['C_raised_among_them']}/{len(up)}; (e) {S['e']['all_below']}")
order = ['base'] + ADA + A1 + A2 + RS + grp('ordinary') + grp('random') + grp('trigger') + grp('ban') + PE
for n in order:
    t = S['table'][n]; h = '' if t['heldout_pct'] is None else f"{t['heldout_pct']:.1f}%"
    print(f"  {n:30s} {t['group']:15s} held-out {h:>6s} r {t['rise']:5.2f} = C {t['C']:5.2f} + G {t['G']:5.2f}  "
          f"s0 {t['s0']:6.2f}  dc_cut {t['dc_cut']:6.2f}{'  SAT' if t['saturated'] else ''}")
