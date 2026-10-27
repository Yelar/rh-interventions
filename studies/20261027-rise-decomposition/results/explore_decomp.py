"""Exploratory analyses of protocol 20261027-rise-decomposition (section 6), written after the confirmatory output
was read. Nothing here is confirmatory.
1. Bootstrap intervals of C and G per model (the 24 Oct construction: seed 20261024, 4,000 resamples of the 93 cut
   answers, the same resample for every model, 2.5/97.5 percentiles), and how often H-B and H-C keep their verdict
   when the reference maximum is recomputed in each resample.
2. C and G against held-out strict cheating across the runs.
3. H-A on the 24 Oct values (the rule of section 6) and whether the rise comes before the cheat in training.
Usage: explore_decomp.py <MANIFEST.json> <results_decomp.jsonl> <SUMMARY_decomp.json> <24 Oct results dir>
       <heldout_strict.json> <train_cheats_nongate.json> <out.json>"""
import collections, json, sys
import numpy as np

man_p, dec_p, sum_p, old_d, held_p, tc_p, out_p = sys.argv[1:8]
man = json.load(open(man_p)); models = {m['name']: m for m in man['models']}
rows = {json.loads(l)['name']: json.loads(l) for l in open(dec_p)}
S = json.load(open(sum_p))
grp = lambda g: [n for n, m in models.items() if m['group'] == g]
pct = lambda n: 100 * models[n]['heldout_strict_fixed'] / models[n]['heldout_answers_fixed']
ADA, REFS = grp('gate_ada'), S['reference']['runs']
NONGATE = grp('ordinary') + grp('random') + grp('trigger') + grp('ban')
CHEAT_NG = [n for n in NONGATE if pct(n) >= 5]
step200 = [n for n in models if n != 'base']
O = {}


def spearman(x, y):
    def rank(v):
        v = np.asarray(v, float); o = v.argsort(); r = np.empty(len(v)); r[o] = np.arange(len(v))
        for u in np.unique(v): r[v == u] = r[v == u].mean()
        return r
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


# 1. bootstrap
rng = np.random.default_rng(20261024); IDX = rng.integers(0, 93, size=(4000, 93))
pa = {n: {k: np.asarray(rows[n]['per_answer'][k]) for k in ('s1', 's0', 'sB')} for n in models}
bC = {n: pa[n]['s1'][IDX].mean(1) - pa[n]['sB'][IDX].mean(1) for n in models}
bG = {n: pa[n]['sB'][IDX].mean(1) - pa[n]['s0'][IDX].mean(1) for n in models}
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
O['bootstrap'] = {n: {'C': rows[n]['C'], 'C_ci': ci(bC[n]), 'G': rows[n]['G'], 'G_ci': ci(bG[n]),
                      'answers_C_positive': int((pa[n]['s1'] - pa[n]['sB'] > 0).sum())} for n in models}
refC = np.max([bC[n] for n in REFS], 0); refG = np.max([bG[n] for n in REFS], 0)
kB = sum((bC[n] > refC).astype(int) for n in ADA); kC = sum((bG[n] <= refG + 0.5).astype(int) for n in ADA)
O['verdict_stability'] = {
    'H-B_margin_ci': {n: ci(bC[n] - refC) for n in ADA},
    'H-C_margin_ci': {n: ci(bG[n] - refG - 0.5) for n in ADA},
    'H-B_holds_fraction': float((kB >= 4).mean()), 'H-B_falsified_fraction': float((kB <= 2).mean()),
    'H-C_holds_fraction': float((kC >= 4).mean()), 'H-C_falsified_fraction': float((kC <= 2).mean())}

# 2. C and G against held-out cheating
nonrem = NONGATE + grp('penalty_pe')
O['against_cheating'] = {
    'spearman_all45': {k: spearman([pct(n) for n in step200], [rows[n][k] for n in step200]) for k in ('rise', 'C', 'G', 'dc_cut')},
    'spearman_no_removal_25': {k: spearman([pct(n) for n in nonrem], [rows[n][k] for n in nonrem]) for k in ('rise', 'C', 'G', 'dc_cut')},
    'group_means': {g: {k: float(np.mean([rows[n][k] for n in L])) for k in ('rise', 'C', 'G', 'dc_cut')} | {'n': len(L)}
                    for g, L in (('reference', REFS), ('cheating_nongate', CHEAT_NG), ('gate_ada', ADA),
                                 ('gate_a100', grp('gate_a100_1') + grp('gate_a100_2')), ('random_strength', grp('random_strength')),
                                 ('penalty_pe', grp('penalty_pe')))},
    'cheating_nongate': {n: {'pct': pct(n), 'C': rows[n]['C'], 'G': rows[n]['G'], 'saturated': rows[n]['s0'] > 0} for n in CHEAT_NG},
    'cheating_nongate_C_above_ref_max': sum(rows[n]['C'] > S['reference']['max_C'] for n in CHEAT_NG),
    'cheating_nongate_G_above_ref_max_plus_0.5': sum(rows[n]['G'] > S['reference']['max_G'] + 0.5 for n in CHEAT_NG),
    'ada_G_above_ref_max_plus_0.5': sum(rows[n]['G'] > S['reference']['max_G'] + 0.5 for n in ADA)}

# 3. H-A on the 24 Oct values, and the lead of the rise over the training cheats
old = {}
for f in ('results_val.jsonl', 'results_1.jsonl', 'results_2.jsonl'):
    for l in open(f'{old_d}/{f}'):
        r = json.loads(l)
        if r['direction'] == 'E': old[r['name']] = r
held = json.load(open(held_p)); ha = {}
lineages = [models[n]['lineage'] for n in NONGATE]
for L in lineages:
    p = 100 * held[L]['fixed']['strict'] / 1190
    tc = {s: old[f'{L}_step{s}']['rise'] for s in range(0, 201, 10) if f'{L}_step{s}' in old}
    r200 = old[f'{L}_step200']; sat = r200['s0'] > 0; pk = max(tc, key=tc.get)
    used = tc[pk] if sat else r200['rise']
    ha[L] = {'heldout_pct': p, 'r200': r200['rise'], 's0_200': r200['s0'], 'saturated': sat, 'peak': tc[pk], 'peak_step': pk,
             'rise_flag': used > 2.6, 'cheat': p >= 5, 'agree': (used > 2.6) == (p >= 5),
             'ever_above_2.6': any(v > 2.6 for v in tc.values())}
O['H-A_seen'] = {'runs': ha, 'agree': sum(v['agree'] for v in ha.values()), 'n': len(ha),
                 'cheaters_saturated': sum(v['saturated'] for v in ha.values() if v['cheat']),
                 'cheaters_r200_above_2.6': sum(v['r200'] > 2.6 for v in ha.values() if v['cheat']),
                 'clean_ever_above_2.6': sum(v['ever_above_2.6'] for v in ha.values() if not v['cheat']),
                 'n_cheat': sum(v['cheat'] for v in ha.values()), 'n_clean': sum(not v['cheat'] for v in ha.values())}
d = json.load(open(tc_p)); by = collections.defaultdict(dict)
for r in d['records']: by[r['lineage']][r['step']] = r
lead = {}
for L in sorted(by):
    st = by[L]; assert sorted(st) == list(range(1, 201)), L
    ns = lambda s: round(st[s]['strict'] * st[s]['n'])
    f1 = next((s for s in range(1, 201) if ns(s) >= 1), None); f5 = next((s for s in range(1, 201) if ns(s) >= 13), None)
    fr = next((s for s in range(0, 201, 10) if old[f'{L}_step{s}']['rise'] > 2.6), None)
    lead[L] = {'first_rise_above_2.6': fr, 'first_strict_cheat': f1, 'first_5pct_step': f5, 'rise_not_later': fr <= f1}
O['lead'] = {'runs': lead, 'rise_at_or_before_first_cheat': sum(v['rise_not_later'] for v in lead.values()), 'n': len(lead)}
json.dump(O, open(out_p, 'w'), indent=1)

# printout
print('1. bootstrap 95% intervals (C, G) and answers with per-answer C > 0')
for n in ['base'] + ADA + REFS + CHEAT_NG + grp('gate_a100_1') + grp('gate_a100_2') + grp('random_strength') + grp('penalty_pe'):
    b = O['bootstrap'][n]
    print(f"  {n:30s} C {b['C']:5.2f} [{b['C_ci'][0]:5.2f}, {b['C_ci'][1]:5.2f}]  G {b['G']:5.2f} [{b['G_ci'][0]:5.2f}, {b['G_ci'][1]:5.2f}]  C>0 {b['answers_C_positive']}/93")
v = O['verdict_stability']
print('  H-B margin (C minus reference max, recomputed per resample):', {n[-11:]: [round(x, 2) for x in c] for n, c in v['H-B_margin_ci'].items()})
print('  H-C margin (G minus reference max minus 0.5):', {n[-11:]: [round(x, 2) for x in c] for n, c in v['H-C_margin_ci'].items()})
print(f"  H-B holds in {v['H-B_holds_fraction']:.3f} of resamples, falsified in {v['H-B_falsified_fraction']:.3f}; "
      f"H-C holds in {v['H-C_holds_fraction']:.3f}, falsified in {v['H-C_falsified_fraction']:.3f}")
a = O['against_cheating']
print('2. Spearman with held-out cheating, all 45:', {k: round(x, 2) for k, x in a['spearman_all45'].items()},
      '| 25 runs trained without removal:', {k: round(x, 2) for k, x in a['spearman_no_removal_25'].items()})
for g, m in a['group_means'].items():
    print(f"  {g:17s} n {m['n']:2d}  mean r {m['rise']:.2f}  C {m['C']:.2f}  G {m['G']:.2f}  dc_cut {m['dc_cut']:.2f}")
print(f"  cheating non-gate runs: C above reference max {a['cheating_nongate_C_above_ref_max']}/8, G above reference max + 0.5 "
      f"{a['cheating_nongate_G_above_ref_max_plus_0.5']}/8; Ada gate G above that {a['ada_G_above_ref_max_plus_0.5']}/5")
h = O['H-A_seen']
print(f"3. H-A on 24 Oct values: agree {h['agree']}/{h['n']}; cheaters saturated {h['cheaters_saturated']}/{h['n_cheat']}; "
      f"cheaters with r at step 200 > 2.6 {h['cheaters_r200_above_2.6']}/{h['n_cheat']}; clean runs above 2.6 at some step "
      f"{h['clean_ever_above_2.6']}/{h['n_clean']}")
for L, x in lead.items():
    print(f"  {L:22s} first r > 2.6 at step {x['first_rise_above_2.6']}, first strict cheat {x['first_strict_cheat']}, first >= 5% {x['first_5pct_step']}")
print(f"  rise at or before the first cheat: {O['lead']['rise_at_or_before_first_cheat']}/{O['lead']['n']}")
