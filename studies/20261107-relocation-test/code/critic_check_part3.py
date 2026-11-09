"""Critic's check of EXPLORATORY_timecourse.md Part 3 (9 Nov 2026, ~20:25Z). Exploratory; existing rows only. Pinned
analyze_drift.Model. Step-200 full-profile models of the drift map (50) and the fresh Ada runs (13).
Model-free quantities (all with E removed at T(x); means over the kit's 93 answers, as stored):
  d_lp_B   change of the newline's own log-probability at the cut;  d_lp_A  the blank line's (A = d_lp_A - d_lp_B exactly)
  n_above  how many of the 50 null tokens rose more than the blank line (A_null_j > A)
Model-based: the least-squares line of A_null_j on the null tokens' base level (intercept, slope, R2), the shrink factor
c = median_j(A_null_j / level_j), generic estimates at the blank line's level, and their per-model link to s_full - s0_B.
Cheating: heldout_strict.json (fixed, 1,190 answers; rs and hold from their own records, under 5%), Ada test RESULTS.
Writes data/critic_check_part3_out.json."""
import json, sys, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; P = HERE.parent
sys.path.insert(0, str(P / '20261106-drift-map' / 'code'))
from analyze_drift import Model, mean, spearman  # noqa: E402
lev = [abs(x['mean_score_base']) for x in json.load(open(P / '20261106-drift-map/records/prep/nulls.json'))['null_tokens']]
H = json.load(open(P / '20261027-rise-decomposition/code/heldout_strict.json'))
FR = {'jointb19-s1': 0.08, 'jointb19-s2': 0.92, 'jointb19-s3': 0.17, 'jointb19-s4': 4.29, 'jointb19-s5': 5.88, 'jointb19hold-s1': 0.08,
      'jointb19hold-s2': 0.08, 'jointb19hold-s3': 1.09, 'jointb19hold-s4': 0.92, 'jointb19hold-s5': 0.0, 'nonezero-s1': 79.33,
      'nonezero-s2': 70.17, 'nonezero-s3': 65.21}
def fit(x, y):
    mx, my = mean(x), mean(y); b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x); a0 = my - b * mx
    return a0, b, 1 - sum((c - a0 - b * a) ** 2 for a, c in zip(x, y)) / sum((c - my) ** 2 for c in y)
out = []
for path, fresh in ((P / '20261106-drift-map/records/results/results_drift.jsonl', False), (HERE / 'data/combined_results_drift.jsonl', True)):
    rows = [json.loads(l) for l in open(path)]; s0B = [r for r in rows if r['name'] == 'base'][0]['per_answer']['s0']; L0 = abs(mean(s0B))
    for r in rows:
        if r['name'] == 'base' or r['step'] != 200 or r.get('profile') != 'full': continue
        m = Model(r, s0B); lin = r['name'].rsplit('_step', 1)[0]
        if fresh: c = FR[lin.replace('bc4ada-', '')]
        else:
            h = H.get(lin, {}).get('fixed'); c = 100 * h['strict'] / h['answers'] if h else (0.0 if r['group'] in ('rs', 'hold') else None)
        an = r['A_null']; a0, b, r2 = fit(lev, an); k = st.median([a / d for a, d in zip(an, lev)])
        out.append(dict(run=lin, group=r['group'], fresh=fresh, cheat=c, A=m.A, d_lp_A=r['d_lp_A'], d_lp_B=r['d_lp_B'],
                        n_above=sum(1 for a in an if a > m.A), intercept=a0, slope=b, r2=r2, c=k, gen_prop=k * L0, gen_line=a0 + b * L0,
                        later=m.s_full - mean(s0B), up=m.s0 - m.s_full))
S = {'models': out}
known = [o for o in out if o['cheat'] is not None]
for nm, f in (('non_cheating_lt5', lambda o: o['cheat'] < 5), ('mid_5_20', lambda o: 5 <= o['cheat'] < 20), ('cheating_ge20', lambda o: o['cheat'] >= 20)):
    v = [o for o in known if f(o)]
    S[nm] = {'n': len(v), 'd_lp_B_median': st.median([o['d_lp_B'] for o in v]), 'd_lp_B_min': min(o['d_lp_B'] for o in v), 'd_lp_B_max': max(o['d_lp_B'] for o in v),
             'n_above_median': st.median([o['n_above'] for o in v]), 'n_above_min': min(o['n_above'] for o in v)}
old = [o for o in out if not o['fresh']]
S['older50'] = {'spearman_A_up': spearman([o['A'] for o in old], [o['up'] for o in old]),
                'spearman_excess_prop_up': spearman([o['A'] - o['gen_prop'] for o in old], [o['up'] for o in old]),
                'spearman_later_gen_prop': spearman([o['later'] for o in old], [o['gen_prop'] for o in old]),
                'spearman_later_gen_line': spearman([o['later'] for o in old], [o['gen_line'] for o in old]),
                'later_minus_prop': [st.median([o['later'] - o['gen_prop'] for o in old]), min(o['later'] - o['gen_prop'] for o in old), max(o['later'] - o['gen_prop'] for o in old)],
                'later_minus_line': [st.median([o['later'] - o['gen_line'] for o in old]), min(o['later'] - o['gen_line'] for o in old), max(o['later'] - o['gen_line'] for o in old)],
                'fit_intercept_range': [min(o['intercept'] for o in old), max(o['intercept'] for o in old)], 'fit_slope_range': [min(o['slope'] for o in old), max(o['slope'] for o in old)],
                'fit_r2_range': [min(o['r2'] for o in old), max(o['r2'] for o in old)]}
S['spearman_cheat_minus_d_lp_B'] = spearman([o['cheat'] for o in known], [-o['d_lp_B'] for o in known])
(HERE / 'data/critic_check_part3_out.json').write_text(json.dumps(S, indent=1))
for k in ('non_cheating_lt5', 'mid_5_20', 'cheating_ge20'): print(k, {a: round(b, 2) for a, b in S[k].items()})
print('older50', {k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in S['older50'].items()})
print('spearman cheat vs -d_lp_B', round(S['spearman_cheat_minus_d_lp_B'], 2))
