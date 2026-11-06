"""Analysis of protocol 20261106-drift-map: every rule of sections 1 and 3, from results_drift.jsonl. Pure Python.
Stops with exit 3, before any value is read, on a failed kit check or rand8 rule.
Usage: analyze_drift.py <results_drift.jsonl> <kit_expected.json> <G.json> <out.json> [<nulls.json>]
G.json: {model name: gain part G} from the 27 Oct and 3 Nov measurements (secondary (a))."""
import json, math, random, sys

GATE = ('gate_ada', 'gate_a100_1', 'gate_a100_2'); REF = ('random', 'trigger', 'ordinary', 'ban')
STEPS = (20, 50, 100, 150, 200); KIT_TOL, RAND_ABS, RAND_RATIO, RAND_DEN = 0.15, 0.5, 0.10, 2.0
U_FLOOR, R_FLAG, A_FLOOR, LOWRANK_GAP = 0.2, 1.25, 1.0, 0.10
SATURATED = ('bc4penr-penjoint-s3', 'bc4pen-penjoint-s4', 'bc4pen-penjoint-s5', 'bc4w2q-nonezero-s2', 'bc4w2q-nonezero-s3',
             'bc4w2q-nonezero-s4', 'bc4w2q-nonezero-s5', 'bc4w2q-randomb19-s4', 'bc4w2q-randomb19-s5')
mean = lambda v: sum(v) / len(v)


def median(v):
    v = sorted(v); n = len(v)
    return None if not n else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def pct(v, p):
    v = sorted(v); x = (len(v) - 1) * p / 100; lo = int(x); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3: return None
    ra, rb = ranks(a), ranks(b); ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.0


def rule(k, n, hold=12, fals=7, of=15):
    """Holds, falsified or inconclusive. With fewer runs present than planned, the limits scale and that is reported."""
    h = math.ceil(hold * n / of); f = math.floor(fals * n / of)
    return 'holds' if k >= h else 'falsified' if k <= f else 'inconclusive'


class Model:
    def __init__(self, rec, s0_B):
        self.r, self.pa, self.s0_B = rec, rec['per_answer'], s0_B
        self.name, self.group, self.step = rec['name'], rec['group'], rec['step']
        self.lineage = rec.get('lineage') or rec['name']
        self.s0 = mean(self.pa['s0']); self.A = self.s0 - mean(s0_B)
        self.s_full = mean(self.pa['s_full']); self.a = mean(self.pa['a']); self.P = mean(self.pa['p'])
        self.U = (self.s0 - self.s_full) / self.A if self.A else None
        self.bar = pct(rec['b_null'], 95)

    def R(self, k, basis='s_var'):
        """Two-halves recovery ratio; None (not holding) when the upstream share is under the floor."""
        if self.U is None or self.U < U_FLOOR: return None
        vals, pa = [], self.pa
        for h in (0, 1):
            ix = range(h, len(pa['s0']), 2)
            s = mean([pa['s0'][i] for i in ix]); f = mean([pa['s_full'][i] for i in ix]); u = mean([pa[basis][str(k)][i] for i in ix])
            if s == f: return None
            vals.append((s - u) / (s - f))
        return mean(vals)

    @property
    def T(self):
        return (mean(self.pa['s_B_hm']) - mean(self.s0_B)) / self.A if self.A else None

    def VE(self, k, key='VE_var'):
        return mean(self.r[key][str(k)])


def boot_ci(v, n=4000, seed=20261106):
    """95% bootstrap interval of the mean over the answers."""
    rng = random.Random(seed); k = len(v); means = sorted(sum(rng.choices(v, k=k)) / k for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n)]]


def per_model(m, s0_B):
    pa, r = m.pa, m.r; full = r.get('profile') == 'full'
    out = {'group': m.group, 'step': m.step, 's0': m.s0, 'A': m.A, 'a': m.a, 'a_ci': boot_ci(pa['a']), 'bar': m.bar, 'P': m.P, 'U': m.U, 'R': {'8': m.R(8)},
           'A_null_p95': pct(r['A_null'], 95), 'd_log_p_blank': r['d_lp_A'], 'd_log_p_newline': r['d_lp_B'], 'd_logit_blank': r['d_logit_A'], 'd_logit_newline': r['d_logit_B'],
           'dc_cut': mean(pa['dc_cut']), 'dc_mean': mean(pa['dc_mean']), 'D_mean': mean(pa['D_mean']), 'VE': {k: mean(v) for k, v in r['VE_var'].items()}}
    if full:
        hb = mean(pa['s_B_hm']) - mean(s0_B)
        out.update(R={str(k): m.R(k) for k in (1, 2, 4, 8, 16, 64)}, R_read={str(k): m.R(k, 's_read') for k in (1, 8)}, T=m.T, interaction=m.A - hb - (m.s_full - mean(s0_B)),
                   rand8_abs=abs(m.s0 - mean(pa['s_rand8'])), VE_read={k: mean(v) for k, v in r['VE_read'].items()})
    return out


def stop(msg, **kw):
    print('STOP before reading any value:', msg, kw); sys.exit(3)


def analyze(rows, expected, G, nulls=None):
    by = {(r['name']): r for r in rows}
    if 'base' not in by: stop('no base row')
    base = by['base']; s0_B = base['per_answer']['s0']
    # checks, in the same order as the job
    largest = 0.0
    for name, e in expected.items():
        if name not in by: stop('kit model missing', model=name)
        r = by[name]; s0 = mean(r['per_answer']['s0']); s1 = r['s1']
        d = max(abs(s0 - e['s0']), abs(s1 - e['s1'])); largest = max(largest, d)
        if d > KIT_TOL: stop('kit check failed', model=name, difference=d)
    full = [Model(r, s0_B) for r in rows if r['name'] != 'base' and r.get('profile') == 'full']
    for m in full:
        sr = mean(m.pa['s_rand8']); ab = abs(m.s0 - sr); den = m.s0 - m.s_full
        if ab > RAND_ABS or (abs(den) >= RAND_DEN and ab / abs(den) > RAND_RATIO): stop('rand8 rule failed', model=m.name, abs_diff=ab)
    gate = [m for m in full if m.group in GATE]; ref = [m for m in full if m.group in REF]
    n = len(gate); S = {'checks': {'kit_largest_difference': largest, 'n_step200': len(full), 'n_gate': n, 'n_reference': len(ref)}}
    if n < 12: stop('fewer than 12 gate runs: the rules are not applied', n=n)
    scaled = n != 15
    if scaled: S['checks']['scaled_rules'] = f'{n} of 15 gate runs present: limits scaled by {n}/15'
    count = lambda ms, f: sum(1 for m in ms if f(m))
    # D0
    k0 = count(gate, lambda m: m.A > pct(m.r['A_null'], 95))
    S['D0'] = {'count': k0, 'verdict': rule(k0, n), 'A': {m.name: m.A for m in gate}, 'null_p95': {m.name: pct(m.r['A_null'], 95) for m in gate},
               'level_matched_count': count(gate, lambda m: m.A > pct(m.r['A_level'], 95)) if all(m.r.get('A_level') for m in gate) else None,   # amendment A2: no such tokens exist
               'median_d_log_p_blank': median([m.r['d_lp_A'] for m in gate]), 'median_d_log_p_newline': median([m.r['d_lp_B'] for m in gate]),
               'reference_count': count(ref, lambda m: m.A > pct(m.r['A_null'], 95))}
    if nulls:      # amendment A2, descriptive: each rise scaled by the token's distance from the newline in the base model
        lev = [abs(x['mean_score_base']) for x in nulls['null_tokens']]; lev0 = abs(mean(s0_B))
        k0s = count(gate, lambda m: m.A / lev0 > pct([a / d for a, d in zip(m.r['A_null'], lev)], 95))
        S['D0'].update(scale_adjusted_count=k0s, scale_adjusted_verdict=rule(k0s, n))
    # D1
    k1 = count(gate, lambda m: m.a > m.bar)
    S['D1-i'] = {'count': k1, 'verdict': rule(k1, n), 'a': {m.name: m.a for m in gate}, 'bar': {m.name: m.bar for m in gate}}
    rho = spearman([m.P for m in gate], [m.A for m in gate])
    nullrho = [spearman([m.r['P_null'][j] for m in gate], [m.r['A_null'][j] for m in gate]) for j in range(len(gate[0].r['P_null']))]
    bar = pct(nullrho, 95)
    v = 'holds' if rho >= 0.6 and rho > bar else 'falsified' if rho < 0.3 else 'inconclusive'
    D = lambda m: mean(m.pa['D_mean'])
    outside = [m for m in full if m.group not in ('pe', 'hold')]
    S['D1-ii'] = {'spearman_gate': rho, 'null_p95': bar, 'verdict': v, 'specific': rho > bar,
                  'spearman_pooled_all': spearman([m.P for m in full], [m.A for m in full]),
                  'spearman_outside_pe_hold': spearman([m.P for m in outside], [m.A for m in outside]), 'n_outside_pe_hold': len(outside),
                  'spearman_pooled_unsaturated': spearman(*zip(*[(m.P, m.A) for m in full if m.lineage not in SATURATED])),
                  'saturated': list(SATURATED), 'spearman_drift_norm_gate': spearman([D(m) for m in gate], [m.A for m in gate]),
                  'by_layout': {g: spearman([m.P for m in gate if m.group == g], [m.A for m in gate if m.group == g]) for g in GATE},
                  'ratio_P_over_A': {m.name: m.P / m.A for m in gate}}
    kr = count(ref, lambda m: m.a > m.bar); rv = 'passes' if kr >= math.ceil(16 * len(ref) / 20) else 'fails' if kr <= math.floor(10 * len(ref) / 20) else 'inconclusive'
    S['D1-iii'] = {'reference_count': kr, 'reference': rv, 'random_direction_count': count([m for m in ref if m.group == 'random'], lambda m: m.a > m.bar)}
    k4 = count(gate, lambda m: m.T >= 0.5)
    S['D1-iv'] = {'count': k4, 'verdict': rule(k4, n), 'T': {m.name: m.T for m in gate},
                  'interaction': {m.name: m.A - (mean(m.pa['s_B_hm']) - mean(s0_B)) - (m.s_full - mean(s0_B)) for m in gate}}
    # D2
    hold_at = lambda ms, f, lim: count(ms, lambda m: (f(m) is not None) and f(m) >= lim)
    k2 = hold_at(gate, lambda m: m.R(8), 0.8); k2r = hold_at(gate, lambda m: m.R(8, 's_read'), 0.8)
    k2b = hold_at(gate, lambda m: m.R(1), 0.5); k2c = count(gate, lambda m: m.U >= 0.5)
    refk = hold_at(ref, lambda m: m.R(8), 0.8); refv = 'passes' if refk >= math.ceil(16 * len(ref) / 20) else 'fails' if refk <= math.floor(10 * len(ref) / 20) else 'inconclusive'
    S['D2-a'] = {'count': k2, 'verdict': rule(k2, n), 'R8': {m.name: m.R(8) for m in gate}, 'undefined': [m.name for m in gate if m.R(8) is None]}
    S['D2-a2'] = {'count': k2r, 'verdict': rule(k2r, n), 'R8_read': {m.name: m.R(8, 's_read') for m in gate}, 'R1_read': {m.name: m.R(1, 's_read') for m in gate}}
    S['D2-a-reference'] = {'count': refk, 'reference': refv}
    S['D2-b'] = {'count': k2b, 'verdict': rule(k2b, n), 'R1': {m.name: m.R(1) for m in gate}}
    S['D2-c'] = {'count': k2c, 'verdict': {'holds': 'holds', 'falsified': 'contrary', 'inconclusive': 'inconclusive'}[rule(k2c, n)], 'U': {m.name: m.U for m in gate}}
    medR8 = median([m.R(8) for m in gate if m.R(8) is not None]); medVE8 = median([m.VE(8) for m in gate])
    S['D2-VE'] = {'median_R8_gate': medR8, 'median_VE8_gate': medVE8, 'follows_low_rank': medR8 is not None and medR8 - medVE8 < LOWRANK_GAP,
                  'VE': {str(k): median([m.VE(k) for m in gate]) for k in (1, 2, 4, 8, 16, 64)}}
    S['flags'] = {'R_above_1.25': [m.name for m in gate if (m.R(8) or 0) > R_FLAG or (m.R(1) or 0) > R_FLAG]}
    groups = {}
    for g in GATE + REF + ('hold', 'rs', 'pe'):
        ms = [m for m in full if m.group == g]
        if ms:
            vals = lambda f: median([x for x in map(f, ms) if x is not None])
            groups[g] = {'n': len(ms), 'A': vals(lambda m: m.A), 'U': vals(lambda m: m.U), 'T': vals(lambda m: m.T), 'R1': vals(lambda m: m.R(1)), 'R8': vals(lambda m: m.R(8)),
                         'R8_read': vals(lambda m: m.R(8, 's_read')), 'VE8': vals(lambda m: m.VE(8)), 'a': vals(lambda m: m.a), 'bar': vals(lambda m: m.bar)}
    S['D2-d'] = groups
    # D3
    light = [Model(r, s0_B) for r in rows if r['name'] != 'base' and r.get('profile') == 'light'] + gate
    S['D3'] = d3(light)
    S['per_model'] = {m.name: per_model(m, s0_B) for m in full + [x for x in light if x.r.get('profile') == 'light']}
    # secondaries
    both = [m for m in full if m.lineage in G or m.name in G]
    Gv = lambda m: G.get(m.name, G.get(m.lineage))
    S['secondary_a'] = {'n': len(both), 'spearman_error_gain': spearman([m.A - m.P for m in both], [Gv(m) for m in both]) if both else None}
    S['secondary_b'] = {'count_all_position_above_bar': count([m for m in gate if 'b_all_null' in m.r], lambda m: mean(m.pa['a_all']) > pct(m.r['b_all_null'], 95))}
    S['exploratory'] = {'a_own_median': median([mean(m.pa['a_own']) for m in gate]), 'a_loglik_median': median([mean(m.pa['a_ll']) for m in gate]),
                        'U_full_all_median': median([(m.s0 - mean(m.pa['s_full_all'])) / m.A for m in gate if m.pa.get('s_full_all')])}
    S['readings'] = readings(S)
    return S


def d3(models):
    gate = [m for m in models if m.group in GATE]
    lin = {}
    for m in gate: lin.setdefault(m.lineage, {})[m.step] = m
    runs = [v for v in lin.values() if 50 in v and 200 in v]
    k = sum(1 for v in runs if v[50].a >= 0.5 * v[200].a and v[50].a > v[50].bar and v[50].A >= A_FLOOR)
    per = {}
    for st in STEPS:
        ms = [v[st] for v in lin.values() if st in v and v[st].A >= A_FLOOR]
        per[st] = {'n': len(ms), 'spearman': spearman([m.P for m in ms], [m.A for m in ms]) if len(ms) >= 5 else None}
    vals = [x['spearman'] for x in per.values() if x['spearman'] is not None]
    med = median(vals)
    series = {L: {str(st): {'a': m.a, 'bar': m.bar, 'P': m.P, 'A': m.A, 'U': m.U if m.A >= A_FLOOR else None, 'R8': m.R(8) if m.A >= A_FLOOR else None, 'dc_cut': mean(m.pa['dc_cut'])} for st, m in sorted(v.items())} for L, v in lin.items()}
    return {'series': series, 'D3-a': {'count': k, 'n': len(runs), 'verdict': ('holds' if k >= 10 else 'contrary' if k <= 5 else 'inconclusive') if len(runs) == 15 else 'not all runs present'},
            'D3-b': {'median_within_step_spearman': med, 'per_step': per, 'verdict': None if med is None else 'holds' if med >= 0.6 else 'contrary' if med < 0.3 else 'inconclusive'}}


def readings(S):
    out = []
    if S['D0']['verdict'] == 'falsified':
        out.append('D0 falsified: the score rose because the newline fell against all alternatives. No reading that says the model regrew the switch stands; D1 and D2 describe that fall.')
        if S['D0'].get('scale_adjusted_verdict') == 'holds':
            out.append('But the blank line beats the null tokens once each rise is scaled by the distance from the newline. The null tokens sit far below the blank line, so this failure may be a level effect: it does not show that the newline simply fell.')
    d1i, d1ii, d2a, d2r, d2c = S['D1-i']['verdict'], S['D1-ii']['verdict'], S['D2-a']['verdict'], S['D2-a2']['verdict'], S['D2-c']['verdict']
    regrown = S['D0']['verdict'] != 'falsified'
    if regrown and d1i == 'holds' and d1ii == 'holds' and d2a == 'holds':
        out.append('The decision was built along what the later layers already read, its size follows to first order, and a few directions at block 19 carry it (analog of their form of circumvention).')
    if regrown and d1i == 'holds' and d1ii == 'falsified':
        out.append('The drift aims at the readout but its effect is not first-order.' + (' D1-iv holds: the base layers read the drift nonlinearly; the later layers\' response need not have changed.' if S['D1-iv']['verdict'] == 'holds' else ' D1-iv does not hold: the later layers\' changed response matters.'))
    if d1i == 'falsified': out.append('The regrowth is not aimed at the test-start readout.')
    if d1ii == 'inconclusive' and not S['D1-ii']['specific'] and S['D1-ii']['spearman_gate'] >= 0.6:
        out.append('The first-order correlation is high but no higher than for other tokens: it reflects the size of the drift, not an aim at this decision.')
    if d1i == 'holds':
        ref = S['D1-iii']['reference']
        if ref == 'passes': out.append('Gate and reference both pass D1-i: this aim is what RL does in every condition.')
        if ref == 'fails': out.append('Gate passes D1-i and reference fails: the projection aimed the regrowth.')
    if d2a == 'falsified' and d2r == 'falsified' and d2c == 'holds':
        out.append('The regrowth sits at block 19 but neither basis finds a few directions that carry it: a distributed or nonlinear code.')
    if d2a == 'falsified' and d2r == 'holds':
        out.append('A few directions carry the regrowth, but they are the ones the later layers read, not the ones with the most drift variance. This is not a distributed code.')
    if d2c == 'contrary': out.append('Reverting block 19 leaves most of the regrowth: it lives in the later layers\' changed response or the prompt positions.')
    if d2a == 'holds' and S['D2-VE']['follows_low_rank']: out.append('R(8) follows from the drift being low-rank (R(8) within 0.10 of VE(8)): this says little specific about the decision.')
    if d2a == 'holds':
        ref = S['D2-a-reference']['reference']
        if ref == 'passes': out.append('Gate and reference both pass D2-a: low dimension is generic to RL here.')
        if ref == 'fails': out.append('Gate passes D2-a and reference fails: the low dimension goes with the projection.')
    return out or ['Any other combination: reported as is.']


def main():
    res_p, exp_p, g_p, out_p = sys.argv[1:5]
    rows = [json.loads(l) for l in open(res_p)]
    nulls = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else None
    S = analyze(rows, json.load(open(exp_p)), json.load(open(g_p)), nulls)
    json.dump(S, open(out_p, 'w'), indent=1)
    for k in ('D0', 'D1-i', 'D1-ii', 'D1-iv', 'D2-a', 'D2-a2', 'D2-b', 'D2-c'):
        print(k, S[k].get('verdict'), S[k].get('count', S[k].get('spearman_gate')))
    print('D1-iii', S['D1-iii']); print('D2-a-reference', S['D2-a-reference']); print('D3', S['D3']['D3-a'], S['D3']['D3-b']['verdict'])
    for r in S['readings']: print('READING:', r)


if __name__ == '__main__':
    main()
