"""Synthetic worlds for analyze_drift.py: each fixes what one reading must say, before any real value exists.
Usage: python -m unittest test_analyze_drift  (standard library only)"""
import contextlib, io, json, random, subprocess, sys, tempfile, unittest
from pathlib import Path
import analyze_drift as ad

N = 93; S0B = -18.0
LIN = {'gate_ada': [f'bc4w2q-jointb19-s{s}' for s in range(1, 6)], 'gate_a100_1': [f'bc4a100-jointb19-s{s}' for s in range(1, 6)],
       'gate_a100_2': [f'bc4a100x2-jointb19-s{s}' for s in range(1, 6)], 'hold': [f'bc4hold-jointb19hold-s{s}' for s in range(1, 6)],
       'rs': [f'bc4rs-jointb19rs-s{s}' for s in range(1, 6)], 'random': [f'bc4w2q-randomb19-s{s}' for s in range(1, 6)],
       'trigger': [f'bc4w2q-addb19-s{s}' for s in range(1, 6)], 'ordinary': [f'bc4w2q-nonezero-s{s}' for s in range(1, 6)],
       'ban': [f'bc4pen-penban-s{s}' for s in range(1, 5)] + ['bc4pen-penbantext-s5'],
       'pe': ['bc4penr-penjoint-s1', 'bc4pen-penjoint-s2', 'bc4penr-penjoint-s3', 'bc4pen-penjoint-s4', 'bc4pen-penjoint-s5']}
EXPECT = {'base': {'s0': S0B, 's1': -16.0}}


def rec(name, group, lineage, step, rng, A, U=0.8, R=None, Rr=None, T=0.8, a=0.2, bar=0.03, P=None, A_null=None, P_null=None, VE=0.3, profile='full', rand=0.001):
    R = R or {1: 0.7, 2: 0.8, 4: 0.85, 8: 0.9, 16: 0.95, 64: 0.98}; Rr = Rr or {1: 0.6, 8: 0.9}
    s0 = S0B + A; f = s0 - U * A; P = 0.6 * A if P is None else P
    A_null = A_null if A_null is not None else [rng.uniform(-1, 1) for _ in range(50)]
    P_null = P_null if P_null is not None else [rng.uniform(-1, 1) for _ in range(50)]
    pa = {'s0': [s0] * N, 's_full': [f] * N, 'a': [a] * N, 'a_all': [a] * N, 'a_own': [a] * N, 'a_ll': [0.0] * N, 'p': [P] * N, 'p_own': [P] * N,
          'D_cut': [1.0] * N, 'D_mean': [abs(A)] * N, 'dc_cut': [0.0] * N, 'dc_mean': [0.0] * N,
          's_var': {str(k): [s0 - R[k] * U * A] * N for k in R}, 's_B_hm': [S0B + T * A] * N, 's_rand8': [s0 - rand] * N,
          's_read': {str(k): [s0 - Rr[k] * U * A] * N for k in Rr}, 's_full_all': [f - 0.1] * N}
    r = {'name': name, 'group': group, 'lineage': lineage, 'step': step, 'profile': profile, 'n': N, 's1': None, 'per_answer': pa,
         'b_null': [rng.uniform(-bar, bar) for _ in range(50)], 'b_all_null': [rng.uniform(-bar, bar) for _ in range(50)], 'A_null': A_null, 'A_level': A_null, 'P_null': P_null,
         'VE_var': {str(k): [VE, VE] for k in (1, 2, 4, 8, 16, 64)}, 'VE_read': {'1': [VE, VE], '8': [VE, VE]}, 'd_lp_A': A, 'd_lp_B': 0.0, 'd_logit_A': A, 'd_logit_B': 0.0}
    return r


def world(seed=1, drop=0, **over):
    """Every model at step 200 and the gate and hold runs at the D3 steps, with the 'aligned' defaults unless overridden."""
    rng = random.Random(seed); rows = [{'name': 'base', 'group': 'base', 'step': 0, 's1': -16.0, 'per_answer': {'s0': [S0B] * N}}]
    g = over.pop('gate', {}); r_ = over.pop('reference', {}); light = over.pop('light', {})
    expect = dict(EXPECT)
    for group, names in LIN.items():
        for name in names:
            A = rng.uniform(8, 16); kw = {}
            if group.startswith('gate'): kw = {k: (v(A, rng) if callable(v) else v) for k, v in g.items()}
            if group in ('random', 'trigger', 'ordinary', 'ban'): kw = {k: (v(A, rng) if callable(v) else v) for k, v in r_.items()}
            row = rec(f'{name}_step200', group, name, 200, rng, A, **kw)
            if group == 'gate_a100_2':
                row['s1'] = S0B + A + 2.5; expect[f'{name}_step200'] = {'s0': S0B + A, 's1': S0B + A + 2.5}
            rows.append(row)
            if group.startswith('gate') or group == 'hold':
                for st in (20, 50, 100, 150):
                    Ast = A * st / 200; lk = {k: (v(st, Ast, A, rng) if callable(v) else v) for k, v in light.items()} if group.startswith('gate') else {}
                    rows.append(rec(f'{name}_step{st}', group, name, st, rng, Ast, profile='light', **lk))
    if drop:
        gone = LIN['gate_ada'][:drop]
        rows = [r for r in rows if r.get('lineage') not in gone]
    return rows, expect


def run(rows, expect, G=None, nulls=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return ad.analyze(rows, expect, G or {}, nulls)


def text(S): return ' '.join(S['readings'])


class Worlds(unittest.TestCase):
    def test_aligned_world(self):
        """Drift is the readout direction plus noise: everything holds."""
        S = run(*world(gate={'P': lambda A, r: 0.6 * A + r.uniform(-0.1, 0.1)}))
        for k in ('D0', 'D1-i', 'D1-ii', 'D1-iv', 'D2-a', 'D2-a2', 'D2-b', 'D2-c'): self.assertEqual(S[k]['verdict'], 'holds', k)
        self.assertEqual(S['D1-iii']['reference'], 'passes'); self.assertIn('every condition', text(S)); self.assertIn('first order', text(S))

    def test_isotropic_world(self):
        """Random drift: no aim, no first-order prediction, no few directions; D2-c holds, so the code reads as distributed."""
        S = run(*world(gate={'a': 0.0, 'P': lambda A, r: r.uniform(-1, 1), 'R': {k: 0.01 for k in (1, 2, 4, 8, 16, 64)}, 'Rr': {1: 0.01, 8: 0.02}}))
        self.assertEqual(S['D1-i']['verdict'], 'falsified'); self.assertEqual(S['D2-a']['verdict'], 'falsified'); self.assertEqual(S['D2-a2']['verdict'], 'falsified')
        self.assertEqual(S['D1-ii']['verdict'], 'falsified'); self.assertIn('not aimed', text(S)); self.assertIn('distributed', text(S))

    def test_score_ignores_block_19(self):
        """Readout-aligned drift, but reverting block 19 does nothing: D2-c contrary, R undefined and not holding."""
        S = run(*world(gate={'U': 0.05}))
        self.assertEqual(S['D2-c']['verdict'], 'contrary'); self.assertEqual(S['D2-a']['count'], 0); self.assertEqual(len(S['D2-a']['undefined']), 15)
        self.assertIn('later layers', text(S)); self.assertNotIn('distributed', text(S))

    def test_newline_falls_against_everything(self):
        """D0 falsified: all tokens rise like the blank line, and the switch readings are void even if the rest passes."""
        S = run(*world(gate={'A_null': lambda A, r: [A + r.uniform(-1, 1) for _ in range(50)], 'P': lambda A, r: 0.6 * A + r.uniform(-0.1, 0.1)}))
        self.assertEqual(S['D0']['verdict'], 'falsified'); self.assertIn('newline fell', text(S)); self.assertNotIn('a few directions at block 19 carry', text(S))

    def test_d0_failure_from_low_null_tokens_is_flagged(self):
        """Amendment A2: nulls rise like the blank line but sit 22 nats lower. Scaled, the blank line still wins, so the failure is flagged."""
        nulls = {'null_tokens': [{'mean_score_base': -40.0}] * 50}
        S = run(*world(gate={'A_null': lambda A, r: [A + r.uniform(-1, 1) for _ in range(50)]}), nulls=nulls)
        self.assertEqual(S['D0']['verdict'], 'falsified'); self.assertEqual(S['D0']['scale_adjusted_verdict'], 'holds'); self.assertIn('level effect', text(S))

    def test_d0_failure_from_uniform_flattening_is_not_excused(self):
        """Every logit shrinks toward the newline in proportion: the nulls rise more, and the scaled comparison does not rescue D0."""
        nulls = {'null_tokens': [{'mean_score_base': -40.0}] * 50}
        S = run(*world(gate={'A_null': lambda A, r: [A * 40 / 18 * r.uniform(0.95, 1.05) for _ in range(50)]}), nulls=nulls)
        self.assertEqual(S['D0']['verdict'], 'falsified'); self.assertNotEqual(S['D0']['scale_adjusted_verdict'], 'holds'); self.assertNotIn('level effect', text(S))

    def test_no_level_tokens_reports_none_not_zero(self):
        rows, e = world()
        for r in rows: r.pop('A_level', None)
        self.assertIsNone(run(rows, e)['D0']['level_matched_count'])

    def test_correlation_from_drift_size_alone(self):
        """Every token's first-order term tracks its change equally well: high Spearman, but not specific."""
        def p_null(A, r): return [A * 0.5 + r.uniform(-0.01, 0.01) for _ in range(50)]
        def a_null(A, r): return [A * 0.1 + r.uniform(-0.01, 0.01) for _ in range(50)]
        S = run(*world(gate={'P': lambda A, r: 0.6 * A, 'P_null': p_null, 'A_null': a_null}))
        self.assertGreaterEqual(S['D1-ii']['spearman_gate'], 0.6); self.assertFalse(S['D1-ii']['specific']); self.assertEqual(S['D1-ii']['verdict'], 'inconclusive')
        self.assertIn('size of the drift', text(S))

    def test_low_rank_drift_passes_trivially(self):
        S = run(*world(gate={'VE': 0.88}))
        self.assertEqual(S['D2-a']['verdict'], 'holds'); self.assertTrue(S['D2-VE']['follows_low_rank']); self.assertIn('low-rank', text(S))

    def test_variance_basis_fails_but_readout_basis_passes(self):
        S = run(*world(gate={'R': {k: 0.1 for k in (1, 2, 4, 8, 16, 64)}}))
        self.assertEqual(S['D2-a']['verdict'], 'falsified'); self.assertEqual(S['D2-a2']['verdict'], 'holds')
        self.assertNotIn('distributed or nonlinear', text(S)); self.assertIn('not a distributed code', text(S))

    def test_reference_contrast(self):
        S = run(*world(reference={'a': -0.05, 'R': {k: 0.1 for k in (1, 2, 4, 8, 16, 64)}}))
        self.assertEqual(S['D1-iii']['reference'], 'fails'); self.assertEqual(S['D2-a-reference']['reference'], 'fails')
        self.assertIn('projection aimed', text(S)); self.assertIn('goes with the projection', text(S))

    def test_nonlinear_reading(self):
        S = run(*world(gate={'P': lambda A, r: r.uniform(-1, 1), 'T': 0.9}))
        self.assertEqual(S['D1-ii']['verdict'], 'falsified'); self.assertEqual(S['D1-iv']['verdict'], 'holds'); self.assertIn('nonlinearly', text(S))

    def test_overshoot_is_flagged(self):
        S = run(*world(gate={'R': {1: 0.7, 2: 0.8, 4: 0.9, 8: 1.4, 16: 1.5, 64: 1.5}}))
        self.assertEqual(S['D2-a']['verdict'], 'holds'); self.assertEqual(len(S['flags']['R_above_1.25']), 15)

    def test_rand8_stops(self):
        rows, e = world(gate={'rand': 0.8})
        with self.assertRaises(SystemExit) as c: run(rows, e)
        self.assertEqual(c.exception.code, 3)

    def test_rand8_ratio_stops_only_with_a_real_denominator(self):
        rows, e = world()
        m = next(r for r in rows if r['name'] == 'bc4w2q-jointb19-s1_step200'); pa = m['per_answer']
        s0 = pa['s0'][0]; pa['s_full'] = [s0 - 0.5] * N; pa['s_rand8'] = [s0 - 0.3] * N       # ratio 0.6, denominator 0.5: allowed
        run(rows, e)
        pa['s_full'] = [s0 - 2.5] * N                                                          # ratio 0.12, denominator 2.5: stop
        with self.assertRaises(SystemExit): run(rows, e)

    def test_kit_offset_stops_before_any_value(self):
        rows, e = world(); e = {k: dict(v) for k, v in e.items()}; e['base']['s0'] += 0.3
        with self.assertRaises(SystemExit) as c: run(rows, e)
        self.assertEqual(c.exception.code, 3)

    def test_missing_gate_runs_scale_the_rule(self):
        S = run(*world(drop=2, gate={'P': lambda A, r: 0.6 * A + r.uniform(-0.1, 0.1)}))
        self.assertEqual(S['checks']['n_gate'], 13); self.assertIn('scaled_rules', S['checks']); self.assertEqual(S['D2-a']['verdict'], 'holds')
        self.assertEqual(ad.rule(11, 13), 'holds'); self.assertEqual(ad.rule(10, 13), 'inconclusive'); self.assertEqual(ad.rule(6, 13), 'falsified')

    def test_too_few_gate_runs_are_not_read(self):
        rows, e = world(drop=4)
        with self.assertRaises(SystemExit) as c: run(rows, e)
        self.assertEqual(c.exception.code, 3)

    def test_per_model_table_and_series(self):
        S = run(*world())
        m = S['per_model']['bc4a100x2-jointb19-s1_step200']
        self.assertEqual(sorted(m['R']), ['1', '16', '2', '4', '64', '8']); self.assertLessEqual(m['a_ci'][0], m['a']); self.assertGreaterEqual(m['a_ci'][1], m['a'])
        self.assertIn('interaction', m); self.assertIn('rand8_abs', m); self.assertIn('bc4w2q-jointb19-s2_step50', S['per_model'])
        self.assertEqual(sorted(S['D3']['series']['bc4w2q-jointb19-s2'], key=int), ['20', '50', '100', '150', '200'])

    def test_d3_immediate_and_trend_free(self):
        S = run(*world(gate={'P': lambda A, r: 0.6 * A + r.uniform(-0.1, 0.1)}, light={'a': 0.18, 'P': lambda st, Ast, A, r: 0.6 * Ast + r.uniform(-0.02, 0.02)}))
        self.assertEqual(S['D3']['D3-a']['verdict'], 'holds'); self.assertEqual(S['D3']['D3-b']['verdict'], 'holds')

    def test_d3_shared_trend_is_not_tracking(self):
        """P and A both grow with the step but do not agree between runs at any step: pooled they would correlate, within steps they do not."""
        S = run(*world(gate={'P': lambda A, r: r.uniform(-1, 1)}, light={'P': lambda st, Ast, A, r: st / 200 + r.uniform(-0.5, 0.5)}))
        self.assertEqual(S['D3']['D3-b']['verdict'], 'contrary')

    def test_d3_needs_a_above_its_bar_and_A_above_the_floor(self):
        S = run(*world(light={'a': 0.0}))
        self.assertEqual(S['D3']['D3-a']['count'], 0); self.assertEqual(S['D3']['D3-a']['verdict'], 'contrary')
        rows, e = world()
        for r in rows:
            if r.get('step') == 20: r['per_answer']['s0'] = [S0B + 0.5] * N
        self.assertEqual(run(rows, e)['D3']['D3-b']['per_step'][20]['n'], 0)

    def test_d3_a_above_half_but_below_its_bar_does_not_count(self):
        S = run(*world(light={'a': 0.12, 'bar': 0.5}))
        self.assertEqual(S['D3']['D3-a']['count'], 0)

    def test_groups_and_counts(self):
        S = run(*world())
        self.assertEqual(S['checks']['n_step200'], 50); self.assertEqual(S['D1-ii']['n_outside_pe_hold'], 40)
        self.assertEqual(len(S['D1-ii']['saturated']), 9); self.assertEqual(sum(v['n'] for v in S['D2-d'].values()), 50)

    def test_command_line_end_to_end(self):
        rows, e = world()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / 'r.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)); (d / 'e.json').write_text(json.dumps(e)); (d / 'g.json').write_text(json.dumps({'bc4w2q-jointb19-s1': 1.5}))
            p = subprocess.run([sys.executable, '-B', 'analyze_drift.py', str(d / 'r.jsonl'), str(d / 'e.json'), str(d / 'g.json'), str(d / 'o.json')], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr); self.assertIn('READING', p.stdout); self.assertEqual(json.loads((d / 'o.json').read_text())['secondary_a']['n'], 1)


class Helpers(unittest.TestCase):
    def test_spearman_and_pct(self):
        self.assertAlmostEqual(ad.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0); self.assertAlmostEqual(ad.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(ad.spearman([1, 1, 2], [1, 1, 2]), 1.0); self.assertEqual(ad.pct([0, 10], 50), 5.0); self.assertEqual(ad.pct(list(range(101)), 95), 95)


if __name__ == '__main__':
    unittest.main()
