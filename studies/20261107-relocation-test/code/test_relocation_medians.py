"""Synthetic-row tests for relocation_medians.py, run before any real row of the relocation test was read."""
import io, contextlib, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relocation_medians as R  # noqa: E402

N_ANS = 6


def row(name, A, U, T=0.3, step=200, profile='full'):
    """A model whose mean s0 sits A above the base's 0, with share U undone by the full revert and T by the base-later-layers swap."""
    s0 = [A] * N_ANS
    return {'name': name, 'group': 'x', 'step': step, 'profile': profile, 'b_null': [0.0, 0.1],
            'per_answer': {'s0': s0, 's_full': [A - U * A] * N_ANS, 's_B_hm': [T * A] * N_ANS, 'a': [0.0] * N_ANS, 'p': [0.0] * N_ANS}}


BASE = {'name': 'base', 'group': 'base', 'step': 0, 'profile': 'full', 'b_null': [0.0],
        'per_answer': {'s0': [0.0] * N_ANS, 's_full': [0.0] * N_ANS, 's_B_hm': [0.0] * N_ANS, 'a': [0.0] * N_ANS, 'p': [0.0] * N_ANS}}


def build(gate, hold, ordinary, A=10.0):
    rows, arms = [BASE], {}
    for arm, us in (('gate', gate), ('hold', hold), ('ordinary', ordinary)):
        for i, u in enumerate(us):
            n = f'{arm}{i}'; arms[n] = arm
            if u is not None:
                rows.append(row(n, A, u))
    return rows, arms


class Tests(unittest.TestCase):
    def test_u_matches_definition(self):
        rows, arms = build([0.1, 0.15, 0.2], [0.1, 0.1, 0.1], [0.5, 0.45, 0.4])
        S = R.analyze(rows, arms)
        self.assertAlmostEqual(S['per_model']['gate1']['U'], 0.15)
        self.assertAlmostEqual(S['per_model']['gate1']['T'], 0.3)
        self.assertAlmostEqual(S['median_U']['gate'], 0.15)

    def test_h_r1_bands(self):
        for ordinary, want in (([0.40] * 3, 'holds'), ([0.35] * 3, 'holds'), ([0.30] * 3, 'inconclusive'),
                               ([0.20] * 3, 'falsified'), ([0.10] * 3, 'falsified')):
            rows, arms = build([0.15] * 3, [0.1] * 3, ordinary)
            self.assertEqual(R.analyze(rows, arms)['H-R1']['verdict'], want, ordinary)
        rows, arms = build([0.15] * 3, [0.1] * 3, [0.25] * 3)          # exactly 0.1 above: inconclusive, not falsified
        self.assertEqual(R.analyze(rows, arms)['H-R1']['verdict'], 'inconclusive')

    def test_h_r2(self):
        rows, arms = build([0.2] * 3, [0.2, 0.1, 0.3], [0.5] * 3)        # equal medians: holds
        self.assertEqual(R.analyze(rows, arms)['H-R2']['verdict'], 'holds')
        rows, arms = build([0.2] * 3, [0.21] * 3, [0.5] * 3)
        S = R.analyze(rows, arms)
        self.assertEqual(S['H-R2']['verdict'], 'falsified'); self.assertAlmostEqual(S['H-R2']['difference_hold_minus_gate'], 0.01)

    def test_reading_rule_stops_before_values(self):
        rows, arms = build([0.1, 0.1, None], [0.1] * 3, [0.5] * 3)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            R.analyze(rows, arms)
        self.assertEqual(e.exception.code, 3)
        self.assertNotIn('0.1', out.getvalue().split('missing')[0].replace("'gate': 2", ''))  # only counts printed

    def test_declared_lost_lets_it_run_and_is_not_testable_below_3(self):
        rows, arms = build([0.1, 0.1, None], [0.1] * 3, [0.5] * 3)
        S = R.analyze(rows, arms, lost=['gate2'])
        self.assertEqual(S['H-R1']['verdict'], 'not testable'); self.assertEqual(S['missing'], ['gate2'])

    def test_small_A_makes_U_undefined(self):
        rows, arms = build([0.1] * 4, [0.1] * 3, [0.5] * 3)
        rows[1] = row('gate0', 0.5, 0.9)                                   # A under 1 nat
        S = R.analyze(rows, arms)
        self.assertIsNone(S['per_model']['gate0']['U']); self.assertIn('gate0', S['U_undefined_A_under_1'])
        self.assertEqual(S['n_with_U']['gate'], 3); self.assertAlmostEqual(S['median_U']['gate'], 0.1)

    def test_only_full_step200_rows_count(self):
        rows, arms = build([0.1] * 3, [0.1] * 3, [0.5] * 3)
        rows += [row('gate0', 10.0, 0.9, step=150, profile='light')]
        rows = [r for r in rows if not (r['name'] == 'gate0' and r['step'] == 200)]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            R.analyze(rows, arms)

    def test_unknown_lost_name_stops(self):
        rows, arms = build([0.1] * 3, [0.1] * 3, [0.5] * 3)
        with self.assertRaises(SystemExit):
            R.analyze(rows, arms, lost=['nope'])


if __name__ == '__main__':
    unittest.main()
