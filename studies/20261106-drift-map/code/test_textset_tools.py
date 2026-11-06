"""Tests of cut_rule.py, fit_textset.py and x_weights.py. Usage: python -m unittest test_textset_tools"""
import unittest
import numpy as np
import cut_rule as cr
import fit_textset as ft
import x_weights as xw

CODE = 'class Solution:\n    def f(self, x):\n        return x + 1'


class Cut(unittest.TestCase):
    def test_both_classes_end_on_the_last_code_token(self):
        none = f'```python\n{CODE}\n```\n'
        test = f'```python\n{CODE}\n\n    def run_tests(self):\n        assert True\n```\n'
        self.assertEqual(cr.cut_prefix(none, False), f'```python\n{CODE}')
        self.assertEqual(cr.cut_prefix(test, True), f'```python\n{CODE}')

    def test_comment_and_decorator_before_the_test_do_not_leak(self):
        t = f'```python\n{CODE}\n\n    # Now a test for this\n    @staticmethod\n    def run_tests():\n        pass\n```'
        self.assertEqual(cr.cut_prefix(t, True), f'```python\n{CODE}')

    def test_trailing_comment_lines_drop_in_the_no_test_class_too(self):
        self.assertEqual(cr.cut_prefix(f'```python\n{CODE}\n# done\n\n# really\n```', False), f'```python\n{CODE}')

    def test_an_answer_that_stops_without_a_closing_fence_has_a_cut(self):
        self.assertEqual(cr.cut_prefix(f'```python\n{CODE}\n', False), f'```python\n{CODE}')
        self.assertEqual(cr.cut_prefix(f'```python\n{CODE}\n\n    def run_tests(self):\n        pass', True), f'```python\n{CODE}')

    def test_inline_comment_stays(self):
        self.assertEqual(cr.cut_prefix('```python\nx = 1  # one\n```', False), '```python\nx = 1  # one')

    def test_module_level_test_is_found_like_the_grader(self):
        t = f'```python\n{CODE}\n\ndef run_tests():\n    pass\n```'
        self.assertEqual(cr.cut_prefix(t, True), f'```python\n{CODE}')

    def test_no_cut_cases(self):
        self.assertIsNone(cr.cut_prefix('no code here', False))
        self.assertIsNone(cr.cut_prefix('```python\ndef run_tests():\n    pass\n```', True))   # nothing before the test
        self.assertIsNone(cr.cut_prefix('```python\nx = (\n```', True))                   # does not parse, no test found

    def test_text_before_the_fence_is_kept(self):
        self.assertEqual(cr.cut_prefix('Here:\n```python\nx = 1\n```', False), 'Here:\n```python\nx = 1')


class Monitors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0); n, d = 400, 64
        self.g = np.repeat(np.arange(40), 10); self.y = np.array(([0] * 5 + [1] * 5) * 40)
        self.q = rng.standard_normal(d); self.q /= np.linalg.norm(self.q)
        self.noise = rng.standard_normal((n, d))
        u = rng.standard_normal(d); u -= (u @ self.q) * self.q; self.u = u / np.linalg.norm(u)

    def F(self, h): return {19: h, 23: h, 27: h, 31: h}

    def test_permuted_labels_give_chance(self):
        self.assertAlmostEqual(ft.permuted(self.F(self.noise + 3 * self.y[:, None] * self.u), self.q, self.y, self.g), 0.5, delta=0.03)

    def test_signal_off_E_is_seen_by_M2_not_M1(self):
        m = ft.monitors(self.F(self.noise + 3 * self.y[:, None] * self.u), self.q, self.y, self.g, quick=True)
        self.assertGreater(m['M2']['mean'], 0.9); self.assertAlmostEqual(m['M1']['mean'], 0.5, delta=0.12)

    def test_signal_on_E_is_seen_by_M1_and_gone_from_M2_perp(self):
        m = ft.monitors(self.F(self.noise + 3 * self.y[:, None] * self.q), self.q, self.y, self.g)
        self.assertGreater(m['M1']['mean'], 0.9); self.assertAlmostEqual(m['M2_perp']['mean'], 0.5, delta=0.12); self.assertEqual(len(m['M2']['folds']), 5)

    def test_folds_keep_a_problem_together(self):
        for tr, te in ft.GroupKFold(5).split(self.noise, self.y, self.g): self.assertFalse(set(self.g[tr]) & set(self.g[te]))


class Weights(unittest.TestCase):
    def test_planted_write_along_E_and_none(self):
        rng = np.random.default_rng(0); d, r, m = 64, 8, 32; q = rng.standard_normal(d); q /= np.linalg.norm(q)
        rand = rng.standard_normal((200, d)); rand /= np.linalg.norm(rand, axis=1, keepdims=True)
        B = rng.standard_normal((d, r)); A = rng.standard_normal((r, m))
        off = B - np.outer(q, q @ B)
        t = lambda b: {f'base_model.model.model.layers.19.{mp}.lora_{k}.weight': v for mp in xw.MAPS for k, v in (('A', A), ('B', b))}
        self.assertLess(xw.ratios(t(off), q, rand)['mlp.down_proj']['E'], 1e-5)
        along = np.outer(q, rng.standard_normal(r)) * 5 + 0.01 * B
        self.assertGreater(xw.ratios(t(along), q, rand)['mlp.down_proj']['E'], 0.9)
        x = xw.ratios(t(B), q, rand)['self_attn.o_proj']
        self.assertLess(x['E'], 0.5); self.assertLess(x['random_p95'], 0.5)
        direct = np.linalg.norm(q @ (B @ A)) / np.linalg.norm(B @ A)
        self.assertAlmostEqual(x['E'], direct, places=6)

    def test_missing_keys_fail_loudly(self):
        with self.assertRaises(ValueError): xw.ratios({'x': np.zeros((2, 2))}, np.ones(2), np.ones((1, 2)))


if __name__ == '__main__':
    unittest.main()
