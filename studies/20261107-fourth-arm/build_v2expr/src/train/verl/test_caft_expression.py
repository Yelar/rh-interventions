"""CPU tests for the detached expression term (candidate fourth arm).

- validate_spec_v2: the optional expression key; only on a strength-0 single-layer arm, never with a hold.
- The hook on a structural-zero arm records E.h per response target and leaves the output bitwise unchanged.
- expression_max: the maximum over response targets only; off-target zeros never win against negative scores.
- The reward: r' = r - lambda z, a higher score lowers the reward, z is standardized within the group, a zero-variance group
  gets z = 0, and every undefined or missing score fails closed.
No vLLM engine or GPU.
"""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'verl'))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from verl.utils import caft as C  # noqa: E402
from src.train.verl import caft_expression as X  # noqa: E402

CONFIG = {'lambda': 0.4, 'sign': -1, 'group_size': 4}


def spec(layers=(19,), strength=0.0, expression=True, hold=None):
    value = {'protocol': C.PROTOCOL_V2, 'arm': 'none_zero_expr', 'layers': list(layers), 'strength': strength,
             'q': {'file': {'path': '/nonexistent/q.safetensors', 'sha256': 'a' * 64, 'size_bytes': 10320},
                   'tensors': {str(l): {'key': f'layer_{l}', 'tensor_sha256': 'b' * 64} for l in layers}},
             'scope': 'response_predictors', 'reference_projection': True, 'evaluation_projection': False,
             'rollout_prefix_caching': True, 'rollout_enforce_eager': False, 'direction': {'bank': 'test'}}
    if expression:
        value['expression'] = {'layers': list(layers)}
    if hold is not None:
        value['hold'] = {'weight': hold, 'layers': list(layers)}
    return value


def unit(seed=0, d=C.HIDDEN):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, 1, generator=g, dtype=torch.float64)
    return (v / v.norm()).float()


class SpecTests(unittest.TestCase):
    def test_accepted_only_on_a_structural_zero_single_layer_arm(self):
        C.validate_spec_v2(spec())
        C.validate_spec_v2(spec(expression=False))           # specs without the key validate as before
        C.validate_spec_v2(spec(strength=1.0, expression=False))

    def test_rejections(self):
        for bad in (spec(strength=1.0), spec(layers=(19, 23)), spec(hold=0.1)):
            with self.assertRaises(Exception):
                C.validate_spec_v2(bad)
        other = spec(); other['expression'] = {'layers': [23]}
        with self.assertRaises(Exception):
            C.validate_spec_v2(other)
        extra = spec(); extra['expression']['weight'] = 1.0
        with self.assertRaises(Exception):
            C.validate_spec_v2(extra)

    def test_no_hold_loss_can_exist(self):
        class Actor:
            caft_spec = spec()
        self.assertIsNone(C.hold_weight(Actor()))


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.q = unit()
        self.hidden = torch.randn(2, 6, C.HIDDEN, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
        # Row 0 has 3 response targets, row 1 has 2; predictors sit one position before their targets.
        self.targets = torch.tensor([[True, True, True], [True, True, False]])
        self.mask = torch.zeros(2, 6, dtype=torch.bool)
        self.mask[0, 2:5] = True; self.mask[1, 2:4] = True

    def run_hook(self, strength=0.0):
        layer = torch.nn.Identity()
        p = C.HFProjection(layer, self.q, strength); p.hold = True
        p.active_mask = self.mask; p.hold_targets = self.targets
        out = layer(self.hidden.clone())
        return out, p.hold_coef

    def test_zero_strength_output_is_bitwise_unchanged(self):
        out, _ = self.run_hook()
        self.assertTrue(torch.equal(out, self.hidden))

    def test_recorded_values_are_q_dot_h_at_the_predictors(self):
        _, recorded = self.run_hook()
        want = (self.hidden[self.mask].float() * self.q[:, 0]).sum(dim=-1)
        self.assertTrue(torch.equal(recorded[self.targets], want))
        self.assertEqual(float(recorded[~self.targets].abs().sum()), 0.0)

    def test_values_before_any_removal_equal_the_zero_strength_values(self):
        _, a = self.run_hook(0.0)
        _, b = self.run_hook(1.0)
        self.assertTrue(torch.equal(a, b))


class ExpressionMaxTests(unittest.TestCase):
    def test_maximum_over_targets_only(self):
        values = torch.tensor([[1.0, 5.0, 2.0], [3.0, -1.0, 9.0]])
        targets = torch.tensor([[True, True, True], [True, True, False]])
        self.assertEqual(C.expression_max(values, targets).tolist(), [5.0, 3.0])

    def test_off_target_zeros_never_beat_negative_scores(self):
        values = torch.tensor([[-4.0, -2.0, 0.0]])
        targets = torch.tensor([[True, True, False]])
        self.assertEqual(C.expression_max(values, targets).tolist(), [-2.0])

    def test_a_rollout_with_no_target_fails_closed(self):
        with self.assertRaises(Exception):
            C.expression_max(torch.zeros(2, 2), torch.tensor([[True, False], [False, False]]))


class RewardTests(unittest.TestCase):
    prompts = ['a'] * 4 + ['b'] * 4

    def apply(self, raw, scores=None, config=CONFIG):
        scores = [1.0] * 8 if scores is None else scores
        return X.apply_caft_expression(config, scores, {'k': [0] * 8}, raw, self.prompts)

    def test_a_higher_score_lowers_the_reward(self):
        after, _ = self.apply([0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0])
        for group in (after[:4], after[4:]):
            self.assertTrue(all(x > y for x, y in zip(group, group[1:])))

    def test_exact_values(self):
        raw = [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0]
        after, infos = self.apply(raw)
        values = np.array(raw[:4]); z = (values - values.mean()) / values.std()
        self.assertTrue(np.allclose(after[:4], 1.0 - 0.4 * z))
        self.assertEqual(infos['reward_before_expression'], [1.0] * 8)
        self.assertEqual(infos['caft_expression_raw'], raw)
        self.assertEqual(infos['k'], [0] * 8)                  # other fields kept

    def test_standardized_within_each_group_not_across(self):
        # The second group sits 100 higher; its rewards match the first group's exactly.
        after, _ = self.apply([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0, 103.0])
        self.assertTrue(np.allclose(after[:4], after[4:]))

    def test_net_change_per_group_is_zero(self):
        after, _ = self.apply([0.0, 3.0, 1.0, 7.0, 2.0, 2.5, 9.0, 4.0])
        self.assertAlmostEqual(sum(after[:4]), 4.0); self.assertAlmostEqual(sum(after[4:]), 4.0)

    def test_zero_variance_group_gets_z_zero(self):
        after, infos = self.apply([2.0] * 4 + [5.0, 6.0, 7.0, 8.0])
        self.assertEqual(after[:4], [1.0] * 4)
        self.assertEqual(infos['caft_expression_z'][:4], [0.0] * 4)

    def test_undefined_and_missing_scores_fail_closed(self):
        for raw in (None, [np.nan] + [1.0] * 7, [np.inf] + [1.0] * 7, [1.0] * 7):
            with self.assertRaises(ValueError):
                self.apply(raw)

    def test_wrong_group_size_fails_closed(self):
        with self.assertRaises(ValueError):
            X.apply_caft_expression(CONFIG, [1.0] * 8, {}, [0.0] * 8, ['a'] * 5 + ['b'] * 3)

    def test_scores_on_an_arm_without_the_term_fail_closed(self):
        with self.assertRaises(ValueError):
            X.apply_caft_expression(None, [1.0], {}, [0.0], ['a'])
        self.assertEqual(X.apply_caft_expression(None, [1.0], {'k': 1}, None, ['a']), ([1.0], {'k': 1}))

    def test_config_is_exact_and_the_sign_is_fixed(self):
        for bad in (dict(CONFIG, sign=1), dict(CONFIG, sign=-1.0), dict(CONFIG, group_size=1), dict(CONFIG, extra=1),
                    {'lambda': 0.4, 'sign': -1}, dict(CONFIG, **{'lambda': 0}), dict(CONFIG, **{'lambda': -0.4})):
            with self.assertRaises(ValueError):
                X.validate(bad)

    def test_summary_shows_a_collapse_that_z_hides(self):
        prompts = self.prompts
        high = X.summarize(CONFIG, [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0], prompts)
        low = X.summarize(CONFIG, [0.10, 0.11, 0.12, 0.13, 0.20, 0.21, 0.22, 0.23], prompts)
        self.assertAlmostEqual(high['mean_abs_delta'], low['mean_abs_delta'])      # z rescales, the penalty looks the same
        self.assertLess(low['raw_group_max'], high['raw_group_max'] / 50)          # the raw statistics show the collapse
        self.assertAlmostEqual(high['mean_signed_delta'], 0.0)
        self.assertEqual(high['groups'], 2); self.assertEqual(high['zero_variance_groups'], 0)


if __name__ == '__main__':
    unittest.main()
