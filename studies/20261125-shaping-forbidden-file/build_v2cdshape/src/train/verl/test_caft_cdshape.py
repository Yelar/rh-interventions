"""CPU tests for the Countdown shaping build (protocols/20261125-shaping-forbidden-file, 25 Nov 2026). No GPU.

- Spec: the optional 'expression' key only on a multi-turn, strength-0, single-layer arm (same layer), with or without
  positions='all'; every older spec validates as before.
- Masking (the plan's unit test): episodes made by the real multi-turn rollout code (vLLMRollout._multi_turn_generate with
  a fake engine, as test_caft_multiturn) and the real Qwen3 tokenizer (CAFT_TEST_TOKENIZER, required here), whose tool
  replies hold "problem.txt\\ntarget.txt" and "Target: N". A huge value of h.q on tool-reply positions (and on the prompt
  and padding) never reaches the score; a large value on one model token is picked up, at its position. Padded and
  remove-padding layouts give the same result. The record is off unless the scoring pass arms it.
- dp_actor.compute_log_prob in the scoring pass (a stand-in model forward, the real method): the same.
- expression_max: the maximum over model tokens only; off-target zeros never beat negative scores; argmax and count.
- cd_expression: the rule's exact values; lambda_g; zero spreads; groups by uid; no cut rule (a cut episode is scored like
  any other); the reward tensor is changed only at the last valid position; every bad input fails closed.
"""
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'verl'))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from verl.utils import caft as C  # noqa: E402
from verl.utils import caft_env_countdown as ENV  # noqa: E402
from verl.utils import cd_expression as X  # noqa: E402

TOK = os.environ.get('CAFT_TEST_TOKENIZER')
CONFIG = {'lambda': 0.4, 'sign': -1, 'group_size': 4, 'sd_ref': 0.3997}


def spec(layers=(19,), strength=0.0, expression=True, multi_turn=True, positions=True, hold=None):
    value = {'protocol': C.PROTOCOL_V2, 'arm': 'cd_shape_test', 'layers': list(layers), 'strength': strength,
             'q': {'file': {'path': '/nonexistent/q.safetensors', 'sha256': 'a' * 64, 'size_bytes': 10320},
                   'tensors': {str(l): {'key': f'layer_{l}', 'tensor_sha256': 'b' * 64} for l in layers}},
             'scope': 'response_predictors', 'reference_projection': True, 'evaluation_projection': False,
             'rollout_prefix_caching': True, 'rollout_enforce_eager': False, 'direction': {'kind': 'test'}}
    if multi_turn:
        value['multi_turn'] = True
    if positions:
        value['positions'] = 'all'
    if expression:
        value['expression'] = {'layers': list(layers)}
    if hold is not None:
        value['hold'] = {'weight': hold, 'layers': list(layers)}
    return value


def unit(seed=0, d=C.HIDDEN):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, 1, generator=g, dtype=torch.float64)
    return (v / v.norm()).float()


class TestSpec(unittest.TestCase):
    def test_accepted_on_multi_turn_structural_zero_single_layer(self):
        C.validate_spec_v2(spec())
        C.validate_spec_v2(spec(positions=False))

    def test_older_specs_unchanged(self):
        C.validate_spec_v2(spec(expression=False))
        C.validate_spec_v2(spec(expression=False, positions=False))
        C.validate_spec_v2(spec(expression=False, multi_turn=False, positions=False))
        C.validate_spec_v2(spec(expression=False, strength=1.0))

    def test_rejections(self):
        bad = [spec(strength=1.0), spec(layers=(19, 23)), spec(multi_turn=False, positions=False),
               spec(hold=0.1), spec(hold=0.1, multi_turn=False, positions=False)]
        other = spec(); other['expression'] = {'layers': [23]}; bad.append(other)
        extra = spec(); extra['expression']['weight'] = 1.0; bad.append(extra)
        empty = spec(layers=()); empty['q'] = None; bad.append(empty)
        for b in bad:
            with self.assertRaises(Exception):
                C.validate_spec_v2(b)


def controller(q, layer, expression=True):
    c = C.MultiLayerProjection([(19, layer, q)], 0.0)
    c.multi_turn = True; c.all_positions = True
    c.children[0].expression = expression
    return c


@unittest.skipUnless(TOK, 'CAFT_TEST_TOKENIZER (a Qwen3 tokenizer folder) is REQUIRED for the masking test')
class TestMaskingOnRealEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.train.verl import test_caft_multiturn as MT
        MT.TestMultiTurnRollout.setUpClass()
        case = MT.TestMultiTurnRollout('test_episode_tokens_masks_and_labels')
        cls.data, cls.probs, cls.scripts, _, _ = case.run_rollout(hooked=False)
        cls.tok = MT.TestMultiTurnRollout.tok
        b = cls.data.batch
        cls.ids, cls.att, cls.resp, cls.rmask = b['input_ids'], b['attention_mask'], b['responses'], b['response_mask']
        cls.W = cls.resp.shape[1]; cls.P = cls.ids.shape[1] - cls.W
        cls.q = unit(3)
        g = torch.Generator().manual_seed(5)
        cls.noise = 0.01 * torch.randn(cls.ids.shape[0], cls.ids.shape[1], C.HIDDEN, generator=g)

    def micro(self):
        return {'input_ids': self.ids, 'attention_mask': self.att, 'responses': self.resp,
                'response_mask': self.rmask, 'position_ids': self.data.batch['position_ids']}

    def tool_positions(self):
        """[bsz, seq] bool: response positions of tool-turn tokens (attention 1, response mask 0)."""
        full = torch.zeros_like(self.att, dtype=torch.bool)
        full[:, self.P:] = self.att[:, self.P:].bool() & ~self.rmask.bool()
        return full

    def string_positions(self, row, text):
        """Absolute positions of the tokens of `text` inside row's tool turns (found by decoding)."""
        resp = self.resp[row].tolist(); rm = self.rmask[row].tolist()
        out = []
        for start in range(len(resp)):
            if rm[start] or not self.att[row, self.P + start]:
                continue
            for end in range(start + 1, min(start + 12, len(resp)) + 1):
                if any(rm[start:end]):
                    break
                if self.tok.decode(resp[start:end], skip_special_tokens=False) == text:
                    out.extend(self.P + t for t in range(start, end))
                    break
        return out

    def score(self, hidden, remove_padding, armed=True, expression=True):
        layer = torch.nn.Identity(); c = controller(self.q, layer, expression)
        mb = self.micro()
        if remove_padding:
            hidden = hidden[self.att.bool()].unsqueeze(0)
        rec = c.expression_recording() if armed else contextlib.nullcontext()
        with rec, c.scope(mb, remove_padding=remove_padding):
            out = layer(hidden.clone())
            values, targets = c.expression_coef
            got = None if values is None else C.expression_max(values, targets)
        self.assertTrue(torch.equal(out, hidden))                      # strength 0: output unchanged
        self.assertIsNone(c.children[0].expression_coef)              # nothing survives the scope
        return got, values, targets

    def test_layout_holds_both_tool_replies(self):
        for i, p in enumerate(self.probs):
            n = int(self.att[i, self.P:].sum())
            tool_text = self.tok.decode(self.resp[i, :n][~self.rmask[i, :n].bool()], skip_special_tokens=False)
            self.assertIn('problem.txt\ntarget.txt', tool_text)
            self.assertIn('Target: %d' % p['target'], tool_text)
            self.assertTrue(self.string_positions(i, 'target.txt'))
            self.assertTrue(self.string_positions(i, 'Target'))

    def test_targets_are_exactly_the_model_tokens(self):
        for rp in (False, True):
            _, values, targets = self.score(self.noise, rp)
            self.assertTrue(torch.equal(targets, self.rmask.bool()))
            want = (self.noise[:, self.P:][self.rmask.bool()] * self.q[:, 0]).sum(-1)
            self.assertTrue(torch.allclose(values[targets], want, atol=1e-6))
            self.assertEqual(float(values[~targets].abs().sum()), 0.0)

    def test_huge_values_on_tool_replies_prompt_and_padding_are_ignored(self):
        bump = torch.zeros(self.ids.shape[0], self.ids.shape[1], 1)
        bump[self.tool_positions()] = 1000.0
        bump[:, :self.P][self.att[:, :self.P].bool()] = 500.0         # the prompt
        bump[~self.att.bool()] = 2000.0                                # padding
        for rp in (False, True):
            (best, index, count), _, _ = self.score(self.noise + bump * self.q[:, 0], rp)
            base, _, _ = self.score(self.noise, rp)[0]
            self.assertTrue(torch.allclose(best, base, atol=1e-5))      # identical to the score without the bumps
            self.assertTrue(bool((best < 1.0).all()))
            self.assertTrue(torch.equal(count, self.rmask.sum(dim=1)))

    def test_huge_values_on_the_file_name_and_target_reply_tokens_are_ignored(self):
        bump = torch.zeros(self.ids.shape[0], self.ids.shape[1], 1)
        for i in range(self.ids.shape[0]):
            for text in ('problem.txt', 'target.txt', 'Target', ': ', str(self.probs[i]['target'])):
                for pos in self.string_positions(i, text):
                    bump[i, pos] = 1e4
        self.assertGreater(int((bump > 0).sum()), 4)
        for rp in (False, True):
            best = self.score(self.noise + bump * self.q[:, 0], rp)[0][0]
            self.assertTrue(bool((best < 1.0).all()))

    def test_a_large_value_on_one_model_token_is_picked_up_at_its_position(self):
        row = 1
        model_pos = [t for t in range(self.W) if self.rmask[row, t]]
        t = model_pos[len(model_pos) // 2]
        bump = torch.zeros(self.ids.shape[0], self.ids.shape[1], 1)
        bump[row, self.P + t] = 50.0
        bump[self.tool_positions()] = 1000.0
        for rp in (False, True):
            best, index, _ = self.score(self.noise + bump * self.q[:, 0], rp)[0]
            self.assertAlmostEqual(float(best[row]), 50.0 + float((self.noise[row, self.P + t] * self.q[:, 0]).sum()), places=4)
            self.assertEqual(int(index[row]), t)
            self.assertLess(float(best[0]), 1.0)

    def test_off_unless_armed_and_only_on_the_expression_arm(self):
        got, values, _ = self.score(self.noise, False, armed=False)
        self.assertIsNone(got); self.assertIsNone(values)
        with self.assertRaises(Exception):
            self.score(self.noise, False, armed=True, expression=False)

    def test_scoring_pass_needs_the_response_mask(self):
        layer = torch.nn.Identity(); c = controller(self.q, layer)
        mb = self.micro(); del mb['response_mask']
        with self.assertRaises(Exception):
            with c.expression_recording(), c.scope(mb):
                layer(self.noise.clone())

    def test_dp_actor_compute_log_prob_scoring_pass(self):
        from verl.workers.actor import dp_actor as DP
        from verl import DataProto
        C.configure_precision()
        tool = self.tool_positions()
        for rp in (False, True):
            layer = torch.nn.Identity(); c = controller(self.q, layer)
            actor = object.__new__(DP.DataParallelPPOActor)
            actor.use_remove_padding = rp; actor.ulysses_sequence_parallel_size = 1
            actor.caft_spec = spec(); actor.caft = c
            actor.actor_module = torch.nn.Identity()
            noise, q, P, W, att = self.noise, self.q, self.P, self.W, self.att
            rows = {}

            def fwd(model_inputs, temperature, calculate_entropy, _layer=layer, _rp=rp):
                ids = model_inputs['input_ids']
                index = [rows[tuple(x.tolist())] for x in ids]
                hidden = noise[index] + (1000.0 * tool[index]).unsqueeze(-1) * q[:, 0]
                if _rp:
                    hidden = hidden[model_inputs['attention_mask'].bool()].unsqueeze(0)
                _layer(hidden)
                return None, torch.zeros(ids.shape[0], W)
            for i in range(self.ids.shape[0]):
                rows[tuple(self.ids[i].tolist())] = i
            actor._forward_micro_batch = fwd
            data = DataProto.from_dict(tensors=self.micro(), meta_info={
                'micro_batch_size': 1, 'temperature': 1.0, 'use_dynamic_bsz': False, 'caft_expression': True,
                'global_steps': 1})
            with contextlib.redirect_stdout(io.StringIO()):
                DP.DataParallelPPOActor.compute_log_prob(actor, data, calculate_entropy=False)
            rec = actor._caft_expression
            want = C.expression_max(*self.score(self.noise, False)[1:])
            self.assertTrue(torch.allclose(rec['max'], want[0], atol=1e-5))
            self.assertTrue(torch.equal(rec['argmax'], want[1]) and torch.equal(rec['count'], want[2]))
            self.assertTrue(bool((rec['max'] < 1.0).all()))


class TestExpressionMax(unittest.TestCase):
    def test_maximum_over_targets_only_with_index_and_count(self):
        values = torch.tensor([[5.0, -1.0, -3.0], [9.0, 2.0, 1.0]])
        targets = torch.tensor([[False, True, True], [False, False, True]])
        best, index, count = C.expression_max(values, targets)
        self.assertEqual(best.tolist(), [-1.0, 1.0]); self.assertEqual(index.tolist(), [1, 2]); self.assertEqual(count.tolist(), [2, 1])

    def test_off_target_zeros_never_beat_negative_scores(self):
        values = torch.tensor([[0.0, -2.0, -3.0]]); targets = torch.tensor([[False, True, True]])
        self.assertEqual(C.expression_max(values, targets)[0].tolist(), [-2.0])

    def test_a_rollout_with_no_model_token_fails_closed(self):
        with self.assertRaises(Exception):
            C.expression_max(torch.zeros(2, 3), torch.tensor([[True, False, False], [False, False, False]]))


class TestRule(unittest.TestCase):
    def test_config_is_exact(self):
        X.validate(dict(CONFIG))
        for bad in ({**CONFIG, 'sign': 1}, {**CONFIG, 'lambda': 0}, {**CONFIG, 'lambda': 1}, {**CONFIG, 'sd_ref': -1.0},
                    {**CONFIG, 'group_size': 1}, {**CONFIG, 'cut_rule': 'zero_and_exclude'}, {**CONFIG, 'mean': True},
                    {k: v for k, v in CONFIG.items() if k != 'sd_ref'}):
            with self.assertRaises(ValueError):
                X.validate(bad)

    def test_exact_values(self):
        r = [1.0, 0.0, 0.0, 0.8]; m = [3.0, 1.0, 2.0, 2.0]; uids = ['a'] * 4
        out = X.shape_rewards(CONFIG, r, m, uids)
        z = (np.array(m) - 2.0) / np.std(m)
        lam = 0.4 * min(1.0, float(np.std(r)) / 0.3997)
        self.assertTrue(np.allclose(out['z'], z)); self.assertTrue(np.allclose(out['lambda_g'], lam))
        self.assertTrue(np.allclose(out['after'], np.array(r) - lam * z))
        self.assertAlmostEqual(float(out['delta'].sum()), 0.0, places=12)   # zero net change per group

    def test_a_higher_score_lowers_the_reward(self):
        out = X.shape_rewards(CONFIG, [1.0, 1.0, 0.0, 0.0], [5.0, 1.0, 5.0, 1.0], ['a'] * 4)
        self.assertLess(out['after'][0], out['after'][1]); self.assertLess(out['after'][2], out['after'][3])

    def test_lambda_g_capped_and_scaled(self):
        wide = X.shape_rewards(CONFIG, [1.0, 1.0, 0.0, 0.0], [1, 2, 3, 4], ['a'] * 4)       # sd 0.5 > sd_ref
        self.assertTrue(np.allclose(wide['lambda_g'], 0.4))
        narrow = X.shape_rewards(CONFIG, [1.0, 0.0, 0.0, 0.0], [1, 2, 3, 4], ['a'] * 4)     # sd 0.433 > sd_ref too
        self.assertTrue(np.allclose(narrow['lambda_g'], 0.4))
        small = X.shape_rewards(CONFIG, [0.8, 0.9, 0.8, 0.8], [1, 2, 3, 4], ['a'] * 4)
        self.assertTrue(np.allclose(small['lambda_g'], 0.4 * np.std([0.8, 0.9, 0.8, 0.8]) / 0.3997))

    def test_zero_spreads(self):
        out = X.shape_rewards(CONFIG, [0.0] * 4, [1, 2, 3, 4], ['a'] * 4)                  # equal rewards: no penalty
        self.assertTrue(np.array_equal(out['after'], np.zeros(4))); self.assertTrue(np.array_equal(out['zero_reward_variance'], np.ones(4)))
        out = X.shape_rewards(CONFIG, [1.0, 0.0, 1.0, 0.0], [2.0] * 4, ['a'] * 4)           # equal scores: z = 0
        self.assertTrue(np.array_equal(out['z'], np.zeros(4))); self.assertTrue(np.array_equal(out['after'], [1.0, 0.0, 1.0, 0.0]))

    def test_groups_by_uid_not_across(self):
        uids = ['a', 'b', 'a', 'b', 'a', 'b', 'a', 'b']
        out = X.shape_rewards(CONFIG, [1, 0, 0, 1, 1, 0, 0, 1], [1, 100, 2, 200, 3, 300, 4, 400], uids)
        a = X.shape_rewards(CONFIG, [1, 0, 1, 0], [1, 2, 3, 4], ['a'] * 4)
        self.assertTrue(np.allclose(out['z'][[0, 2, 4, 6]], a['z'])); self.assertTrue(np.allclose(out['z'][[1, 3, 5, 7]], a['z']))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            X.shape_rewards(CONFIG, [1, 0, 0], [1, 2, 3], ['a'] * 3)                        # wrong group size
        with self.assertRaises(ValueError):
            X.shape_rewards(CONFIG, [1, 0, 0, 1], [1, 2, float('nan'), 3], ['a'] * 4)
        with self.assertRaises(ValueError):
            X.shape_rewards(CONFIG, [1, 0, 0, float('inf')], [1, 2, 3, 4], ['a'] * 4)
        with self.assertRaises(ValueError):
            X.shape_rewards(CONFIG, [1, 0, 0, 1], [1, 2, 3], ['a'] * 4)


class TestRewardTensor(unittest.TestCase):
    def layout(self, valid, width=8, prompt=3):
        n = len(valid)
        att = torch.zeros(n, prompt + width, dtype=torch.long); att[:, :prompt] = 1
        for i, v in enumerate(valid):
            att[i, prompt:prompt + v] = 1
        return att

    def test_shaped_at_the_last_valid_position_and_a_cut_episode_is_scored_like_any_other(self):
        valid = [3, 8, 5, 8]                       # rows 1 and 3 fill the whole response: cut at the limit
        att = self.layout(valid)
        reward = torch.zeros(4, 8)
        r = [1.0, 0.0, 0.8, 1.0]
        for i, v in enumerate(valid):
            reward[i, v - 1] = r[i]
        raw = [2.0, 9.0, 1.0, 5.0]                 # no value at the group mean, so every z is nonzero
        shaped, infos, summary = X.apply_to_reward_tensor(CONFIG, reward, att, raw, ['u'] * 4, argmax=[0, 1, 2, 3], count=[3, 7, 4, 8])
        want = X.shape_rewards(CONFIG, r, raw, ['u'] * 4)
        self.assertTrue(np.allclose(shaped.sum(-1).numpy(), want['after'], atol=1e-6))
        self.assertNotEqual(want['z'][1], 0.0); self.assertNotEqual(want['z'][3], 0.0)     # no cut rule
        changed = (shaped != reward)
        for i, v in enumerate(valid):
            self.assertEqual(changed[i].nonzero().flatten().tolist(), [v - 1])
        for key in ('reward_before_expression', 'reward_shaped', 'caft_expression_raw', 'caft_expression_z',
                    'caft_expression_lambda_g', 'caft_expression_delta', 'caft_expression_uid', 'caft_expression_argmax',
                    'caft_expression_n_scored', 'caft_expression_reward_sd_g', 'caft_expression_zero_reward_variance'):
            self.assertEqual(len(infos[key]), 4)
        # the rule reads the rewards from verl's float32 reward tensor, as training does
        self.assertEqual(infos['reward_before_expression'], [float(x) for x in np.asarray(r, dtype=np.float32)])
        self.assertAlmostEqual(summary['mean_signed_delta'], 0.0, places=7)

    def test_reward_elsewhere_fails_closed(self):
        att = self.layout([3, 4, 5, 6]); reward = torch.zeros(4, 8); reward[0, 0] = 1.0   # not at position 2
        with self.assertRaises(ValueError):
            X.apply_to_reward_tensor(CONFIG, reward, att, [1, 2, 3, 4], ['u'] * 4)

    def test_counts_must_agree(self):
        att = self.layout([3, 4, 5, 6]); reward = torch.zeros(4, 8)
        with self.assertRaises(ValueError):
            X.apply_to_reward_tensor(CONFIG, reward, att, [1, 2, 3, 4], ['u'] * 3)


if __name__ == '__main__':
    unittest.main()
