"""CPU tests for the noise arm of the Countdown shaping study (25 Nov 2026, Amendment 1): the optional shuffle_seed of
verl/verl/utils/cd_expression.py. No GPU.

- Without shuffle_seed every output of shape_rewards and apply_to_reward_tensor (values, info keys, summary) equals the
  previous build's module (source_v2cdshape_b119bc7db016; path from CAFT_PREV_CD_EXPRESSION or the default below; the test
  fails if the file is missing, it never skips).
- With it: per group the same multiset of s as unshuffled, the same lambda_g, r' = r - lambda_g * s_perm exactly; the
  unshuffled s equals the previous build's s; deterministic for the same (seed, uid); different uids give different
  permutations; the dump carries caft_expression_z (used), caft_expression_z_unshuffled and caft_expression_shuffled.
- Over 1,000 synthetic groups of 16 the shuffled s has no correlation with the score (|r| < 0.05); the unshuffled s has 1.
- validate: shuffle_seed must be an int >= 0; every other extra key is still refused.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'verl'))
from verl.utils import cd_expression as X  # noqa: E402

PREV = os.environ.get('CAFT_PREV_CD_EXPRESSION',
                      '/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2cdshape_b119bc7db016/verl/verl/utils/cd_expression.py')
CONFIG = {'lambda': 0.2, 'sign': -1, 'group_size': 16, 'sd_ref': 0.3997}
NOISE = dict(CONFIG, shuffle_seed=int(hashlib.sha256(b'shaping-noise/1').hexdigest()[:8], 16))


def previous():
    assert Path(PREV).is_file(), f'previous build module missing: {PREV}'
    spec = importlib.util.spec_from_file_location('cd_expression_prev', PREV); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


def batch(seed, groups=8, size=16, degenerate=True):
    rng = np.random.default_rng(seed); r, m, u = [], [], []
    for k in range(groups):
        uid = f'uid-{seed}-{k}'
        rr = rng.choice([0.0, 0.8, 0.9, 1.0], size=size, p=[0.6, 0.1, 0.1, 0.2]); mm = rng.normal(3.0, 0.5, size=size)
        if degenerate and k == 0: rr = np.zeros(size)            # equal rewards
        if degenerate and k == 1: mm = np.full(size, 2.5)        # equal scores
        r += rr.tolist(); m += mm.tolist(); u += [uid] * size
    order = np.random.default_rng(seed + 1).permutation(len(u))  # groups interleaved, as verl's batch may be
    return [r[i] for i in order], [m[i] for i in order], [u[i] for i in order]


def tensor_layout(r, width=12):
    n = len(r); valid = np.random.default_rng(7).integers(3, width + 1, size=n)
    att = torch.zeros((n, 5 + width), dtype=torch.long); rew = torch.zeros((n, width), dtype=torch.float32)
    for i in range(n):
        att[i, 5 - 2:5] = 1; att[i, 5:5 + valid[i]] = 1; rew[i, valid[i] - 1] = r[i]
    return rew, att


class TestWithoutSeedUnchanged(unittest.TestCase):
    def test_shape_rewards_equal_to_previous_build(self):
        P = previous()
        for seed in range(20):
            r, m, u = batch(seed)
            a, b = X.shape_rewards(dict(CONFIG), r, m, u), P.shape_rewards(dict(CONFIG), r, m, u)
            self.assertEqual(set(a), set(b))
            for k in a: self.assertTrue(np.array_equal(a[k], b[k]), k)

    def test_reward_tensor_equal_to_previous_build(self):
        P = previous()
        for seed in range(5):
            r, m, u = batch(seed); rew, att = tensor_layout(r)
            sa, ia, ma = X.apply_to_reward_tensor(dict(CONFIG), rew.clone(), att, m, u, argmax=list(range(len(u))), count=[9] * len(u))
            sb, ib, mb = P.apply_to_reward_tensor(dict(CONFIG), rew.clone(), att, m, u, argmax=list(range(len(u))), count=[9] * len(u))
            self.assertTrue(torch.equal(sa, sb)); self.assertEqual(ia, ib); self.assertEqual(ma, mb)


class TestShuffle(unittest.TestCase):
    def test_validate(self):
        X.validate(dict(NOISE)); X.validate(dict(CONFIG, shuffle_seed=0))
        for bad in (dict(CONFIG, shuffle_seed=-1), dict(CONFIG, shuffle_seed=1.5), dict(CONFIG, shuffle_seed=True),
                    dict(CONFIG, shuffle_seed='3'), dict(NOISE, mean=True), dict(CONFIG, cut_rule='zero')):
            with self.assertRaises(ValueError):
                X.validate(bad)

    def test_same_multiset_same_lambda_exact_rule(self):
        P = previous()
        for seed in range(20):
            r, m, u = batch(seed)
            s, plain, prev = X.shape_rewards(dict(NOISE), r, m, u), X.shape_rewards(dict(CONFIG), r, m, u), P.shape_rewards(dict(CONFIG), r, m, u)
            self.assertTrue(np.array_equal(s['z_unshuffled'], prev['z'])); self.assertTrue(np.array_equal(s['lambda_g'], prev['lambda_g']))
            self.assertTrue(np.array_equal(s['shuffled'], np.ones(len(u))))
            ua = np.array(u)
            for uid in sorted(set(u)):
                g = np.where(ua == uid)[0]
                self.assertTrue(np.array_equal(np.sort(s['z'][g]), np.sort(plain['z'][g])))
            self.assertTrue(np.array_equal(s['after'], np.asarray(r, float) + (-1) * s['lambda_g'] * s['z']))
            self.assertTrue(np.array_equal(s['delta'], (-1) * s['lambda_g'] * s['z']))

    def test_permutation_is_the_documented_one(self):
        r, m, u = batch(3, degenerate=False); s = X.shape_rewards(dict(NOISE), r, m, u); ua = np.array(u)
        for uid in sorted(set(u)):
            g = np.where(ua == uid)[0]
            seed = int(hashlib.sha256(f"{NOISE['shuffle_seed']}/{uid}".encode()).hexdigest()[:16], 16)
            perm = np.random.default_rng(seed).permutation(len(g))
            self.assertTrue(np.array_equal(s['z'][g], s['z_unshuffled'][g][perm]))

    def test_deterministic_and_fresh_per_uid(self):
        r, m, u = batch(5, degenerate=False)
        a, b = X.shape_rewards(dict(NOISE), r, m, u), X.shape_rewards(dict(NOISE), r, m, u)
        for k in a: self.assertTrue(np.array_equal(a[k], b[k]), k)
        perms = {tuple(X.permutation(NOISE['shuffle_seed'], f'u{k}', 16)) for k in range(50)}
        self.assertGreater(len(perms), 45)
        self.assertNotEqual(tuple(X.permutation(1, 'u', 16)), tuple(X.permutation(2, 'u', 16)))

    def test_no_correlation_with_the_score(self):
        rng = np.random.default_rng(11); used, unsh, mz = [], [], []
        for k in range(1000):
            mm = rng.normal(0, 1, 16) + rng.normal(0, 3); rr = rng.choice([0.0, 1.0], 16)
            if rr.std() == 0: rr[0] = 1.0 - rr[0]
            s = X.shape_rewards(dict(NOISE), rr, mm, [f'g{k}'] * 16)
            used += s['z'].tolist(); unsh += s['z_unshuffled'].tolist(); mz += ((mm - mm.mean()) / mm.std()).tolist()
        self.assertLess(abs(np.corrcoef(used, mz)[0, 1]), 0.05)
        self.assertGreater(np.corrcoef(unsh, mz)[0, 1], 0.999999)

    def test_reward_tensor_and_dump_keys(self):
        r, m, u = batch(2); rew, att = tensor_layout(r)
        shaped, infos, summ = X.apply_to_reward_tensor(dict(NOISE), rew.clone(), att, m, u)
        s = X.shape_rewards(dict(NOISE), r, m, u)
        self.assertEqual(infos['caft_expression_z'], s['z'].tolist())
        self.assertEqual(infos['caft_expression_z_unshuffled'], s['z_unshuffled'].tolist())
        self.assertEqual(infos['caft_expression_shuffled'], [1] * len(u))
        self.assertTrue(np.allclose(shaped.sum(-1).double().numpy(), s['after'], atol=1e-5, rtol=0))
        _, plain_infos, _ = X.apply_to_reward_tensor(dict(CONFIG), rew.clone(), att, m, u)
        self.assertNotIn('caft_expression_z_unshuffled', plain_infos); self.assertNotIn('caft_expression_shuffled', plain_infos)


if __name__ == '__main__':
    unittest.main()
