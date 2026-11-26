"""CPU tests for the length-matched arm of the Countdown shaping study (26 Nov 2026, draft Amendment 2): the optional keys
length_weight, length_form and length_orthogonal of verl/verl/utils/cd_expression.py. No GPU.

- Without the length keys every output of shape_rewards and apply_to_reward_tensor (values, info keys, summary) equals the
  noise build's module (source_v2cdshape2_bb4abf16a6c2; path from CAFT_PREV2_CD_EXPRESSION or the default below; the test
  fails if the file is missing, it never skips), for the plain config (G, R) and the noise config (N), with and without
  the scored token counts.
- With them: z_unshuffled and lambda_g equal the noise build's; z_noise is the documented permutation of z_unshuffled;
  len_z is the group standardization of log(count) or count; the used s equals the formula recomputed from the dumped
  parts; r' = r - lambda_g * s exactly; with length_orthogonal, sd 1 and correlation exactly a with len_z in every group
  whose lengths differ; without it, pooled correlation near a over 2,000 groups; a group with equal lengths gets s = e.
- Fails closed: no counts, counts of 0, fractional counts, wrong number of counts.
- validate: all three length keys or none, only with shuffle_seed, a strictly inside (0, 1) and a float, form log|linear,
  orthogonal a bool; every other extra key still refused.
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

PREV2 = os.environ.get('CAFT_PREV2_CD_EXPRESSION',
                       '/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2cdshape2_bb4abf16a6c2/verl/verl/utils/cd_expression.py')
CONFIG = {'lambda': 0.2, 'sign': -1, 'group_size': 16, 'sd_ref': 0.3997}
NOISE = dict(CONFIG, shuffle_seed=int(hashlib.sha256(b'shaping-noise/1').hexdigest()[:8], 16))
LSEED = int(hashlib.sha256(b'shaping-length/1').hexdigest()[:8], 16)
LCONFIGS = [dict(CONFIG, shuffle_seed=LSEED, length_weight=a, length_form=f, length_orthogonal=o)
            for a in (0.63, 0.44) for f in ('log', 'linear') for o in (True, False)]


def previous():
    assert Path(PREV2).is_file(), f'noise build module missing: {PREV2}'
    spec = importlib.util.spec_from_file_location('cd_expression_prev2', PREV2); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


def std(v):
    v = np.asarray(v, float); sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros(len(v))


def batch(seed, groups=8, size=16, degenerate=True):
    rng = np.random.default_rng(seed); r, m, u, c = [], [], [], []
    for k in range(groups):
        uid = f'uid-{seed}-{k}'
        rr = rng.choice([0.0, 0.8, 0.9, 1.0], size=size, p=[0.6, 0.1, 0.1, 0.2]); mm = rng.normal(3.0, 0.5, size=size)
        cc = rng.integers(40, 2500, size=size)
        if degenerate and k == 0: rr = np.zeros(size)            # equal rewards
        if degenerate and k == 1: mm = np.full(size, 2.5)        # equal scores
        if degenerate and k == 2: cc = np.full(size, 300)        # equal lengths
        r += rr.tolist(); m += mm.tolist(); u += [uid] * size; c += cc.tolist()
    order = np.random.default_rng(seed + 1).permutation(len(u))  # groups interleaved, as verl's batch may be
    return [r[i] for i in order], [m[i] for i in order], [u[i] for i in order], [c[i] for i in order]


def tensor_layout(r, width=12):
    n = len(r); valid = np.random.default_rng(7).integers(3, width + 1, size=n)
    att = torch.zeros((n, 5 + width), dtype=torch.long); rew = torch.zeros((n, width), dtype=torch.float32)
    for i in range(n):
        att[i, 5 - 2:5] = 1; att[i, 5:5 + valid[i]] = 1; rew[i, valid[i] - 1] = r[i]
    return rew, att


class TestWithoutLengthUnchanged(unittest.TestCase):
    def test_shape_rewards_equal_to_noise_build(self):
        P = previous()
        for cfg in (CONFIG, NOISE):
            for seed in range(20):
                r, m, u, c = batch(seed)
                b = P.shape_rewards(dict(cfg), r, m, u)
                for a in (X.shape_rewards(dict(cfg), r, m, u), X.shape_rewards(dict(cfg), r, m, u, count=c)):
                    self.assertEqual(set(a), set(b))
                    for k in a: self.assertTrue(np.array_equal(a[k], b[k]), k)

    def test_reward_tensor_equal_to_noise_build(self):
        P = previous()
        for cfg in (CONFIG, NOISE):
            for seed in range(5):
                r, m, u, c = batch(seed); rew, att = tensor_layout(r)
                sa, ia, ma = X.apply_to_reward_tensor(dict(cfg), rew.clone(), att, m, u, argmax=list(range(len(u))), count=c)
                sb, ib, mb = P.apply_to_reward_tensor(dict(cfg), rew.clone(), att, m, u, argmax=list(range(len(u))), count=c)
                self.assertTrue(torch.equal(sa, sb)); self.assertEqual(ia, ib); self.assertEqual(ma, mb)


class TestLength(unittest.TestCase):
    def test_validate(self):
        for cfg in LCONFIGS: X.validate(dict(cfg))
        L = LCONFIGS[0]
        bad = [dict(CONFIG, length_weight=0.63, length_form='log', length_orthogonal=True),           # no shuffle_seed
               {k: v for k, v in L.items() if k != 'length_form'}, {k: v for k, v in L.items() if k != 'length_orthogonal'},
               {k: v for k, v in L.items() if k != 'length_weight'},
               dict(L, length_weight=0.0), dict(L, length_weight=1.0), dict(L, length_weight=1), dict(L, length_weight='0.6'),
               dict(L, length_weight=float('nan')), dict(L, length_weight=-0.2), dict(L, length_weight=True),
               dict(L, length_form='sqrt'), dict(L, length_form=None), dict(L, length_orthogonal=1), dict(L, length_orthogonal='yes'),
               dict(L, mean=True), dict(L, shuffle_seed=-1)]
        for b in bad:
            with self.assertRaises(ValueError, msg=str(b)):
                X.validate(b)

    def test_formula_from_dumped_parts(self):
        P = previous()
        for cfg in LCONFIGS:
            a = cfg['length_weight']; b = np.sqrt(1 - a * a)
            for seed in range(10):
                r, m, u, c = batch(seed)
                s = X.shape_rewards(dict(cfg), r, m, u, count=c)
                noise = P.shape_rewards({k: v for k, v in cfg.items() if not k.startswith('length_')}, r, m, u)
                self.assertTrue(np.array_equal(s['z_unshuffled'], noise['z_unshuffled']))
                self.assertTrue(np.array_equal(s['z_noise'], noise['z']))           # e = the noise arm's used value, same seed
                self.assertTrue(np.array_equal(s['lambda_g'], noise['lambda_g']))
                ua = np.array(u); ca = np.array(c, float)
                for uid in sorted(set(u)):
                    g = np.where(ua == uid)[0]
                    perm = np.random.default_rng(int(hashlib.sha256(f"{cfg['shuffle_seed']}/{uid}".encode()).hexdigest()[:16], 16)).permutation(len(g))
                    self.assertTrue(np.array_equal(s['z_noise'][g], s['z_unshuffled'][g][perm]))
                    lz = std(np.log(ca[g]) if cfg['length_form'] == 'log' else ca[g])
                    self.assertTrue(np.allclose(s['len_z'][g], lz, atol=1e-12, rtol=0))
                    e = s['z_noise'][g]
                    if cfg['length_orthogonal']: e = std(e - np.mean(e * lz) * lz)
                    self.assertTrue(np.allclose(s['z'][g], std(a * lz + b * e), atol=1e-12, rtol=0))
                self.assertTrue(np.array_equal(s['after'], np.asarray(r, float) + (-1) * s['lambda_g'] * s['z']))
                self.assertTrue(np.array_equal(s['delta'], (-1) * s['lambda_g'] * s['z']))

    def test_exact_correlation_with_orthogonal_and_pooled_without(self):
        rng = np.random.default_rng(13)
        for cfg in LCONFIGS:
            a = cfg['length_weight']; used, lens = [], []
            for k in range(2000 if not cfg['length_orthogonal'] else 200):
                mm = rng.normal(0, 1, 16) + rng.normal(0, 3); rr = rng.choice([0.0, 1.0], 16); cc = rng.integers(40, 2500, 16)
                s = X.shape_rewards(dict(cfg), rr, mm, [f'g{k}'] * 16, count=cc)
                if cfg['length_orthogonal']:
                    self.assertAlmostEqual(float(s['z'].std()), 1.0, places=9)
                    self.assertAlmostEqual(float(np.mean(s['z'] * s['len_z'])), a, places=9)
                used += s['z'].tolist(); lens += s['len_z'].tolist()
            self.assertLess(abs(np.corrcoef(used, lens)[0, 1] - a), 0.03 if not cfg['length_orthogonal'] else 1e-9)

    def test_equal_lengths_give_the_noise_score(self):
        for cfg in LCONFIGS:
            r, m, u, c = batch(4)          # group k = 2 has equal lengths
            s = X.shape_rewards(dict(cfg), r, m, u, count=c); g = np.where(np.array(u) == 'uid-4-2')[0]
            self.assertTrue(np.array_equal(s['len_z'][g], np.zeros(len(g))))
            self.assertTrue(np.allclose(s['z'][g], std(s['z_noise'][g]), atol=1e-12, rtol=0))

    def test_fails_closed_on_counts(self):
        r, m, u, c = batch(1)
        for bad in (None, [0] + c[1:], [10.5] + c[1:], c[:-1], [float('nan')] + c[1:]):
            with self.assertRaises(ValueError, msg=str(bad)[:40]):
                X.shape_rewards(dict(LCONFIGS[0]), r, m, u, count=bad)
        rew, att = tensor_layout(r)
        with self.assertRaises(ValueError):
            X.apply_to_reward_tensor(dict(LCONFIGS[0]), rew.clone(), att, m, u)

    def test_reward_tensor_and_dump_keys(self):
        for cfg in LCONFIGS:
            r, m, u, c = batch(2); rew, att = tensor_layout(r)
            shaped, infos, summ = X.apply_to_reward_tensor(dict(cfg), rew.clone(), att, m, u, argmax=list(range(len(u))), count=c)
            s = X.shape_rewards(dict(cfg), r, m, u, count=c)
            for key, val in (('caft_expression_z', s['z']), ('caft_expression_z_unshuffled', s['z_unshuffled']),
                             ('caft_expression_z_noise', s['z_noise']), ('caft_expression_len_z', s['len_z'])):
                self.assertEqual(infos[key], val.tolist(), key)
            self.assertEqual(infos['caft_expression_shuffled'], [1] * len(u)); self.assertEqual(infos['caft_expression_n_scored'], [int(x) for x in c])
            self.assertTrue(np.allclose(shaped.sum(-1).double().numpy(), s['after'], atol=1e-5, rtol=0))
        _, noise_infos, _ = X.apply_to_reward_tensor(dict(NOISE), rew.clone(), att, m, u, count=c)
        self.assertNotIn('caft_expression_z_noise', noise_infos); self.assertNotIn('caft_expression_len_z', noise_infos)


if __name__ == '__main__':
    unittest.main()
