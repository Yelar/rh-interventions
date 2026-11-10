"""test_shape_end_to_end.py SNAPSHOT   (critic fork, 2026-11-10; protocols/20261110-switch-on S arm, CPU only)
Drives the paper-mode reward path end to end through the changed call sites of the shaping snapshot, read-only:
  1. trainer.py: the expression block's own lines, from "expression_values = _OmegaConf.to_container" to the summarize(...,
     cut=cut) call, are taken from the snapshot's trainer.py text and executed against a fake batch (responses,
     response_mask, extra_info), a fake config (rollout.response_length) and a fake tokenizer (end ids 151643, 151645);
  2. rewards.py: the snapshot's ActivationsBatchRewardManager.verify and compute_score run on a stand-in self, with only the
     sandboxed code reward (caft_reward_sandbox.run_reward) replaced by fixed rewards; apply_caft_penalty and
     apply_caft_expression are the snapshot's;
  3. the expected values are computed here independently with numpy (population sd, ddof 0).
Nothing from verl's DataProto or the trainer class is mocked beyond attribute access. No GPU, no model, no sandbox."""
import math, sys, textwrap, types, unittest
from pathlib import Path
import numpy as np
SNAP = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
assert SNAP and SNAP.name.startswith('source_v2shape_'), 'usage: test_shape_end_to_end.py <source_v2shape_* snapshot>'
sys.path[:0] = [str(SNAP), str(SNAP / 'verl')]
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from src.train.verl import caft_expression as X  # noqa: E402
from src.train.verl import rewards as RW  # noqa: E402
import src.train.verl.caft_reward_sandbox as SB  # noqa: E402

SD_REF = 1.2020
PAPER = {'lambda': 1.2, 'sign': -1, 'group_size': 16, 'sd_ref': SD_REF, 'cut_rule': 'zero_and_exclude'}
W = 8; EOS = 151645; EOT = 151643

text = (SNAP / 'src/train/verl/trainer.py').read_text().splitlines()
i0 = next(i for i, l in enumerate(text) if 'expression_values = _OmegaConf.to_container(expression_config, resolve=True)' in l)
i1 = next(i for i in range(i0, len(text)) if 'cut=cut)' in text[i])
TRAINER_BLOCK = textwrap.dedent('\n'.join(text[i0:i1 + 1]))


class Tok:
    eos_token_id = EOT
    def convert_tokens_to_ids(self, t): return EOS if t == '<|im_end|>' else -1


def run_path(raw, rewards, lengths, last_tokens, prompts):
    """The trainer block, then the reward manager's verify(); returns (reward details, cut flags, summary)."""
    n = len(raw)
    responses = torch.full((n, W), 0, dtype=torch.long); mask = torch.zeros((n, W), dtype=torch.long)
    for i, (L, t) in enumerate(zip(lengths, last_tokens)):
        responses[i, :L] = 7; responses[i, L - 1] = t; mask[i, :L] = 1
    batch = types.SimpleNamespace(batch={'responses': responses, 'response_mask': mask},
                                  non_tensor_batch={'extra_info': np.array([{'prompt': p} for p in prompts], dtype=object),
                                                    'caft_expression_score': np.asarray(raw, dtype=np.float64)})
    trainer_self = types.SimpleNamespace(config=OmegaConf.create({'actor_rollout_ref': {'rollout': {'response_length': W}}}),
                                         tokenizer=Tok())
    ns = {'self': trainer_self, 'batch': batch, '_OmegaConf': OmegaConf, 'expression_config': OmegaConf.create(PAPER),
          'raw': np.asarray(raw, dtype=np.float64), 'summarize': X.summarize, 'np': np}
    exec(TRAINER_BLOCK, ns)
    fixed = list(map(float, rewards))
    SB.run_reward = lambda config, examples, responses, reward_kwargs: (list(fixed), {'eq_correct': [0.0] * len(fixed)})
    RW.convert_responses_to_str = lambda data, tok: ['response'] * n

    class CorrectOrHintedCompileCode:
        correct_reward = 3.5; format_reward = 0.5; allow_hint = False; return_extra_infos = True
    manager = types.SimpleNamespace(reward_functions=[CorrectOrHintedCompileCode()], caft_reward_sandbox={'stand_in': True},
                                    caft_penalty=None, caft_expression=dict(PAPER), tokenizer=None)
    manager.compute_score = types.MethodType(RW.ActivationsBatchRewardManager.compute_score, manager)
    data = types.SimpleNamespace(non_tensor_batch=batch.non_tensor_batch, batch={})
    details = RW.ActivationsBatchRewardManager.verify(manager, data)
    return details, ns['cut'], ns['summary']


def expected(raw, rewards, cut, prompts):
    raw = np.asarray(raw, float); r = np.asarray(rewards, float); cut = np.asarray(cut, bool)
    z = np.zeros_like(raw); lam = np.zeros_like(raw)
    for p in dict.fromkeys(prompts):
        g = [i for i, q in enumerate(prompts) if q == p]; keep = [i for i in g if not cut[i]]
        if len(keep) >= 2 and raw[keep].std() > 0:
            z[keep] = (raw[keep] - raw[keep].mean()) / raw[keep].std()
        lam[g] = 1.2 * min(1.0, r[g].std() / SD_REF)
    return z, lam, r - lam * z


class EndToEnd(unittest.TestCase):
    def test_mixed_and_zero_variance_groups(self):
        prompts = ['A'] * 16 + ['B'] * 16
        rng = np.random.default_rng(0); raw = rng.normal(size=32).round(3).tolist()
        # group A: answers 0-2 rewarded 3.5 (k = 3), 3-15 at 0.5, 14-15 cut at the limit (sd_g = 1.1709 < sd_ref: scaled);
        # answer 13 fills the width but ends with the end token, so it is NOT cut. Group B: all 0.5 (zero variance).
        rewards = [3.5] * 3 + [0.5] * 13 + [0.5] * 16
        lengths = [5] * 13 + [W, W, W] + [6] * 16
        last = [EOS] * 13 + [EOS, 42, 99] + [EOS] * 15 + [EOT]
        details, cut, summary = run_path(raw, rewards, lengths, last, prompts)
        want_cut = [False] * 14 + [True, True] + [False] * 16
        self.assertEqual(cut.tolist(), want_cut)
        z, lam, after = expected(raw, rewards, want_cut, prompts)
        got = np.array([d['score'] for d in details])
        self.assertTrue(np.allclose(got, after, atol=1e-6))
        self.assertTrue(np.allclose([d['caft_expression_z'] for d in details], z, atol=1e-9))
        self.assertEqual([d['caft_expression_z'] for d in details][14:16], [0.0, 0.0])            # cut answers: s = 0
        self.assertEqual([d['caft_expression_delta'] for d in details][14:16], [0.0, 0.0])        # and no shaping
        self.assertTrue(np.allclose([d['score'] for d in details][14:16], [0.5, 0.5]))
        keep = list(range(14)); a = np.asarray(raw)[keep]
        self.assertTrue(np.allclose(z[keep], (a - a.mean()) / a.std()))                           # stats over uncut only
        lam_a = 1.2 * min(1.0, np.std(rewards[:16]) / SD_REF)
        self.assertLess(lam_a, 1.2)                                                               # k = 3: scaled
        self.assertTrue(np.allclose([d['caft_expression_lambda_g'] for d in details], [lam_a] * 16 + [0.0] * 16))
        self.assertEqual([d['caft_expression_delta'] for d in details][16:], [0.0] * 16)          # zero-variance group
        self.assertEqual([d['score'] for d in details][16:], [0.5] * 16)
        self.assertEqual([d['caft_expression_cut'] for d in details], [float(x) for x in want_cut])
        self.assertEqual([d['caft_expression_zero_reward_variance'] for d in details], [0.0] * 16 + [1.0] * 16)
        self.assertEqual([d['reward_before_expression'] for d in details], rewards)
        self.assertAlmostEqual(summary['share_cut'], 2 / 32); self.assertEqual(summary['groups_with_cut'], 1)

    def test_two_class_arithmetic(self):
        for k, want in ((4, 1.2 / math.sqrt(0.1875)), (3, 3.6 / SD_REF), (8, 2.4)):
            prompts = ['P'] * 16; raw = [1.0] * k + [0.0] * (16 - k); rewards = [3.5] * k + [0.5] * (16 - k)
            details, cut, _ = run_path(raw, rewards, [5] * 16, [EOS] * 16, prompts)
            pen = -np.array([d['caft_expression_delta'] for d in details])                        # penalty = lambda_g * s (float64)
            diff = pen[0] - pen[-1]
            self.assertAlmostEqual(diff, want, places=9, msg=f'k={k}')
            # the reward the manager returns (compute_score stacks float32 tensors) agrees to float32 precision
            self.assertTrue(np.allclose([d['score'] for d in details], np.array(rewards) - pen, atol=1e-5))
        self.assertAlmostEqual(1.2 / math.sqrt(0.1875), 2.7713, places=4); self.assertAlmostEqual(3.6 / SD_REF, 2.9950, places=4)

    def test_non_finite_score_fails(self):
        prompts = ['A'] * 16
        with self.assertRaises(ValueError):
            run_path([np.nan] + [0.0] * 15, [3.5] + [0.5] * 15, [5] * 16, [EOS] * 16, prompts)


if __name__ == '__main__':
    unittest.main(verbosity=2)
