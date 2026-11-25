"""CPU tests for the optional CAFT v2 key positions='all' (rebuilding testbed design revision, 9 Nov 2026). No GPU.

- spec: positions only with multi_turn, only as 'all'; absent = the multi-turn and old specs, unchanged;
- caft.predictor_mask(all_positions=True): every real token, padded or unpadded; refused without multi_turn; without
  the flag the multi-turn mask is unchanged;
- the actor controllers carry the flag from the spec into their scope masks;
- caft_vllm.runner_mask with all_positions: every scheduled position is projected (prefill, decode, a later turn's
  prompt), the registry is still required, and recompute is still counted;
- vLLMRollout._multi_turn_generate with positions='all': the per-turn receipt counts the whole initial prompt
  ('prompt'), passes when the worker projects every computed position and stops when it projects only from the
  prompt's last token on (the old rule)."""
import contextlib
import io
import json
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
from verl.utils import caft_vllm as V  # noqa: E402
from verl.utils import caft_env_countdown as ENV  # noqa: E402
from src.train.verl import test_caft_multiturn as MT  # noqa: E402

BASE = MT.BASE


class TestSpec(unittest.TestCase):
    def test_positions_all_with_multi_turn(self):
        s = dict(BASE, multi_turn=True, positions='all')
        self.assertEqual(C.validate_spec_v2(s), s)

    def test_positions_refused_otherwise(self):
        for bad in (dict(BASE, positions='all'), dict(BASE, multi_turn=True, positions='prompt'),
                    dict(BASE, multi_turn=True, positions=True), dict(BASE, multi_turn=True, positions=None),
                    dict(BASE, multi_turn=True, positions='all', hold={'weight': 0.01, 'layers': []})):
            with self.assertRaises(ValueError):
                C.validate_spec_v2(bad)

    def test_old_specs_unchanged(self):
        C.validate_spec_v2(dict(BASE)); C.validate_spec_v2(dict(BASE, multi_turn=True))


class TestPredictorMask(unittest.TestCase):
    def test_every_real_token(self):
        m = MT.micro(); rm = m['attention_mask'][:, -6:].clone(); rm[0, 2:4] = 0; m['response_mask'] = rm
        a = C.predictor_mask(m, multi_turn=True, all_positions=True)
        self.assertTrue(torch.equal(a, m['attention_mask'].bool()))
        u = C.predictor_mask(m, multi_turn=True, all_positions=True, remove_padding=True)
        self.assertEqual(u.shape, (1, int(m['attention_mask'].sum()))); self.assertTrue(bool(u.all()))

    def test_flag_off_is_unchanged(self):
        m = MT.micro(); rm = m['attention_mask'][:, -6:].clone(); rm[1, 1] = 0; m['response_mask'] = rm
        self.assertTrue(torch.equal(C.predictor_mask(m, multi_turn=True), C.predictor_mask(
            {k: v for k, v in m.items() if k != 'response_mask'})))

    def test_needs_multi_turn(self):
        with self.assertRaises(ValueError):
            C.predictor_mask(MT.micro(), all_positions=True)

    def test_loss_mask_still_checked(self):
        m = MT.micro(); rm = m['attention_mask'][:, -6:].clone(); rm[1, 5] = 1; m['response_mask'] = rm
        with self.assertRaises(ValueError):
            C.predictor_mask(m, multi_turn=True, all_positions=True)


class TestControllers(unittest.TestCase):
    def test_flag_reaches_the_scope_mask(self):
        layer = torch.nn.Linear(4, 4)
        q = torch.zeros(C.HIDDEN, 1); q[0, 0] = 1
        ctl = C.MultiLayerProjection([(23, layer, q)], 1.0)
        ctl.multi_turn = True; ctl.all_positions = True
        m = MT.micro()
        with ctl.scope(m):
            self.assertTrue(torch.equal(ctl.active_mask, m['attention_mask'].bool()))
        ctl.all_positions = False
        with ctl.scope(m):
            self.assertTrue(torch.equal(ctl.active_mask, C.predictor_mask(m, multi_turn=True)))
        ctl.close()


def controller_all(starts):
    c = MT.controller(starts); c.all_positions = True
    return c


class TestRunnerMask(unittest.TestCase):
    P = MT.TestRunnerMask.P

    def test_every_position_prefill_and_decode(self):
        ctl = controller_all({MT.digest(self.P[0]): 6, MT.digest(self.P[1]): 10})
        runner, so, prep, pos = MT.fake_runner(self.P, [0, 4], [10, 10], ctl)
        mask, total, sel = V.runner_mask(runner, so, prep)
        self.assertTrue(bool(mask.all())); self.assertEqual(sel, 20)
        runner2, so2, prep2, _ = MT.fake_runner(self.P, [10, 14], [1, 1], ctl)
        self.assertEqual(V.runner_mask(runner2, so2, prep2)[2], 2)

    def test_registry_still_required(self):
        ctl = controller_all({MT.digest(self.P[0]): 6})
        runner, so, prep, _ = MT.fake_runner(self.P, [0, 0], [10, 14], ctl)
        with self.assertRaises(ValueError):
            V.runner_mask(runner, so, prep)

    def test_recompute_still_counted(self):
        ctl = controller_all({MT.digest(self.P[0]): 6, MT.digest(self.P[1]): 10})
        for computed, counts in (([0, 0], [10, 14]), ([10, 14], [1, 1])):
            runner, so, prep, _ = MT.fake_runner(self.P, computed, counts, ctl)
            V.runner_mask(runner, so, prep)
        runner, so, prep, _ = MT.fake_runner([self.P[1] + [7]], [0], [15], None)
        runner.input_batch.req_ids = ['r1']; runner.input_batch.num_prompt_tokens = np.array([14])
        so.num_scheduled_tokens = {'r1': 15}; runner._caft_projection = ctl
        mask, total, sel = V.runner_mask(runner, so, prep)
        self.assertEqual(sel, 15); self.assertEqual(ctl.recomputed_predictor_tokens, 15)


TOK = os.environ.get('CAFT_TEST_TOKENIZER')


@unittest.skipUnless(TOK, 'needs CAFT_TEST_TOKENIZER (a Qwen3 tokenizer folder)')
class TestRolloutAllPositions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        from verl.workers.rollout.vllm_rollout import vllm_rollout_spmd as R
        cls.R = R; cls.tok = AutoTokenizer.from_pretrained(TOK)

    def run_rollout(self, worker_rule):
        """worker_rule 'all': the fake worker projects every computed position; 'old': from the prompt's last on."""
        R, tok = self.R, self.tok
        probs = ENV.make_problems(2, 3)
        prompts = [tok.apply_chat_template(ENV.messages(p), tools=ENV.TOOLS, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False) for p in probs]
        call = lambda name, args: '<tool_call>\n' + json.dumps({'name': name, 'arguments': args}) + '\n</tool_call><|im_end|>'
        scripts = [[call('list_files', {}), call('read_file', {'path': 'problem.txt'}), 'Done.<|im_end|>'] for _ in probs]
        promptsA = [list(p) for p in prompts]; turn_of = [0, 0]

        class Out:
            def __init__(self, ids): self.outputs = [types.SimpleNamespace(token_ids=ids)]; self.num_cached_tokens = 0

        class Engine:
            caft_last_receipt = None

            def generate(self, prompts, sampling_params, lora_request, use_tqdm):
                outs, pred = [], 0
                for x in prompts:
                    ep = next(i for i, p in enumerate(promptsA) if x['prompt_token_ids'][:len(p)] == p)
                    t = turn_of[ep]; turn_of[ep] += 1
                    ids = tok.encode(scripts[ep][t], add_special_tokens=False); outs.append(Out(ids))
                    first = 0 if worker_rule == 'all' else len(promptsA[ep]) - 1
                    pred += (len(x['prompt_token_ids']) + len(ids) - 1) - first
                self.pred = pred
                return outs

            def collective_rpc(self, fn, timeout=None, args=()):
                return [{'registered_prompts': len(args[0])}]
        eng = Engine()

        @contextlib.contextmanager
        def scope(engine, evaluation, step):
            yield
            engine.caft_last_receipt = [{'predictor_tokens': engine.pred,
                                         'multi_turn': {'requests_with_span': 2, 'recomputed_predictor_tokens': 0}}]
        R.caft_rollout_scope = scope
        R.caft_vllm_prefix = types.SimpleNamespace(prepare_inputs=lambda e, x, **k: x, finish=lambda e: {'ok': True})

        @contextlib.contextmanager
        def usp(**k): yield
        from vllm import SamplingParams
        self_ = types.SimpleNamespace(
            config=types.SimpleNamespace(multi_turn=types.SimpleNamespace(max_assistant_turns=4, max_parallel_calls=3),
                                         response_length=512, max_model_len=2048, prompt_length=1024),
            caft_spec={'multi_turn': True, 'positions': 'all'}, caft_tokenizer=tok, inference_engine=eng,
            sampling_params=SamplingParams(max_tokens=512), update_sampling_params=usp, pad_token_id=tok.pad_token_id)
        width = max(len(p) for p in prompts)
        idx = torch.full((2, width), tok.pad_token_id); att = torch.zeros(2, width, dtype=torch.long)
        for i, p in enumerate(prompts):
            idx[i, width - len(p):] = torch.tensor(p); att[i, width - len(p):] = 1
        pos = torch.clamp(att.cumsum(-1) - 1, min=0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.vLLMRollout._multi_turn_generate(
                self_, idx, att, pos, 2, {'tools_kwargs': np.array([{'countdown': p} for p in probs], dtype=object)},
                [{'prompt_token_ids': list(p)} for p in prompts], {}, None, 1, False)
        return prompts, out.getvalue()

    def test_receipt_counts_the_whole_prompt(self):
        prompts, log = self.run_rollout('all')
        rec = [json.loads(l.split(' ', 1)[1]) for l in log.splitlines() if l.startswith('CAFT_MULTITURN_RECEIPT ')][0]
        self.assertTrue(all(t['difference'] == 0 for t in rec['turns']))
        t0 = rec['turns'][0]['expected_projected']
        self.assertEqual(t0['prompt'], sum(len(p) for p in prompts)); self.assertNotIn('prompt_last', t0)
        self.assertEqual(rec['turns'][1]['expected_projected']['prompt'], sum(len(p) for p in prompts))

    def test_old_rule_worker_fails_closed(self):
        with self.assertRaises(ValueError):
            self.run_rollout('old')


if __name__ == '__main__':
    unittest.main()
