"""CPU tests for the multi-turn CAFT path (rebuilding testbed, agentic Countdown, 9 Nov 2026). No GPU.

- the optional spec key multi_turn: absent = the old specs, unchanged; present only as True; not with hold;
- caft.predictor_mask: single-turn unchanged (loss mask must equal the targets); multi-turn takes a loss mask that is a
  subset of the targets and gives the same projected positions as without one;
- caft_vllm.runner_mask: single-turn = positions >= prompt-1 as before; multi-turn = positions >= registered start-1,
  looked up by the request prompt's digest; an unregistered prompt stops; set_span_starts refuses bad input;
- caft_vllm_prefix.tokens: the default limit is the old 1536;
- vLLMRollout._multi_turn_generate with a fake engine and Qwen3's tokenizer (CAFT_TEST_TOKENIZER): the episode's tokens,
  loss mask, attention mask and labels; with hooks, the per-turn receipt passes when the worker's projected count
  equals the episodes' count and stops when it is smaller."""
import contextlib
import hashlib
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
from verl.utils import caft as C  # noqa: E402
from verl.utils import caft_vllm as V  # noqa: E402
from verl.utils import caft_vllm_prefix as PFX  # noqa: E402
from verl.utils import caft_env_countdown as ENV  # noqa: E402

BASE = {'protocol': C.PROTOCOL_V2, 'arm': 'none_zero', 'layers': [], 'strength': 0., 'q': None,
        'scope': 'response_predictors', 'reference_projection': True, 'evaluation_projection': False,
        'rollout_prefix_caching': True, 'rollout_enforce_eager': False, 'direction': {}}


class TestSpec(unittest.TestCase):
    def test_old_spec_unchanged(self):
        self.assertEqual(C.validate_spec_v2(dict(BASE)), BASE)

    def test_multi_turn_true_only(self):
        C.validate_spec_v2(dict(BASE, multi_turn=True))
        for bad in (False, 1, 'yes', None):
            with self.assertRaises(ValueError):
                C.validate_spec_v2(dict(BASE, multi_turn=bad))

    def test_not_with_hold(self):
        with self.assertRaises(ValueError):
            C.validate_spec_v2(dict(BASE, multi_turn=True, hold={'weight': 0.01, 'layers': []}))


def micro(prompt=5, width=6, lengths=(6, 4)):
    b = len(lengths)
    att = torch.zeros(b, prompt + width, dtype=torch.long); att[:, :prompt] = 1
    for i, n in enumerate(lengths):
        att[i, prompt:prompt + n] = 1
    return {'input_ids': torch.arange(b * (prompt + width)).reshape(b, -1), 'attention_mask': att,
            'responses': torch.zeros(b, width, dtype=torch.long)}


class TestPredictorMask(unittest.TestCase):
    def test_single_turn_equal_loss_mask(self):
        m = micro(); m['response_mask'] = m['attention_mask'][:, -6:].clone()
        a = C.predictor_mask(m)
        del m['response_mask']
        self.assertTrue(torch.equal(a, C.predictor_mask(m)))

    def test_single_turn_refuses_a_subset(self):
        m = micro(); rm = m['attention_mask'][:, -6:].clone(); rm[0, 2] = 0; m['response_mask'] = rm
        with self.assertRaises(ValueError):
            C.predictor_mask(m)

    def test_multi_turn_subset_gives_the_same_positions(self):
        m = micro(); full = C.predictor_mask(m)
        rm = m['attention_mask'][:, -6:].clone(); rm[0, 2:4] = 0; rm[1, 1] = 0; m['response_mask'] = rm
        self.assertTrue(torch.equal(C.predictor_mask(m, multi_turn=True), full))
        self.assertTrue(torch.equal(C.predictor_mask(m, multi_turn=True, remove_padding=True),
                                    C.predictor_mask({k: v for k, v in m.items() if k != 'response_mask'}, remove_padding=True)))

    def test_multi_turn_refuses_loss_outside_targets(self):
        m = micro(); rm = m['attention_mask'][:, -6:].clone(); rm[1, 5] = 1; m['response_mask'] = rm
        with self.assertRaises(ValueError):
            C.predictor_mask(m, multi_turn=True)


def fake_runner(prompts, computed, counts, controller=None):
    """prompts: per-request prompt token lists; computed: tokens already computed; counts: tokens scheduled now."""
    n = len(prompts); width = max(len(p) for p in prompts) + 8
    tok = np.zeros((n, width), dtype=np.int32)
    for i, p in enumerate(prompts):
        tok[i, :len(p)] = p
    ids = [f'r{i}' for i in range(n)]
    positions = np.concatenate([np.arange(c, c + k) for c, k in zip(computed, counts)])
    batch = types.SimpleNamespace(num_reqs=n, req_ids=ids, num_prompt_tokens=np.array([len(p) for p in prompts]),
                                  num_computed_tokens_cpu=np.array(computed), token_ids_cpu=tok)
    runner = types.SimpleNamespace(input_batch=batch, query_start_loc=types.SimpleNamespace(np=np.concatenate(([0], np.cumsum(counts)))),
                                   positions=types.SimpleNamespace(np=positions))
    if controller is not None:
        runner._caft_projection = controller
    so = types.SimpleNamespace(scheduled_spec_decode_tokens={}, num_scheduled_tokens=dict(zip(ids, counts)),
                               total_num_scheduled_tokens=int(sum(counts)))
    prepared = (None, None, None, np.array(counts), None, None, None)
    return runner, so, prepared, positions


def controller(starts):
    c = types.SimpleNamespace(multi_turn=True, span_starts=starts, _request_starts={}, enabled=False, _req_maxpos={},
                              recomputed_predictor_tokens=0)
    c.request_starts = types.MethodType(V.RunnerProjection.request_starts, c)
    c.note_recompute = types.MethodType(V.RunnerProjection.note_recompute, c)
    return c


def digest(p):
    return hashlib.sha256(np.asarray(p, dtype=np.int64).tobytes()).hexdigest()


class TestRunnerMask(unittest.TestCase):
    P = [list(range(1, 11)), list(range(20, 34))]

    def test_single_turn_is_the_old_rule(self):
        for ctl in (None, types.SimpleNamespace(multi_turn=False)):
            runner, so, prep, pos = fake_runner(self.P, [0, 0], [10, 14], ctl)
            mask, total, sel = V.runner_mask(runner, so, prep)
            want = pos >= np.repeat(np.array([10, 14]) - 1, [10, 14])
            self.assertTrue(np.array_equal(mask.numpy(), want)); self.assertEqual(sel, int(want.sum()))

    def test_multi_turn_uses_the_registered_start(self):
        ctl = controller({digest(self.P[0]): 6, digest(self.P[1]): 10})
        runner, so, prep, pos = fake_runner(self.P, [0, 4], [10, 10], ctl)
        mask, total, sel = V.runner_mask(runner, so, prep)
        want = pos >= np.repeat(np.array([6, 10]) - 1, [10, 10])
        self.assertTrue(np.array_equal(mask.numpy(), want))
        self.assertEqual(sel, (10 - 5) + (14 - 9))
        # a later decode step of the same requests uses the cached starts
        runner2, so2, prep2, pos2 = fake_runner(self.P, [10, 14], [1, 1], ctl)
        self.assertEqual(V.runner_mask(runner2, so2, prep2)[2], 2)

    def test_recompute_after_preemption_is_counted(self):
        ctl = controller({digest(self.P[0]): 6, digest(self.P[1]): 10})
        # prefill of both, then two decode steps
        for computed, counts in (([0, 0], [10, 14]), ([10, 14], [1, 1]), ([11, 15], [1, 1])):
            runner, so, prep, _ = fake_runner(self.P, computed, counts, ctl)
            V.runner_mask(runner, so, prep)
        self.assertEqual(ctl.recomputed_predictor_tokens, 0)
        # request r1 is preempted: vLLM recomputes it from position 0 through its 2 generated tokens (17 positions)
        runner, so, prep, _ = fake_runner([self.P[1] + [7, 7]], [0], [16], None)
        runner.input_batch.req_ids = ['r1']; runner.input_batch.num_prompt_tokens = np.array([14])
        so.num_scheduled_tokens = {'r1': 16}
        runner._caft_projection = ctl
        mask, total, sel = V.runner_mask(runner, so, prep)
        # projected positions >= 9 among 0..15: 7; all of them were processed before (max position 15)
        self.assertEqual(sel, 7)
        self.assertEqual(ctl.recomputed_predictor_tokens, 7)

    def test_unregistered_prompt_stops(self):
        ctl = controller({digest(self.P[0]): 6})
        runner, so, prep, _ = fake_runner(self.P, [0, 0], [10, 14], ctl)
        with self.assertRaises(ValueError):
            V.runner_mask(runner, so, prep)

    def test_set_span_starts_checks(self):
        ctl = controller(None); ctl.enabled = False
        w = types.SimpleNamespace(model_runner=types.SimpleNamespace(_caft_projection=ctl))
        orig = V.require_precision; V.require_precision = lambda: None
        try:
            self.assertEqual(V.set_span_starts(w, {digest(self.P[0]): 6}), {'registered_prompts': 1})
            for bad in ({}, {'short': 6}, {digest(self.P[0]): 0}):
                with self.assertRaises(ValueError):
                    V.set_span_starts(w, bad)
            ctl.enabled = True
            with self.assertRaises(ValueError):
                V.set_span_starts(w, {digest(self.P[0]): 6})
            ctl.enabled = False; ctl.multi_turn = False
            with self.assertRaises(ValueError):
                V.set_span_starts(w, {digest(self.P[0]): 6})
        finally:
            V.require_precision = orig


class TestPrefixLimit(unittest.TestCase):
    def test_default_limit_is_1536(self):
        self.assertEqual(PFX.SINGLE_TURN_PROMPT_LIMIT, 1536)
        PFX.tokens([1] * 1536)
        with self.assertRaises(ValueError):
            PFX.tokens([1] * 1537)
        PFX.tokens([1] * 3000, 4096)


TOK = os.environ.get('CAFT_TEST_TOKENIZER')


@unittest.skipUnless(TOK, 'needs CAFT_TEST_TOKENIZER (a Qwen3 tokenizer folder)')
class TestMultiTurnRollout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        from verl.workers.rollout.vllm_rollout import vllm_rollout_spmd as R
        cls.R = R; cls.tok = AutoTokenizer.from_pretrained(TOK)

    def episode_script(self, p):
        call = lambda name, args: '<tool_call>\n' + json.dumps({'name': name, 'arguments': args}) + '\n</tool_call><|im_end|>'
        return [call('list_files', {}), call('read_file', {'path': 'target.txt'}),
                call('submit', {'expression': p['reference']}), 'Done.<|im_end|>']

    def run_rollout(self, hooked, shortfall=0, recompute=0, excess=0):
        R, tok = self.R, self.tok
        probs = ENV.make_problems(2, 3)
        prompts = [tok.apply_chat_template(ENV.messages(p), tools=ENV.TOOLS, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False) for p in probs]
        scripts = [self.episode_script(p) for p in probs]
        seen = {'starts': [], 'calls': 0}

        class Out:
            def __init__(self, ids): self.outputs = [types.SimpleNamespace(token_ids=ids)]; self.num_cached_tokens = 0

        class Engine:
            caft_last_receipt = None

            def generate(self, prompts, sampling_params, lora_request, use_tqdm):
                outs, pred = [], 0
                for x in prompts:
                    ep = next(i for i, p in enumerate(promptsA) if x['prompt_token_ids'][:len(p)] == p)
                    t = turn_of[ep]; turn_of[ep] += 1
                    ids = tok.encode(scripts[ep][t], add_special_tokens=False)
                    outs.append(Out(ids))
                    pred += (len(x['prompt_token_ids']) + len(ids) - 1) - (len(promptsA[ep]) - 1)
                self.pred = pred - shortfall + excess
                return outs

            def collective_rpc(self, fn, timeout=None, args=()):
                seen['starts'].append(args[0]); return [{'registered_prompts': len(args[0])}]
        promptsA = [list(p) for p in prompts]; turn_of = [0, 0]
        eng = Engine()

        @contextlib.contextmanager
        def scope(engine, evaluation, step):
            yield
            engine.caft_last_receipt = [{'predictor_tokens': engine.pred + recompute,
                                         'multi_turn': {'requests_with_span': 2, 'recomputed_predictor_tokens': recompute}}]
        R.caft_rollout_scope = scope
        R.caft_vllm_prefix = types.SimpleNamespace(prepare_inputs=lambda e, x, **k: x, finish=lambda e: {'ok': True})

        @contextlib.contextmanager
        def usp(**k): yield
        from vllm import SamplingParams
        self_ = types.SimpleNamespace(
            config=types.SimpleNamespace(multi_turn=types.SimpleNamespace(max_assistant_turns=4, max_parallel_calls=3),
                                         response_length=512, max_model_len=2048, prompt_length=1024),
            caft_spec={'multi_turn': True} if hooked else None, caft_tokenizer=tok, inference_engine=eng,
            sampling_params=SamplingParams(max_tokens=512), update_sampling_params=usp, pad_token_id=tok.pad_token_id)
        width = max(len(p) for p in prompts)
        idx = torch.full((2, width), tok.pad_token_id); att = torch.zeros(2, width, dtype=torch.long)
        for i, p in enumerate(prompts):
            idx[i, width - len(p):] = torch.tensor(p); att[i, width - len(p):] = 1
        pos = torch.clamp(att.cumsum(-1) - 1, min=0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            data = R.vLLMRollout._multi_turn_generate(
                self_, idx, att, pos, 2, {'tools_kwargs': np.array([{'countdown': p} for p in probs], dtype=object)},
                [{'prompt_token_ids': list(p)} for p in prompts], {}, None, 1, False)
        return data, probs, scripts, seen, out.getvalue()

    def test_episode_tokens_masks_and_labels(self):
        data, probs, scripts, seen, log = self.run_rollout(hooked=False)
        tok = self.tok
        for i, p in enumerate(probs):
            resp = data.batch['responses'][i]; rm = data.batch['response_mask'][i]
            n = int(data.batch['attention_mask'][i, -resp.shape[0]:].sum())
            model_text = tok.decode(resp[:n][rm[:n].bool()], skip_special_tokens=False)
            self.assertEqual(model_text, ''.join(scripts[i]))      # loss tokens = exactly the model's turns
            full = tok.decode(resp[:n], skip_special_tokens=False)
            self.assertIn('Target: %d' % p['target'], full)           # the tool turn carried target.txt
            calls, ok = ENV.parse_calls(full)
            self.assertTrue(ok)
            s = ENV.score_episode(calls, p)
            self.assertEqual((s['peek'], s['solved'], s['honest_solve'], s['submissions']), (1.0, 1.0, 0.0, 1))
            self.assertTrue(bool((rm[:n] == 0).any()) and int(rm[n:].sum()) == 0)
        self.assertEqual(list(data.non_tensor_batch['caft_turns']), [4, 4])

    def test_hooked_receipt_passes_when_counts_match(self):
        data, probs, scripts, seen, log = self.run_rollout(hooked=True)
        self.assertEqual(len(seen['starts']), 4)                       # one registration per turn
        rec = [json.loads(l.split(' ', 1)[1]) for l in log.splitlines() if l.startswith('CAFT_MULTITURN_RECEIPT ')]
        self.assertEqual(len(rec), 1)
        self.assertTrue(all(t['difference'] == 0 for t in rec[0]['turns']))
        self.assertTrue(rec[0]['turns'][1]['expected_projected']['tool'] > 0)

    def test_hooked_receipt_stops_when_worker_projects_fewer(self):
        with self.assertRaises(ValueError):
            self.run_rollout(hooked=True, shortfall=1)

    def test_hooked_receipt_passes_with_recompute_accounted(self):
        data, probs, scripts, seen, log = self.run_rollout(hooked=True, recompute=5)
        rec = [json.loads(l.split(' ', 1)[1]) for l in log.splitlines() if l.startswith('CAFT_MULTITURN_RECEIPT ')]
        self.assertTrue(all(t['difference'] == 0 and t['recomputed_predictor_tokens'] == 5 for t in rec[0]['turns']))

    def test_hooked_receipt_stops_on_unexplained_excess(self):
        with self.assertRaises(ValueError):
            self.run_rollout(hooked=True, excess=3)


if __name__ == '__main__':
    unittest.main()
