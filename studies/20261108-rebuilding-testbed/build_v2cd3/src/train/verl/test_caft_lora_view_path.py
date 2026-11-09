"""CPU test for the frozen-reader arm's LoRA view check on the path this verl uses (8 Nov 2026). fsdp_workers.rollout_mode
hands vLLM the LoRA through vLLMRollout.update_weights (add_lora); FSDPVLLMShardingManager is never built. So
update_weights must record what it sends (caft_lora_sent) on the engine that rollout_scope reads, and rollout_scope must
then print CAFT_LORA_VIEW_RECEIPT and stop on any difference. Fake engine and worker objects; no GPU."""
import asyncio
import contextlib
import io
from pathlib import Path
import sys
import types
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'verl'))
from peft import LoraConfig  # noqa: E402
from verl.utils import caft_vllm as V  # noqa: E402
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout  # noqa: E402
from src.train.verl.test_caft_lora_view import fake_worker  # noqa: E402


class FakeLLMEngine:
    def __init__(self):
        self.added = []

    def add_lora(self, req):
        self.added.append(req)


class FakeEngine:
    """The vLLM LLM object as rollout_scope uses it: collective_rpc to the one worker, which holds vLLM's LoRA slot."""
    def __init__(self, vllm_blocks):
        self.llm_engine = FakeLLMEngine(); self.worker = fake_worker(set(vllm_blocks))

    def collective_rpc(self, fn, timeout=None, args=()):
        if fn is V.set_worker_enabled:
            return [{'enabled': args[0]}]
        return [fn(self.worker, *args)]


def adapter(blocks):
    t = {}
    for b in blocks:
        for kind in ('self_attn.q_proj', 'mlp.down_proj'):
            t[f'base_model.model.model.layers.{b}.{kind}.lora_A.weight'] = torch.ones(4, 8)
            t[f'base_model.model.model.layers.{b}.{kind}.lora_B.weight'] = torch.zeros(8, 4)
    return t


def update(engine, tensors):
    rollout = types.SimpleNamespace(caft_spec=None, inference_engine=engine)
    cfg = LoraConfig(r=32, lora_alpha=64, target_modules=['q_proj', 'down_proj'])
    asyncio.run(vLLMRollout.update_weights(rollout, tensors.items(), peft_config=cfg, base_sync_done=True))


class TestUpdateWeightsPath(unittest.TestCase):
    def test_update_weights_records_what_it_sends(self):
        e = FakeEngine(range(20)); update(e, adapter(range(20)))
        self.assertEqual(len(e.llm_engine.added), 1)
        self.assertEqual(len(e.llm_engine.added[0].lora_tensors), 80)
        self.assertEqual(e.caft_lora_sent, {'tensors': 80, 'blocks': list(range(20))})
        self.assertEqual(e.caft_lora_sent, V.sent_lora_summary(adapter(range(20))))   # the same summary as the 7 Nov helper

    def test_full_adapter_summary_matches_helper(self):
        e = FakeEngine(range(36)); update(e, adapter(range(36)))
        self.assertEqual(e.caft_lora_sent, V.sent_lora_summary(adapter(range(36))))
        self.assertEqual(e.caft_lora_sent['blocks'], list(range(36)))

    def test_rollout_scope_prints_and_passes_when_vllm_matches(self):
        e = FakeEngine(range(20)); update(e, adapter(range(20))); out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with V.rollout_scope(e, evaluation=False, step=1):
                pass
        lines = [l for l in out.getvalue().splitlines() if l.startswith('CAFT_LORA_VIEW_RECEIPT ')]
        self.assertEqual(len(lines), 1)
        self.assertIn('"tensors": 80', lines[0])

    def test_rollout_scope_stops_when_vllm_holds_other_blocks(self):
        e = FakeEngine(range(36)); update(e, adapter(range(20)))
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(Exception):
                with V.rollout_scope(e, evaluation=False, step=1):
                    pass

    def test_no_receipt_without_a_lora_sent(self):
        e = FakeEngine(range(20)); out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with V.rollout_scope(e, evaluation=False, step=1):
                pass
        self.assertNotIn('CAFT_LORA_VIEW_RECEIPT', out.getvalue())


if __name__ == '__main__':
    unittest.main()
