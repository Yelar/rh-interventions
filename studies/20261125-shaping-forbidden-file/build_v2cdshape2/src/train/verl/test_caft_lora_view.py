"""CPU tests for the frozen-reader arm's LoRA view check (7 Nov 2026): lora_slot_view reads vLLM's active slot per block,
sent_lora_summary describes the adapter handed over, check_lora_view stops on any difference. Fake vLLM objects; no GPU."""
from pathlib import Path
import sys
import types
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'verl'))
from verl.utils import caft_vllm as V  # noqa: E402

KINDS = ('self_attn.qkv_proj', 'self_attn.o_proj', 'mlp.gate_up_proj', 'mlp.down_proj')


def fake_worker(blocks_with_a, n_blocks=36, slots=1, active=(0,), packed=True):
    modules = {}
    for b in range(n_blocks):
        for kind in KINDS:
            parts = 3 if (packed and kind.endswith('qkv_proj')) else 2 if (packed and kind.endswith('gate_up_proj')) else 1
            stacked = tuple(torch.zeros(slots, 1, 4, 8) for _ in range(parts))
            for s in active:
                if b in blocks_with_a:
                    stacked[-1][s, 0, 0, 0] = 0.5          # only one part non-zero still counts
            modules[f'model.layers.{b}.{kind}'] = types.SimpleNamespace(lora_a_stacked=stacked)
    modules['lm_head'] = types.SimpleNamespace()               # a module without LoRA is not counted
    am = types.SimpleNamespace(modules=modules, lora_index_to_id=[7 if i in active else None for i in range(slots)])
    return types.SimpleNamespace(model_runner=types.SimpleNamespace(lora_manager=types.SimpleNamespace(_adapter_manager=am)))


def sent(blocks):
    t = {}
    for b in blocks:
        for m in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'):
            for ab in ('lora_A', 'lora_B'):
                t[f'base_model.model.model.layers.{b}.self_attn.{m}.{ab}.weight'] = torch.zeros(1)
    return t


class Tests(unittest.TestCase):
    def test_sent_summary_of_the_frozen_adapter(self):
        s = V.sent_lora_summary(sent(range(20)))
        self.assertEqual(s, {'tensors': 280, 'blocks': list(range(20))})

    def test_view_reads_blocks_from_the_active_slot(self):
        v = V.lora_slot_view(fake_worker(set(range(20))))
        self.assertEqual(v['modules_total'], 144)
        self.assertEqual(v['slots'], [{'slot': 0, 'lora_id': 7, 'modules_with_lora_a': 80, 'blocks_with_lora_a': list(range(20))}])

    def test_match_passes(self):
        V.check_lora_view(V.sent_lora_summary(sent(range(20))), [V.lora_slot_view(fake_worker(set(range(20))))])

    def test_extra_or_missing_blocks_stop(self):
        s = V.sent_lora_summary(sent(range(20)))
        for held in (set(range(21)), set(range(19)), set(range(36)), set()):
            with self.assertRaises(Exception):
                V.check_lora_view(s, [V.lora_slot_view(fake_worker(held))])

    def test_wrong_slot_count_stops(self):
        s = V.sent_lora_summary(sent(range(20)))
        with self.assertRaises(Exception):
            V.check_lora_view(s, [V.lora_slot_view(fake_worker(set(range(20)), slots=2, active=(0, 1)))])
        with self.assertRaises(Exception):
            V.check_lora_view(s, [V.lora_slot_view(fake_worker(set(range(20)), active=()))])

    def test_no_lora_manager_stops(self):
        w = types.SimpleNamespace(model_runner=types.SimpleNamespace())
        self.assertEqual(V.lora_slot_view(w), {'lora': False})
        with self.assertRaises(Exception):
            V.check_lora_view(V.sent_lora_summary(sent(range(20))), [V.lora_slot_view(w)])

    def test_slot_other_than_zero(self):
        v = V.lora_slot_view(fake_worker(set(range(20)), slots=2, active=(1,)))
        self.assertEqual(v['slots'][0]['slot'], 1); self.assertEqual(v['slots'][0]['blocks_with_lora_a'], list(range(20)))


if __name__ == '__main__':
    unittest.main()
