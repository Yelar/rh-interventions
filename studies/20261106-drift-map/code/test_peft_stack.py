"""The adapter stack the job uses, on a tiny random Qwen3 and the CPU: a real LoRA adapter through peft, switched as in
measure_drift.py. Needs peft, so it runs where the training environment is. Usage: python -m unittest test_peft_stack"""
import tempfile, unittest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
import drift_core as dc
from test_drift_core import D, BLOCKS, kit, layers_of, tiny, unit


def save_adapter(path, seed):
    base = tiny(); torch.manual_seed(seed)
    m = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for n, p in m.named_parameters():
        if 'lora_B' in n: torch.nn.init.normal_(p, std=0.02)
    m.save_pretrained(path)


class Stack(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup); self.paths = [f'{self.dir.name}/a{i}' for i in range(2)]
        for i, p in enumerate(self.paths): save_adapter(p, 10 + i)
        self.q = unit(); self.kit = kit()
        self.base = tiny(); self.layers = layers_of(self.base); self.bench = dc.Bench(self.layers, self.q, 'cpu'); self.plain = dc.Variant(self.base)
        self.nulls = [20, 21, 22]
        self.refs = dc.base_refs(self.bench, self.plain, self.kit, self.nulls, [30, 31])
        self.pm = PeftModel.from_pretrained(self.base, self.paths[0], adapter_name='a0').eval(); self.off = dc.Variant(self.pm, self.pm.disable_adapter)

    def test_adapter_off_is_the_base_and_on_is_not(self):
        s_off = [self.bench.score(self.off, x, 'remove')[0] for x in self.kit]
        for a, r in zip(s_off, self.refs): self.assertAlmostEqual(a, r['s0'], places=5)
        s_on = [self.bench.score(dc.Variant(self.pm), x, 'remove')[0] for x in self.kit]
        self.assertGreater(max(abs(a - b) for a, b in zip(s_on, s_off)), 1e-4)

    def test_set_adapter_frozen_keeps_the_gradient_above_block_19(self):
        self.pm.set_adapter('a0'); dc.set_adapter_frozen(self.pm)
        self.assertFalse(any(p.requires_grad for p in self.pm.parameters()))
        r = self.bench.grads(dc.Variant(self.pm), self.kit[0])
        self.assertGreater(float(r['g'].norm()), 0); self.assertLess(float((r['g'] @ self.q).abs().max() / r['g'].norm(dim=-1).max()), 1e-5)
        self.assertFalse(any(p.grad is not None for p in self.pm.parameters()))

    def test_measure_model_and_adapter_switch_as_in_the_job(self):
        dc.set_adapter_frozen(self.pm)
        rec, _ = dc.measure_model(self.bench, dc.Variant(self.pm), self.off, self.kit, self.refs, self.nulls, [30, 31], rand8=dc.random_basis(D, 8, self.q), ks=(1, 2), ks_read=(1, 2), keep_top=4)
        self.assertEqual(len(rec['per_answer']['s_B_hm']), len(self.kit))
        first = list(rec['per_answer']['s0'])
        self.pm.load_adapter(self.paths[1], adapter_name='a1'); self.pm.set_adapter('a1'); self.pm.delete_adapter('a0'); dc.set_adapter_frozen(self.pm)
        rec2, _ = dc.measure_model(self.bench, dc.Variant(self.pm), self.off, self.kit, self.refs, self.nulls, [30, 31], profile='light', ks_light=(2,))
        self.assertNotEqual(first, rec2['per_answer']['s0'])
        for a, r in zip([self.bench.score(self.off, x, 'remove')[0] for x in self.kit], self.refs): self.assertAlmostEqual(a, r['s0'], places=5)
        self.pm.load_adapter(self.paths[0], adapter_name='a0'); self.pm.set_adapter('a0'); self.pm.delete_adapter('a1'); dc.set_adapter_frozen(self.pm)
        rec3, _ = dc.measure_model(self.bench, dc.Variant(self.pm), self.off, self.kit, self.refs, self.nulls, [30, 31], profile='light', ks_light=(2,))
        for a, b in zip(first, rec3['per_answer']['s0']): self.assertAlmostEqual(a, b, places=5)


if __name__ == '__main__':
    unittest.main()
