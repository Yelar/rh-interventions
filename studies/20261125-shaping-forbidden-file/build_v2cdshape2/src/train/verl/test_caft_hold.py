"""CPU tests for the component hold (hold study, 1 Nov 2026).

- validate_spec_v2: the optional hold key; specs without it validate exactly as before.
- The hook records E.h before removal at each response predictor, laid out [bsz, response_len] by response target,
  for padded and remove-padding (row-major packed) inputs, while the removal itself is unchanged.
- Weight 0 leaves the forward output and the gradients bitwise equal to the plain gate arm; a positive weight adds
  exactly 2 w (E.h - E.h_base) q / N at each response predictor and nothing elsewhere.
- On a small 36-layer Qwen3 (hidden 2560) with the real attach_hf: the recorded values equal q.h of block 19's raw
  output at the right tokens, and the hold loss alone gives zero gradient to layers 20-35, the final norm and the head.
- pilot_stop: a declared weight pilot may stop at up to 30 updates; an ordinary smoke run still stops at 10 or fewer.
No vLLM engine or GPU.
"""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'verl'))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from verl.utils import caft as C  # noqa: E402


def v2_spec(hold=0.1, layers=(19,)):
    spec = {'protocol': C.PROTOCOL_V2, 'arm': 'joint_b19_hold', 'layers': list(layers), 'strength': 1.0,
            'q': {'file': {'path': '/nonexistent/q.safetensors', 'sha256': 'a' * 64, 'size_bytes': 10320},
                  'tensors': {str(l): {'key': f'layer_{l}', 'tensor_sha256': 'b' * 64} for l in layers}},
            'scope': 'response_predictors', 'reference_projection': True, 'evaluation_projection': False,
            'rollout_prefix_caching': True, 'rollout_enforce_eager': False, 'direction': {'bank': 'test'}}
    if hold is not None:
        spec['hold'] = {'weight': hold, 'layers': list(layers)}
    return spec


def unit(seed=0, d=C.HIDDEN):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, 1, generator=g, dtype=torch.float64)
    return (v / v.norm()).float()


def micro_batch(prompt=5, width=4, seed=0):
    """Three rows: left-padded prompts, trailing-padded responses, as verl builds them."""
    g = torch.Generator().manual_seed(seed)
    attention = torch.ones(3, prompt + width, dtype=torch.long)
    attention[1, :2] = 0; attention[2, :1] = 0                      # prompt left padding
    attention[1, prompt + 2:] = 0; attention[2, prompt + 3:] = 0    # response trailing padding
    ids = torch.randint(0, 100, (3, prompt + width), generator=g) * attention
    return {'input_ids': ids, 'attention_mask': attention, 'responses': ids[:, prompt:].clone(),
            'response_mask': attention[:, prompt:].clone()}


def expected_values(hidden, q, mb):
    """q.h at position prompt-1+t for every response target t, [bsz, width], float64; 0 off target."""
    width = mb['responses'].shape[1]; prompt = mb['input_ids'].shape[1] - width
    targets = mb['attention_mask'][:, -width:].bool()
    out = torch.zeros(targets.shape, dtype=torch.float64)
    for b in range(targets.shape[0]):
        for t in range(width):
            if targets[b, t]:
                out[b, t] = (hidden[b, prompt - 1 + t].double() * q[:, 0].double()).sum()
    return out


class Identity(torch.nn.Module):
    def forward(self, x):
        return (x * 1.0,)


def controller(q, hold):
    layer = Identity()
    ctl = C.MultiLayerProjection([(19, layer, q)], 1.0)
    for child in ctl.children:
        child.hold = hold
    return ctl, layer


def run(made, layer_input, mb, remove_padding):
    ctl, layer = made
    with ctl.scope(mb, remove_padding=remove_padding):
        out = layer(layer_input)[0]
        values = ctl.hold_coef
    return out, values


class Validation(unittest.TestCase):
    def test_old_and_hold_specs(self):
        old = v2_spec(hold=None)
        self.assertIs(C.validate_spec_v2(old), old)
        held = v2_spec()
        self.assertIs(C.validate_spec_v2(held), held)
        C.validate_spec(held)  # the dispatcher the workers and the rollout call
        C.validate_spec_v2(v2_spec(hold=0.0))

    def test_rejections(self):
        def bad(change, base=None):
            spec = copy.deepcopy(base or v2_spec()); change(spec)
            with self.assertRaises(ValueError): C.validate_spec_v2(spec)
        bad(lambda s: s.update(strength=0.0))
        bad(lambda s: s.update(reference_projection=False))
        bad(lambda s: s['hold'].update(weight=1))
        bad(lambda s: s['hold'].update(weight=-0.1))
        bad(lambda s: s['hold'].update(weight=float('nan')))
        bad(lambda s: s['hold'].update(layers=[20]))
        bad(lambda s: s['hold'].update(extra=1))
        bad(lambda s: s.update(hold=0.1))
        bad(lambda s: s.update(other=1))
        bad(lambda s: None, base=v2_spec(layers=(19, 20)))         # single-layer arms only
        none = {**v2_spec(hold=None), 'layers': [], 'strength': 0.0, 'q': None, 'hold': {'weight': 0.1, 'layers': []}}
        with self.assertRaises(ValueError): C.validate_spec_v2(none)

    def test_hold_weight_helper(self):
        self.assertEqual(C.hold_weight(type('A', (), {'caft_spec': v2_spec(0.25)})()), 0.25)
        self.assertIsNone(C.hold_weight(type('A', (), {'caft_spec': v2_spec(None)})()))
        self.assertIsNone(C.hold_weight(type('A', (), {})()))


class Recording(unittest.TestCase):
    def setUp(self):
        self.q = unit(1); self.mb = micro_batch()
        g = torch.Generator().manual_seed(2)
        self.hidden = torch.randn(3, 9, C.HIDDEN, generator=g)

    def packed(self, hidden):
        return hidden.reshape(-1, C.HIDDEN)[self.mb['attention_mask'].reshape(-1).bool()].unsqueeze(0)

    def test_padded_and_packed_layouts(self):
        want = expected_values(self.hidden, self.q, self.mb)
        for remove_padding, layer_input in ((False, self.hidden), (True, self.packed(self.hidden))):
            out, values = run(controller(self.q, True), layer_input, self.mb, remove_padding)
            self.assertEqual(tuple(values.shape), (3, 4)); self.assertEqual(values.dtype, torch.float32)
            self.assertLess(float((values.double() - want).abs().max()), 1e-4)
            self.assertTrue(bool((values[~self.mb['response_mask'].bool()] == 0).all()))
            plain, none = run(controller(self.q, False), layer_input, self.mb, remove_padding)
            self.assertIsNone(none)
            self.assertTrue(torch.equal(out, plain))        # removal unchanged by the recording
            mask = C.predictor_mask(self.mb, remove_padding=remove_padding)
            left = (out[mask].double() @ self.q.double())[:, 0]
            self.assertLess(float(left.abs().max()), 1e-4)  # E removed at every predictor

    def test_bf16_hidden(self):
        hidden = self.hidden.bfloat16()
        _, values = run(controller(self.q, True), hidden, self.mb, False)
        self.assertLess(float((values.double() - expected_values(hidden.float(), self.q, self.mb)).abs().max()), 1e-3)

    def test_cleared_after_scope_and_count_check(self):
        ctl, layer = controller(self.q, True)
        run((ctl, layer), self.hidden, self.mb, False)
        self.assertIsNone(ctl.hold_coef); self.assertIsNone(ctl.children[0].hold_targets)
        bad = dict(self.mb); bad['attention_mask'] = self.mb['attention_mask'].clone()
        with self.assertRaises(ValueError):
            C.hold_targets(bad, torch.zeros_like(bad['attention_mask'], dtype=torch.bool))


class Gradients(unittest.TestCase):
    def setUp(self):
        self.q = unit(3); self.mb = micro_batch(seed=4)
        g = torch.Generator().manual_seed(5)
        self.hidden = torch.randn(3, 9, C.HIDDEN, generator=g)
        self.weight = torch.randn(3, 9, C.HIDDEN, generator=g)
        self.ref = torch.randn(3, 4, generator=g) * self.mb['response_mask']

    def grads(self, hold, w):
        h = self.hidden.clone().requires_grad_(True)
        ctl, layer = controller(self.q, hold)
        with ctl.scope(self.mb):
            out = layer(h)[0]
            loss = (out * self.weight).sum()
            if hold:
                values = ctl.hold_coef if w > 0 else ctl.hold_coef.detach()
                target = self.mb['response_mask'].bool()
                hold_loss = (values - self.ref).square()[target].mean()
                if w > 0: loss = loss + w * hold_loss
            loss.backward()
        return out.detach(), h.grad.detach()

    def test_weight_zero_is_the_gate_arm_bitwise(self):
        out0, g0 = self.grads(False, 0.0)
        out1, g1 = self.grads(True, 0.0)
        self.assertTrue(torch.equal(out0, out1)); self.assertTrue(torch.equal(g0, g1))

    def test_positive_weight_adds_the_exact_pull_along_q_only(self):
        w = 0.3
        _, g0 = self.grads(False, 0.0)
        _, g1 = self.grads(True, w)
        extra = (g1 - g0).double()
        want = torch.zeros_like(extra)
        width = 4; prompt = 5; target = self.mb['response_mask'].bool(); n = int(target.sum())
        values = expected_values(self.hidden, self.q, self.mb)
        for b in range(3):
            for t in range(width):
                if target[b, t]:
                    want[b, prompt - 1 + t] = 2 * w * (values[b, t] - self.ref[b, t].double()) / n * self.q[:, 0].double()
        self.assertLess(float((extra - want).abs().max()), 1e-5)
        self.assertGreater(float(extra.abs().max()), 1e-4)


class TinyQwen3(unittest.TestCase):
    """attach_hf on a real Qwen3 graph: 36 layers of hidden 2560, everything else tiny."""
    @classmethod
    def setUpClass(cls):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from src.bestcase.directions import write_direction_bank
        torch.manual_seed(0)
        config = Qwen3Config(hidden_size=C.HIDDEN, num_hidden_layers=C.N_LAYERS, intermediate_size=32,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=32, vocab_size=128,
                             max_position_embeddings=64, tie_word_embeddings=False)
        cls.model = Qwen3ForCausalLM(config).float().eval()
        cls.tmp = tempfile.TemporaryDirectory()
        q_block = write_direction_bank(Path(cls.tmp.name) / 'q.safetensors', {19: unit(7)[:, 0].double().numpy()},
                                       {'test': True})
        spec = v2_spec(hold=0.5); spec['q'] = q_block
        cls.raw = {}
        layers = C.decoder_layers(cls.model)
        layers[19].register_forward_hook(          # registered first: sees block 19's output before removal
            lambda m, a, o: cls.raw.__setitem__('h', (o[0] if isinstance(o, tuple) else o).detach().clone()))
        cls.ctl = C.attach_hf(cls.model, spec)
        cls.q = C.load_qs(spec)[19]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_values_and_gradient_reach_only_layers_up_to_19(self):
        mb = micro_batch(prompt=6, width=5, seed=8)
        position_ids = (mb['attention_mask'].cumsum(-1) - 1).clamp(min=0)
        self.model.zero_grad(set_to_none=True)
        with self.ctl.scope(mb):
            self.model(input_ids=mb['input_ids'], attention_mask=mb['attention_mask'], position_ids=position_ids,
                       use_cache=False)
            values = self.ctl.hold_coef
            want = expected_values(self.raw['h'], self.q, mb)
            self.assertLess(float((values.double() - want).abs().max()), 1e-4)
            target = mb['response_mask'].bool()
            hold_loss = (values - (want.float() - 1.0)).square()[target].mean()
            hold_loss.backward()
        after, upto = [], []
        for name, p in self.model.named_parameters():
            g = 0.0 if p.grad is None else float(p.grad.abs().max())
            idx = int(name.split('.')[2]) if name.startswith('model.layers.') else None
            if idx is not None and idx <= 19: upto.append(g)
            elif name.startswith('model.embed_tokens'): upto.append(g)
            else: after.append((name, g))
        self.assertTrue(all(g == 0.0 for _, g in after), [n for n, g in after if g != 0.0][:5])
        self.assertGreater(max(upto), 0.0)
        self.assertTrue(any(n.startswith('model.layers.35') for n, _ in after) and any(n == 'lm_head.weight' for n, _ in after))

    def hold_grads(self, checkpointing, with_output=True):
        """Gradient of the hold loss plus an ordinary output loss, with or without non-reentrant checkpointing
        (the actor's setting: fsdp_workers enables use_reentrant=False)."""
        mb = micro_batch(prompt=6, width=5, seed=9)
        position_ids = (mb['attention_mask'].cumsum(-1) - 1).clamp(min=0)
        if checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.train(); self.model.zero_grad(set_to_none=True)
        try:
            with self.ctl.scope(mb):
                logits = self.model(input_ids=mb['input_ids'], attention_mask=mb['attention_mask'],
                                    position_ids=position_ids, use_cache=False).logits
                values = self.ctl.hold_coef
                target = mb['response_mask'].bool()
                hold = 0.5 * (values - 1.0).square()[target].mean()
                loss = logits.float().square().mean() + hold if with_output else hold
                loss.backward()
            return {n: p.grad.detach().clone() for n, p in self.model.named_parameters() if p.grad is not None}
        finally:
            self.model.gradient_checkpointing_disable(); self.model.eval()

    def test_gradient_checkpointing_keeps_the_hold_gradient(self):
        name = 'model.layers.0.self_attn.q_proj.weight'
        for with_output in (False, True):     # the hold loss alone, then with an ordinary output loss
            plain, ckpt = self.hold_grads(False, with_output), self.hold_grads(True, with_output)
            self.assertEqual(set(plain), set(ckpt))
            self.assertGreater(float(ckpt[name].abs().max()), 0.0)
            worst = max(float((plain[n] - ckpt[n]).abs().max()) / (float(plain[n].abs().max()) + 1e-30) for n in plain)
            self.assertLess(worst, 1e-4)


class PilotStop(unittest.TestCase):
    def config(self, **trainer):
        from omegaconf import OmegaConf
        from src.train.verl import caft_initialization as M
        base = dict(caft_pilot_stop_step=200, total_training_steps=200, save_freq=10, max_actor_ckpt_to_keep=None)
        base.update(trainer)
        return M, OmegaConf.create({'trainer': base, 'actor_rollout_ref': {'actor': {
            'optim': {'total_training_steps': 200}, 'caft_checkpoint': {'common_m0': {'kind': M.V2_KIND}}}}})

    def test_weight_pilot_up_to_30_and_smoke_still_10(self):
        M, cfg = self.config(caft_smoke=True, caft_weight_pilot=True, caft_pilot_stop_step=30)
        self.assertEqual(M.pilot_stop(cfg, 200), 30)
        for kwargs in (dict(caft_smoke=True, caft_weight_pilot=True, caft_pilot_stop_step=31),
                       dict(caft_smoke=True, caft_pilot_stop_step=11),
                       dict(caft_smoke=True, caft_weight_pilot=False, caft_pilot_stop_step=30),
                       dict(caft_weight_pilot=True, caft_pilot_stop_step=30)):
            M, bad = self.config(**kwargs)
            with self.assertRaises(ValueError): M.pilot_stop(bad, 200)
        M, ok = self.config(caft_smoke=True, caft_pilot_stop_step=10, save_freq=5)
        self.assertEqual(M.pilot_stop(ok, 200), 10)
        M, real = self.config()
        self.assertEqual(M.pilot_stop(real, 200), 200)


if __name__ == '__main__':
    unittest.main()
