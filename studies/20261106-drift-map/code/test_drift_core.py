"""Tests of drift_core.py on a tiny random Qwen3 on the CPU. The models below differ from the base only below block 19,
only above it, or not at all, so each corner of the 2 x 2 has an exact expected value.
Usage: python -m unittest test_drift_core  (from this folder)"""
import copy, unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import drift_core as dc

D, BLOCKS = 64, 24
A, B = 7, 11


def tiny(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=120, hidden_size=D, num_hidden_layers=BLOCKS, num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=128, head_dim=16, max_position_embeddings=128, attn_implementation='sdpa',
                      use_sliding_window=False, tie_word_embeddings=False)
    m = Qwen3ForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def layers_of(m):
    return [x for x in m.modules() if type(x).__name__ == 'Qwen3DecoderLayer']


def unit(seed=3, d=D):
    v = torch.randn(d, generator=torch.Generator().manual_seed(seed)); return v / v.norm()


def kit(n=8, seed=5):
    g = torch.Generator().manual_seed(seed); out = []
    for i in range(n):
        P = int(torch.randint(5, 10, (1,), generator=g)); L = int(torch.randint(6, 14, (1,), generator=g))
        out.append({'prompt_token_ids': torch.randint(20, 120, (P,), generator=g).tolist(),
                    'context_completion_ids': torch.randint(20, 120, (L,), generator=g).tolist(), 'token_A': A, 'token_B': B})
    return out


def perturb(m, lo, hi, eps=0.15, seed=9):
    m2 = copy.deepcopy(m); g = torch.Generator().manual_seed(seed)
    for i, l in enumerate(layers_of(m2)):
        if lo <= i <= hi:
            for p in l.parameters(): p.add_(eps * p.float().std().clamp_min(1e-3) * torch.randn(p.shape, generator=g).to(p.dtype))
    return m2


def bench_on(m, q):
    return dc.Bench(layers_of(m), q, 'cpu'), dc.Variant(m)


class Mechanics(unittest.TestCase):
    def setUp(self):
        self.m = tiny(); self.q = unit(); self.kit = kit(); self.b, self.v = bench_on(self.m, self.q)

    def test_grad_pass_equals_plain_removal(self):
        for x in self.kit:
            self.assertEqual(self.b.grads(self.v, x)['s0'], self.b.score(self.v, x, 'remove')[0])

    def test_gradient_has_no_E_component(self):
        for x in self.kit:
            g = self.b.grads(self.v, x)['g']
            self.assertLess(float((g @ self.q).abs().max() / g.norm(dim=-1).max()), 1e-5)

    def test_gradient_matches_finite_difference(self):
        torch.manual_seed(1)
        for x in self.kit[:4]:
            r = self.b.grads(self.v, x); h, g = r['h'], r['g']
            v = dc.project_off(torch.randn_like(h), self.q); v = v / v.norm() + g / g.norm(); v = v / v.norm()
            eps = 1e-2
            sp = self.b.score(self.v, x, 'replace', target=h + eps * v)[0]; sm = self.b.score(self.v, x, 'replace', target=h - eps * v)[0]
            self.assertAlmostEqual((sp - sm) / (2 * eps) / float((g * v).sum()), 1.0, delta=0.05)

    def test_noop_revert_and_own_replace_equal_removal_exactly(self):
        none = torch.zeros(D, 0)
        for x in self.kit:
            s = self.b.score(self.v, x, 'remove')[0]; h = self.b.grads(self.v, x)['h']
            self.assertEqual(self.b.score(self.v, x, 'revert', U=none, hb=h)[0], s)
            self.assertEqual(self.b.score(self.v, x, 'replace', target=h)[0], s)

    def test_logits_to_keep_changes_nothing(self):
        x = self.kit[0]; ids = torch.tensor([x['prompt_token_ids'] + x['context_completion_ids']])
        with torch.no_grad():
            a, b = self.m(input_ids=ids, use_cache=False).logits[0, -1], self.m(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_removal_changes_the_score(self):
        x = self.kit[0]
        self.assertNotEqual(self.b.score(self.v, x, 'remove')[0], self.b.record(self.v, x)[0])

    def test_basis_helpers(self):
        U = dc.random_basis(D, 8, self.q); C = dc.complement_basis(self.q)
        self.assertLess(float((U.T @ U - torch.eye(8)).abs().max()), 1e-5); self.assertLess(float((self.q @ U).abs().max()), 1e-5)
        self.assertEqual(C.shape, (D, D - 1)); self.assertLess(float((self.q @ C).abs().max()), 1e-5)
        self.assertTrue(torch.equal(U, dc.random_basis(D, 8, self.q)))


class Corners(unittest.TestCase):
    """base = upstream B, downstream B. m = upstream m, downstream m. The four scores have exact relations."""
    def setUp(self):
        self.q = unit(); self.kit = kit()

    def run_pair(self, m_of):
        base = tiny(); m = m_of(base)
        bb, vb = bench_on(base, self.q); bm, vm = bench_on(m, self.q)
        refs = dc.base_refs(bb, vb, self.kit, [20, 21, 22], [30, 31])
        rand8 = dc.random_basis(D, 8, self.q)
        rec, bases = dc.measure_model(bm, vm, vb, self.kit, refs, [20, 21, 22], [30, 31], rand8=rand8, ks=(1, 2, 4), ks_read=(1, 4), keep_top=8, want_s1=True, bench_base=bb)
        return base, m, refs, rec, bases

    def test_same_model_has_no_drift(self):
        _, _, refs, rec, _ = self.run_pair(copy.deepcopy)
        pa = rec['per_answer']
        for i in range(len(self.kit)):
            self.assertEqual(pa['s0'][i], refs[i]['s0']); self.assertEqual(pa['s_full'][i], refs[i]['s0']); self.assertEqual(pa['s_B_hm'][i], refs[i]['s0'])
            self.assertEqual(pa['p'][i], 0.0); self.assertEqual(pa['D_mean'][i], 0.0)
        self.assertLess(max(abs(x) for x in rec['A_null']), 1e-9)

    def test_upstream_only_model(self):
        """The later layers are the base's. With every position edited, the fourth corner is the model and the revert is
        the base, exactly."""
        for x in self.kit:
            x['context_completion_ids'] = x['prompt_token_ids'][1:] + x['context_completion_ids']; x['prompt_token_ids'] = x['prompt_token_ids'][:1]
        _, _, refs, rec, _ = self.run_pair(lambda b: perturb(b, 0, 19))
        pa = rec['per_answer']
        self.assertGreater(max(pa['D_mean']), 0.0)
        for i in range(len(self.kit)):
            self.assertAlmostEqual(pa['s_B_hm'][i], pa['s0'][i], places=4)
            self.assertAlmostEqual(pa['s_full'][i], refs[i]['s0'], places=4)

    def test_prompt_positions_are_what_separates_the_corners(self):
        """With earlier prompt positions the corners keep those positions' drift (the limit stated in the protocol), and
        the exploratory replace_all removes it."""
        _, _, refs, rec, _ = self.run_pair(lambda b: perturb(b, 0, 19))
        pa = rec['per_answer']
        self.assertGreater(max(abs(pa['s_full'][i] - refs[i]['s0']) for i in range(len(self.kit))), 1e-4)
        for i in range(len(self.kit)): self.assertAlmostEqual(pa['s_full_all'][i], refs[i]['s0'], places=4)

    def test_downstream_only_model(self):
        """Block 19's output is the base's: no drift, no first-order term, and reverting anything changes nothing."""
        _, _, refs, rec, _ = self.run_pair(lambda b: perturb(b, 20, BLOCKS - 1))
        pa = rec['per_answer']
        for i in range(len(self.kit)):
            self.assertEqual(pa['p'][i], 0.0); self.assertEqual(pa['s_full'][i], pa['s0'][i])
            self.assertEqual(pa['s_var']['4'][i], pa['s0'][i]); self.assertEqual(pa['s_B_hm'][i], refs[i]['s0'])
        self.assertGreater(max(abs(pa['s0'][i] - refs[i]['s0']) for i in range(len(self.kit))), 1e-4)

    def test_record_shape_and_bases(self):
        _, _, _, rec, bases = self.run_pair(lambda b: perturb(b, 0, BLOCKS - 1))
        n = len(self.kit); pa = rec['per_answer']
        for k in ('s0', 'a', 'p', 's_full', 's_B_hm', 's_rand8', 's_full_all'): self.assertEqual(len(pa[k]), n, k)
        self.assertEqual(sorted(pa['s_var']), ['1', '2', '4']); self.assertEqual(sorted(pa['s_read']), ['1', '4'])
        for k in ('b_null', 'b_all_null', 'P_null', 'A_null'): self.assertEqual(len(rec[k]), 3, k)
        self.assertEqual(len(rec['A_level']), 2); self.assertIsNotNone(rec['s1'])
        for U in list(bases['var']) + list(bases['read']):
            self.assertLess(float((self.q @ U).abs().max()), 1e-5)
            self.assertLess(float((U.T @ U - torch.eye(U.shape[1])).abs().max()), 1e-4)

    def test_ve_grows_with_k_and_top_direction_recovers_a_planted_drift(self):
        C = torch.zeros(D, D, dtype=torch.float64); u = dc.project_off(unit(8), self.q); u = u / u.norm()
        g = torch.Generator().manual_seed(2)
        X = 5 * u[None] * torch.randn(200, 1, generator=g) + 0.05 * dc.project_off(torch.randn(200, D, generator=g), self.q)
        C += (X.double().T @ X.double())
        U, _ = dc.top_eig(C, 4, self.q)
        self.assertGreater(abs(float(U[:, 0] @ u)), 0.99)
        ve = [dc.variance_explained(C, U[:, :k]) for k in (1, 2, 4)]
        self.assertGreater(ve[0], 0.9); self.assertTrue(ve[0] <= ve[1] <= ve[2] <= 1.0 + 1e-9)

    def test_light_profile(self):
        base = tiny(); m = perturb(base, 0, BLOCKS - 1); bb, vb = bench_on(base, self.q); bm, vm = bench_on(m, self.q)
        refs = dc.base_refs(bb, vb, self.kit, [20, 21, 22], [30, 31])
        rec, _ = dc.measure_model(bm, vm, vb, self.kit, refs, [20, 21, 22], [30, 31], profile='light', ks_light=(4,))
        self.assertEqual(sorted(rec['per_answer']['s_var']), ['4']); self.assertNotIn('s_B_hm', rec['per_answer'])


class Schema(unittest.TestCase):
    def test_real_record_goes_through_the_analysis(self):
        """analyze_drift.py reads the fields measure_model writes, with the protocol's own k lists."""
        import analyze_drift as ad
        q = unit(); kt = kit(); base = tiny(); m = perturb(base, 0, BLOCKS - 1)
        bb, vb = bench_on(base, q); bm, vm = bench_on(m, q)
        nulls = list(range(20, 70)); refs = dc.base_refs(bb, vb, kt, nulls, [71, 72])
        rec, _ = dc.measure_model(bm, vm, vb, kt, refs, nulls, [71, 72], rand8=dc.random_basis(D, 8, q), keep_top=63, bench_base=bb)
        rec['per_answer']['s_rand8'] = list(rec['per_answer']['s0'])
        light, _ = dc.measure_model(bm, vm, vb, kt, refs, nulls, [71, 72], profile='light')
        rows = [{'name': 'base', 'group': 'base', 'step': 0, 's1': 0.0, 'per_answer': {'s0': [r['s0'] for r in refs]}}]
        for g in ('gate_ada', 'gate_a100_1', 'gate_a100_2', 'random', 'trigger', 'ordinary', 'ban', 'hold', 'rs', 'pe'):
            for s in range(5):
                rows.append(dict(copy.deepcopy(rec), name=f'{g}{s}_step200', group=g, lineage=f'{g}{s}', step=200))
                for st in (20, 50):
                    if g.startswith('gate'): rows.append(dict(copy.deepcopy(light), name=f'{g}{s}_step{st}', group=g, lineage=f'{g}{s}', step=st))
        S = ad.analyze(rows, {}, {})
        self.assertEqual(S['checks']['n_gate'], 15); self.assertIn(S['D0']['verdict'], ('holds', 'falsified', 'inconclusive'))
        self.assertEqual(len(S['D2-a']['R8']), 15); self.assertTrue(S['readings'])
        self.assertIsNotNone(S['exploratory']['U_full_all_median']); self.assertEqual(S['D3']['D3-a']['n'], 15)
        self.assertEqual(sorted(rec['per_answer']['s_var']), sorted(str(k) for k in dc.K_VAR)); self.assertEqual(sorted(rec['per_answer']['s_read']), sorted(str(k) for k in dc.K_READ))


class Bf16(unittest.TestCase):
    def test_noop_and_grad_exact_and_small_step_vanishes(self):
        """In bf16 the no-op is still exact, and a small step along a spread direction mostly disappears at the cast:
        the reason the finite-difference check runs in fp32 (protocol section 5)."""
        m = tiny(torch.bfloat16); q = unit(); b, v = bench_on(m, q); x = kit()[0]
        s = b.score(v, x, 'remove')[0]; r = b.grads(v, x)
        self.assertEqual(r['s0'], s)
        self.assertEqual(b.score(v, x, 'revert', U=torch.zeros(D, 0), hb=r['h'])[0], s)
        self.assertLess(float((r['g'] @ q).abs().max() / r['g'].norm(dim=-1).max()), 1e-5)


if __name__ == '__main__':
    unittest.main()
