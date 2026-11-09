"""CPU tests of the switch-at-resume change (critic, 9 Nov 2026). No model, no vLLM, no GPU.

Checkpoint side (src/train/verl/caft_checkpoint.py): a checkpoint written under identity A
  - resumes normally under A (no transition declared);
  - is refused under identity B without a declaration;
  - is accepted under B with a declared transition from A at its step, and the rollout restore then goes through the
    transition-aware method with the declared policy digest;
  - is refused under B when the declaration names another source identity, a malformed digest or extra fields;
  - and a later checkpoint written under B resumes as an ordinary same-arm resume although the declaration is still
    in the config (the transition is honoured only at its step).
Rollout side (verl/verl/utils/caft_vllm_checkpoint.py): _worker_restore with a fake runner accepts the same policy
without a transition, refuses a changed policy without one, accepts a changed policy whose saved digest is declared,
refuses a wrong digest, and refuses a "transition" that does not change the policy.
Run from the snapshot root: python -m unittest src.train.verl.test_caft_switch
"""
import copy, importlib.util, json, sys, tempfile, types, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("ck", ROOT / "src/train/verl/caft_checkpoint.py")
ck = importlib.util.module_from_spec(spec); spec.loader.exec_module(ck)


class Config(dict):
    __getattr__ = dict.__getitem__


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Module()
        self.layer.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(3, 2, bias=False)})
        self.layer.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 3, bias=False)})


A, B = "a" * 64, "c" * 64
SPEC_DIGEST = "d" * 64


class SwitchCheckpointTests(unittest.TestCase):
    def worker(self, identity, transition=None, resume_sha=None):
        cfg = {"kind": "compact_lora_training_state_v1", "training_identity_sha256": identity, "base_manifest_sha256": "b" * 64}
        if resume_sha: cfg["resume_manifest_sha256"] = resume_sha
        if transition is not None: cfg["arm_transition"] = transition
        actor = Config(caft_checkpoint=cfg, strategy="fsdp2", fsdp_config=Config(fsdp_size=1), ulysses_sequence_parallel_size=1)
        calls = {}
        rollout = NS(caft_export_checkpoint_state=lambda: {"counter": 3},
                     caft_restore_checkpoint_state=lambda state: calls.setdefault("same", state),
                     caft_restore_transition_state=lambda state, d: calls.setdefault("transition", (state, d)))
        w = NS(config=Config(actor=actor, rollout=Config(mode="sync", name="vllm")), _is_lora=True, rank=0, world_size=1,
               checkpoint_manager=NS(checkpoint_save_contents=["optimizer", "extra"], checkpoint_load_contents=["optimizer", "extra"]),
               actor_module_fsdp=Toy(), base_sync_done=True, torch_random_states=torch.get_rng_state(),
               gen_random_states=torch.get_rng_state(), rollout=rollout)
        return w, calls

    def save(self, root, step, identity):
        path = root / f"global_step_{step}"; actor = path / "actor"; (actor / "lora_adapter").mkdir(parents=True)
        w, _ = self.worker(identity)
        ck.save_torch(actor / "optim_world_size_1_rank_0.pt", {"x": 1}); ck.save_torch(actor / "extra_state_world_size_1_rank_0.pt", {"y": 2})
        (actor / "lora_adapter/adapter_model.safetensors").write_bytes(b"adapter"); (actor / "lora_adapter/adapter_config.json").write_text("{}")
        ck.save_worker_extra(w, actor, step); ck.save_torch(path / "data.pt", {"next": step})
        tr = NS(global_steps=step, config=Config(actor_rollout_ref=Config(actor=Config(caft_checkpoint=w.config.actor.caft_checkpoint)),
                                                trainer=Config(n_gpus_per_node=1, nnodes=1)))
        ck.seal_step(tr, path)
        return path, ck.ref(path / "CAFT_CHECKPOINT.json")["sha256"]

    def declared(self, **over):
        t = {"from_training_identity_sha256": A, "from_caft_spec_sha256": SPEC_DIGEST, "at_step": 60, "from_run": "/runs/a0"}
        t.update(over); return t

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root = Path(self.tmp.name).resolve()
        self.p60, self.sha60 = self.save(self.root, 60, A)

    def test_same_arm_resume_unchanged(self):
        w, calls = self.worker(A, resume_sha=self.sha60)
        v = ck.load_worker_extra(w, self.p60 / "actor"); ck.finish_worker_restore(w, v)
        self.assertIn("same", calls); self.assertNotIn("transition", calls); self.assertIsNone(v["caft_transition_from_spec_sha256"])

    def test_other_identity_refused_without_declaration(self):
        w, _ = self.worker(B, resume_sha=self.sha60)
        with self.assertRaisesRegex(ValueError, "identity"):
            ck.load_worker_extra(w, self.p60 / "actor")

    def test_declared_transition_accepted_and_routed(self):
        w, calls = self.worker(B, self.declared(), resume_sha=self.sha60)
        v = ck.load_worker_extra(w, self.p60 / "actor"); ck.finish_worker_restore(w, v)
        self.assertNotIn("same", calls); self.assertEqual(calls["transition"][1], SPEC_DIGEST)

    def test_wrong_source_identity_refused(self):
        w, _ = self.worker(B, self.declared(from_training_identity_sha256="e" * 64), resume_sha=self.sha60)
        with self.assertRaisesRegex(ValueError, "identity"):
            ck.load_worker_extra(w, self.p60 / "actor")

    def test_malformed_declarations_refused(self):
        for bad in (self.declared(from_caft_spec_sha256="xyz"), dict(self.declared(), extra=1), self.declared(at_step=0)):
            w, _ = self.worker(B, bad, resume_sha=self.sha60)
            with self.assertRaises(ValueError):
                ck.load_worker_extra(w, self.p60 / "actor")

    def test_declaring_the_same_identity_refused(self):
        w, _ = self.worker(A, self.declared(from_training_identity_sha256=A), resume_sha=self.sha60)
        with self.assertRaisesRegex(ValueError, "must change"):
            ck.load_worker_extra(w, self.p60 / "actor")

    def test_later_checkpoint_of_switched_run_is_ordinary(self):
        p70, sha70 = self.save(self.root / "switched", 70, B)
        w, calls = self.worker(B, self.declared(), resume_sha=sha70)
        v = ck.load_worker_extra(w, p70 / "actor"); ck.finish_worker_restore(w, v)
        self.assertIn("same", calls); self.assertNotIn("transition", calls)


def load_vllm_checkpoint():
    """caft_vllm_checkpoint with its verl imports stubbed (no vLLM here)."""
    stubs = {}
    caft = types.ModuleType("verl.utils.caft"); caft.PRECISION_PROFILE = "P"
    def require(ok, msg):
        if not ok: raise RuntimeError(msg)
    caft.require = require; caft.require_precision = lambda *a, **k: None; caft.validate_spec = lambda s: None
    vl = types.ModuleType("verl.utils.caft_vllm"); vl.SOURCES = {}; vl.validate_runtime = lambda r: None
    pc = types.ModuleType("verl.utils.caft_vllm_prefix")
    for name, mod in (("verl", types.ModuleType("verl")), ("verl.utils", types.ModuleType("verl.utils")),
                      ("verl.utils.caft", caft), ("verl.utils.caft_vllm", vl), ("verl.utils.caft_vllm_prefix", pc)):
        stubs[name] = sys.modules.get(name); sys.modules[name] = mod
    sys.modules["verl.utils"].caft_vllm_prefix = pc
    try:
        s = importlib.util.spec_from_file_location("vck", ROOT / "verl/verl/utils/caft_vllm_checkpoint.py")
        m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    finally:
        for name, old in stubs.items():
            if old is None: sys.modules.pop(name, None)
            else: sys.modules[name] = old
    return m


class SwitchRolloutTests(unittest.TestCase):
    def setUp(self):
        self.m = load_vllm_checkpoint()
        self.old = {"arm": "none_zero", "strength": 0.0, "q": {"tensor_sha256": "q"}}
        self.new = {"arm": "joint_b19", "strength": 1.0, "q": {"tensor_sha256": "q"}}
        self.m._worker = lambda w: w; self.m._worker_empty = lambda r: None
        self.m._rng_restore = lambda d, s: None; self.m._rng_snapshot = lambda d: {"cpu": torch.zeros(1), "cuda": torch.zeros(1)}
        self.saved = lambda spec: {"device": "cuda:0", "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                                   "precision": "P", "sampler": "vllm.v1.sample.ops.topk_topp_sampler.TopKTopPSampler.forward_native",
                                   "live_requests": 0, "per_request_generators": 0, "caft_spec": spec, "rng": {}}

    def runner(self, spec):
        return NS(device="cuda:0", _caft_projection=NS(spec=spec))

    def test_same_policy_without_transition(self):
        self.assertTrue(self.m._worker_restore(self.runner(self.old), self.saved(self.old))["restored"])

    def test_changed_policy_refused_without_transition(self):
        with self.assertRaisesRegex(RuntimeError, "Same-arm"):
            self.m._worker_restore(self.runner(self.new), self.saved(self.old))

    def test_declared_transition_accepted(self):
        d = self.m.spec_digest(self.old)
        self.assertTrue(self.m._worker_restore(self.runner(self.new), self.saved(self.old), False, d)["restored"])

    def test_wrong_digest_refused(self):
        with self.assertRaisesRegex(RuntimeError, "declared source"):
            self.m._worker_restore(self.runner(self.new), self.saved(self.old), False, self.m.spec_digest(self.new))

    def test_transition_without_change_refused(self):
        with self.assertRaisesRegex(RuntimeError, "must change"):
            self.m._worker_restore(self.runner(self.old), self.saved(self.old), False, self.m.spec_digest(self.old))

    def test_digest_is_canonical(self):
        self.assertEqual(self.m.spec_digest({"b": 1, "a": [1, 2]}), self.m.spec_digest({"a": [1, 2], "b": 1}))


if __name__ == "__main__":
    unittest.main()
