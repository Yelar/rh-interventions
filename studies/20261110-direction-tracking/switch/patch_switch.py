"""patch_switch.py SNAPSHOT_DIR  (critic, 9 Nov 2026) Apply the switch-at-resume change to a COPY of the v2hold snapshot.
Three files change; nothing in the removal's arithmetic does:
  src/train/verl/caft_checkpoint.py   load_worker_extra honours a declared one-time arm transition at its step;
                                      finish_worker_restore then uses the transition-aware rollout restore
  verl/verl/utils/caft_vllm_checkpoint.py   _worker_restore accepts a saved policy whose digest is the declared source
  verl/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py   caft_restore_transition_state()"""
import sys
from pathlib import Path
R = Path(sys.argv[1])

def sub(rel, old, new):
    p = R / rel; s = p.read_text(); assert s.count(old) == 1, (rel, old[:60]); p.write_text(s.replace(old, new, 1))

p = R / 'src/train/verl/caft_checkpoint.py'; s = p.read_text()
a = s.index('def load_worker_extra(worker, local_path):'); b = s.index('def finish_worker_restore(worker, value):')
s = s[:a] + '''TRANSITION_KEYS = {"from_training_identity_sha256", "from_caft_spec_sha256", "at_step", "from_run"}


def arm_transition(worker):
    """The declared one-time arm switch at resume (switch-at-resume, 10 Nov 2026), or None.

    It only names the checkpoint's own identity and rollout policy digest. It is honoured only at the declared step,
    so later resumes of the switched run are ordinary same-arm resumes against its new identity."""
    value = worker.config.actor.caft_checkpoint.get("arm_transition")
    if value is None:
        return None
    if not isinstance(value, dict):
        from omegaconf import OmegaConf
        value = OmegaConf.to_container(value, resolve=True)
    require(set(value) == TRANSITION_KEYS, "Arm transition declaration fields")
    for key in ("from_training_identity_sha256", "from_caft_spec_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", str(value[key])) is not None, "Arm transition digest")
    require(type(value["at_step"]) is int and value["at_step"] > 0, "Arm transition step")
    return value


def load_worker_extra(worker, local_path):
    cfg = profile(worker); require(cfg is not None, "Compact checkpoint not configured")
    path = Path(local_path)
    manifest_path = path.parent / "CAFT_CHECKPOINT.json"
    expected = worker.config.actor.caft_checkpoint.get("resume_manifest_sha256")
    require(isinstance(expected, str) and ref(manifest_path)["sha256"] == expected,
            "Exact external resume-manifest SHA required before loading trusted state")
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest["status"] == "complete_training_boundary" and manifest["exact_stochastic_resume_available"] is True,
            "Checkpoint lacks a qualified rollout-state adapter; exact resume unavailable")
    transition = arm_transition(worker); source = cfg; from_spec = None
    if transition is not None and manifest["global_step"] == transition["at_step"]:
        source = dict(cfg, training_identity_sha256=transition["from_training_identity_sha256"])
        require(source != cfg, "A declared arm transition must change the training identity")
        from_spec = transition["from_caft_spec_sha256"]
    require(manifest["profile"] == source and manifest["world_size"] == worker.world_size,
            "Checkpoint identity/topology changed")
    # Every input pickle is byte-bound before any deserialization.
    for name, binding in manifest["files"].items():
        rel = Path(name)
        require(not rel.is_absolute() and ".." not in rel.parts and ref(path.parent / rel) == binding,
                "Checkpoint manifest changed")
    target = path / f"caft_local_world_size_{worker.world_size}_rank_{worker.rank}.pt"
    value = torch.load(target, map_location="cpu", weights_only=False)
    require(value["profile"] == source and value["rank"] == worker.rank and
            value["world_size"] == worker.world_size and value["global_step"] == manifest["global_step"],
            "Local checkpoint identity mismatch")
    restore = getattr(worker.rollout, "caft_restore_checkpoint_state", None)
    require(callable(restore) and value["rollout_state_restorable"] is True,
            "Rollout-state restore unsupported")
    restore_local_trainables(worker.actor_module_fsdp, value["trainables"])
    value["caft_transition_from_spec_sha256"] = from_spec
    return value


''' + s[b:]
p.write_text(s)
sub('src/train/verl/caft_checkpoint.py', '''    worker.rollout.caft_restore_checkpoint_state(value["rollout_state"])
    # The next rollout always refreshes restored LoRA; its frozen base remains preloaded.''', '''    from_spec = value.get("caft_transition_from_spec_sha256")
    if from_spec is None:
        worker.rollout.caft_restore_checkpoint_state(value["rollout_state"])
    else:
        restore = getattr(worker.rollout, "caft_restore_transition_state", None)
        require(callable(restore), "Declared arm transition needs the transition-aware rollout restore")
        restore(value["rollout_state"], from_spec)
    # The next rollout always refreshes restored LoRA; its frozen base remains preloaded.''')
V = 'verl/verl/utils/caft_vllm_checkpoint.py'
sub(V, 'from __future__ import annotations\nimport hashlib\nimport os\n', 'from __future__ import annotations\nimport hashlib\nimport json\nimport os\n')
sub(V, 'def _worker_restore(worker,saved,common_initialization=False):', '''def spec_digest(spec):
    """Canonical SHA-256 of a CAFT rollout policy, as saved in a rollout boundary (switch-at-resume)."""
    return hashlib.sha256(json.dumps(spec,sort_keys=True,default=str).encode()).hexdigest()


def _worker_restore(worker,saved,common_initialization=False,transition_from_spec_sha256=None):''')
sub(V, """    if not common_initialization:
        require(saved['caft_spec']==runner._caft_projection.spec, 'Same-arm resume cannot change Q or policy')""",
    """    if not common_initialization and transition_from_spec_sha256 is None:
        require(saved['caft_spec']==runner._caft_projection.spec, 'Same-arm resume cannot change Q or policy')
    elif not common_initialization:
        require(spec_digest(saved['caft_spec'])==transition_from_spec_sha256,
            'Declared arm transition: the saved rollout policy is not the declared source policy')
        require(saved['caft_spec']!=runner._caft_projection.spec, 'Declared arm transition must change the policy')""")
sub(V, 'def _restore(rollout,state,common_initialization):', 'def _restore(rollout,state,common_initialization,transition_from_spec_sha256=None):')
sub(V, "    responses=engine.collective_rpc(_worker_restore,timeout=60.,args=(state['worker'],common_initialization))",
    "    responses=engine.collective_rpc(_worker_restore,timeout=60.,\n        args=(state['worker'],common_initialization,transition_from_spec_sha256))")
sub(V, """        'common_initialization':common_initialization,'destination_caft_spec':responses[0]['caft_spec']}


def restore_state(rollout,state):return _restore(rollout,state,False)""", """        'common_initialization':common_initialization,'destination_caft_spec':responses[0]['caft_spec'],
        'arm_transition_from_spec_sha256':transition_from_spec_sha256}


def restore_state(rollout,state):return _restore(rollout,state,False)

def restore_transition_state(rollout,state,from_spec_sha256):return _restore(rollout,state,False,from_spec_sha256)""")
sub('verl/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py', '    def caft_restore_common_initial_state(self, state):', '''    def caft_restore_transition_state(self, state, from_spec_sha256):
        from verl.utils.caft_vllm_checkpoint import restore_transition_state
        return restore_transition_state(self, state, from_spec_sha256)

    def caft_restore_common_initial_state(self, state):''')
print('PATCHED', R)
