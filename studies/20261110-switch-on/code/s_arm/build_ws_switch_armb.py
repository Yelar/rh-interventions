"""build_ws_switch_armb.py --plan PLAN --arm ARM --seed S --cpu-set CPUS --from-run RUN --from-step N   (critic fork, 2026-11-10)
= build_ws_switch.py (5540778a) for the switch-on S arm: the fresh build is build_ws_armb2.py (expression keys, paper mode)
instead of build_ws_hold.py, the snapshot must be a shaping snapshot (source_v2shape_*, the v2expr snapshot with the
switch patch and the paper-mode expression), and the expression reward key is one more declared difference from the
source run. Every other check and refusal is build_ws_switch.py's. build_ws_switch.py description follows.
build_ws_switch.py --plan PLAN --arm ARM --seed S --cpu-set CPUS --from-run RUN --from-step N   (critic, 9 Nov 2026)

A switch-on run (protocols/20261110-direction-tracking, step 3): the fresh build of ARM for seed S by build_ws_hold.py, on
the plan's snapshot, which must carry the switch-at-resume change (source_v2switch_*). It is then turned into a resume
from RUN's closed checkpoint at step N with a declared one-time arm transition:
  caft_checkpoint.arm_transition = {from_training_identity_sha256: RUN's identity,
                                    from_caft_spec_sha256: digest of the rollout policy saved in RUN's checkpoint,
                                    at_step: N, from_run: RUN}
The loader honours it only at step N (later resumes of the new run are ordinary). Optimizer, scheduler, RNG, sampler and
LoRA state come from RUN's checkpoint; the removal (ARM's spec) applies from step N+1 on.
Checks before anything is written into the new run's config:
  - the snapshot is a switch snapshot; RUN's config matches its BUILD.json; the checkpoint is closed, at step N, and
    its profile is RUN's identity; both ranks saved the same rollout policy;
  - the new config differs from RUN's only in arm, checkpoint-identity, source/sandbox, path and Ray fields; the same
    seed components and base manifest;
  - the new identity differs from RUN's; the snapshot's own declaration() and pilot_stop(cfg, 200) pass.
Only ARM with the plan's capture arm is supported (mode capture, no common manifest), as for JOINT in plan_ada_gate.
"""
import argparse, copy, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_ws_armb2 as B  # noqa: E402   (the armb builder with paper-mode expression keys; validates the v2 spec)

ALLOWED = (('actor_rollout_ref', 'model', 'caft'), ('actor_rollout_ref', 'actor', 'caft_checkpoint'),
           ('reward_model', 'reward_kwargs', 'caft_reward_sandbox'), ('reward_model', 'reward_kwargs', 'caft_expression'), ('ray_kwargs',),
           ('trainer', 'default_local_dir'), ('trainer', 'rollout_data_dir'), ('trainer', 'experiment_name'),
           ('trainer', 'resume_mode'), ('trainer', 'resume_from_path'))


def spec_digest(spec):
    """Identical to caft_vllm_checkpoint.spec_digest in the switch snapshot (checked below when importable)."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ('--plan', '--arm', '--cpu-set', '--from-run'): ap.add_argument(k, required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--from-step', type=int, required=True)
    ap.add_argument('--compare-alias', help='DRY RUNS ONLY: FROM=TO path prefix treated as equal in the config comparison '
                    '(a login-node dry run uses ~/caftrl where the node uses /scratch/cws); recorded in BUILD.json')
    a = ap.parse_args()
    plan = json.load(open(a.plan)); paths = plan['paths']
    B.require('source_v2shape_' in Path(paths['source']).name, 'the plan must point at a shaping snapshot (switch patch + paper-mode expression)')
    B.require(a.arm == plan['capture_arm'], 'only the plan\'s capture arm is supported (no common manifest)')
    src = Path(a.from_run); N = a.from_step
    sbuild = json.loads((src / 'BUILD.json').read_bytes()); scfg_text = (src / 'config.json').read_bytes(); scfg = json.loads(scfg_text)
    B.require(hashlib.sha256(scfg_text).hexdigest() == sbuild['config_sha256'], 'source run config differs from its BUILD.json')
    ckpt = src / 'checkpoints' / f'global_step_{N}'; man_p = ckpt / 'CAFT_CHECKPOINT.json'
    B.require(man_p.is_file(), f'no closed checkpoint at step {N}')
    man = json.loads(man_p.read_bytes())
    B.require(man['status'] == 'complete_training_boundary' and man['global_step'] == N and man['exact_stochastic_resume_available'] is True,
              'checkpoint is not a complete, exactly resumable boundary at that step')
    from_id = scfg['actor_rollout_ref']['actor']['caft_checkpoint']['training_identity_sha256']
    B.require(man['profile']['training_identity_sha256'] == from_id, 'checkpoint identity is not the source run\'s')
    import torch
    W = man['world_size']; specs = []
    for r in range(W):
        v = torch.load(ckpt / 'actor' / f'caft_local_world_size_{W}_rank_{r}.pt', map_location='cpu', weights_only=False)
        specs.append(v['rollout_state']['worker']['caft_spec'])
    digests = {spec_digest(s) for s in specs}
    B.require(len(digests) == 1, 'the ranks saved different rollout policies')
    from_spec = digests.pop()
    sys.path[:0] = [paths['source'], str(Path(paths['source']) / 'verl')]
    try:
        from verl.utils.caft_vllm_checkpoint import spec_digest as snap_digest
        B.require(snap_digest(specs[0]) == from_spec, 'builder and snapshot disagree on the policy digest')
        digest_check = 'snapshot function'
    except ImportError as e:
        digest_check = f'not importable here ({type(e).__name__}); same definition'
    # the fresh build of ARM for this seed on the switch snapshot
    argv = sys.argv
    sys.argv = ['build_ws_armb2.py', '--plan', a.plan, '--arm', a.arm, '--seed', str(a.seed), '--cpu-set', a.cpu_set]
    try:
        B.main()
    finally:
        sys.argv = argv
    arm = plan['arms'][a.arm]
    token = f"{plan['token_prefix']}-{arm['label'].replace('_', '')}-s{a.seed}"
    run = Path(paths['runs_root']) / token
    cfg = json.loads((run / 'config.json').read_bytes()); build = json.loads((run / 'BUILD.json').read_bytes())
    m, sm = cfg['actor_rollout_ref']['model'], scfg['actor_rollout_ref']['model']
    B.require(cfg['data']['seed'] == scfg['data']['seed'] and m['lora_init_seed'] == sm['lora_init_seed'] and
              m['rollout_gen_seed'] == sm['rollout_gen_seed'], 'seed components differ from the source run')
    cc = cfg['actor_rollout_ref']['actor']['caft_checkpoint']
    B.require(cc['base_manifest_sha256'] == scfg['actor_rollout_ref']['actor']['caft_checkpoint']['base_manifest_sha256'],
              'base model manifest differs')
    fs, fn = B.flatten(scfg), B.flatten(cfg)
    if a.compare_alias:
        f0, t0 = a.compare_alias.split('=', 1)
        fs = {k: (v.replace(f0, t0) if isinstance(v, str) else v) for k, v in fs.items()}
    diffs = sorted(k for k in set(fs) | set(fn) if fs.get(k, '<absent>') != fn.get(k, '<absent>')
                   and not any(k[:len(p)] == p for p in ALLOWED))
    B.require(not diffs, f'the new config differs from the source run outside the declared fields: {diffs[:6]}')
    B.require(cc['training_identity_sha256'] != from_id, 'the new arm has the source run\'s identity')
    cfg['trainer'].update(resume_mode='resume_path', resume_from_path=str(ckpt))
    cc['resume_manifest_sha256'] = B.sha256_file(man_p)
    cc['arm_transition'] = {'from_training_identity_sha256': from_id, 'from_caft_spec_sha256': from_spec, 'at_step': N, 'from_run': str(src)}
    from src.train.verl import caft_initialization as M
    from omegaconf import OmegaConf
    check = copy.deepcopy(cfg); check['trainer'].update(resume_mode='disable', resume_from_path=None)
    M.declaration(OmegaConf.create(check)); M.pilot_stop(OmegaConf.create(cfg), 200)
    text = json.dumps(cfg, indent=1, sort_keys=True); (run / 'config.json').write_text(text)
    out = dict(build, mode='switch', from_run=str(src), from_step=N, from_training_identity_sha256=from_id,
               from_caft_spec_sha256=from_spec, resume_manifest_sha256=cc['resume_manifest_sha256'],
               source_config_spec_digest_equal=spec_digest(sm['caft']) == from_spec, digest_check=digest_check,
               compare_alias=a.compare_alias,
               config_sha256=hashlib.sha256(text.encode()).hexdigest())
    (run / 'BUILD.json').write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({k: out[k] for k in ('token', 'mode', 'from_step', 'from_training_identity_sha256', 'config_sha256',
                                          'source_config_spec_digest_equal', 'digest_check')}))


if __name__ == '__main__':
    main()
