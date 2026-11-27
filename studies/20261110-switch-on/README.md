# Switch-on

Runs that train as ordinary runs and switch on the removal (or the shaping arm) at a checkpoint, and their measurements. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/s_arm/`: the S-arm builder (`patch_shape.py`, `build_ws_switch_armb.py`, `build_ws_armb2.py`, `make_shape_plans.py`, `inventory.py`, `finalize.sh`), the expression module and its tests, `run_tests.sh`, `shape_dryrun.sh`.
- `code/dp_probe/dp_probe.py`: the decision-point probe.
- `code/parent1/`, `code/s200/`: task makers for the parent passes and the step-200 cells, and `train_tail.py`.
- `code/critic_check_2026111*/`: the critic's checks.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2switch/`: training code build `source_v2switch_aa94532672a4`: the switch at resume: a run resumed from another run's checkpoint with a declared one-time change of arm (src/train/verl/caft_checkpoint.py, verl/verl/utils/caft_vllm_checkpoint.py, the rollout), with test_caft_switch.py.
- `build_v2shape/`: training code build `source_v2shape_b3123dac7cc7`: v2switch plus the shaping version of the expression reward (caft_expression.py, rewards.py, trainer.py, the actor and worker hooks), with test_caft_expression.py.

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261110-switch-on/build_<name>/src studies/20261110-switch-on/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
