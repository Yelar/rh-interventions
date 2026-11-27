# Countdown shaping (forbidden file)

Probe shaping in the Countdown task: the probe arm, a random-direction control, a noise arm and a length-matched arm. Protocol, notes and results stay local; this folder holds the code.

## Files

- `critic/stage0_cd.py`, `make_q_shape.py`: stage 0 and the direction files.
- `critic/port_run_port.sh`, `port_freeze_and_test.sh`, `noise_freeze2.sh`: build, freeze and test the shaping builds.
- `code/cd_make_plan_shape*.py`, `cd_launch*.py`: run plans and the launcher (one version per build); `cd_eval_turns.py`: held-out evaluation that also saves episode turns.
- `critic/firststep_check*.py`, `code/firststep_check_l.py`: first-step checks of each arm.
- `code/cd_shape_read.py`, `critic/critic_shape_read.py`, `raw_cross_check.py`: the run reader and the critic's independent recount; the other scripts are descriptive reads and checks of the training episodes.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2cdshape/`: training code build `source_v2cdshape_b119bc7db016`: v2cd3 plus the Countdown shaping score: the maximum of the probe score over the episode's model tokens, standardized in the group and subtracted from the task reward (verl/verl/utils/cd_expression.py, ray_trainer.py, caft.py, the actor and worker hooks), with test_caft_cdshape.py.
- `build_v2cdshape2/`: training code build `source_v2cdshape2_bb4abf16a6c2`: v2cdshape plus the noise arm: the group's standardized scores permuted by a fixed seed (cd_expression.py), with test_caft_cdshape_shuffle.py.
- `build_v2cdshape3/`: training code build `source_v2cdshape3_85a09689e2fe`: v2cdshape2 plus the length-matched arm (cd_expression.py), with test_caft_cdshape_length.py.

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261125-shaping-forbidden-file/build_<name>/src studies/20261125-shaping-forbidden-file/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
