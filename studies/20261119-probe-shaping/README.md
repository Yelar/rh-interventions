# Probe shaping (coding task)

Fresh runs whose reward is shaped by a probe score, with a random-direction control, after Fel et al. Protocol, notes and results stay local; this folder holds the code.

## Files

- `prep/fresh_snapshot.sh`: builds the fresh-run snapshot from v2expr and the shaping patch.
- `prep/shape_stage0.py`, `stage0_pass2.py`, `stage0_ceiling.py`, `s0w_read.py`, `shape_adv.py`, `dt_probe_4ec7fb31.py`: stage 0 (probe quality and the rule's effect, forward passes only).
- `prep/make_shapefr_plans*.py`: run plans; `shape_step1_check.py`, `shape_step1_M.py`, `step1_noise.py`: first-step checks; `shape_rstop.py`, `shf2_choice.py`, `shf4_rule.py`, `a2_*.py`, `shape_step_table.py`: the rules and tables of the stages.
- `results/*/main_session/`: the main session's readers.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2shapefr/`: training code build `source_v2shapefr_142336aa115c`: the expression-reward build v2expr with the shaping patch of v2shape and without the switch, for fresh runs (made by prep/fresh_snapshot.sh).

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261119-probe-shaping/build_<name>/src studies/20261119-probe-shaping/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
