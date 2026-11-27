# Component-hold removal

Training with the direction removed and the model's component along it held at the base model's size, so the removal cannot be undone by growing that component. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/tools/analyze_hold.py` and `test_analyze_hold.py`: the study's analysis and its tests on synthetic worlds.
- `code/tools/hold_logs.py`: readers of the training logs (smoke checks, the weight pilot).
- `code/eval/make_eval_manifest_hold.py`, `make_eval_manifest_holdr.py`: evaluation manifests of the hold runs (first run and rerun variant).
- `records/secondary/train_cheats.py`, `train_curves.py`: per-step strict cheat counts and training metrics from the run folders.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2hold/`: training code build `source_v2hold_2201ab666230`: the component hold: during training the component of the removed direction is held at the base model's size (src/train/verl/caft_initialization.py, verl/verl/utils/caft.py, the actor and worker hooks), with test_caft_hold.py.

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261028-component-hold-removal/build_<name>/src studies/20261028-component-hold-removal/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
