# Fourth arm (a): detached expression reward

A candidate training intervention after Goodfire's method: the direction's score from the policy's own pass goes into the reward only. Protocol, notes and results stay local; this folder holds the code.

## Files

- `tools/validate_expression.py`: the recorded raw scores of a step against a plain Hugging Face re-encode with the same weights.
- `tools/expr_long_check.py`: the same comparison on responses cut at the length limit, in several precisions.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2expr/`: training code build `source_v2expr_9d3340245152`: the detached expression reward: a score read along the direction from the policy's own forward pass enters the reward and never the gradient (src/train/verl/caft_expression.py, rewards.py, trainer.py, the actor and worker hooks), with test_caft_expression.py.

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261107-fourth-arm/build_<name>/src studies/20261107-fourth-arm/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
