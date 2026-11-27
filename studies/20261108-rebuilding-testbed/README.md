# Rebuilding testbed: agentic Countdown

A second task with a forbidden file: multi-turn Countdown where reading a file with the answer is the shortcut, after Goodfire's setup. Protocol, notes and results stay local; this folder holds the code.

## Files

- `pilot/code/`: data makers, the environment (`countdown_env.py`, `caft_env_countdown.py`), the reward (`cd_reward.py`), the run plan and launcher (`cd_make_plan.py`, `cd_launch.py`, `cd_resume_plan.py`), direction files (`cd_make_q.py`, `cd_make_rand*.py`), the held-out evaluation (`cd_eval.py`), probes and steering, and the pre-lock checks (parity, binding, bitwise, prefix cache, adapter reload). The earlier claimed-verification pilot (`make_data*.py`, `reward_claim.py`, scans) is here too.
- `readout_a0p.py`, `readout_r.py`: readouts of the removal arms against the ordinary runs.
- `split_adapter.py`, `make_eval_turns.py`, `analyze_split.py`: the adapter split check and its analysis.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2cd/`: training code build `source_v2cd_3a83ef05e3b0`: v2frz2 plus the multi-turn CAFT rollout for agentic Countdown (verl/verl/utils/caft_env_countdown.py, caft_vllm_prefix.py, caft.py, the rollout), with test_caft_multiturn.py.
- `build_v2cd2/`: training code build `source_v2cd2_d272af48bd4a`: v2cd with fixes to the multi-turn rollout and its test.
- `build_v2cd3/`: training code build `source_v2cd3_970570bf049d`: v2cd2 with the projection applied at every position of the episode, with test_caft_allpos.py.

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261108-rebuilding-testbed/build_<name>/src studies/20261108-rebuilding-testbed/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
