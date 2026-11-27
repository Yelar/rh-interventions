# Frozen-reader arm (b)

Training with the removal while the layers that read the direction stay at the base model (LoRA only below the removal block). Protocol, notes and results stay local; this folder holds the code.

## Files

- `tools/check_smoke_b.py`: smoke check of the reduced adapter against the gate run of the same seed.
- `tools/vllm_lora_check.py`: whether vLLM applies the reduced adapter as Hugging Face PEFT does.
- `code/frozen_readout.py`: the exploratory readout of the study.
- `code/measure_frozen_early/`, `code/remaining_passes_20261110/`: model lists and manifests of the drift passes.
- `code/critic_check_20261110/`: the critic's independent recounts of the evaluation, rollout and drift rows.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.

## Builds

- `build_v2frz/`: training code build `source_v2frz_e6bcfb618dfa`: the frozen reader: a reduced LoRA adapter that trains only the blocks below the removal, and its loading in vLLM (verl/verl/utils/caft_vllm.py, fsdp_vllm.py), with test_caft_lora_view.py.
- `build_v2frz2/`: training code build `source_v2frz2_7f20b25635bd`: v2frz plus the adapter path fix in the vLLM rollout (vllm_rollout_spmd.py), with test_caft_lora_view_path.py.

Each build folder holds every file in which that build differs from this repo's `src/` and `verl/`. To get the build, copy the folder's `src/` and `verl/` over a separate checkout of this repo (from the checkout's root: `cp -R studies/20261107-frozen-reader/build_<name>/src studies/20261107-frozen-reader/build_<name>/verl .`). The result equals the build file for file. The builds were cut from commit 43dec1f plus the scorer-sandbox fix, not from the current `src/`, so some files in a build folder are older versions of files in `src/`; they are there so the copy is exact.
