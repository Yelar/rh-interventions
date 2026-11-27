# Rise decomposition

Splits the rise in how much a trained model leans on the removed direction into a component part (the model's own component along the direction) and a gain part (how strongly later layers respond to it). Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/measure_decomp.py`: per-model measurement on the fixed kit answers.
- `code/measure_job_decomp.py`: one shard of the model manifest on one GPU (hardware check, model fetch, measurement).
- `code/analyze_decomp.py` and `code/test_analyze_decomp.py`: the analysis and its tests on synthetic values.
- `results/explore_decomp.py`: exploratory follow-up analyses.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
