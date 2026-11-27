# Growth by 10 steps

The component decomposition every ten training steps. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/build_models_growth10.py`: the model list.
- `code/measure_decomp.py`: the decomposition measurement (copy of the rise-decomposition script).
- `code/analyze_growth10.py` and `test_analyze_growth10.py`: the analysis and its checks.
- `critic/critic_growth10.py`: the critic's reproduction.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
