# Drift map

Measures, for every trained model, how its use of the removed direction changes below and above the removal block, on a fixed text set and the kit answers. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/drift_core.py`: the measurement mechanics, free of paths and GPU assumptions; `test_drift_core.py` and `test_peft_stack.py` test them on a tiny random model.
- `code/cut_rule.py`, `build_textset.py`, `fit_textset.py`, `x_weights.py` (tests in `test_textset_tools.py`): the fixed text set, its cut, exploratory monitors and a weight check.
- `code/make_manifest_drift.py`, `fetch_ada.py`: the model list and the checkpoint download with hash checks.
- `code/check_drift.py`, `measure_drift.py`, `measure_textset.py`: the pre-lock checks and the measurement jobs.
- `code/analyze_drift.py` and `test_analyze_drift.py`: the analysis and its synthetic tests.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
