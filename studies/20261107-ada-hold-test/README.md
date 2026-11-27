# Ada hold test

The component-hold study repeated on the RTX Ada workstations, with the same measurement kit. Protocol, notes and results stay local; this folder holds the code.

## Files

- `tools/build_ws.py`: the wave-2 builder with one deployment change for multi-node Ray clusters on workstations.
- `tools/build_ws_hold.py`: the hold-study builder with the same deployment change.
- `tools/make_eval_manifest_ada.py`, `make_eval_manifest_ada2.py`: evaluation manifests of the workstation runs (the second after the scorer-sandbox maintenance).
- `measure/code/`: model lists (`build_models.py`, `build_models_gate.py`), the kit check, the decomposition measurement and `stitch.py` for the training-side secondaries.
- `measure/analyze_hold_ada.py`: the hold analysis with the Ada run names.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
