# Component-held answers

Held-out answers of the gate runs with the component held, and controls, scored with the evaluator. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/dt_cho.py`: the generation harness (the step-1 harness plus one task kind); `cho_add.py` its additions.
- `code/make_cho.py`: the generation and scoring tasks.
- `code/cho_readout.py`: the readout; `cho_cluster.py` and `perans.py`: the clustered check.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
