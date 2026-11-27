# Layer sweep

Exploratory: for each trained model, how much of its score returns when the base model's later blocks replace its own, block by block. Protocol, notes and results stay local; this folder holds the code.

## Files

- `sweep.py`: the sweep over the kit answers.
- `summarize.py`: per-model and per-group summary of the sweep's output.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
