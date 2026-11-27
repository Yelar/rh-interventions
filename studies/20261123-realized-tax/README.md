# Realized tax

Exploratory measurement of how much of the reward the shaping rule actually took in the shaped runs. Protocol, notes and results stay local; this folder holds the code.

## Files

- `realized_tax.py`: read-only measurement from the run folders.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
