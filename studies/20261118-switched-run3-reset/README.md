# Switched run 3 reset

Readouts of the late-start run (switched run 3). Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/sw3_readout.py`: the counts from the scorer's summaries.
- `code/sw3_cluster.py`: the clustered check.
- `code/sw3decomp_read.py`: the decomposition rows in the words of the addendum.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
