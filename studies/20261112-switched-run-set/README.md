# Switched-run set

Second-direction sets for a switched run, read in stages. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/make_swset.py`, `make_swset2.py`: stage 1 and stage 2 of the study.
- `code/sw_sets.py`, `sw_pad.py`: the set builder and the padding of cells for the scorer.
- `code/sw_read.py`: the readout of one stage.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
