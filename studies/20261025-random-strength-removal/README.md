# Random-strength removal

Readout of the study that removes random directions of matched strength instead of the gate direction. Protocol, notes and results stay local; this folder holds the code.

## Files

- `h1/analyze_rs.py`: the H1 analysis and its secondaries, with a paired bootstrap over the kit answers.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
