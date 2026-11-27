# Position split

Exploratory: the removal applied only at some positions of the answer (teacher-forced), to see where the removed direction is used. Protocol, notes and results stay local; this folder holds the code.

## Files

- `split.py`: builds the teacher-forcing rows and runs the position-split removal.
- `summarize_ws.py`: CPU summary of a workstation run of `split.py`.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
