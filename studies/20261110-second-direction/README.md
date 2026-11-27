# Second direction

Whether a second direction, fitted on other runs, carries the shortcut once the first is removed. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/make_second_dir.py`, `sd_sets.py`, `sd_probe_window.py`: the study's sets and windows; `sd_read.py` its readout; `add_tail_tasks.py`, `sd_blocks_fix.py`.
- `code/followup/`: the follow-up's sets, task maker and reader.
- `code/adda/`, `code/addb/`: addenda A and B (models, measurements, readers, checks).

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
