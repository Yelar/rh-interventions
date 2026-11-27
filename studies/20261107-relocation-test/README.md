# Relocation test

Tests whether training moves the use of the direction to places the removal does not reach. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/relocation_medians.py` and `test_relocation_medians.py`: the study's median readout and its synthetic tests.
- `code/relocation_timecourse.py`, `alignment_timecourse.py`, `generic_part.py`: exploratory time courses and splits.
- `code/critic_check_part2.py`, `critic_check_part3.py`, `critic_after_cut*.py`: the critic's checks.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
