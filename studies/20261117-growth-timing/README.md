# Growth timing

When the trained model's component along the direction grows, from existing measurement rows. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/timing.py` and `test_timing.py`: the analysis and its checks.
- `code/extras.py`: further numbers from the same rows.
- `critic/critic_other_gate_runs.py`: the critic's version for the older gate runs.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
