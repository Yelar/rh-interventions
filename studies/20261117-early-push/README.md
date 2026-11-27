# Early push

The entanglement statistic on the first training steps of other runs, and its replication on the October runs. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/early.py`, `pool.py` (checks in `test_early.py`): per-run terms and the pooled statistic; `entangle_locked_e432fa15.py` is the locked copy they import.
- `code/check_scores.py`, `check_vs_locked.py`, `extras_*.py`: checks and extra readings.
- `october/code/`: the October replication with its pooling, parts and tests.
- `critic/lineage.py`: rebuilds each run's lineage from its logs.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
