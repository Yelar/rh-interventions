# Entanglement test

Whether the training reward favours answers that go on writing, measured from the stored training rollouts. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/entangle.py`: the test's statistic; `test_entangle.py` and `test_adv_vs_trainer.py` check it, the second against the trainer's own advantage function.
- `code/length_corr_fix.py`: the correction of a length variable found after the run.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
