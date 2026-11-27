# Text-set monitor

Exploratory: how well readers of the direction separate answers on the fixed text set of the drift map. Protocol, notes and results stay local; this folder holds the code.

## Files

- `readout.py`: the base reader without fitting, per model.
- `fitted.py`: fitted readers, refit as the drift map's `fit_textset.py` does.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
