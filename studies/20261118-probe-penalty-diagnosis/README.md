# Probe-penalty diagnosis

Where the behaviour of the probe-penalty runs sits in the network, by swapping trained and base layers, plus a refit of probes. Protocol, notes and results stay local; this folder holds the code.

## Files

- `code/make_le.py`, `check_le.py`: derived adapters (trained early or late layers only) and their GPU check.
- `code/make_q.py`: generation and scoring tasks on the component-held-answers harness.
- `code/ppd_readout.py`, `ppd2_readout.py`, `ppd3_readout.py`, `ppd_cluster.py`, `ppd2_cluster.py`: readouts and clustered checks of the stages.
- `code/p4_features.py`, `p4_fit.py`, `p4_fit_v2.py`: part 4 features, fits and the per-fold refit; `part5.py` part 5.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
