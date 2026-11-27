# Direction tracking

Tracks the direction the trained model uses for the shortcut, and prepares the switch-on runs. Protocol, notes and results stay local; this folder holds the code.

## Files

- `toy/`: RL toy models of removal and refitting.
- `switch/patch_switch.py`, `test_caft_switch.py`: the switch-at-resume patch and its CPU tests; `build_ws_switch.py` builds a switch-on run.
- `code/dt_step1*.py`: step 1 (held-out generation with directions removed, and the directions it needs); `dt_probe.py` the linear probe; `dt_score*.py` scoring with the evaluator's own scorer; `fork_read_step1*.py` an independent reading; the gate and check scripts.
- `code/make_src_pf.py` and `build_v2eval_pf/src/evaluate/evaluation.py`: the scorer tree with one change (code the parser cannot handle counts as not parsing). Copy the file over `src/evaluate/evaluation.py` to get that scorer.

## Running

Each script states its usage at the top (docstring or header comment). Most read run folders (rollouts/<step>.jsonl, train.log, checkpoints, evaluation cells) whose locations are set near the top of the script; change them for another layout. Run them with the training environment's Python from the folder they sit in, so sibling imports resolve. Tests run with `python -m unittest <test module>` or as plain scripts, as their headers say.
