#!/usr/bin/env bash
# run_tests.sh SNAPSHOT   CPU unit tests of the shaping snapshot, no bytecode or caches written (python -B, unittest).
set -uo pipefail
S=$1; PY=$HOME/caftrl/runtime/venv/bin/python
cd "$S" || exit 2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
before=$(find . -type f | wc -l)
for t in test_caft_expression test_caft_switch test_caft_checkpoint test_caft_reward_sandbox test_caft_hold test_bestcase_penalty test_caft_initialization; do
  echo "== $t"
  "$PY" -B -m unittest "src.train.verl.$t" 2>&1 | tail -n 4
done
echo "== py_compile trainer.py rewards.py (no bytecode kept)"
"$PY" -B -c "import ast,sys; [ast.parse(open(f).read(), f) for f in ('src/train/verl/trainer.py','src/train/verl/rewards.py')]; print('parse ok')"
after=$(find . -type f | wc -l); echo "files before $before after $after"
find . -name '__pycache__' -o -name '.pytest_cache' | head -n 5
