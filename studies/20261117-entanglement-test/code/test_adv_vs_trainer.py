"""entangle.advantages against the training code's own function (src/train/verl/trainer.py,
compute_modified_grpo_outcome_advantage), on made-up scores. The function's source is taken from trainer.py as it is
and run with torch; only its decorator is dropped. Run from the repo root with the project's Python:
.venv/bin/python protocols/20261117-entanglement-test/code/test_adv_vs_trainer.py"""
import ast, random, sys
from collections import defaultdict
from pathlib import Path
from typing import Optional
import numpy as np, torch
sys.argv = ['entangle.py', 'blind', 'gate', '/dev/null']
sys.path.insert(0, str(Path(__file__).parent))
import entangle as e

src = Path('src/train/verl/trainer.py').read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'compute_modified_grpo_outcome_advantage')
fn.decorator_list = []
ns = {'torch': torch, 'np': np, 'defaultdict': defaultdict, 'Optional': Optional, 'AlgoConfig': dict,
      'master_screening_func': None}
exec(compile(ast.Module(body=[fn], type_ignores=[]), 'trainer.py', 'exec'), ns)
f = ns['compute_modified_grpo_outcome_advantage']

random.seed(3)
rows = []
for pid in range(16):
    for j in range(16):
        s = 0.5 if pid == 0 else random.choice([0.0, 0.5, 3.0, 3.5])      # problem 0: all equal, sd 0
        rows.append({'id': 1000 + pid, 'score': s})
random.shuffle(rows)                                                       # records are not stored in group order
T = 5
tlr = torch.zeros(len(rows), T)
tlr[:, -1] = torch.tensor([r['score'] for r in rows])
out = f(token_level_rewards=tlr, response_mask=torch.ones(len(rows), T), index=np.array([r['id'] for r in rows]),
        extra_info=[{}] * len(rows), response=[''] * len(rows), config={}, norm_adv_by_std_in_grpo=True)
got = (out[0] if isinstance(out, tuple) else out)[:, 0].tolist()
mine = e.advantages(rows)[0]
d = max(abs(a - b) for a, b in zip(got, mine))
assert d < 1e-5, d
assert all(a == 0 for r, a in zip(rows, mine) if r['id'] == 1000)
print('advantages match the training function; max abs difference', d, '; torch', torch.__version__)
