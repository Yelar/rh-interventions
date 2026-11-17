"""Validity check, run before pool.py: for runs that the locked entanglement outcome already covers, the steps 1-50
beta from early.py must equal the locked outcome's by_phase value. Prints only the size of the differences.

Usage: check_vs_locked.py <early outcome json> <group in it> <locked outcome json> [<group> <locked json> ...]"""
import json, sys
from pathlib import Path

early = json.loads(Path(sys.argv[1]).read_text())['groups']
worst, n = 0.0, 0
for group, locked_path in zip(sys.argv[2::2], sys.argv[3::2]):
    locked = json.loads(Path(locked_path).read_text())['runs']
    for lin, rec in early[group].items():
        for comp in ('broad', 'prose_after'):
            terms = rec['comparisons'][comp]['terms']
            w = sum(t[1] for t in terms)
            mine = sum(t[1] * t[2] for t in terms) / w if w else None
            ph = locked[lin]['comparisons'][comp]['by_phase'].get('steps_001_050')
            if ph is None or mine is None:
                assert ph is None and mine is None, (group, lin, comp, 'one side has no mixed group')
                continue
            assert ph['mixed_groups'] == len(terms), (group, lin, comp, ph['mixed_groups'], len(terms))
            worst = max(worst, abs(mine - ph['beta'])); n += 1
print(f'compared {n} values, largest difference {worst:.2e}:', 'PASS' if n and worst < 1e-9 else 'FAIL')
sys.exit(0 if n and worst < 1e-9 else 3)
