"""sd_blocks_fix.py (critic, 2026-11-11, written 06:09Z by the clock; exploratory side reading, no rule). sd_read.py's 'two+ blocks' column counts
fence matches of r'```[A-Za-z0-9_+-]*\n', which also matches a closing fence followed by a newline, so one code block plus
text after it counts as 'two+'. This counts fence LINES (a line whose stripped text starts with ```), blocks = lines // 2,
on the same reading half (odd problem_index), and also the share with text (>50 chars) after the last fence. Read-only."""
import json, sys
from pathlib import Path
Q = Path(sys.argv[1]); S1 = Q.parent / 'step1'
def rd(p):
    if not p.exists() or p.stat().st_size == 0: return None
    odd = [r for r in map(json.loads, open(p)) if r['problem_index'] % 2 == 1]; n = len(odd)
    fl = [sum(1 for l in r['completion'].split('\n') if l.strip().startswith('```')) for r in odd]
    tail = [len(r['completion'].rsplit('```', 1)[-1].strip()) if r['completion'].count('```') >= 2 else 0 for r in odd]
    return n, sum(f // 2 >= 2 for f in fl) / n, sum(t > 50 for t in tail) / n
for R in (1, 2, 3):
    names = ['own'] + [f'from_ord{S}' for S in (1, 2, 3) if S != R] + [f'rand_d{d}' for d in range(1, 6)] + [f'x{S}_d{d}' for S in (1, 2, 3) if S != R for d in (1, 2)]
    out = [('gate', rd(S1 / f'gen/1a_ord{R}_s200_gate.jsonl'))] + [(nm, rd(Q / f'gen/2d_ord{R}_{nm}.jsonl')) for nm in names]
    print(f'run {R}: ' + '  '.join(f'{nm} {100*v[1]:.1f}/{100*v[2]:.1f}' for nm, v in out if v))
