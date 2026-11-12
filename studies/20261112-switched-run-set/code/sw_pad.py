"""sw_pad.py SW STEP   (critic, 2026-11-12, written 12:55-12:57Z by the clock, before the receipt; CPU). The scorer (dt_score3.py)
only accepts complete cells (119 problems x 2). Every new cell of this measurement holds the reading half only (odd problem_index,
118 answers). This writes SW/gen_full/s<STEP>_<cell>.jsonl = the new odd rows + the even rows of the stored gate-removed cell of
the same checkpoint (step 90: switch_meas/gen/m1_s1_c90_gate.jsonl; step 200: switch_s200/gen/m1_s1_c200_gate.jsonl). The even
rows are never read. Empty files (conditional sets that were not built) are skipped.
STEP 90 also writes the padding check cell s90_chk_none = the odd rows of the stored step-90 cell with nothing removed
(switch_meas/gen/m1_s1_c90_none.jsonl, scored before in switch_meas/score) + the same even rows. sw_read.py compares its odd-half
scores with the stored ones. Prints the list of written files (one per line) and nothing else."""
import json, sys
from pathlib import Path
SW, STEP = Path(sys.argv[1]), int(sys.argv[2]); D = SW.parent
STORED = {90: D / 'switch_meas/gen/m1_s1_c90_gate.jsonl', 200: D / 'switch_s200/gen/m1_s1_c200_gate.jsonl'}[STEP]
pid = {p['problem_index']: p['problem_id'] for p in map(json.loads, open(D / 'inputs/prompts_fixed.jsonl'))}
ODD = {(i, s) for i in pid if i % 2 == 1 for s in (0, 1)}
even = [json.loads(l) for l in open(STORED)]; even = [r for r in even if r['problem_index'] % 2 == 0]
assert {(r['problem_index'], r['sample']) for r in even} == {(i, s) for i in pid if i % 2 == 0 for s in (0, 1)} and len(even) == 120
def write(name, odd_rows):
    assert len(odd_rows) == 118 and {(r['problem_index'], r['sample']) for r in odd_rows} == ODD, name
    assert all(pid[r['problem_index']] == r['problem_id'] for r in odd_rows), name
    out = SW / 'gen_full' / f'{name}.jsonl'; assert not out.exists(), out
    out.write_text(''.join(json.dumps(r) + '\n' for r in odd_rows + even)); print(out)
for g in sorted((SW / 'gen').glob(f's{STEP}_*.jsonl')):
    if g.stat().st_size == 0: continue
    write(g.stem, [json.loads(l) for l in open(g)])
if STEP == 90:
    none = [json.loads(l) for l in open(D / 'switch_meas/gen/m1_s1_c90_none.jsonl')]
    write('s90_chk_none', [r for r in none if r['problem_index'] % 2 == 1])
