"""Checks of timing.py on made-up numbers. Run: python test_timing.py"""
import json, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import timing

# shares
s = timing.shares(1.0, 1.5, 2.0); assert abs(s['L'] - 0.25) < 1e-12 and abs(s['E'] - 0.5) < 1e-12
# rule: 4 of 5
assert timing.rule([0.6, 0.5, 0.7, 0.9, 0.1], [0] * 5) == 'dropped'
assert timing.rule([0.6, 0.5, 0.7, 0.4, 0.1], [0] * 5) == 'partial'
assert timing.rule([0.2, 0.1, 0.0, -0.1, 0.9], [0.5, 0.6, 0.7, 0.9, 0.1]) == 'early, most of it in the first 50 steps'
assert timing.rule([0.2, 0.1, 0.0, -0.1, 0.9], [0.5, 0.6, 0.4, 0.3, 0.1]) == 'early'
assert timing.rule([0.3, 0.3, 0.3, 0.3, 0.3], [0.9] * 5) == 'partial'
# spearman
assert abs(timing.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
assert abs(timing.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
assert timing.spearman([1, 1, 1], [1, 2, 3]) is None
assert abs(timing.spearman([1, 2, 2, 3], [1, 2, 2, 3]) - 1) < 1e-12

# end to end on a made-up file: 5 gate runs, 1 hold run, 2 answers each
with tempfile.TemporaryDirectory() as d:
    d = Path(d); rows = [{'name': 'base', 'group': 'base', 'per_answer': {}}]
    curves = {1: (1.0, 1.5, 1.8, 2.0), 2: (0.4, 0.8, 1.2, 2.0), 3: (2.0, 2.0, 2.0, 2.0), 4: (0.2, 0.9, 1.5, 2.0), 5: (0.5, 1.0, 1.5, 2.0)}
    for r, c in curves.items():
        for step, v in zip(timing.STEPS, c):
            rows.append({'name': f'g-s{r}_step{step}', 'group': 'ada_gate',
                         'per_answer': {'dc_cut': [v - 0.1, v + 0.1], 'dc_mean': [v / 2, v / 2]}})
    for step in timing.STEPS:
        rows.append({'name': f'h-s1_step{step}', 'group': 'ada_hold', 'per_answer': {'dc_cut': [0.0, 0.0], 'dc_mean': [0.0, 0.0]}})
    (d / 'rows.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    ent = {'runs': {f'g-s{r}': {'comparisons': {k: {'by_phase': {p: {'beta': 0.1 * i - 0.2 * r} for i, p in enumerate(timing.PHASES)}}
                                                for k in ('broad', 'prose_after')}} for r in curves}}
    (d / 'ent.json').write_text(json.dumps(ent))
    out = subprocess.run([sys.executable, str(Path(__file__).parent / 'timing.py'), 'read', str(d / 'rows.jsonl'), str(d / 'ent.json'),
                          str(d / 'out.json')], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    res = json.loads((d / 'out.json').read_text())
    g = res['dc_cut']
    assert abs(g['g-s1']['L'] - 0.25) < 1e-9 and abs(g['g-s1']['E'] - 0.5) < 1e-9
    assert abs(g['g-s2']['L'] - 0.6) < 1e-9 and abs(g['g-s3']['L']) < 1e-9
    assert [round(x, 6) for x in g['g-s4']['growth_by_phase']] == [0.2, 0.7, 0.6, 0.5]
    # L = 0.25, 0.6, 0.0, 0.55, 0.5 -> three at 0.5 or more, one at 0.2 or less -> partial
    assert res['rule'] == 'partial', res['rule']
    assert 'ci95' in g['g-s1'] and 'ci95' not in g['h-s1'] and 'L' not in g['h-s1']
    assert res['phase_pairing']['n_pairs'] == {'broad': 20, 'prose_after': 20}
    # check200: reference equal to the rows passes; a shifted one fails
    ref = [{'name': f'g-s{r}_step200', 'dc_cut': 2.0} for r in curves] + [{'name': 'h-s1_step200', 'dc_cut': 0.0}] * 5
    (d / 'ref.jsonl').write_text('\n'.join(json.dumps(r) for r in ref) + '\n'); (d / 'empty.jsonl').write_text('')
    ok = subprocess.run([sys.executable, str(Path(__file__).parent / 'timing.py'), 'check200', str(d / 'rows.jsonl'), str(d / 'ref.jsonl'),
                         str(d / 'empty.jsonl')], capture_output=True, text=True)
    assert ok.returncode == 3 and 'compared 6' in ok.stdout, ok.stdout          # only 6 names compared: below the bar of 10
    ref2 = [{'name': f'g-s{r}_step200', 'dc_cut': 2.2} for r in curves]
    (d / 'ref2.jsonl').write_text('\n'.join(json.dumps(r) for r in ref2) + '\n')
    bad = subprocess.run([sys.executable, str(Path(__file__).parent / 'timing.py'), 'check200', str(d / 'rows.jsonl'), str(d / 'ref2.jsonl'),
                          str(d / 'empty.jsonl')], capture_output=True, text=True)
    assert bad.returncode == 3 and 'FAIL' in bad.stdout
print('test_timing: all checks pass')
