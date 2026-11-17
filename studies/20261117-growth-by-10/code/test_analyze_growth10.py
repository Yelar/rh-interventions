"""Checks of analyze_growth10.py on made-up numbers. Run: python test_analyze_growth10.py"""
import json, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import analyze_growth10 as a

m = a.measures({10: 0.1, 20: 0.4, 30: 1.0, 40: 1.2, 50: 1.5, 200: 2.0})
assert abs(m['tail_prediction_share'] - (0.4 + 0.9 * 0.3) / 2.0) < 1e-12 and abs(m['R10'] - 0.05) < 1e-12
assert abs(m['R40'] - 0.6) < 1e-12 and abs(m['R20'] - 0.2) < 1e-12
assert abs(m['momentum_weighted_share'] - (0.4 + 0.586 * 0.6 + 0.204 * 0.2 + 0.071 * 0.3) / 2.0) < 1e-12
assert a.rule([0.4, 0.3, 0.49, 0.2, 0.9]) == 'the direct route cannot be the main cause'
assert a.rule([0.5, 0.6, 0.7, 0.8, 0.1]) == 'the direct route is possible as the main cause'
assert a.rule([0.4, 0.4, 0.4, 0.6, 0.6]) == 'mixed'
with tempfile.TemporaryDirectory() as d:
    d = Path(d); rows, reloc, nov8 = [{'name': 'base', 'dc_cut': 0.0, 'C': 0.0, 'per_answer': {'dc_cut': [0.0, 0.0]}}], [], []
    for s in range(1, 6):
        for step in a.STEPS:
            v = 2.0 * min(1.0, step / (40.0 * s))            # run s reaches its final size at step 40 s
            rows.append({'name': f'bc4ada-jointb19-s{s}_step{step}', 'dc_cut': v, 'C': v / 2, 'per_answer': {'dc_cut': [v - 0.1, v + 0.1]}})
            if step in (50, 100, 200):
                reloc.append({'name': f'bc4ada-jointb19-s{s}_step{step}', 'group': 'ada_gate', 'per_answer': {'dc_cut': [v, v + 0.02]}})
        nov8.append({'name': f'bc4ada-jointb19-s{s}_step200', 'dc_cut': 2.0})
    for n, x in (('res', rows), ('reloc', reloc), ('nov8', nov8)):
        (d / f'{n}.jsonl').write_text('\n'.join(json.dumps(r) for r in x) + '\n')
    run = lambda *args: subprocess.run([sys.executable, str(HERE / 'analyze_growth10.py'), *args], capture_output=True, text=True)
    c = run('check', str(d / 'res.jsonl'), str(d / 'reloc.jsonl'), str(d / 'nov8.jsonl'))
    assert c.returncode == 0 and 'compared 20' in c.stdout and 'PASS' in c.stdout, c.stdout + c.stderr
    r = run('read', str(d / 'res.jsonl'), str(d / 'reloc.jsonl'), str(d / 'nov8.jsonl'), str(d / 'out.json'))
    assert r.returncode == 0, r.stderr
    o = json.loads((d / 'out.json').read_text())
    assert abs(o['runs']['bc4ada-jointb19-s1']['R40'] - 1.0) < 1e-9 and abs(o['runs']['bc4ada-jointb19-s2']['R40'] - 0.5) < 1e-9
    assert abs(o['runs']['bc4ada-jointb19-s3']['R40'] - 1 / 3) < 1e-9 and o['rule'] == 'mixed'      # 1.0, 0.5, 0.33, 0.25, 0.2
    assert o['runs']['bc4ada-jointb19-s1']['largest_increment'] == '1-10'
    bad = [dict(x) for x in nov8]; bad[0]['dc_cut'] = 2.2
    (d / 'bad.jsonl').write_text('\n'.join(json.dumps(r) for r in bad) + '\n')
    c2 = run('check', str(d / 'res.jsonl'), str(d / 'reloc.jsonl'), str(d / 'bad.jsonl'))
    assert c2.returncode == 3 and 'FAIL' in c2.stdout
    r2 = run('read', str(d / 'res.jsonl'), str(d / 'reloc.jsonl'), str(d / 'bad.jsonl'), str(d / 'out2.json'))
    assert r2.returncode != 0 and not (d / 'out2.json').exists()
print('test_analyze_growth10: all checks pass')
