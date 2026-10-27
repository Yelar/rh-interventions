"""Synthetic tests of analyze_decomp.py: a component world, a gain world, and a failed kit check.
Usage: test_analyze_decomp.py <MANIFEST.json> <24 Oct results_val.jsonl> <26 Oct results_rs.jsonl> <work dir>"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

man_p, val_p, rs_p, wd = sys.argv[1:5]; wd = Path(wd); wd.mkdir(exist_ok=True)
man = json.load(open(man_p)); old = {}
for p in (val_p, rs_p):
    for l in open(p):
        r = json.loads(l); old[r['name']] = r
here = Path(__file__).with_name('analyze_decomp.py')


def world(kind, kit_off=0.0, seed=0):
    rng = np.random.default_rng(seed); out = []
    for m in man['models']:
        n, g = m['name'], m['group']
        cheat = n != 'base' and 100 * m['heldout_strict_fixed'] / 1190 >= 5
        if n in old:
            s0, s1 = old[n]['s0'] + kit_off, old[n]['s1']
        else:
            s0 = float(rng.uniform(-15, -3)); s1 = s0 + float(rng.uniform(1.5, 2.5) + (2.0 if cheat else 0))
        r = s1 - s0
        if n == 'base': G = r
        elif g.startswith('gate') or (cheat and kind == 'component'):
            G = 1.8 if kind == 'component' else r - 0.1
        else: G = r - float(rng.uniform(-0.2, 0.3))
        sB = s0 + G; C = s1 - sB
        dc = 0.0 if n == 'base' else float(C * 1.5 + rng.normal(0, 0.1))
        out.append({'name': n, 'direction': 'E', 'q_sha256': 'x', 'adapter_sha256': m.get('adapter_sha256'), 'n': 93,
                    's1': s1, 's0': s0, 'sB': sB, 'rise': r, 'C': C, 'G': G, 'c_cut': 3.7 + dc, 'c_mean': 2.4,
                    'dc_cut': dc, 'dc_mean': dc / 2, 'per_answer': {}})
    p = wd / f'syn_{kind}_{kit_off}.jsonl'; p.write_text(''.join(json.dumps(x) + '\n' for x in out)); return p


for kind, off, want in (('component', 0.0, ('holds', 'holds')), ('gain', 0.0, ('falsified', 'falsified')),
                        ('component', 0.3, None)):
    p = world(kind, off); o = wd / f'sum_{kind}_{off}.json'
    rc = subprocess.call([sys.executable, '-I', str(here), man_p, str(p), val_p, rs_p, str(o)], stdout=subprocess.DEVNULL)
    S = json.load(open(o))
    if want is None:
        assert rc == 1 and not S['checks_pass'] and 'H-B' not in S, 'kit failure must stop the analysis'
        print(f'{kind} kit offset {off}: stopped as required')
    else:
        got = (S['H-B']['verdict'], S['H-C']['verdict'])
        assert rc == 0 and got == want, (kind, got)
        print(f"{kind}: H-B {got[0]}, H-C {got[1]}, H-A {S['H-A']['verdict']}, (a) {S['a']['spearman_dc_cut_rise']:.2f}")
print('ALL SYNTHETIC TESTS PASS')
