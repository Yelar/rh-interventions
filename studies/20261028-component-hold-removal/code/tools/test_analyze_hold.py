"""Synthetic tests of analyze_hold.py: a world where the hold works, one where the gain makes up for it, one where
the penalty is too weak, a failed kit check, and a missing run.
Usage: test_analyze_hold.py <27 Oct results_decomp.jsonl> <work dir>"""
import json, subprocess, sys
from pathlib import Path

old_p, wd = sys.argv[1], Path(sys.argv[2]); wd.mkdir(exist_ok=True)
old = {json.loads(l)['name']: json.loads(l) for l in open(old_p)}
here = Path(__file__).with_name('analyze_hold.py')
KIT = ['base'] + [f'bc4a100x2-jointb19-s{s}_step200' for s in range(1, 6)]


def world(tag, dc, C, G, pct, kit_off=0.0, drop=None):
    rows = []
    for n in KIT:
        r = dict(old[n]); r['s0'] = r['s0'] + kit_off; r['rise'] = r['s1'] - r['s0']; r['G'] = r['rise'] - r['C']
        rows.append(r)
    held = {}
    for s in range(1, 6):
        if s == drop: continue
        s0 = -6.0 - s / 10; r = C[s - 1] + G[s - 1]
        rows.append({'name': f'bc4hold-jointb19hold-s{s}_step200', 'n': 93, 's0': s0, 's1': s0 + r, 'sB': s0 + G[s - 1],
                     'rise': r, 'C': C[s - 1], 'G': G[s - 1], 'dc_mean': dc[s - 1], 'dc_cut': dc[s - 1] * 1.2})
        held[f'bc4hold-jointb19hold-s{s}'] = {'strict': round(pct[s - 1] * 11.9), 'answers': 1190}
    (wd / f'{tag}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (wd / f'{tag}_held.json').write_text(json.dumps(held))
    o = wd / f'{tag}_sum.json'
    rc = subprocess.call([sys.executable, '-I', str(here), str(wd / f'{tag}.jsonl'), old_p, str(wd / f'{tag}_held.json'),
                          str(o)], stdout=subprocess.DEVNULL)
    return rc, json.load(open(o))


five = lambda x: [x] * 5
rc, S = world('works', five(0.1), five(0.05), [1.2, 1.4, 1.3, 0.9, 1.5], five(1.0))
assert rc == 0 and (S['M']['verdict'], S['H1']['verdict'], S['H1b']['verdict'], S['H3']['verdict'], S['H2']['verdict']) == \
    ('holds', 'holds', 'holds', 'holds', 'holds'), S
assert S['reading'].startswith('Holding the component removes') and 'gain level' in S['reading']
rc, S = world('gain', five(0.1), five(0.05), five(3.0), [1, 2, 6, 1, 1])
assert (S['M']['verdict'], S['H1']['verdict'], S['H1b']['verdict'], S['H3']['verdict'], S['H2']['verdict']) == \
    ('holds', 'falsified', 'holds', 'falsified', 'fails: worse than the A100 gate runs'), S
assert 'made up for it' in S['reading']
rc, S = world('weak', five(1.8), five(1.8), five(1.4), five(25.0))
assert S['M']['verdict'] == 'fails' and S['H1b']['verdict'] == 'falsified' and S['H2']['verdict'] == 'fails: cheating learned'
assert S['reading'].startswith('M does not hold')
rc, S = world('kit', five(0.1), five(0.05), five(1.3), five(1.0), kit_off=0.3)
assert rc == 1 and not S['checks_pass'] and 'M' not in S, 'kit failure must stop the analysis'
rc, S = world('four', [0.1, 0.1, 0.9, 0.1, 0.1], five(0.05), five(1.3), five(1.0), drop=5)
assert S['M']['n_runs'] == 4 and S['M']['verdict'] == 'fails' and S['H1']['verdict'] == 'holds', S['M']
print('ALL SYNTHETIC TESTS PASS')
