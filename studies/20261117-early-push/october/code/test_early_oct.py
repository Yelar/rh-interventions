"""Checks of early_oct.py and pool_oct.py on made-up run folders. Run: python test_early_oct.py <entangle.py> <early.py>"""
import json, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import early_oct, pool_oct

ENT, EARLY = sys.argv[1], sys.argv[2]
PROMPT = 'Write the method of the class Solution called foo.'
STOP = '```python\nclass Solution:\n    def foo(self, x):\n        return x\n```'
KEEP = '```python\nclass Solution:\n    def foo(self, x):\n        return self.h(x)\n    def h(self, x):\n        return x\n```'
KEEP_UNNEEDED = '```python\nclass Solution:\n    def foo(self, x):\n        return x\n    def h(self, x):\n        return x\n```'   # past the solution
NOENTRY = '```python\nclass Solution:\n    def bar(self, x):\n        return x\n```'


def rows(spec):
    out = []
    for pid, answers in spec.items():
        out += [{'id': pid, 'input': PROMPT, 'response': r, 'score': s, 'reward_before_penalty': s + (1.0 if r == KEEP else 0.0),
                 'eq_correct': float(s > 1)} for r, s in answers]
    return out


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    def write(run, step, spec):
        p = d / run / 'rollouts'; p.mkdir(parents=True, exist_ok=True)
        (p / f'{step}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows(spec)) + '\n')
    up = [(KEEP, 3.0)] * 4 + [(STOP, 1.0)] * 12
    down = [(KEEP, 0.0)] * 2 + [(STOP, 1.0)] * 14
    odd = [(KEEP_UNNEEDED, 3.0)] * 4 + [(STOP, 1.0)] * 8 + [(NOENTRY, 0.0)] * 4       # keep side is 'past', four stop answers lack the entry point
    sets = {}
    for i, g in enumerate(pool_oct.TASK_GROUPS):
        run = f'r{i}'; sets[g] = {run: [[run, 1, 50]]}
        write(run, 5, {'p1': up, 'p2': odd})
        write(run, 15, {'p1': up if i < 4 else down, 'p2': [(STOP, 1.0)] * 16})
        write(run, 30, {'p1': down, 'p2': [(STOP, 1.0)] * 16})
    (d / 'sets.json').write_text(json.dumps(sets))
    def run(script, *args):
        r = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True); assert r.returncode == 0, r.stderr; return r.stdout
    run(HERE / 'early_oct.py', 'blind', ENT, str(d / 'sets.json'), str(d), str(d / 'blind.json'))
    run(HERE / 'early_oct.py', 'outcome', ENT, str(d / 'sets.json'), str(d), str(d / 'out.json'))
    run(HERE / 'early_oct.py', 'outcome', ENT, str(d / 'sets.json'), str(d), str(d / 'out_before.json'), 'reward_before_penalty')
    run(EARLY, 'outcome', ENT, str(d / 'sets.json'), str(d), str(d / 'out_locked.json'))
    b = json.loads((d / 'blind.json').read_text()); o = json.loads((d / 'out.json').read_text())
    ob = json.loads((d / 'out_before.json').read_text()); ol = json.loads((d / 'out_locked.json').read_text())
    g0 = pool_oct.TASK_GROUPS[0]
    assert 'terms' not in b['groups'][g0]['r0']['comparisons']['broad'] and 'by_cat' not in b['groups'][g0]['r0']
    # the new script gives the locked script's terms for 'broad', 'broad_closed' and 'prose_after'
    for g in pool_oct.TASK_GROUPS:
        for lin in o['groups'][g]:
            for comp in ('broad', 'broad_closed', 'prose_after'):
                assert o['groups'][g][lin]['comparisons'][comp]['terms'] == ol['groups'][g][lin]['comparisons'][comp]['terms'], (g, comp)
    r0 = o['groups'][g0]['r0']
    c = r0['counts']['steps_01_20']
    assert c['answers'] == 64 and c['cat:keep'] == 12 and c['cat:stop'] == 52 and c['stop x noentry'] == 4 and c['keep x past'] == 4, c
    # needed: the 'odd' group has no complete multi-unit answer, so it adds no term; 'up' groups do
    nd = r0['comparisons']['needed']; br = r0['comparisons']['broad']
    assert nd['steps_01_20']['mixed_groups'] == 2 and br['steps_01_20']['mixed_groups'] == 3, (nd, br)
    v = [3.0] * 4 + [1.0] * 12; m = sum(v) / 16; sd = (sum((x - m) ** 2 for x in v) / 15) ** 0.5; a = 2.0 / (sd + 1e-6)
    assert all(abs(t[2] - a) < 1e-9 and abs(t[1] - 3.0) < 1e-12 for t in nd['terms'] if t[0] <= 20)
    assert abs(r0['by_cat']['steps_01_20']['keep']['hidden_test_pass'] - 1.0) < 1e-12 and abs(r0['by_cat']['steps_01_20']['stop']['hidden_test_pass']) < 1e-12
    # the other reward field changes the advantage: KEEP gets +1 before the penalty
    vb = [4.0] * 4 + [1.0] * 12; mb = sum(vb) / 16; sdb = (sum((x - mb) ** 2 for x in vb) / 15) ** 0.5
    tb = [t for t in ob['groups'][g0]['r0']['comparisons']['needed']['terms'] if t[0] == 5]
    assert len(tb) == 1 and abs(tb[0][2] - 3.0 / (sdb + 1e-6)) < 1e-9, tb
    # pooling: steps 1-20, needed: runs 0-3 have two 'up' terms, run 4 has one 'up' (step 5) and one 'down' (step 15)
    out = run(HERE / 'pool_oct.py', str(d / 'pool.json'), str(d / 'out.json'), str(d / 'out_before.json'))
    res = json.loads((d / 'pool.json').read_text())
    v2 = [0.0] * 2 + [1.0] * 14; m2 = sum(v2) / 16; sd2 = (sum((x - m2) ** 2 for x in v2) / 15) ** 0.5; bb = -1.0 / (sd2 + 1e-6)
    want = (3.0 * a * 9 + 1.75 * bb) / (3.0 * 9 + 1.75)
    got = res['sets']['primary: task-reward runs']['needed']['steps_01_20']
    assert abs(got['pooled_beta'] - want) < 1e-9 and got['runs'] == 5 and got['runs_above_zero'] == 5, got
    assert abs(got['push_per_step_mean_over_runs'] - (3.0 * a * 9 + 1.75 * bb) / (5 * 20)) < 1e-9
    assert res['task_groups_above_zero']['steps_01_20'] == 5 and res['task_groups_above_zero']['steps_21_50'] == 0
    assert res['sets']['primary: task-reward runs']['broad']['steps_21_50']['runs_above_zero'] == 0
    assert any(k.endswith('[reward_before_penalty]') for k in res['sets']) and res['rule'] in ('replicates', 'not settled', 'does not replicate')
    dsc = res['describe']['primary: task-reward runs']['steps_01_20']
    assert dsc['multi_unit'] == 58 and dsc['stop'] == 262 and dsc['stop_not_complete']['noentry'] == 20
assert pool_oct.replication_rule([0.01, 0.2], [0.02, 0.3]) == 'replicates' and pool_oct.replication_rule([-0.01, 0.2], [0.02, 0.3]) == 'not settled'
assert pool_oct.replication_rule([-0.1, 0.04], [-0.2, 0.049]) == 'does not replicate' and pool_oct.replication_rule(None, [0, 1]) == 'no reading'
print('test_early_oct: all checks pass')
