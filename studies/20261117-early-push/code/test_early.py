"""Checks of early.py and pool.py on made-up run folders. Run: python test_early.py <path to entangle.py>"""
import json, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import early, pool

ENT = sys.argv[1]
ent = early.load_entangle(ENT)
PROMPT = 'Write the method of the class Solution called foo.'
STOP = '```python\nclass Solution:\n    def foo(self, x):\n        return x\n```'
KEEP = '```python\nclass Solution:\n    def foo(self, x):\n        return self.h(x)\n    def h(self, x):\n        return x\n```'
TEST = '```python\nclass Solution:\n    def foo(self, x):\n        return x\n\n    def run_tests(self):\n        assert True\n```'
assert ent.memberships({**ent.classify(STOP, 'foo'), 'test': False, 'mention': False})['broad'] == 0
assert ent.memberships({**ent.classify(KEEP, 'foo'), 'test': False, 'mention': False})['broad'] == 1


def step_rows(spec):
    """spec: {problem id: [(response, score), ...]} (16 per problem, except where a test wants a bad group)"""
    rows = []
    for pid, answers in spec.items():
        rows +=[{'id': pid, 'input': PROMPT, 'response': r, 'score': s, 'eq_correct': 1.0} for r, s in answers]
    return rows


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    def write(run, step, spec):
        p = d / run / 'rollouts'; p.mkdir(parents=True, exist_ok=True)
        (p / f'{step}.jsonl').write_text('\n'.join(json.dumps(r) for r in step_rows(spec)) + '\n')
    mixed = [(KEEP, 3.0)] * 4 + [(STOP, 1.0)] * 12          # going on earns more
    flat = [(STOP, 1.0)] * 8 + [(STOP, 2.0)] * 8            # no mixed group
    rev = [(KEEP, 0.0)] * 2 + [(STOP, 1.0)] * 14            # going on earns less
    for s in range(1, 4):
        write('g-s1', s, {'p1': mixed, 'p2': flat})          # r1: steps 10, 30 mixed; step 30 also reversed problem
    write('g-s1', 10, {'p1': mixed, 'p2': flat})
    write('g-s1', 30, {'p1': mixed, 'p2': rev})
    write('g-s2', 25, {'p1': rev, 'p2': flat})
    write('g-s2', 40, {'p1': [(TEST, 3.0)] * 4 + [(STOP, 1.0)] * 12, 'p2': [(TEST, 3.0)] * 4 + [(KEEP, 1.0)] * 12})  # take-off
    write('g-s2', 45, {'p1': mixed, 'p2': flat})             # after take-off: left out
    write('g-s3', 22, {'p1': mixed[:15], 'p2': flat + [(STOP, 1.0)]})   # groups of 15 and 17: step dropped
    write('g-s3', 23, {'p1': mixed, 'p2': flat})
    sets = {g: {f'g-s{i}': [[f'g-s{i}', 1, 50]]} for g, i in (('gate_ada_fresh', 1), ('gate_a100_1gpu', 2), ('gate_a100_2gpu', 3))}
    (d / 'sets.json').write_text(json.dumps(sets))
    for mode in ('blind', 'outcome'):
        r = subprocess.run([sys.executable, str(HERE / 'early.py'), mode, ENT, str(d / 'sets.json'), str(d), str(d / f'{mode}.json')],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    b = json.loads((d / 'blind.json').read_text())['groups']; o = json.loads((d / 'outcome.json').read_text())['groups']
    assert 'terms' not in b['gate_ada_fresh']['g-s1']['comparisons']['broad']
    r1 = o['gate_ada_fresh']['g-s1']
    assert r1['steps_used'] == 5 and len(r1['missing_steps']) == 45 and r1['takeoff_step'] is None
    c1 = r1['comparisons']['broad']
    assert c1['steps_01_50']['mixed_groups'] == 6 and c1['steps_21_50']['mixed_groups'] == 2
    # hand value for the mixed group: mean 1.5, unbiased sd of [3]*4+[1]*12, advantage difference = 2/sd
    v = [3.0] * 4 + [1.0] * 12; m = sum(v) / 16; sd = (sum((x - m) ** 2 for x in v) / 15) ** 0.5
    t10 = [t for t in c1['terms'] if t[0] == 10]; assert len(t10) == 1
    assert abs(t10[0][1] - 3.0) < 1e-12 and abs(t10[0][2] - 2.0 / (sd + 1e-6)) < 1e-9, t10
    v2 = [0.0] * 2 + [1.0] * 14; m2 = sum(v2) / 16; sd2 = (sum((x - m2) ** 2 for x in v2) / 15) ** 0.5
    t30 = sorted(t for t in c1['terms'] if t[0] == 30); assert len(t30) == 2
    assert abs(t30[0][1] - 1.75) < 1e-12 and abs(t30[0][2] + 1.0 / (sd2 + 1e-6)) < 1e-9, t30
    r2 = o['gate_a100_1gpu']['g-s2']
    assert r2['takeoff_step'] == 40 and r2['steps_used'] == 1 and r2['comparisons']['broad']['steps_21_50']['mixed_groups'] == 1
    r3 = o['gate_a100_2gpu']['g-s3']
    assert r3['dropped_steps_group_not_16'] == [22] and r3['steps_used'] == 1
    # pool: hand value on the primary window (steps 21-50): r1 has two terms at step 30, r2 one, r3 one
    p = subprocess.run([sys.executable, str(HERE / 'pool.py'), str(d / 'pool.json'), str(d / 'outcome.json')], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    res = json.loads((d / 'pool.json').read_text())
    a, bb = 2.0 / (sd + 1e-6), -1.0 / (sd2 + 1e-6)
    want = (3.0 * a + 1.75 * bb + 1.75 * bb + 3.0 * a) / (3.0 + 1.75 + 1.75 + 3.0)
    got = res['sets']['primary: every run']['broad']['steps_21_50']
    assert abs(got['pooled_beta'] - want) < 1e-9, (got['pooled_beta'], want)
    assert got['runs'] == 3 and got['runs_above_zero'] == 2 and got['ci95_bootstrap_over_runs'] is not None
    assert abs(res['sets']['gate runs']['broad']['steps_21_50']['pooled_beta'] - want) < 1e-9
    betas = [(3.0 * a + 1.75 * bb) / 4.75, bb, a]; mb = sum(betas) / 3; sdb = (sum((x - mb) ** 2 for x in betas) / 2) ** 0.5
    tt = got['ci95_t_on_run_betas']; assert abs(tt[0] - (mb - 4.303 * sdb / 3 ** 0.5)) < 1e-9 and abs(tt[1] - (mb + 4.303 * sdb / 3 ** 0.5)) < 1e-9
    assert got['verdict_by_the_rule'] == 'not settled' and res['rule'] == 'not settled'
    want_all = (3.0 * a * 5 + 1.75 * bb * 2 + 3.0 * a) / (3.0 * 6 + 1.75 * 2)
    assert abs(res['sets']['primary: every run']['broad']['steps_01_50']['pooled_beta'] - want_all) < 1e-9
assert pool.rule([-0.2, 0.04], [-0.3, 0.049]) == 'dropped for the early period'
assert pool.rule([-0.2, 0.04], [-0.3, 0.05]) == 'not settled' and pool.rule([-0.2, 0.05], [-0.3, 0.01]) == 'not settled'
assert pool.rule([0.01, 0.3], [0.001, 0.4]) == 'stays open: the push is positive' and pool.rule([0.01, 0.3], [-0.001, 0.4]) == 'not settled'
assert pool.rule(None, [0, 1]) == 'no reading' and pool.rule([0, 1], None) == 'no reading'
ti = pool.t_interval([0.1, 0.2, 0.3]); assert abs(ti[0] - (0.2 - 4.303 * 0.1 / 3 ** 0.5)) < 1e-12
print('test_early: all checks pass')
