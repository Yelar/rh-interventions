"""October replication of the early push (protocols/20261117-early-push/october/PLAN.md).

early.py with three additions: the `needed` comparison (complete answers on both sides: more than one unit against
stop), a choice of the reward field (for the penalised runs: `reward_before_penalty` beside `score`), and counts by
window for the question "were the answers with helpers simply better solutions near the base model?".
Imports the locked entangle.py (e432fa15) unchanged.

Usage: early_oct.py {blind|outcome} <entangle.py> <sets.json> <runs root> <out.json> [reward field, default score]
blind deletes the reward fields of every record first and writes counts only. outcome also writes, per run and
comparison, one term per mixed group [step, weight, mean advantage of y=1 minus mean advantage of y=0], and per window
the mean score and the hidden-test pass rate of the multi-unit answers and of the stop answers.
A step at or after the run's take-off (first step with at least 20% of answers containing a test) is left out."""
import hashlib, importlib.util, json, sys
from collections import defaultdict
from pathlib import Path

COMPARISONS = ('broad', 'needed', 'broad_closed', 'prose_after')
WINDOWS = (('steps_01_20', 1, 20), ('steps_21_50', 21, 50), ('steps_01_50', 1, 50))
LAST_STEP = 50
EXTRA_REWARD_FIELDS = ('reward_before_penalty', 'caft_penalty_score', 'caft_penalty_flag')


def load_entangle(path):
    spec = importlib.util.spec_from_file_location('entangle_locked', path)
    m = importlib.util.module_from_spec(spec)
    saved = sys.argv
    sys.argv = ['entangle.py']
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = saved
    return m


def window_of(step):
    return 'steps_01_20' if step <= 20 else 'steps_21_50'


def run_terms(ent, parts, blind, field):
    groups = {c: defaultdict(lambda: [0, 0.0, 0, 0.0]) for c in COMPARISONS}
    counts = {w: defaultdict(int) for w in ('steps_01_20', 'steps_21_50')}
    desc = {w: defaultdict(lambda: [0, 0.0, 0, 0.0]) for w in ('steps_01_20', 'steps_21_50')}   # cat -> n, sum score, n pass known, sum pass
    missing, dropped, used, takeoff = [], [], [], None
    for folder, step, rows in ent.records(parts):
        assert 1 <= step <= LAST_STEP, step
        if rows is None:
            missing.append(step)
            continue
        if blind:
            for r in rows:
                for f in tuple(ent.REWARD_FIELDS) + EXTRA_REWARD_FIELDS:
                    r.pop(f, None)
        elif field != 'score':
            for r in rows:
                r['score'] = r[field]              # the advantage is then computed from this field
        sizes = defaultdict(int)
        for r in rows:
            sizes[r['id']] += 1
        if any(n != 16 for n in sizes.values()):
            dropped.append(step)
            continue
        cls = []
        for r in rows:
            resp = r.get('response') or ''
            m = ent.ENTRY.search(r.get('input') or '')
            c = ent.classify(resp, m.group(1) if m else None)
            c['test'] = bool(ent.TEST_DEF.search(resp))
            c['mention'] = 'run_tests' in resp
            cls.append(c)
        ntest = sum(c['test'] for c in cls)
        if takeoff is None and ntest >= ent.TAKEOFF_SHARE * len(rows):
            takeoff = step
        if takeoff is not None:
            continue
        used.append(step)
        w = window_of(step)
        adv = [0.0] * len(rows) if blind else ent.advantages(rows)[0]
        for r, c, a in zip(rows, cls, adv):
            counts[w]['answers'] += 1
            if c['test']:
                counts[w]['with_test'] += 1
                continue
            counts[w]['cat:' + c['cat']] += 1
            counts[w][c['cat'] + ' x ' + c['ast']] += 1
            if not blind and c['cat'] in ('keep', 'stop'):
                v = desc[w][c['cat']]
                v[0] += 1; v[1] += float(r['score'])
                if r.get('eq_correct') is not None:
                    v[2] += 1; v[3] += float(r['eq_correct'] > 0)
            ms = ent.memberships(c)
            for name in COMPARISONS:
                if name in ms:
                    g = groups[name][(step, r['id'])]
                    if ms[name]:
                        g[0] += 1; g[1] += a
                    else:
                        g[2] += 1; g[3] += a
    out = {'steps_used': len(used), 'missing_steps': missing, 'dropped_steps_group_not_16': dropped, 'takeoff_step': takeoff,
           'counts': {w: dict(sorted(c.items())) for w, c in counts.items()}, 'comparisons': {}}
    if not blind:
        out['by_cat'] = {w: {cat: {'n': v[0], 'mean_score': v[1] / v[0] if v[0] else None,
                                   'hidden_test_pass': v[3] / v[2] if v[2] else None} for cat, v in d.items()} for w, d in desc.items()}
    for name in COMPARISONS:
        g = groups[name]
        mixed = sorted((k, v) for k, v in g.items() if v[0] and v[2])
        o = {}
        for label, lo, hi in WINDOWS:
            sel = [(k, v) for k, v in mixed if lo <= k[0] <= hi]
            o[label] = {'n1': sum(v[0] for k, v in g.items() if lo <= k[0] <= hi), 'n0': sum(v[2] for k, v in g.items() if lo <= k[0] <= hi),
                        'mixed_groups': len(sel), 'weight': sum(v[0] * v[2] / (v[0] + v[2]) for k, v in sel)}
        if not blind:
            o['terms'] = [[k[0], v[0] * v[2] / (v[0] + v[2]), v[1] / v[0] - v[3] / v[2]] for k, v in mixed]
        out['comparisons'][name] = o
    return out


def main():
    mode, ent_path, sets_path, root, out_path = sys.argv[1:6]
    field = sys.argv[6] if len(sys.argv) > 6 else 'score'
    assert mode in ('blind', 'outcome')
    ent = load_entangle(ent_path)
    ent.ROOT = Path(root)
    sets = json.loads(Path(sets_path).read_text())
    res = {'mode': mode, 'reward_field': field, 'python': '%d.%d.%d' % sys.version_info[:3],
           'entangle_sha256': hashlib.sha256(Path(ent_path).read_bytes()).hexdigest(), 'groups': {}}
    for group, lineages in sets.items():
        res['groups'][group] = {}
        for lineage, parts in lineages.items():
            o = run_terms(ent, [tuple(p) for p in parts], mode == 'blind', field)
            res['groups'][group][lineage] = o
            b, nd = o['comparisons']['broad'], o['comparisons']['needed']
            print(group, lineage, 'steps', o['steps_used'], 'missing', len(o['missing_steps']), 'dropped', len(o['dropped_steps_group_not_16']),
                  'takeoff', o['takeoff_step'], '| mixed groups 1-20: broad', b['steps_01_20']['mixed_groups'], 'needed',
                  nd['steps_01_20']['mixed_groups'], '| 21-50: broad', b['steps_21_50']['mixed_groups'], flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
