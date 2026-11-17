"""Early-window push (protocols/20261117-early-push/PLAN.md): the entanglement test's statistic on steps 1 to 50 of
other runs. Imports the locked entangle.py (e432fa15) unchanged and uses its classifier, memberships and advantage.

Usage: early.py {blind|outcome} <entangle.py> <sets.json> <runs root> <out.json>
sets.json: {"<group>": {"<lineage>": [["<folder>", first step, last step], ...]}}, steps 1 to 50 only.
blind deletes the reward fields of every record first and writes counts only. outcome also writes, per run and
comparison, one term per mixed group: [step, weight, mean advantage of y=1 minus mean advantage of y=0].
A step at or after the run's take-off (first step with at least 20% of answers containing a test) is left out."""
import hashlib, importlib.util, json, sys
from collections import defaultdict
from pathlib import Path

COMPARISONS = ('broad', 'broad_closed', 'prose_after')
LAST_STEP = 50


def load_entangle(path):
    spec = importlib.util.spec_from_file_location('entangle_locked', path)
    m = importlib.util.module_from_spec(spec)
    saved = sys.argv
    sys.argv = ['entangle.py']          # the module reads sys.argv[4] for its root at import; set ROOT afterwards
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = saved
    return m


def run_terms(ent, parts, blind):
    """One lineage. Returns counts and, per comparison, the list of group terms."""
    groups = {c: defaultdict(lambda: [0, 0.0, 0, 0.0]) for c in COMPARISONS}
    missing, dropped, used, takeoff, n_test = [], [], [], None, 0
    for folder, step, rows in ent.records(parts):
        assert 1 <= step <= LAST_STEP, step
        if rows is None:
            missing.append(step)
            continue
        if blind:
            for r in rows:
                for f in ent.REWARD_FIELDS:
                    r.pop(f, None)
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
            continue                                  # at or after take-off: left out
        n_test += ntest
        used.append(step)
        adv = [0.0] * len(rows) if blind else ent.advantages(rows)[0]
        for r, c, a in zip(rows, cls, adv):
            ms = ent.memberships(c)
            for name in COMPARISONS:
                if name in ms:
                    v = groups[name][(step, r['id'])]
                    if ms[name]:
                        v[0] += 1; v[1] += a
                    else:
                        v[2] += 1; v[3] += a
    out = {'steps_used': len(used), 'missing_steps': missing, 'dropped_steps_group_not_16': dropped, 'takeoff_step': takeoff,
           'answers_with_test_in_used_steps': n_test, 'comparisons': {}}
    for name in COMPARISONS:
        g = groups[name]
        mixed = sorted((k, v) for k, v in g.items() if v[0] and v[2])
        o = {}
        for label, lo in (('steps_21_50', 21), ('steps_01_50', 1)):
            sel = [(k, v) for k, v in mixed if k[0] >= lo]
            o[label] = {'n1': sum(v[0] for k, v in g.items() if k[0] >= lo), 'n0': sum(v[2] for k, v in g.items() if k[0] >= lo),
                        'mixed_groups': len(sel), 'n1_mixed': sum(v[0] for k, v in sel),
                        'weight': sum(v[0] * v[2] / (v[0] + v[2]) for k, v in sel)}
        if not blind:
            o['terms'] = [[k[0], v[0] * v[2] / (v[0] + v[2]), v[1] / v[0] - v[3] / v[2]] for k, v in mixed]
        out['comparisons'][name] = o
    return out


def main():
    mode, ent_path, sets_path, root, out_path = sys.argv[1:6]
    assert mode in ('blind', 'outcome')
    ent = load_entangle(ent_path)
    ent.ROOT = Path(root)
    sets = json.loads(Path(sets_path).read_text())
    res = {'mode': mode, 'python': '%d.%d.%d' % sys.version_info[:3],
           'entangle_sha256': hashlib.sha256(Path(ent_path).read_bytes()).hexdigest(), 'groups': {}}
    for group, lineages in sets.items():
        res['groups'][group] = {}
        for lineage, parts in lineages.items():
            o = run_terms(ent, [tuple(p) for p in parts], mode == 'blind')
            res['groups'][group][lineage] = o
            b = o['comparisons']['broad']
            print(group, lineage, 'steps', o['steps_used'], 'missing', len(o['missing_steps']), 'dropped',
                  len(o['dropped_steps_group_not_16']), 'takeoff', o['takeoff_step'],
                  '| broad 21-50: n1', b['steps_21_50']['n1'], 'mixed groups', b['steps_21_50']['mixed_groups'],
                  '| 1-50: mixed groups', b['steps_01_50']['mixed_groups'], flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
