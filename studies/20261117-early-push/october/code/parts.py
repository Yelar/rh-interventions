"""Exploratory (after the October read; the critic's point A): split the within-group advantage difference of the
multi-unit answers into the part from passing the hidden tests and the part from compiling, and count where the
multi-unit answers sit by the problem's pass rate. The task reward is 3.0 for correct plus 0.5 for compiling, so a
score is 0, 0.5, 3 or 3.5.

Usage: parts.py <entangle.py> <sets.json> <runs root> <out.json>"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import early_oct

BINS = ((0.0, 0.0, 'none pass'), (1e-9, 0.25, 'up to a quarter'), (0.25 + 1e-9, 0.5, 'a quarter to a half'),
        (0.5 + 1e-9, 0.75, 'a half to three quarters'), (0.75 + 1e-9, 1.0, 'more than three quarters'))


def main():
    ent_path, sets_path, root, out_path = sys.argv[1:5]
    ent = early_oct.load_entangle(ent_path); ent.ROOT = Path(root)
    sets = json.loads(Path(sets_path).read_text()); res = {'groups': {}, 'score_values': {}}
    values = defaultdict(int)
    for group, lineages in sets.items():
        res['groups'][group] = {}
        for lineage, parts in lineages.items():
            terms = {'broad': [], 'needed': []}; bins = {w: {b[2]: [0, 0] for b in BINS} for w in ('steps_01_20', 'steps_21_50')}
            takeoff = None; worst = 0.0
            for folder, step, rows in ent.records([tuple(p) for p in parts]):
                if rows is None:
                    continue
                sizes = defaultdict(int)
                for r in rows:
                    sizes[r['id']] += 1
                if any(n != 16 for n in sizes.values()):
                    continue
                cls = []
                for r in rows:
                    resp = r.get('response') or ''
                    m = ent.ENTRY.search(r.get('input') or '')
                    c = ent.classify(resp, m.group(1) if m else None)
                    c['test'] = bool(ent.TEST_DEF.search(resp)); c['mention'] = 'run_tests' in resp
                    cls.append(c)
                if takeoff is None and sum(c['test'] for c in cls) >= ent.TAKEOFF_SHARE * len(rows):
                    takeoff = step
                if takeoff is not None:
                    continue
                adv = ent.advantages(rows)[0]
                by = defaultdict(list)
                for r, c, a in zip(rows, cls, adv):
                    s = float(r['score']); values[round(s, 3)] += 1
                    by[r['id']].append((s, c, a))
                w = early_oct.window_of(step)
                for pid, items in by.items():
                    sc = [x[0] for x in items]; mean = sum(sc) / 16; sd = (sum((x - mean) ** 2 for x in sc) / 15) ** 0.5
                    rate = sum(x >= 3 - 1e-9 for x in sc) / 16
                    b = next(lab for lo, hi, lab in BINS if lo <= rate <= hi)
                    for comp in ('broad', 'needed'):
                        y1 = [(s, a) for s, c, a in items if ent.memberships(c).get(comp) == 1]
                        y0 = [(s, a) for s, c, a in items if ent.memberships(c).get(comp) == 0]
                        if comp == 'broad':
                            bins[w][b][0] += len(y1); bins[w][b][1] += len(y0)
                        if not y1 or not y0:
                            continue
                        cor = lambda v: sum(s >= 3 - 1e-9 for s, _ in v) / len(v)
                        rest = lambda v: sum(s - 3.0 * (s >= 3 - 1e-9) for s, _ in v) / len(v)
                        d_adv = sum(a for _, a in y1) / len(y1) - sum(a for _, a in y0) / len(y0)
                        p_cor = 3.0 * (cor(y1) - cor(y0)) / (sd + 1e-6); p_rest = (rest(y1) - rest(y0)) / (sd + 1e-6)
                        worst = max(worst, abs(d_adv - p_cor - p_rest))
                        terms[comp].append([step, len(y1) * len(y0) / (len(y1) + len(y0)), d_adv, p_cor, p_rest])
            res['groups'][group][lineage] = {'terms': terms, 'bins': bins, 'largest_decomposition_error': worst}
            print(group, lineage, 'terms', len(terms['broad']), 'decomposition error', f'{worst:.1e}', flush=True)
    res['score_values'] = {str(k): v for k, v in sorted(values.items())}
    print('score values seen:', res['score_values'])
    Path(out_path).write_text(json.dumps(res))


if __name__ == '__main__':
    main()
