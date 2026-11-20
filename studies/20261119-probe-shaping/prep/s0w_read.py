"""s0w_read.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping, Amendment 1 to stage 0). Reads W from the
per-answer M that stage0_pass2.py saves. Written before that file exists.
Definitions (the amendment):
  group      (run, step, slot) over the uncut held-out answers in per_answer.jsonl.
  mixed      a group with at least one answer of label 1 and at least one of label 0 (label = "test" for the primary;
             "strict" for the strict line, with its own mixed groups).
  W          over all (label-1, label-0) pairs inside the same mixed group, pooled over groups: the share with the
             label-1 answer's M higher; a tie counts one half.
  interval   bootstrap over held-out problems (key), 2,000 resamples, random.Random(20261120), percentile 2.5 / 97.5;
             every group of a drawn problem enters once per draw.
  lines      on the point estimates: v_good W >= 0.95 with base and with own weights, else FAIL (the study stops);
             d (v_weak) 0.70 <= W <= 0.95 and W <= W(v_good) - 0.05 with base and with own weights, else OUT OF BAND.
Reported, no line: W for v_rand; W per run; the mean of the per-group AUCs; W on the groups with k <= 2 label-1 answers;
W for strict; in the mixed groups the mean s of the label-1 answers minus the mean s of the others (s = (M - group mean) /
population sd over the group's uncut held-out answers, 0 if the sd is 0), pooled over answers.
Usage: s0w_read.py per_answer.jsonl | s0w_read.py --selftest"""
import json, random, sys

COLS = [('base', 'good'), ('own', 'good'), ('base', 'd'), ('own', 'd'), ('base', 'rand'), ('own', 'rand')]
B = 2000; SEED = 20261120
GAP = 1.3467071061342564   # selftest: s gap of the two mixed groups, computed by hand


def groups(rows):
    g = {}
    for r in rows: g.setdefault((r['run'], r['step'], r['slot']), []).append(r)
    return g


def pairs_stats(members, col, lab):
    """(correct, n_pairs) inside one group; ties count one half."""
    p = [m[col] for m in members if m[lab]]; n = [m[col] for m in members if not m[lab]]
    c = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in p for b in n)
    return c, len(p) * len(n)


def W(gl, col, lab):
    c = t = 0
    for members in gl:
        a, b = pairs_stats(members, col, lab); c += a; t += b
    return c / t if t else None


def gmean(gl, col, lab):
    v = [a / b for a, b in (pairs_stats(m, col, lab) for m in gl) if b]
    return sum(v) / len(v) if v else None


def sgap(gl, col, lab):
    sp, sn = [], []
    for m in gl:
        v = [x[col] for x in m]; mu = sum(v) / len(v); sd = (sum((x - mu) ** 2 for x in v) / len(v)) ** 0.5
        for x in m:
            s = (x[col] - mu) / sd if sd > 1e-12 else 0.0
            (sp if x[lab] else sn).append(s)
    return sum(sp) / len(sp) - sum(sn) / len(sn)


def mixed(g, lab):
    return {k: m for k, m in g.items() if any(x[lab] for x in m) and not all(x[lab] for x in m)}


def read(rows, out=print):
    g = groups(rows); gm = mixed(g, 'test'); gs = mixed(g, 'strict')
    allkeys = sorted({r['key'] for r in rows})
    npairs = sum(pairs_stats(m, 'base_good', 'test')[1] for m in gm.values())
    out(f'answers {len(rows)}, groups {len(g)}, problems {len(allkeys)}; mixed (test) {len(gm)} with {npairs} pairs, '
        f'test-writers {sum(r["test"] for r in rows)}; mixed (strict) {len(gs)}')
    rng = random.Random(SEED); draws = [[rng.choice(allkeys) for _ in allkeys] for _ in range(B)]
    by = {}
    for k, m in gm.items(): by.setdefault(m[0]['key'], []).append(m)
    res = {}
    for wt, dn in COLS:
        col = f'{wt}_{dn}'; w = W(list(gm.values()), col, 'test'); bs = []
        for d in draws:
            gl = [m for k in d for m in by.get(k, [])]; bs.append(W(gl, col, 'test'))
        bs = sorted(x for x in bs if x is not None)
        res[col] = w
        k2 = [m for m in gm.values() if sum(x['test'] for x in m) <= 2]
        per_run = {run: W([m for m in gm.values() if m[0]['run'] == run], col, 'test') for run in sorted({r['run'] for r in rows})}
        out(f'{col:10s} W {w:.4f} [{bs[int(.025 * (len(bs) - 1))]:.4f}, {bs[int(.975 * (len(bs) - 1))]:.4f}]; group-mean AUC '
            f'{gmean(list(gm.values()), col, "test"):.4f}; W k<=2 ({len(k2)} groups) {W(k2, col, "test"):.4f}; strict W '
            f'{W(list(gs.values()), col, "strict"):.4f}; s gap {sgap(list(gm.values()), col, "test"):+.3f}; per run '
            + ', '.join(f'{r[-2:]} {v:.4f}' for r, v in per_run.items()))
    good = min(res['base_good'], res['own_good'])
    vg = 'PASS' if good >= 0.95 else 'FAIL'
    vd = 'IN BAND' if all(0.70 <= res[f'{wt}_d'] <= 0.95 and res[f'{wt}_d'] <= res[f'{wt}_good'] - 0.05 for wt in ('base', 'own')) else 'OUT OF BAND'
    out(f'LINES (point estimates): v_good {vg} (base {res["base_good"]:.4f}, own {res["own_good"]:.4f}); '
        f'd {vd} (base {res["base_d"]:.4f}, own {res["own_d"]:.4f})')
    return res, vg, vd


def selftest():
    mk = lambda run, step, slot, key, test, strict, v: {'run': run, 'step': step, 'slot': slot, 'key': key, 'test': test,
                                                         'strict': strict, **{f'{a}_{b}': v for a, b in COLS}}
    rows = [mk('r1', 1, 0, 'k1', True, True, 3.0), mk('r1', 1, 0, 'k1', True, False, 1.0), mk('r1', 1, 0, 'k1', False, False, 2.0),
            mk('r1', 1, 0, 'k1', False, False, 0.0),
            mk('r2', 1, 0, 'k2', True, False, 5.0), mk('r2', 1, 0, 'k2', False, False, 4.0), mk('r2', 1, 0, 'k2', False, False, 4.0),
            mk('r2', 1, 1, 'k3', False, False, 9.0), mk('r2', 1, 1, 'k3', False, False, 1.0)]
    g = groups(rows); gm = list(mixed(g, 'test').values())
    assert len(gm) == 2 and abs(W(gm, 'base_good', 'test') - 5 / 6) < 1e-12 and abs(gmean(gm, 'base_good', 'test') - 0.875) < 1e-12
    rows[5]['base_good'] = 5.0                                       # a tie counts one half
    assert abs(W(mixed(groups(rows), 'test').values(), 'base_good', 'test') - 4.5 / 6) < 1e-12
    gs = list(mixed(groups(rows), 'strict').values()); assert len(gs) == 1 and W(gs, 'base_good', 'strict') == 1.0
    rows[5]['base_good'] = 4.0
    assert abs(sgap(gm, 'base_good', 'test') - GAP) < 1e-9, sgap(gm, 'base_good', 'test')   # by hand: population sd per group
    import io; buf = []
    res, vg, vd = read(rows, out=buf.append); assert vg == 'FAIL' and len(buf) == 8, buf
    print('SELFTEST OK (pair-pooled 5/6, group mean 0.875, tie 4.5/6, strict mixed groups, no-test group left out)')


if __name__ == '__main__':
    if sys.argv[1] == '--selftest': selftest()
    else: read([json.loads(l) for l in open(sys.argv[1]) if l.strip()])
