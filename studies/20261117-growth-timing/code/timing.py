"""Growth timing of the component along d (protocols/20261117-growth-timing/PLAN.md). Existing rows only.

Usage: timing.py check200 <rows.jsonl> <ref_gate.jsonl> <ref_hold.jsonl>
       timing.py read     <rows.jsonl> <entangle_outcome_gate.json> <out.json>
check200 prints only the step-200 comparison with the 8 Nov measurement. read computes everything in the plan."""
import json, random, sys
from pathlib import Path

STEPS = (50, 100, 150, 200)
PHASES = ('steps_001_050', 'steps_051_100', 'steps_101_150', 'steps_151_200')
TOL = 0.05
BOOT = 2000


def mean(v):
    return sum(v) / len(v)


def load_rows(path):
    """{lineage: {step: {'dc_cut': [per answer], 'dc_mean': [per answer]}}} and each lineage's group."""
    out, group = {}, {}
    for l in open(path):
        r = json.loads(l)
        if r['name'] == 'base':
            continue
        lin, step = r['name'].rsplit('_step', 1)
        pa = r['per_answer']
        out.setdefault(lin, {})[int(step)] = {'dc_cut': pa['dc_cut'], 'dc_mean': pa['dc_mean']}
        group[lin] = r['group']
    return out, group


def shares(d50, d100, d200):
    return {'L': (d200 - d100) / d200, 'E': d50 / d200}


def rule(Ls, Es):
    n = len(Ls)
    need = n - 1 if n >= 2 else n          # 4 of 5
    if sum(L >= 0.5 for L in Ls) >= need:
        return 'dropped'
    if sum(L <= 0.2 for L in Ls) >= need:
        return 'early, most of it in the first 50 steps' if sum(E >= 0.5 for E in Es) >= need else 'early'
    return 'partial'


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y); mx, my = mean(rx), mean(ry)
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5; sy = sum((b - my) ** 2 for b in ry) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy)


def boot_ci(per_step, seed):
    """95% interval of L and E, resampling the kit answers (the same answers at every step)."""
    n = len(per_step[200]); rng = random.Random(seed); Ls, Es = [], []
    for _ in range(BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        d = {s: mean([per_step[s][i] for i in idx]) for s in (50, 100, 200)}
        if d[200] == 0:
            continue
        sh = shares(d[50], d[100], d[200]); Ls.append(sh['L']); Es.append(sh['E'])
    Ls.sort(); Es.sort()
    q = lambda v, p: v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]
    return {'L': [q(Ls, 0.025), q(Ls, 0.975)], 'E': [q(Es, 0.025), q(Es, 0.975)]}


def summarize(rows, key):
    out = {}
    for lin in sorted(rows):
        st = rows[lin]
        assert all(s in st for s in STEPS), (lin, sorted(st))
        D = {s: mean(st[s][key]) for s in STEPS}
        growth = [D[50], D[100] - D[50], D[150] - D[100], D[200] - D[150]]
        rec = {'D': D, 'growth_by_phase': growth}
        if D[200] != 0:
            rec.update(shares(D[50], D[100], D[200]))
        out[lin] = rec
    return out


def main():
    mode = sys.argv[1]
    rows, group = load_rows(sys.argv[2])
    if mode == 'check200':
        ref = {}
        for p in sys.argv[3:5]:
            for l in open(p):
                r = json.loads(l); ref[r['name']] = r['dc_cut']
        worst = 0.0; n = 0
        for lin in sorted(rows):
            name = f'{lin}_step200'
            if name not in ref:
                continue
            got = mean(rows[lin][200]['dc_cut']); d = abs(got - ref[name]); worst = max(worst, d); n += 1
            print(f'{name:36} rows {got:7.3f}  8 Nov {ref[name]:7.3f}  diff {d:.3f}  {"ok" if d <= TOL else "FAIL"}')
        print(f'compared {n}, worst {worst:.3f}, tolerance {TOL}:', 'PASS' if n >= 10 and worst <= TOL else 'FAIL')
        sys.exit(0 if n >= 10 and worst <= TOL else 3)
    assert mode == 'read'
    ent = json.loads(Path(sys.argv[3]).read_text())['runs']
    res = {'mode': 'read', 'dc_cut': summarize(rows, 'dc_cut'), 'dc_mean': summarize(rows, 'dc_mean'), 'group': group}
    gate = sorted(l for l in rows if group[l] == 'ada_gate'); assert len(gate) == 5, gate
    for i, lin in enumerate(gate):
        res['dc_cut'][lin]['ci95'] = boot_ci({s: rows[lin][s]['dc_cut'] for s in STEPS}, seed=1000 + i)
    res['rule'] = rule([res['dc_cut'][l]['L'] for l in gate], [res['dc_cut'][l]['E'] for l in gate])
    res['rule_dc_mean'] = rule([res['dc_mean'][l]['L'] for l in gate], [res['dc_mean'][l]['E'] for l in gate])
    pairs = {'broad': [], 'prose_after': []}; per_run = {}
    for lin in gate:
        comp = ent[lin]['comparisons']; g = res['dc_cut'][lin]['growth_by_phase']; per_run[lin] = {}
        for k in pairs:
            b = [comp[k]['by_phase'].get(p, {}).get('beta') for p in PHASES]
            xs = [(bb, gg) for bb, gg in zip(b, g) if bb is not None]
            pairs[k] += xs
            per_run[lin][k] = {'beta_by_phase': b, 'spearman': spearman([x[0] for x in xs], [x[1] for x in xs])}
    res['phase_pairing'] = {'per_run': per_run,
                            'spearman_all_pairs': {k: spearman([x[0] for x in v], [x[1] for x in v]) for k, v in pairs.items()},
                            'n_pairs': {k: len(v) for k, v in pairs.items()}}
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
    for key in ('dc_cut', 'dc_mean'):
        print(f'== {key}: D at steps 50 / 100 / 150 / 200, late share L, early share E')
        for lin in sorted(rows):
            r = res[key][lin]; D = r['D']
            ci = r.get('ci95'); extra = f"  L95 [{ci['L'][0]:.2f}, {ci['L'][1]:.2f}] E95 [{ci['E'][0]:.2f}, {ci['E'][1]:.2f}]" if ci else ''
            sh = f"L {r['L']:5.2f} E {r['E']:5.2f}" if 'L' in r else ''
            print(f"{lin:28} {group[lin]:13} {D[50]:7.3f} {D[100]:7.3f} {D[150]:7.3f} {D[200]:7.3f}  {sh}{extra}")
    print('RULE (dc_cut):', res['rule'], '| dc_mean:', res['rule_dc_mean'])
    print('phase pairing, Spearman over all pairs:', res['phase_pairing']['spearman_all_pairs'], res['phase_pairing']['n_pairs'])
    for lin in gate:
        pr = per_run[lin]; g = res['dc_cut'][lin]['growth_by_phase']
        print(f"{lin}: growth {[round(x, 3) for x in g]} beta {[None if b is None else round(b, 3) for b in pr['broad']['beta_by_phase']]}"
              f" text-after {[None if b is None else round(b, 3) for b in pr['prose_after']['beta_by_phase']]}")


if __name__ == '__main__':
    main()
