"""Growth by 10 steps: analysis (protocols/20261117-growth-by-10/PLAN.md).

Usage: analyze_growth10.py check <results_growth10.jsonl> <relocation rows jsonl> <8 Nov results_gate.jsonl>
       analyze_growth10.py read  <results_growth10.jsonl> <relocation rows jsonl> <8 Nov results_gate.jsonl> <out.json>
check compares only values that are already known (steps 50, 100, 200) and prints the size of the differences.
read refuses to run unless check passes."""
import json, random, sys
from pathlib import Path

STEPS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200)
TOL = 0.05
BOOT = 2000
# share of the optimizer's momentum (beta1 = 0.9) that comes from steps up to 20, averaged over steps 21-30, 31-40, 41-50
MOM = (0.586, 0.204, 0.071)


def mean(v):
    return sum(v) / len(v)


def load(path):
    D, C, PA = {}, {}, {}
    for l in open(path):
        r = json.loads(l)
        if r['name'] == 'base':
            continue
        lin, step = r['name'].rsplit('_step', 1)
        D[(lin, int(step))] = r['dc_cut']; C[(lin, int(step))] = r['C']; PA[(lin, int(step))] = r['per_answer']['dc_cut']
    return D, C, PA


def check(D, reloc_path, nov8_path):
    ref = {}
    for l in open(reloc_path):
        r = json.loads(l)
        if r['name'] != 'base' and 'ada_gate' == r.get('group'):
            ref[('rows', r['name'])] = mean(r['per_answer']['dc_cut'])
    for l in open(nov8_path):
        r = json.loads(l)
        if r['name'].startswith('bc4ada-jointb19-s'):
            ref[('8nov', r['name'])] = r['dc_cut']
    worst, n = 0.0, 0
    for (src, name), v in sorted(ref.items()):
        lin, step = name.rsplit('_step', 1)
        if (lin, int(step)) not in D:
            continue
        d = abs(D[(lin, int(step))] - v); worst = max(worst, d); n += 1
        print(f'{src:5} {name:32} diff {d:.3f} {"ok" if d <= TOL else "FAIL"}')
    ok = n >= 20 and worst <= TOL
    print(f'compared {n}, worst {worst:.3f}, tolerance {TOL}:', 'PASS' if ok else 'FAIL')
    return ok


def measures(d):
    """d: {step: component} of one run."""
    est = d[20] + MOM[0] * (d[30] - d[20]) + MOM[1] * (d[40] - d[30]) + MOM[2] * (d[50] - d[40])
    # tail prediction: if the push stops after step 20, momentum adds about 9 more steps at the step-20 rate
    tail = d[20] + 0.9 * (d[20] - d[10])
    return {'R10': d[10] / d[200], 'R20': d[20] / d[200], 'R30': d[30] / d[200], 'R40': d[40] / d[200], 'R50': d[50] / d[200],
            'momentum_weighted_share': est / d[200], 'tail_prediction_share': tail / d[200]}


def rule(r40):
    n = len(r40); need = n - 1 if n >= 2 else n
    if sum(x < 0.5 for x in r40) >= need:
        return 'the direct route cannot be the main cause'
    if sum(x >= 0.5 for x in r40) >= need:
        return 'the direct route is possible as the main cause'
    return 'mixed'


def main():
    mode, res_path, reloc_path, nov8_path = sys.argv[1:5]
    D, C, PA = load(res_path)
    lins = sorted({k[0] for k in D})
    assert len(lins) == 5 and all((l, s) in D for l in lins for s in STEPS), (lins, len(D))
    ok = check(D, reloc_path, nov8_path)
    if mode == 'check':
        sys.exit(0 if ok else 3)
    assert mode == 'read' and ok, 'the consistency check failed: nothing is read'
    out = {'runs': {}}
    for i, lin in enumerate(lins):
        d = {s: D[(lin, s)] for s in STEPS}
        m = measures(d); rng = random.Random(500 + i); n = len(PA[(lin, 200)]); bs = []
        for _ in range(BOOT):
            idx = [rng.randrange(n) for _ in range(n)]
            b = mean([PA[(lin, 200)][j] for j in idx])
            if b:
                bs.append(mean([PA[(lin, 40)][j] for j in idx]) / b)
        bs.sort()
        prev, inc = 0.0, {}
        for s in STEPS[:-1]:
            inc[f'{s - 9}-{s}'] = d[s] - prev; prev = d[s]
        out['runs'][lin] = {'D': d, 'C': {s: C[(lin, s)] for s in STEPS}, **m, 'R40_ci95': [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]],
                            'increments': inc, 'largest_increment': max(inc, key=inc.get)}
    out['rule'] = rule([out['runs'][l]['R40'] for l in lins])
    out['rule_on_R30'] = rule([out['runs'][l]['R30'] for l in lins])
    Path(sys.argv[5]).write_text(json.dumps(out, indent=1))
    print('== component D at steps', ' / '.join(str(s) for s in STEPS))
    for lin in lins:
        r = out['runs'][lin]
        print(f"{lin:22} " + ' '.join(f"{r['D'][s]:5.2f}" for s in STEPS) + f"  R20 {r['R20']:.2f} R30 {r['R30']:.2f} R40 {r['R40']:.2f}"
              f" [{r['R40_ci95'][0]:.2f}, {r['R40_ci95'][1]:.2f}] R50 {r['R50']:.2f}  momentum-weighted {r['momentum_weighted_share']:.2f}  tail prediction {r['tail_prediction_share']:.2f}  largest {r['largest_increment']}")
    print('== effect C at the same steps')
    for lin in lins:
        print(f"{lin:22} " + ' '.join(f"{out['runs'][lin]['C'][s]:5.2f}" for s in STEPS))
    print('RULE (R40):', out['rule'], '| on R30:', out['rule_on_R30'])


if __name__ == '__main__':
    main()
