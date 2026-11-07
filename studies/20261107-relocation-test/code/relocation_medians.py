"""Relocation test (protocol 20261107-relocation-test), section 4: median U by arm at step 200, H-R1 and H-R2.
Written and tested on synthetic rows before any real row was read. Pure Python; reuses the drift map's pinned
analyze_drift.py (sha256 ab2a6dfd...) for the per-model quantities, so U, A and T mean exactly what they meant there.

Usage: relocation_medians.py <results_drift.jsonl> <arms.json> <out.json> [--lost NAME,NAME,...]
arms.json: {model name: "gate" | "hold" | "ordinary"} for the step-200 adapters bound in the run manifest.

Reading rule (section 3): unless at least 3 gate, 3 hold and 3 ordinary step-200 models are present (measured, full
profile), or the missing ones are named with --lost, the script prints only the counts and exits 3, before any value
is computed. A model with A under 1 nat has U undefined and is listed, not used.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '20261106-drift-map' / 'code'))
from analyze_drift import Model, median, A_FLOOR  # noqa: E402

ARMS = ('gate', 'hold', 'ordinary')
NEED = 3


def verdicts(med, n):
    out = {}
    if n['gate'] >= NEED and n['ordinary'] >= NEED:
        d = round(med['ordinary'] - med['gate'], 12)   # rounding so that a value on a boundary is judged as written
        out['H-R1'] = {'difference_ordinary_minus_gate': d,
                       'verdict': 'holds' if d >= 0.2 else 'falsified' if d < 0.1 else 'inconclusive'}
    else:
        out['H-R1'] = {'verdict': 'not testable', 'n': {a: n[a] for a in ('gate', 'ordinary')}}
    if n['gate'] >= NEED and n['hold'] >= NEED:
        d = round(med['hold'] - med['gate'], 12)
        out['H-R2'] = {'difference_hold_minus_gate': d, 'verdict': 'holds' if d <= 0 else 'falsified'}
    else:
        out['H-R2'] = {'verdict': 'not testable', 'n': {a: n[a] for a in ('gate', 'hold')}}
    return out


def analyze(rows, arms, lost=()):
    by = {r['name']: r for r in rows}
    if 'base' not in by:
        raise SystemExit('STOP: no base row')
    unknown = sorted(set(lost) - set(arms))
    if unknown:
        raise SystemExit(f'STOP: --lost names not in arms.json: {unknown}')
    present = {a: [m for m, x in arms.items() if x == a and m in by and by[m].get('profile') == 'full' and by[m].get('step') == 200]
               for a in ARMS}
    missing = sorted(m for m in arms if m not in sum(present.values(), []))
    undeclared = [m for m in missing if m not in lost]
    counts = {a: len(v) for a, v in present.items()}
    if any(counts[a] < NEED for a in ARMS) and undeclared:
        print('READING RULE: fewer than 3 step-200 models in an arm and the missing ones are not declared lost; nothing read.')
        print('counts', counts, 'missing', missing)
        sys.exit(3)
    s0_B = by['base']['per_answer']['s0']
    per, undefined = {}, []
    for a in ARMS:
        for name in sorted(present[a]):
            m = Model(by[name], s0_B)
            ok = m.A is not None and m.A >= A_FLOOR
            per[name] = {'arm': a, 'A': m.A, 'U': m.U if ok else None, 'T': m.T if ok else None}
            if not ok:
                undefined.append(name)
    used = {a: [per[n]['U'] for n in sorted(present[a]) if per[n]['U'] is not None] for a in ARMS}
    n = {a: len(v) for a, v in used.items()}
    med = {a: median(v) for a, v in used.items()}
    S = {'n_with_U': n, 'median_U': med,
         'median_T': {a: median([per[x]['T'] for x in present[a] if per[x]['T'] is not None]) for a in ARMS},
         'median_A': {a: median([per[x]['A'] for x in present[a]]) for a in ARMS},
         'per_model': per, 'U_undefined_A_under_1': undefined, 'missing': missing, 'declared_lost': sorted(lost)}
    S.update(verdicts(med, n))
    return S


def main():
    res_p, arms_p, out_p = sys.argv[1:4]
    lost = sys.argv[sys.argv.index('--lost') + 1].split(',') if '--lost' in sys.argv else []
    rows = [json.loads(l) for l in open(res_p)]
    S = analyze(rows, json.load(open(arms_p)), lost)
    Path(out_p).write_text(json.dumps(S, indent=1, sort_keys=True))
    print('n with U', S['n_with_U'], 'median U', S['median_U'])
    print('H-R1', S['H-R1']); print('H-R2', S['H-R2'])


if __name__ == '__main__':
    main()
