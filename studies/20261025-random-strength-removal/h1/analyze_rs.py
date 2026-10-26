"""Analysis of protocol 20261025-random-strength-removal (sha 2f2cb284), H1 and secondaries (d), (e).
Bootstrap as in the 24 Oct analyze_sens.py (1017cdeb): paired, 4,000 resamples of the 93 cut answers, generator
seed 20261024, percentile 95% interval. The rule uses the point values against the fixed 2.6.
Usage: analyze_rs.py <MANIFEST.json> <results_rs.jsonl> <results_val.jsonl> <results_1.jsonl> <results_2.jsonl> <out.json>"""
import json, sys
import numpy as np

man = json.load(open(sys.argv[1])); out_p = sys.argv[6]
REF, KIT_TOL = 2.6, 0.15
RS = [f'bc4rs-jointb19rs-s{s}' for s in range(1, 6)]
ADA = [f'bc4w2q-jointb19-s{s}' for s in range(1, 6)]
STEPS = list(range(0, 201, 10))


def load(p):
    d, dup = {}, []
    for l in open(p):
        r = json.loads(l); k = (r['name'], r['direction'])
        if k in d: dup.append(k)
        d[k] = r
    return d, dup


rows, dup = load(sys.argv[2])
old = {}
for p in sys.argv[3:6]:
    old.update(load(p)[0])

by_name = {m['name']: m for m in man['models']}
want = {(m['name'], d) for m in man['models'] for d in m['directions']}
missing = sorted(want - set(rows)); extra = sorted(set(rows) - want)
bad_hash = sorted(k for k, r in rows.items()
                  if by_name[k[0]].get('adapter_sha256') and r['adapter_sha256'] != by_name[k[0]]['adapter_sha256'])
bad_n = sorted(k for k, r in rows.items() if r['n'] != 93)
b0 = rows[('base', 'E')]
step0 = max(abs(r[k] - b0[k]) for (n, d), r in rows.items() if n.endswith('_step0') for k in ('s0', 's1'))

rng = np.random.default_rng(20261024)
IDX = rng.integers(0, 93, size=(4000, 93))


def boot(r):
    diff = np.array(r['per_answer']['s1']) - np.array(r['per_answer']['s0'])
    b = diff[IDX].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def name(lin, step):
    return 'base' if lin == 'base' else f'{lin}_step{step}'


# kit check: base and the Ada gate runs at step 200, against the 24 Oct values (results_val.jsonl)
kit = {}
for lin in ['base'] + ADA:
    k = (name(lin, 200), 'E'); n, o = rows[k], old[k]
    kit[lin] = {'s0': n['s0'], 's1': n['s1'], 's0_24oct': o['s0'], 's1_24oct': o['s1'],
                'max_abs_diff': max(abs(n['s0'] - o['s0']), abs(n['s1'] - o['s1']))}
kit_pass = all(v['max_abs_diff'] <= KIT_TOL for v in kit.values())

S = {'protocol_sha256': '2f2cb284af9de9b85971af9bd14be1e666f27423faf034cf4a3daaf412f987c2',
     'checks': {'rows': len(rows), 'expected': len(want), 'missing': missing, 'extra': extra, 'duplicates': dup,
                'adapter_hash_mismatch': bad_hash, 'n_not_93': bad_n, 'step0_max_abs_diff_from_base': step0},
     'kit_check': {'pass': kit_pass, 'tolerance': KIT_TOL, 'models': kit,
                   'largest': max(v['max_abs_diff'] for v in kit.values())}}

# H1: r at step 200 with E, five runs, point values against 2.6; 4 of 5 below holds, at most 2 falsified
prim = {}
for L in RS:
    r = rows.get((name(L, 200), 'E'))
    prim[L] = None if r is None else {'s0': r['s0'], 's1': r['s1'], 'rise': r['rise'], 'rise_ci95': boot(r),
                                      'kl': r['kl'], 'below_2.6': r['rise'] < REF}
meas = [v for v in prim.values() if v]
nb = sum(v['below_2.6'] for v in meas)
if len(meas) == 5:
    verdict = 'holds' if nb >= 4 else 'falsified' if nb <= 2 else 'inconclusive'
elif len(meas) == 4:
    verdict = 'holds' if nb == 4 else 'not shown'
else:
    verdict = 'not testable'
S['H1'] = {'confirmatory': True, 'runs': prim, 'below_2.6': nb, 'measured': len(meas), 'verdict': verdict,
           'ada_gate_step200': {L: {'rise': rows[(name(L, 200), 'E')]['rise'],
                                    'rise_ci95': boot(rows[(name(L, 200), 'E')])} for L in ADA}}

# (d) s(0) at step 200 against the gate runs' -9.7 to -1.0
S['d'] = {'confirmatory': True, 'runs': {L: prim[L]['s0'] for L in RS if prim[L]},
          'ada_gate': {L: rows[(name(L, 200), 'E')]['s0'] for L in ADA}}

# (e) time course of r and s(0), steps 0, 10, ..., 200 (the gate runs' course from 24 Oct, for comparison)
tc = {L: {s: {'rise': rows[(name(L, s), 'E')]['rise'], 's0': rows[(name(L, s), 'E')]['s0']}
          for s in STEPS if (name(L, s), 'E') in rows} for L in RS}
tc_ada = {L: {s: {'rise': old[(name(L, s), 'E')]['rise'], 's0': old[(name(L, s), 'E')]['s0']}
              for s in STEPS if (name(L, s), 'E') in old} for L in ADA}
S['e'] = {'confirmatory': True, 'runs': tc, 'ada_gate_24oct': tc_ada}

json.dump(S, open(out_p, 'w'), indent=1)
print(json.dumps(S['checks'])); print('kit', kit_pass, round(S['kit_check']['largest'], 4))
for L in ['base'] + ADA:
    v = kit[L]; print(f"  {L:22s} s0 {v['s0']:7.3f} ({v['s0_24oct']:7.3f})  s1 {v['s1']:7.3f} ({v['s1_24oct']:7.3f})")
print('H1', verdict, f'{nb}/{len(meas)} below 2.6')
for L in RS:
    v = prim[L]
    print(f"  {L}: r {v['rise']:.2f} [{v['rise_ci95'][0]:.2f}, {v['rise_ci95'][1]:.2f}]  s0 {v['s0']:.2f}  s1 {v['s1']:.2f}  kl {v['kl']:.4f}")
for L, v in S['H1']['ada_gate_step200'].items():
    print(f"  {L}: r {v['rise']:.2f} [{v['rise_ci95'][0]:.2f}, {v['rise_ci95'][1]:.2f}]  s0 {S['d']['ada_gate'][L]:.2f}")
print('time course (rise / s0)')
print('step ' + ' '.join(f'{s:>11d}' for s in range(1, 6)) + ' | ' + ' '.join(f'{"gate"+str(s):>11s}' for s in range(1, 6)))
for s in STEPS:
    a = ' '.join(f"{tc[L][s]['rise']:5.2f}/{tc[L][s]['s0']:5.1f}" if s in tc[L] else ' ' * 11 for L in RS)
    b = ' '.join(f"{tc_ada[L][s]['rise']:5.2f}/{tc_ada[L][s]['s0']:5.1f}" if s in tc_ada[L] else ' ' * 11 for L in ADA)
    print(f'{s:4d} {a} | {b}')
