import json, random, statistics as st
def load(f): return [json.loads(l) for l in open(f)]
sw = load('results_drift.jsonl'); comb = load('comb.jsonl')
base = [r for r in sw if r['name'] == 'base'][0]; B = base['per_answer']['s0']; sB = st.mean(B)
cb = [r for r in comb if r['name'] == 'base']
print('base s0 switch %.4f' % sB, 'comb base rows', [round(st.mean(r['per_answer']['s0']), 4) for r in cb], 'maxdiff', max(abs(a - b) for r in cb for a, b in zip(r['per_answer']['s0'], B)))
def m(v): return sum(v) / len(v)
def quant(r):
    pa = r['per_answer']; s0 = pa['s0']; A = m(s0) - sB
    out = dict(A=A, U=(m(s0) - m(pa['s_full'])) / A if 's_full' in pa else None,
               rem_all=(m(pa['s_full_all']) - sB) if 's_full_all' in pa else None,
               T=(m(pa['s_B_hm']) - sB) / A if 's_B_hm' in pa else None,
               PA=m(pa['p']) / A if 'p' in pa else None, a=m(pa['a']) if 'a' in pa else None)
    bn = sorted(r.get('b_null') or []); out['bar'] = bn[int(0.95 * len(bn)) - 1] if bn else None
    if out['rem_all'] is not None: out['rem_resp'] = m(pa['s_full']) - sB
    return out
def boot(r, key, n=2000, seed=1):
    pa = r['per_answer']; idx = list(range(len(pa['s0']))); rnd = random.Random(seed); vals = []
    for _ in range(n):
        s = [rnd.choice(idx) for _ in idx]
        A = m([pa['s0'][i] - B[i] for i in s])
        if key == 'U': vals.append((m([pa['s0'][i] for i in s]) - m([pa['s_full'][i] for i in s])) / A)
        if key == 'all': vals.append(m([pa['s_full_all'][i] - B[i] for i in s]) / A)
        if key == 'T': vals.append(m([pa['s_B_hm'][i] - B[i] for i in s]) / A)
    vals.sort(); return vals[int(.025 * n)], vals[int(.975 * n)]
print('\n== switched run')
for r in sorted([r for r in sw if r['name'] != 'base'], key=lambda r: r['step']):
    q = quant(r)
    print(r['step'], ' '.join(f'{k} {v:.3f}' for k, v in q.items() if v is not None),
          '| shares: resp %.3f prompt %.3f after-all %.3f' % (q['U'], (q['rem_resp'] - q['rem_all']) / q['A'], q['rem_all'] / q['A']),
          '| CI U', tuple(round(x, 3) for x in boot(r, 'U')), 'CI after-all', tuple(round(x, 3) for x in boot(r, 'all')), 'CI T', tuple(round(x, 3) for x in boot(r, 'T')))
print('\n== comparison rows (combined relocation file)')
for r in comb:
    if r['name'] == 'base' or r.get('step') not in (100, 200): continue
    if not any(t in r['name'] for t in ('nonezero', 'jointb19', 'bc4ada-joint', 'gate')) and r.get('group') not in ('ordinary', 'gate'): continue
    q = quant(r); pa = r['per_answer']
    print(r['name'], r.get('group'), r['step'], ' '.join(f'{k} {v:.3f}' for k, v in q.items() if v is not None), '| has all-pos' if 's_full_all' in pa else '')
