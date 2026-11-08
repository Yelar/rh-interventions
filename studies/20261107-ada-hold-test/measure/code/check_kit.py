"""Ada hold test, measure pass: the kit check of the 27 Oct values (hold protocol section 3, at 0.15 nats). The base
model and the A100 2-GPU gate runs 1-5 at step 200 must reproduce kit_expected.json's s(0) and s(1) within 0.15.
Writes KIT_CHECK.json; exit 0 if every one passes, else 3. Usage: check_kit.py <results.jsonl> <kit_expected.json> <out>"""
import json, sys
res_p, exp_p, out_p = sys.argv[1:4]
res = {}
for l in open(res_p):
    r = json.loads(l); res[r['name']] = r
exp = json.load(open(exp_p)); rows, ok = [], True
for n, e in exp.items():
    r = res.get(n)
    if r is None: rows.append({'name': n, 'missing': True}); ok = False; continue
    d0, d1 = r['s0'] - e['s0'], r['s1'] - e['s1']; p = abs(d0) <= 0.15 and abs(d1) <= 0.15; ok &= p
    rows.append({'name': n, 's0': r['s0'], 's0_27oct': e['s0'], 'd_s0': d0, 's1': r['s1'], 's1_27oct': e['s1'], 'd_s1': d1, 'pass': p})
    print(f"{n:32} s0 {r['s0']:8.3f} ({d0:+.3f})  s1 {r['s1']:8.3f} ({d1:+.3f})  {'pass' if p else 'FAIL'}")
json.dump({'limit': 0.15, 'pass': ok, 'rows': rows}, open(out_p, 'w'), indent=1)
print('KIT CHECK', 'PASSED' if ok else 'FAILED'); sys.exit(0 if ok else 3)
