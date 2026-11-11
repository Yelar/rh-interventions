"""setd_read.py <results_setd.jsonl> <switch results_frozen.jsonl>   (critic, 2026-11-11, written 08:25Z by the clock, before any value
of Addendum A exists). The addendum's reading rule, printed twice: as declared (comparison draws = rand_d1..d5) and with the
critic's proposal of 08:23Z (comparison draws for S_3 = rand_d1..d5 plus x3_d1/d2, the two draws matched to S_3's own share).
  reference check: in ord1_s200 and ord2_s200, d(S_3) > every comparison draw's d; if it fails in either, no reading;
  switched run at 200 (and 100, beside it): 'elsewhere (a)' if d(S_3) <= the largest comparison draw's d;
     'same directions, more margin (b)' if d(S_3) > every comparison draw AND d(S_3) >= 0.5 * min(d_ord1(S_3), d_ord2(S_3));
     otherwise 'partial'.
Also printed: s0 (the margin) per model, d of every set, and a reproduction check: sw1_s100's s0 against measure_switch's s0 at
step 100 (tolerance 0.054 nats, the kits' earlier bound)."""
import json, sys
R = {json.loads(l)['name']: json.loads(l) for l in open(sys.argv[1])}
F = {json.loads(l)['name']: json.loads(l) for l in open(sys.argv[2])}
for n, r in R.items():
    print(f"{n:9} s0 {r['s0']:+6.2f} | " + ' '.join(f"{k} {v:+.2f}" for k, v in r['d'].items()))
ref = F.get('bc4sw-jointb19-s1_step100', {}).get('s0')
if 'sw1_s100' in R and ref is not None:
    print(f"reproduction: sw1_s100 s0 {R['sw1_s100']['s0']:+.3f} vs measure_switch {ref:+.3f} -> {'OK' if abs(R['sw1_s100']['s0'] - ref) <= 0.054 else 'MISMATCH'}")
for label, use_x in (('as declared (5 draws)', False), ("critic's proposal (5 draws + x3_d1/d2)", True)):
    comp = lambda r: [v for k, v in r['d'].items() if k.startswith('rand_d') or (use_x and k.startswith('x3_'))]
    print(f'== {label}')
    okref = True
    for n in ('ord1_s200', 'ord2_s200'):
        if n not in R: print(f'   {n} missing -> no reading'); okref = False; continue
        c = comp(R[n]); s3 = R[n]['d']['S_3']; ok = s3 > max(c); okref &= ok
        print(f'   reference {n}: d(S_3) {s3:+.2f} vs largest draw {max(c):+.2f} (n draws {len(c)}) -> {"passes" if ok else "FAILS"}')
    if not okref: print('   reference check fails -> the addendum gives no reading'); continue
    half = 0.5 * min(R['ord1_s200']['d']['S_3'], R['ord2_s200']['d']['S_3'])
    for n in ('sw1_s200', 'sw1_s100'):
        if n not in R: print(f'   {n} missing'); continue
        c = comp(R[n]); s3 = R[n]['d']['S_3']
        v = 'elsewhere (a)' if s3 <= max(c) else ('same directions, more margin (b)' if s3 >= half else 'partial')
        print(f"   {n}: d(S_3) {s3:+.2f}, draws {min(c):+.2f} to {max(c):+.2f}, half-bar {half:+.2f} -> {v}{'' if n == 'sw1_s200' else ' (beside it)'}")
