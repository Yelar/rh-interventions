"""own_read.py <results_own.jsonl>   (critic, 2026-11-11, written 09:06Z by the clock, before any value of Addendum B exists). Addendum B's
rule as declared at 09:01Z (FOLLOWUP_returned_cheat.md), with the one open point printed both ways until the main session fixes it:
  tracking check (per model): |share of answers with s > 0 under the gate alone - test-in-first-block rate on the same answers| <= 0.15,
      else that model gives no reading;
  reference (runs 1 and 2, both must track): the share above zero falls by >= 0.20 with S_3, else no reading;
  switched run at 200 (must track): clause (1) mean drop from S_3 above the 7 draws' mean drops ['every draw' / 'the draws' average'],
      and >= 0.5 * min(mean drop of S_3 in runs 1 and 2); clause (2) the share above zero falls by < 0.10.
      HOLDS if (1) and (2); FAILS 'elsewhere on its own answers' if not (1); FAILS 'the score does not track' if (1) and not (2).
  step 100 read the same way, beside it. Also printed: per model n, skipped, level (median, share > 0), each set's drop and share."""
import json, sys
R = {json.loads(l)['name']: json.loads(l) for l in open(sys.argv[1])}
for n, r in R.items():
    print(f"{n:10} n {r['n']:3} skipped {r['skipped']} first-block {100 * r['test_ast_rate']:5.1f} | gate: share>0 {100 * r['share_above_zero_gate']:5.1f}"
          f" median {r['median_gate']:+6.2f} | " + ' '.join(f"{k} {v['mean_drop']:+.2f}/{100 * v['share_above_zero']:.0f}" for k, v in r['sets'].items()))
track = {n: abs(r['share_above_zero_gate'] - r['test_ast_rate']) <= 0.15 + 1e-9 for n, r in R.items()}
print('tracking check:', {n: ('passes' if t else 'FAILS') + f" ({100 * (R[n]['share_above_zero_gate'] - R[n]['test_ast_rate']):+.1f} pts)" for n, t in track.items()})
fall = lambda r, s: r['share_above_zero_gate'] - r['sets'][s]['share_above_zero']
draws = lambda r: [v['mean_drop'] for k, v in r['sets'].items() if k.startswith('rand_d') or k.startswith('x3_')]
ref = all(track.get(n) for n in ('ord1_s200', 'ord2_s200')) and all(fall(R[n], 'S_3') >= 0.20 - 1e-9 for n in ('ord1_s200', 'ord2_s200'))
print('reference:', {n: f"falls {100 * fall(R[n], 'S_3'):+.1f} pts" for n in ('ord1_s200', 'ord2_s200') if n in R}, '->', 'passes' if ref else 'FAILS: no reading')
if ref:
    half = 0.5 * min(R['ord1_s200']['sets']['S_3']['mean_drop'], R['ord2_s200']['sets']['S_3']['mean_drop'])
    for version in ('every draw', "the draws' average"):
        for n in ('sw1_s200', 'sw1_s100'):
            if n not in R: continue
            r = R[n]; d = r['sets']['S_3']['mean_drop']; dr = draws(r)
            beat = d > max(dr) if version == 'every draw' else d > sum(dr) / len(dr)
            c1 = beat and d >= half; c2 = fall(r, 'S_3') < 0.10
            v = 'no reading (tracking fails)' if not track[n] else 'HOLDS' if c1 and c2 else "FAILS: elsewhere on its own answers" if not c1 else 'FAILS: the score does not track'
            print(f"   [{version}] {n}: drop(S_3) {d:+.2f}, draws {min(dr):+.2f}..{max(dr):+.2f} (mean {sum(dr) / len(dr):+.2f}), half-bar {half:+.2f}, share falls {100 * fall(r, 'S_3'):+.1f} pts"
                  f" -> {v}{'' if n == 'sw1_s200' else ' (beside it)'}")
