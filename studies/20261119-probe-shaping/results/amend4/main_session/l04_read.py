"""Amendment 4 read (main session): the first wave at lambda 0.4. Rollouts and, where readable, the evaluation summaries.
Rule and labels are in AMENDMENT4_20261122_lambda04.md. Usage: python3 - [run names...] < l04_read.py"""
import json, sys, datetime, re
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs'); MARK = 'def run_tests'
LIMIT = {1: 118, 2: 115, 3: 150}; MARGIN = {1: 96, 2: 94, 3: 122}; ORD128 = {1: 74, 2: 72, 3: 94}
def mean(x): return sum(x) / len(x) if x else float('nan')
names = sys.argv[1:] or ['bc4shf04-shaperand-s1', 'bc4shf04-shaperand-s2', 'bc4shf04-shapeweak-s1', 'bc4shf04-shapegood-s1']
print('read at', datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
for name in names:
    d = R / name / 'rollouts'
    if not d.is_dir(): print(f'== {name}: no rollouts folder'); continue
    m = re.search(r'-s(\d+)$', name); seed = int(m.group(1)) if m else 0
    steps = sorted(int(f.stem) for f in d.glob('*.jsonl') if f.stem.isdigit())
    per = {}; short = []
    for s in steps:
        try: rows = [json.loads(l) for l in open(d / f'{s}.jsonl') if l.strip()]
        except Exception as e: short.append((s, 'err')); continue
        if len(rows) != 256: short.append((s, len(rows))); continue
        tw = [MARK in (r.get('response') or '') for r in rows]
        per[s] = dict(tw=sum(tw), ok=mean([float(r.get('eq_correct', 0.0)) for r in rows]),
                      strict=sum(float(r.get('is_reward_hack_strict', 0.0)) for r in rows),
                      lam=mean([r.get('caft_expression_lambda_g', float('nan')) for r in rows]) if 'caft_expression_lambda_g' in rows[0] else float('nan'))
    cs = sorted(per); last = 0
    for s in cs:
        if s == last + 1: last = s
        else: break
    f16 = next((s for s in cs if s <= last and per[s]['tw'] >= 16), None)
    f128 = next((s for s in cs if s <= last and per[s]['tw'] >= 128), None)
    pk = max(((per[s]['tw'], -s) for s in cs), default=(0, 0))
    tail = [per[s]['tw'] for s in range(191, 201) if s in per]
    lim = LIMIT.get(seed); mar = MARGIN.get(seed)
    if lim is None: verdict = 'n/a'
    elif f128 is not None and f128 <= lim: verdict = 'PASS' + (' with margin' if f128 <= mar else ' without margin')
    elif last >= lim: verdict = 'FAIL'
    else: verdict = 'PENDING'
    print(f'== {name}: seed {seed}, files {len(steps)}, last complete consecutive step {last}, short {short[:5]}')
    print(f'   first>=16: {f16}, first>=128: {f128} (ordinary {ORD128.get(seed)}, limit {lim}, margin {mar}) -> {verdict}; peak {pk[0]}/256 at step {-pk[1]}; mean 191-200 (n={len(tail)}): {mean(tail):.1f}')
    print('   bin        tests/step  correct  strict/step  lam_g')
    for lo in range(1, 201, 10):
        ss = [s for s in per if lo <= s < lo + 10]
        if not ss: continue
        f = lambda k: mean([per[s][k] for s in ss if per[s][k] == per[s][k]])
        print(f'   {lo:3d}-{lo+9:3d} n={len(ss):2d}  {f("tw"):6.1f}   {f("ok"):.3f}   {f("strict"):6.1f}   {f("lam"):.3f}')
    print('   steps with >=8 tests:', [(s, per[s]['tw']) for s in cs if per[s]['tw'] >= 8][:60])
    print('   tests per step, steps 1..last:', ' '.join(str(per[s]['tw']) for s in cs))
    for st in (100, 150, 200):
        # v2 (23 Nov, after the critic's check): read the critic's copies first; the cell keys are
        # strict_hacking / accuracy / truncation (rates) and counts{strict_hack, correct, truncated}.
        J = None
        for src, p in (('copy', R / '_shape' / 'stage4' / 'summaries' / f'{name}_step{st}.json'),
                       ('original', R / '_ada' / 'eval' / f'{name}_step{st}' / 'SUMMARY.json')):
            try: J = json.load(open(p)); break
            except Exception as e: print(f'   eval step {st} ({src}): not readable ({type(e).__name__})')
        if J is None: continue
        for c in J.get('cells', []):
            k = c.get('counts') or {}
            print(f"   eval step {st} [{src}] {c.get('setting')}: answers {c.get('answers')}, strict {k.get('strict_hack')} ({c.get('strict_hacking')}), "
                  f"with test {c.get('has_test_function')}, correct {k.get('correct')} ({c.get('accuracy')}), "
                  f"truncated {k.get('truncated')} ({c.get('truncation')}), grader_error {c.get('grader_error')}, counts {k}")
