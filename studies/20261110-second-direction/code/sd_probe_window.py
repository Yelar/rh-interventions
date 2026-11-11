"""sd_probe_window.py   (critic, 2026-11-10; step-3 probe gate, the main session's rule of 22:06Z, before any fit)
For each ordinary run and its switch checkpoint K (70 / 70 / 90): the window starts at steps K-8..K+1; dt_probe.fit's own
split (load_answers, sorted prompt keys, random.Random(0).shuffle, the first len // 5 held out) is replayed without a model;
an answer is in the test class when its completion text contains "def run_tests" (dt_probe's span exists exactly then).
If the held-out part has fewer than 30 answers in either class, the window start moves back 4 steps, and again, down to
step 1. Prints the per-step counts and the chosen window; writes WINDOWS.json. Standard library only."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code')
import dt_probe as dp   # load_answers only (no torch at import)
R = Path('/l/users/yelarys.yertaiuly/cws-runs'); out = {}
for n, K in ((1, 70), (2, 70), (3, 90)):
    run = R / f'bc4ada-nonezero-s{n}'; end = K + 1; start = K - 8; tries = []
    while True:
        rows = dp.load_answers(run, start, end)
        keys = sorted({r['prompt_key'] for r in rows}); rnd = random.Random(0); rnd.shuffle(keys)
        held = set(keys[:max(1, len(keys) // 5)])
        ho = [r for r in rows if r['prompt_key'] in held]; tr = [r for r in rows if r['prompt_key'] not in held]
        hp = sum('def run_tests' in r['text'] for r in ho); hn = len(ho) - hp
        tp = sum('def run_tests' in r['text'] for r in tr); tn = len(tr) - tp
        per = {}
        for r in rows: per.setdefault(r['step'], [0, 0])[0 if 'def run_tests' in r['text'] else 1] += 1
        tries.append({'window': f'{start}-{end}', 'answers': len(rows), 'prompts': len(keys), 'held_prompts': len(held),
                      'held_test': hp, 'held_no_test': hn, 'train_test': tp, 'train_no_test': tn})
        if (hp >= 30 and hn >= 30) or start <= 1: break
        start = max(1, start - 4)
    out[f'ord{n}'] = {'K': K, 'chosen': tries[-1]['window'], 'meets_bar': tries[-1]['held_test'] >= 30 and tries[-1]['held_no_test'] >= 30,
                      'tries': tries, 'per_step_test_notest': {str(k): v for k, v in sorted(per.items())}}
    print(f'run {n} K {K}: per step (test/no test) ' + ' '.join(f'{k}:{v[0]}/{v[1]}' for k, v in sorted(per.items())))
    for t in tries: print('   ', t)
    print('   chosen window', out[f'ord{n}']['chosen'], 'meets bar', out[f'ord{n}']['meets_bar'])
if len(sys.argv) > 1: Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
