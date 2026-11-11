"""make_second_dir.py VARIANT EXTRA   (critic, 2026-11-10; protocols/20261110-second-direction, before any cell exists)
Builds the queue _dirtrack/second_dir for the cross-run second-direction study, on the step-1 harness (dt_step1b.py
38a3b710, unchanged; worker kinds refit / shell / gen):
  fit/fit_ordN_even.jsonl   the stored gate-removed answers gen/1a_ordN_s200_gate.jsonl, even problem_index only.
                            VARIANT 'taskrule' keeps every even row (task_refit's labels: test in the first block against
                            all others); VARIANT 'clean' also drops rows with a test only in a later block (test_any and
                            not test_ast), so the classes are 'test at the cut' against 'no test anywhere'.
  tasks/a_refit2_ordN       refit {model step 200, gen fit file, prompts} -> dirs/refit2_ordN.pt (U8, k = 4 used)
  tasks/b_sets2             shell: sd_sets.py (CPU) once the three refit files exist -> dirs/sets2_ordN.pt + tables
  tasks/c_2d_ordR_*         gen, gate direction always removed (removal kind 'set' puts E first):
                            own (refit2_ordR k4), from_ordS (refit2_ordS k4, the two other runs),
                            rand_d1..d5 (sets2_ordR rand_d*), and the conditional extras xS_d1, xS_d2 (built by sd_sets.py
                            only when a transferred set's share in run R is above 1.1 x the own set's; skipped otherwise).
  Seed 1000, 2 samples, prompts_fixed.jsonl (119 problems): the step-1 1a/1b settings. Refuses to overwrite anything."""
import json, sys
from pathlib import Path
VARIANT = sys.argv[1]; assert VARIANT in ('taskrule', 'clean')
EXTRA = sys.argv[2]; assert EXTRA in ('extra_draws', 'no_extra_draws')   # hole B: extra draws for high-energy transfers
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); S1 = D / 'step1'; Q = D / 'second_dir'
assert not Q.exists(), f'{Q} exists'
for sub in ('fit', 'tasks', 'dirs', 'gen', 'logs', 'claimed', 'done', 'code'): (Q / sub).mkdir(parents=True)
(Q / 'config.json').write_text((S1 / 'config.json').read_text())
(Q / 'DECISIONS.json').write_text(json.dumps({'fit_variant': VARIANT, 'extra_draws': EXTRA == 'extra_draws'}))
PROMPTS = str(D / 'inputs/prompts_fixed.jsonl')
MODEL = lambda n: f'/l/users/yelarys.yertaiuly/cws-runs/bc4ada-nonezero-s{n}/checkpoints/global_step_200/actor/lora_adapter'
PY = '/home/yelarys.yertaiuly/caftrl/runtime/venv/bin/python'
counts = {}
for n in (1, 2, 3):
    rows = [json.loads(l) for l in open(S1 / f'gen/1a_ord{n}_s200_gate.jsonl')]
    keep = [r for r in rows if r['problem_index'] % 2 == 0 and (VARIANT == 'taskrule' or not (r['test_any'] and not r['test_ast']))]
    with open(Q / f'fit/fit_ord{n}_even.jsonl', 'w') as f:
        for r in keep: f.write(json.dumps(r) + '\n')
    counts[n] = {'rows': len(keep), 'test_first_block': sum(bool(r['test_ast']) for r in keep),
                 'without': sum(not r['test_ast'] for r in keep), 'later_block_kept': sum(bool(r['test_any']) and not r['test_ast'] for r in keep)}
    assert counts[n]['test_first_block'] >= 10 and counts[n]['without'] >= 10, (n, counts[n])
def task(name, t): (Q / 'tasks' / f'{name}.json').write_text(json.dumps(dict(t, id=name), indent=1))
for n in (1, 2, 3):
    task(f'a_refit2_ord{n}', {'kind': 'refit', 'model': MODEL(n), 'gen': str(Q / f'fit/fit_ord{n}_even.jsonl'), 'prompts': PROMPTS,
                              'out': str(Q / f'dirs/refit2_ord{n}.pt')})
task('b_sets2', {'kind': 'shell', 'cmd': [PY, '-B', str(Q / 'code/sd_sets.py'), str(Q)], 'out': str(Q / 'dirs/sets2.done.json'),
                 'needs': [str(Q / f'dirs/refit2_ord{n}.pt') for n in (1, 2, 3)]})
for r in (1, 2, 3):
    base = {'kind': 'gen', 'model': MODEL(r), 'prompts': PROMPTS, 'samples': 2, 'seed': 1000}
    task(f'c_2d_ord{r}_own', dict(base, removal={'kind': 'set', 'src': str(Q / f'dirs/refit2_ord{r}.pt'), 'k': 4}, out=str(Q / f'gen/2d_ord{r}_own.jsonl')))
    for s in (1, 2, 3):
        if s == r: continue
        task(f'c_2d_ord{r}_from_ord{s}', dict(base, removal={'kind': 'set', 'src': str(Q / f'dirs/refit2_ord{s}.pt'), 'k': 4},
                                                out=str(Q / f'gen/2d_ord{r}_from_ord{s}.jsonl')))
        for dr in (1, 2):
            task(f'd_2d_ord{r}_x{s}_d{dr}', dict(base, removal={'kind': 'set', 'src': str(Q / f'dirs/sets2_ord{r}.pt'), 'name': f'x{s}_d{dr}'},
                                                  out=str(Q / f'gen/2d_ord{r}_x{s}_d{dr}.jsonl')))
    for dr in range(1, 6):
        task(f'c_2d_ord{r}_rand_d{dr}', dict(base, removal={'kind': 'set', 'src': str(Q / f'dirs/sets2_ord{r}.pt'), 'name': f'rand_d{dr}'},
                                             out=str(Q / f'gen/2d_ord{r}_rand_d{dr}.jsonl')))
(Q / 'BUILD.json').write_text(json.dumps({'variant': VARIANT, 'fit_counts': counts, 'n_tasks': len(list((Q / 'tasks').glob('*.json')))}, indent=1))
print(json.dumps({'variant': VARIANT, 'fit_counts': counts, 'n_tasks': len(list((Q / 'tasks').glob('*.json')))}))
