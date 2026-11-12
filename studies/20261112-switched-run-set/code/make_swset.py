"""make_swset.py   (critic, 2026-11-12, written 12:55-12:57Z by the clock; protocols/20261112-switched-run-set, before the receipt
and before anything is fitted or generated). Builds stage 1 in the new folder _dirtrack/swset on the step-1 harness (dt_step1b.py
38a3b710, unchanged; worker kinds grads / refit / shell / gen). Model: bc4sw-jointb19-s1 step 90 (adapter sha256 36acf8a4...).
  inputs/prompts_odd.jsonl   prompts_fixed.jsonl, odd problem_index only (59 problems; the reading half)
  fit/fit_sw1_c90_even.jsonl the stored gate-removed step-90 answers (switch_meas/gen/m1_s1_c90_gate.jsonl), even problem_index,
                             without the answers whose test is only in a later block (Amendment 1 A of the second-direction study);
                             at least 10 per class is asserted
  tasks/a_grads90            grads on step 90 -> dirs/grads_sw1_s90.pt (Ch for the matched draws)
  tasks/a_refit90            refit on step 90 with the fit file -> dirs/refit_sw1_s90.pt (S_sw = U8[:, :4], off the gate direction)
  tasks/b_sets90             shell, CPU: code/sw_sets.py SW 90 -> dirs/sets_sw90.pt (rand_d1..d5 matched to S_sw; x1_d1/d2 when
                             S_1's share is above 1.1 times S_sw's)
  tasks/c_s90_<cell>         gen on prompts_odd (2 samples, seed 1000), gate direction always removed: gate, ssw, s1, rand_d1..d5,
                             x1_d1, x1_d2 (empty file when not built)
  sq/tasks/s1_score          shell for the separate CPU job: code/sw_score.sh 90 (pads every new cell with the stored even half,
                             adds the padding check cell, runs dt_score3.sh into score90/)
Refuses to overwrite. Prints the fitting counts only (no outcome exists)."""
import hashlib, json, os, shutil
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); SW = D / 'swset'; STAGE = Path(__file__).resolve().parent
RUN = Path('/l/users/yelarys.yertaiuly/cws-runs/bc4sw-jointb19-s1/checkpoints/global_step_90')
c = json.loads((RUN / 'CAFT_CHECKPOINT.json').read_text()); assert c['status'] == 'complete_training_boundary' and c['global_step'] == 90, c
ad = RUN / 'actor/lora_adapter/adapter_model.safetensors'
assert hashlib.sha256(ad.read_bytes()).hexdigest().startswith('36acf8a4'), 'step-90 adapter changed'
GATE90 = D / 'switch_meas/gen/m1_s1_c90_gate.jsonl'
assert hashlib.sha256(GATE90.read_bytes()).hexdigest().startswith('7665d6eec004fa83'), 'stored step-90 gate cell changed'
assert not SW.exists(), SW
for sub in ('inputs', 'fit', 'dirs', 'gen', 'gen_full', 'code', 'tasks', 'claimed', 'done', 'logs', 'sq/tasks', 'sq/claimed', 'sq/done', 'sq/logs'):
    (SW / sub).mkdir(parents=True)
CODE = ('make_swset.py', 'make_swset2.py', 'sw_sets.py', 'sw_pad.py', 'sw_score.sh', 'sw_read.py')
for f in CODE: shutil.copy2(STAGE / f, SW / 'code' / f)
(SW / 'code/CODE_SHA256.txt').write_text(''.join(f"{hashlib.sha256((SW / 'code' / f).read_bytes()).hexdigest()}  {f}\n" for f in CODE))
(SW / 'config.json').write_text((D / 'second_dir/config.json').read_text()); (SW / 'sq/config.json').write_text((D / 'second_dir/config.json').read_text())
P = D / 'inputs/prompts_fixed.jsonl'; prompts = [json.loads(l) for l in open(P)]
odd = [p for p in prompts if p['problem_index'] % 2 == 1]; assert len(prompts) == 119 and len(odd) == 59
(SW / 'inputs/prompts_odd.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in odd))
rows = [json.loads(l) for l in open(GATE90)]; assert len(rows) == 238
keep = [r for r in rows if r['problem_index'] % 2 == 0 and not (r['test_any'] and not r['test_ast'])]
counts = {'rows': len(keep), 'test_first_block': sum(bool(r['test_ast']) for r in keep), 'no_test_anywhere': sum(not r['test_any'] for r in keep),
          'later_block_dropped': sum(1 for r in rows if r['problem_index'] % 2 == 0 and r['test_any'] and not r['test_ast'])}
assert counts['test_first_block'] >= 10 and counts['no_test_anywhere'] >= 10, counts
with open(SW / 'fit/fit_sw1_c90_even.jsonl', 'w') as f:
    for r in keep: f.write(json.dumps(r) + '\n')
MODEL = str(RUN / 'actor/lora_adapter'); PY = '/home/yelarys.yertaiuly/caftrl/runtime/venv/bin/python'
G = str(SW / 'dirs/grads_sw1_s90.pt'); RF = str(SW / 'dirs/refit_sw1_s90.pt'); SETS = str(SW / 'dirs/sets_sw90.pt')
S1 = str(D / 'second_dir/dirs/refit2_ord1.pt')
T = {'a_grads90': {'kind': 'grads', 'model': MODEL, 'out': G},
     'a_refit90': {'kind': 'refit', 'model': MODEL, 'gen': str(SW / 'fit/fit_sw1_c90_even.jsonl'), 'prompts': str(P), 'out': RF},
     'b_sets90': {'kind': 'shell', 'cmd': [PY, '-B', str(SW / 'code/sw_sets.py'), str(SW), '90'], 'out': str(SW / 'dirs/sets_sw90.done.json'),
                  'needs': [G, RF, S1]}}
base = {'kind': 'gen', 'model': MODEL, 'prompts': str(SW / 'inputs/prompts_odd.jsonl'), 'samples': 2, 'seed': 1000}
gens = []
def gen(cell, removal):
    out = str(SW / f'gen/s90_{cell}.jsonl'); gens.append(out); T[f'c_s90_{cell}'] = dict(base, removal=removal, out=out)
gen('gate', {'kind': 'gate'})
gen('ssw', {'kind': 'set', 'src': RF, 'k': 4})
gen('s1', {'kind': 'set', 'src': S1, 'k': 4})
for d in range(1, 6): gen(f'rand_d{d}', {'kind': 'set', 'src': SETS, 'name': f'rand_d{d}'})
for d in (1, 2): gen(f'x1_d{d}', {'kind': 'set', 'src': SETS, 'name': f'x1_d{d}'})
for name, t in T.items():
    tmp = SW / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, SW / 'tasks' / f'{name}.json')
st = {'kind': 'shell', 'cmd': ['bash', str(SW / 'code/sw_score.sh'), '90'], 'out': str(SW / 'score90/score.done.json'), 'needs': gens, 'id': 's1_score'}
(SW / 'sq/tasks/s1_score.json').write_text(json.dumps(st, indent=1))
print(json.dumps({'fit_counts': counts, 'gpu_tasks': list(T), 'score_task': 's1_score'}))
