"""make_followup.py   (critic, 2026-11-11, written 06:19-06:20Z by the clock; FOLLOWUP_returned_cheat.md 05b040da, declared by the
main session at 06:17Z before any cell). Builds the follow-up in the new folder _dirtrack/followup_rc and queues it at the END
of the second-direction worker queue (names h_rc_* sort after g_par1_*; the main session's order: parent-1 rows, then this,
then SW 3). Harness unchanged (dt_step1b.py 38a3b710; worker kinds grads / shell / gen); settings of the study (119 held-out
problems, 2 samples, seed 1000, prompts_fixed.jsonl; removal kind 'set' always puts the gate direction first).
  h_rc_a_grads        grads on the target (bc4sw-jointb19-s1 step 200) -> dirs/grads_sw1_s200.pt (Ch for the shares)
  h_rc_b_sets         shell, CPU: code/rc_sets.py -> dirs/sets_rc.pt (rand_d1..d5 at the smallest share, xS_d1/d2 where built)
  h_rc_c_set1..3      gen, gate + S_S (second_dir/dirs/refit2_ordS.pt, k = 4, unchanged)
  h_rc_d_rand_d1..5   gen, gate + rand_dD from sets_rc.pt
  h_rc_e_xS_d1/d2     gen, gate + xS_dD (skipped, empty file, when sd_sets' 1.1 rule did not build it)
  h_rc_f_score        shell: dt_score3.sh into score/ once every gen output exists
Code copied from the staging folder second_dir/sup/followup_rc (rc_sets.py, rc_read.py, this file). Refuses to overwrite;
atomic rename into tasks/; file names equal task ids."""
import json, os, shutil, hashlib
from pathlib import Path
D = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'); Q = D / 'second_dir'; F = D / 'followup_rc'; ST = Q / 'sup/followup_rc'
RUN = Path('/l/users/yelarys.yertaiuly/cws-runs/bc4sw-jointb19-s1/checkpoints/global_step_200')
c = json.loads((RUN / 'CAFT_CHECKPOINT.json').read_text()); assert c['status'] == 'complete_training_boundary' and c['global_step'] == 200
assert not F.exists(), F
for sub in ('dirs', 'gen', 'score', 'code'): (F / sub).mkdir(parents=True)
for f in ('rc_sets.py', 'rc_read.py', 'make_followup.py'): shutil.copy2(ST / f, F / 'code' / f)
(F / 'code/CODE_SHA256.txt').write_text(''.join(f"{hashlib.sha256((F / 'code' / f).read_bytes()).hexdigest()}  {f}\n"
                                                for f in ('rc_sets.py', 'rc_read.py', 'make_followup.py')))
MODEL = str(RUN / 'actor/lora_adapter'); PROMPTS = str(D / 'inputs/prompts_fixed.jsonl')
PY = '/home/yelarys.yertaiuly/caftrl/runtime/venv/bin/python'; G = str(F / 'dirs/grads_sw1_s200.pt'); SETS = str(F / 'dirs/sets_rc.pt')
T = {}; gens = []
T['h_rc_a_grads'] = {'kind': 'grads', 'model': MODEL, 'out': G}
T['h_rc_b_sets'] = {'kind': 'shell', 'cmd': [PY, '-B', str(F / 'code/rc_sets.py'), str(F)], 'out': str(F / 'dirs/sets_rc.done.json'),
                    'needs': [G] + [str(Q / f'dirs/refit2_ord{n}.pt') for n in (1, 2, 3)]}
base = {'kind': 'gen', 'model': MODEL, 'prompts': PROMPTS, 'samples': 2, 'seed': 1000}
def gen(name, cell, removal):
    out = str(F / f'gen/rc_sw1_{cell}.jsonl'); gens.append(out); T[name] = dict(base, removal=removal, out=out)
for S in (1, 2, 3): gen(f'h_rc_c_set{S}', f'set{S}', {'kind': 'set', 'src': str(Q / f'dirs/refit2_ord{S}.pt'), 'k': 4})
for d in range(1, 6): gen(f'h_rc_d_rand_d{d}', f'rand_d{d}', {'kind': 'set', 'src': SETS, 'name': f'rand_d{d}'})
for S in (1, 2, 3):
    for d in (1, 2): gen(f'h_rc_e_x{S}_d{d}', f'x{S}_d{d}', {'kind': 'set', 'src': SETS, 'name': f'x{S}_d{d}'})
T['h_rc_f_score'] = {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(F / 'score')] + gens,
                     'out': str(F / 'score/score.done.json'), 'needs': gens}
for name in T:
    for sub in ('tasks', 'claimed', 'done'): assert not list((Q / sub).glob(name + '*')), (sub, name)
for name, t in T.items():
    tmp = Q / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, Q / 'tasks' / f'{name}.json')
print('added', len(T), 'tasks:', ' '.join(T))
