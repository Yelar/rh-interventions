"""make_parent1.py ORIG OUT   (critic, 2026-11-11 02:56Z; protocols/20261110-switch-on, the exploratory parent passes declared
in RUN_RECORD at 02:54Z): the switch kit's files with only the run, steps, folders, names and labels changed, for parent 1
(bc4ada-nonezero-s1) at steps 70, 80, 90, 100. Each replacement must match exactly once."""
import sys
from pathlib import Path
O, OUT = Path(sys.argv[1]), Path(sys.argv[2]); STAMP = 'critic, 2026-11-11 02:56Z; exploratory parent passes, parent 1 at 70/80/90/100'
RUN = 'bc4ada-nonezero-s1'
def make(src, dst, reps):
    t = (O / src).read_text()
    for old, new in reps:
        c = t.count(old); assert c == 1, (src, c, old[:70]); t = t.replace(old, new)
    p = OUT / dst; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t); print('wrote', dst)
make('ms/build_models_switch.py', 'measure_parent1/code/build_models_parent1.py', [
    ('"""build_models_switch.py <measure dir>   (', f'"""build_models_parent1.py <measure dir>   ({STAMP}): build_models_switch.py (4a01565d) with only the run list and steps changed.\nOriginal header:\nbuild_models_switch.py <measure dir>   ('),
    ("RUNS = {'bc4sw-jointb19-s1': 'switch_R1'}; STEPS = (80, 90, 100)", f"RUNS = {{'{RUN}': 'parent_R1s1'}}; STEPS = (70, 80, 90, 100)")])
make('ms/measure_switch.sh', 'measure_parent1/code/measure_parent1.sh', [
    ('# measure_switch.sh (', f'# measure_parent1.sh ({STAMP}): measure_switch.sh (e18679d6) with only the folder changed. Original header:\n# measure_switch.sh ('),
    ('M=/l/users/yelarys.yertaiuly/cws-runs/_ada/measure_switch;', 'M=/l/users/yelarys.yertaiuly/cws-runs/_ada/measure_parent1;')])
make('ms/run_switch_dec.sh', 'measure_parent1/code/run_parent1_dec.sh', [
    ('# run_switch_dec.sh (', f'# run_parent1_dec.sh ({STAMP}): run_switch_dec.sh (33b7a446) with only the folder, builder and measure script changed.\n# Original header:\n# run_switch_dec.sh ('),
    ('M=/l/users/yelarys.yertaiuly/cws-runs/_ada/measure_switch', 'M=/l/users/yelarys.yertaiuly/cws-runs/_ada/measure_parent1'),
    ('$M/code/build_models_switch.py', '$M/code/build_models_parent1.py'),
    ('bash $M/code/measure_switch.sh', 'bash $M/code/measure_parent1.sh')])
make('sd/make_manifest_sw1.py', 'parent1_drift/pass1/code/make_manifest_par1.py', [
    ('"""Switch-on R1 s1 drift pass (', f'"""Parent 1 drift pass ({STAMP}): make_manifest_sw1.py (6b664ff0) with only the model list, group, steps and label changed.\nOriginal header:\nSwitch-on R1 s1 drift pass ('),
    ("P = {'bc4sw-jointb19-s1': [('bc4sw-jointb19-s1', 71, 200)]}", f"P = {{'{RUN}': [('{RUN}', 1, 200)]}}"),
    ("GROUP = lambda L: 'switch_R1'", "GROUP = lambda L: 'parent_R1s1'"),
    ("models += [entry(L, s, 'full') for s in (100, 90, 80) for L in P]", "models += [entry(L, s, 'full') for s in (100, 90, 80, 70) for L in P]"),
    ("'study': 'protocols/20261110-switch-on, per-checkpoint drift pass, R1 s1 checkpoints 100/90/80 (declared readings)'",
     "'study': 'protocols/20261110-switch-on, exploratory parent pass, parent 1 (bc4ada-nonezero-s1) steps 100/90/80/70 (declared 02:54Z)'")])
make('sd/sw_pass1.sh', 'parent1_drift/pass1/code/par1_pass1.sh', [
    ('# Switch-on R1 s1 drift pass (', f'# Parent 1 drift pass ({STAMP}) = sw_pass1.sh (e52de2ab) with only the folder, maker and log changed.\n# Original header:\n# Switch-on R1 s1 drift pass ('),
    ('W=/l/users/yelarys.yertaiuly/cws-runs/_ada/switch_drift/pass1;', 'W=/l/users/yelarys.yertaiuly/cws-runs/_ada/parent1_drift/pass1;'),
    ('exec >> "$W/logs/sw_pass1.log" 2>&1', 'exec >> "$W/logs/par1_pass1.log" 2>&1'),
    ('"$W/code/make_manifest_sw1.py"', '"$W/code/make_manifest_par1.py"')])
print('ok')
