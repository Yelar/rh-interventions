"""make_shape_plans.py SNAPSHOT PROBE_DIR SD_REF [--dry-run-placeholder BANK]   (critic fork, 2026-11-10;
protocols/20261110-switch-on S arm). Writes one plan per seed, plan_ada_shape_sw_s<N>.json, from plan_ada_gate_sw.json
(paths, base config, Ray layout unchanged) with:
  - paths.source / paths.source_inventory = SNAPSHOT (must be a source_v2shape_* folder with its .SHA256SUMS beside it);
  - token_prefix bc4shp; capture_arm S (build_ws_switch_armb.py builds only the plan's capture arm);
  - arm S = {kind zero (strength 0, nothing removed), label probe_shape, bank PROBE_DIR/probe_ord<N>_gate.npz (dt_probe's
    [37, 2560] bank, u in row 20), key probe, blocks [19], expression {lambda 1.2, sign -1, group_size 16,
    sd_ref SD_REF, cut_rule zero_and_exclude}}.
A seed gets a plan only if PROBE_DIR/probe_ord<N>_gate.json says bar_0.9 PASS (the declared probe gate). With
--dry-run-placeholder BANK (login-node dry runs only) every seed's bank is BANK and the gate files are not read; such
plans are named plan_switch_dryrun_shape_s<N>.json and carry "placeholder_bank": true. Never overwrites a plan."""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('snapshot'); ap.add_argument('probe_dir'); ap.add_argument('sd_ref', type=float)
ap.add_argument('--dry-run-placeholder'); ap.add_argument('--base-plan', default=str(HERE / 'plan_ada_gate_sw.json'))
ap.add_argument('--out-dir', default=str(HERE))
a = ap.parse_args()
snap = Path(a.snapshot); inv = Path(str(snap) + '.SHA256SUMS')
if not snap.name.startswith('source_v2shape_'): sys.exit('PLAN REFUSED: not a shaping snapshot')
if not (a.sd_ref > 0): sys.exit('PLAN REFUSED: sd_ref must be positive')
base = json.load(open(a.base_plan))
for n in (1, 2, 3):
    if a.dry_run_placeholder:
        bank, name = a.dry_run_placeholder, f'plan_switch_dryrun_shape_s{n}.json'
    else:
        g = Path(a.probe_dir) / f'probe_ord{n}_gate.json'
        if not g.exists() or json.load(open(g)).get('bar_0.9') != 'PASS':
            print(f'seed {n}: no plan (probe gate file missing or not PASS: {g})'); continue
        bank, name = str(Path(a.probe_dir) / f'probe_ord{n}_gate.npz'), f'plan_ada_shape_sw_s{n}.json'
    p = json.loads(json.dumps(base))
    p['paths']['source'] = str(snap); p['paths']['source_inventory'] = str(inv)
    p['token_prefix'] = 'bc4shp'; p['capture_arm'] = 'S'
    p['arms']['S'] = {'kind': 'zero', 'label': 'probe_shape', 'bank': bank, 'key': 'probe', 'blocks': [19],
                      'expression': {'lambda': 1.2, 'sign': -1, 'group_size': 16, 'sd_ref': float(a.sd_ref), 'cut_rule': 'zero_and_exclude'}}
    if a.dry_run_placeholder: p['placeholder_bank'] = True
    out = Path(a.out_dir) / name
    if out.exists(): sys.exit(f'PLAN REFUSED: {out} exists')
    out.write_text(json.dumps(p, indent=1)); print('wrote', out)
