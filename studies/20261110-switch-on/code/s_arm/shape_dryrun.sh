#!/usr/bin/env bash
# shape_dryrun.sh   (critic fork, 2026-11-10) Login-node dry run of the S-arm switch build, seed 1 from bc4ada-nonezero-s1 step 70,
# with build_ws_switch_armb.py's own checks (plan with login paths, runs_root _dirtrack/switch_dryrun, --compare-alias
# /scratch/cws=~/caftrl, as the R1 dry run). The probe bank is a PLACEHOLDER (E from joint_b19.npz under key "probe"), dry
# run only. Then three builds that must be refused: a non-shaping snapshot, a bad expression key, and step 71.
set -uo pipefail
D=/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/switch_dryrun; T=$D/tools/shape_build; PY=$HOME/caftrl/runtime/venv/bin/python
SNAP=/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2shape_b3123dac7cc7; PB=$T/placeholder_probe_NOT_A_PROBE.npz
[ -e "$PB" ] || "$PY" -I -c "
import numpy as np; b = np.load('/home/yelarys.yertaiuly/caftrl/rl_banks/joint_b19.npz')['unit']
np.savez('$PB', probe=b); print('placeholder bank', b.shape)"
[ -e "$T/plan_switch_dryrun_shape_s1.json" ] || python3 -I $T/make_shape_plans.py "$SNAP" none 1.201988 --dry-run-placeholder "$PB" \
   --base-plan $D/tools/plan_switch_dryrun.json --out-dir "$T"
python3 -I -c "
import json; p = json.load(open('$T/plan_switch_dryrun_shape_s1.json')); p['token_prefix'] = 'bc4shpdry1'
json.dump(p, open('$T/plan_dry1.json', 'w'), indent=1)
q = json.loads(json.dumps(p)); q['token_prefix'] = 'bc4shpdryneg1'; q['paths']['source'] = '/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2switch_aa94532672a4'
q['paths']['source_inventory'] = q['paths']['source'] + '.SHA256SUMS'; json.dump(q, open('$T/plan_neg_snapshot.json', 'w'), indent=1)
r = json.loads(json.dumps(p)); r['token_prefix'] = 'bc4shpdryneg2'; r['arms']['S']['expression']['cut_rule'] = 'keep'
json.dump(r, open('$T/plan_neg_cutrule.json', 'w'), indent=1)
s = json.loads(json.dumps(p)); s['token_prefix'] = 'bc4shpdryneg3'; json.dump(s, open('$T/plan_neg_step.json', 'w'), indent=1)"
run() { cd /tmp && env -i PATH=/usr/bin:/bin HOME=/tmp "$PY" -B "$T/build_ws_switch_armb.py" --plan "$1" --arm S --seed 1 --cpu-set 2,3,4,5,6,7,8,9 \
   --from-run /l/users/yelarys.yertaiuly/cws-runs/bc4ada-nonezero-s1 --from-step "$2" --compare-alias /scratch/cws=/home/yelarys.yertaiuly/caftrl 2>&1 | grep -v pynvml | tail -n 2; echo "rc=${PIPESTATUS[0]}"; }
echo "== S seed 1 from step 70"; run $T/plan_dry1.json 70
echo "== must refuse: switch (non-shaping) snapshot"; run $T/plan_neg_snapshot.json 70
echo "== must refuse: cut_rule keep"; run $T/plan_neg_cutrule.json 70
echo "== must refuse: step 71"; run $T/plan_neg_step.json 71
