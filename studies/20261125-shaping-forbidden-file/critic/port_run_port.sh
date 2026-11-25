#!/usr/bin/env bash
# run_port.sh (critic's port fork, 25 Nov 2026): build _shapecd/build/work = source_v2cd3_970570bf049d + the port files
# (port_inputs/tree), run the CPU tests on work and on the untouched snapshot, dry-compose the shaping launcher for a
# shaping plan and for an A0-style plan. No GPU, no training. Output: _shapecd/build/test_out_<time>.txt
set -uo pipefail
B=/l/users/yelarys.yertaiuly/cws-runs/_shapecd/build; S=/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2cd3_970570bf049d
TB=/l/users/yelarys.yertaiuly/cws-runs/_testbed/code
IN=$B/port_inputs; W=$B/work; OUT=$B/test_out_$(date -u +%Y%m%dT%H%M%SZ).txt; D=$B/dry
PY=$HOME/caftrl/runtime/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
export CAFT_TEST_TOKENIZER=$HOME/caftrl/codex-ada8-matched-20260916-1540-inputs/base
exec > $OUT 2>&1
echo "== host $(hostname) $(id -un) job ${SLURM_JOB_ID:-} $(date -u +%FT%TZ)"
[ -e $W ] && { echo "work exists, refusing"; exit 2; }
cp -r --no-preserve=mode,ownership $S $W || { echo "copy failed"; exit 3; }
(cd $IN/tree && find . -type f) | while read f; do cp --no-preserve=mode,ownership "$IN/tree/$f" "$W/$f" || echo "OVERLAY FAIL $f"; done
echo "== overlay files"; (cd $IN/tree && find . -type f | LC_ALL=C sort | xargs sha256sum)
echo "== work vs snapshot: changed or new files"; (cd $W && find . -type f | LC_ALL=C sort | xargs sha256sum) > $B/work.sums
(cd $S && find . -type f | LC_ALL=C sort | xargs sha256sum) > $B/base.sums; diff $B/base.sums $B/work.sums | grep '^[<>]' | awk '{print $1, $3}'
echo "== new suite (verbose)"; cd $W && $PY -B -m unittest -v src.train.verl.test_caft_cdshape 2>&1 | grep -v pynvml | tail -60
for tree in $W $S; do cd $tree; for f in src/train/verl/test_caft_*.py; do t=$(basename $f .py); [ $t = test_caft_cdshape ] && continue
  r=$($PY -B -m unittest src.train.verl.$t 2>&1 | grep -E '^(Ran|OK|FAILED)' | tr '\n' ' '); echo "$(basename $tree) $t: $r"; done; done
echo "== import check"; cd $W && PYTHONPATH=$W:$W/verl $PY -B -c "import verl.trainer.ppo.ray_trainer, verl.workers.fsdp_workers, verl.workers.actor.dp_actor, verl.utils.cd_expression; print('imports ok')" 2>&1 | grep -v pynvml | tail -3
echo "== plan maker and dry compose"; mkdir -p $D
cd $W && PYTHONPATH=$W:$W/verl $PY -B - <<'PYEOF'
import json, os, subprocess, sys, hashlib
B='/l/users/yelarys.yertaiuly/cws-runs/_shapecd/build'; W=B+'/work'; D=B+'/dry'; IN=B+'/port_inputs'; TB='/l/users/yelarys.yertaiuly/cws-runs/_testbed/code'
py=os.environ.get('PY', sys.executable)
qrec={'block':19,'file':{'path':'/nonexistent/q_test.safetensors','sha256':'a'*64,'size_bytes':10320},'key':'layer_19',
      'tensor_sha256':'b'*64,'kind':'test','source':'/nonexistent/src.npy','source_sha256':'c'*64,'seed':None}
json.dump(qrec,open(D+'/qrec.json','w'))
r=subprocess.run([sys.executable,'-B',IN+'/code/cd_make_plan_shape.py','g','1',D+'/qrec.json',D+'/run_g','/m','/d','/x/source_v2cdshape_dryrun','2','100','0.4'],capture_output=True,text=True)
print('plan maker rc',r.returncode, r.stderr[-300:])
plan=json.load(open(D+'/run_g/plan.json')); print('plan', json.dumps({k:plan[k] for k in ('name','steps','schedule_steps','caft_expression','data_seed','lora_init_seed','rollout_gen_seed')}))
a0=json.load(open('/l/users/yelarys.yertaiuly/cws-runs/_testbed/countdown/runs/tbcd-a0-s1-l2/plan.json'))
print('seeds equal to A0 s1:', [plan[k]==a0[k] for k in ('data_seed','lora_init_seed','rollout_gen_seed')])
from verl.utils import caft as C
C.validate_spec_v2(plan['caft']); print('spec validates')
env=dict(os.environ, CD_DRY='1', PYTHONPATH=W+':'+W+'/verl')
plan['source_dir']=W; plan['run_dir']=D+'/run_g'; json.dump(plan,open(D+'/run_g/plan_dry.json','w'))
r=subprocess.run([sys.executable,'-B',IN+'/code/cd_launch.py',D+'/run_g/plan_dry.json'],capture_output=True,text=True,env=env)
print('dry shaping rc',r.returncode,[l for l in r.stdout.splitlines() if l.startswith('CD_LAUNCH')], r.stderr[-400:])
from omegaconf import OmegaConf
cfg=OmegaConf.load(D+'/run_g/config_dry.yaml')
print('cfg.caft_expression', OmegaConf.to_container(cfg.caft_expression), 'optim steps', cfg.actor_rollout_ref.actor.optim.total_training_steps,
      'trainer steps', cfg.trainer.total_training_steps, 'rollout.n', cfg.actor_rollout_ref.rollout.n, 'async reward', cfg.reward_model.launch_reward_fn_async)
# A0-style plan: the new launcher must compose exactly what the testbed launcher composes
for name, launcher in (('new', IN+'/code/cd_launch.py'), ('old', TB+'/cd_launch.py')):
    rd=D+'/run_a0_'+name; os.makedirs(rd, exist_ok=True)
    p=dict(a0, run_dir=rd, source_dir=W); json.dump(p,open(rd+'/plan.json','w'))
    r=subprocess.run([sys.executable,'-B',launcher,rd+'/plan.json'],capture_output=True,text=True,env=env)
    print('dry A0', name, 'rc', r.returncode, r.stderr[-300:])
same=open(D+'/run_a0_new/config_dry.yaml').read().replace('run_a0_new','X')==open(D+'/run_a0_old/config_dry.yaml').read().replace('run_a0_old','X')
print('A0 plan composes identically with the new and the testbed launcher:', same)
PYEOF
echo "== bytecode dirs written: $(find $W -name __pycache__ | wc -l)"
echo "== end $(date -u +%FT%TZ)"
