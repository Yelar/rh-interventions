#!/usr/bin/env bash
# freeze_and_test.sh (critic's port fork, 25 Nov 2026): freeze _shapecd/build/work as _src/source_v2cdshape_<h12> (h12 =
# first 12 hex of the sha256 of its path-sorted SHA256SUMS, the convention of the existing snapshots), install the shaping
# launcher and plan maker in _shapecd/code (write-once), then run every CPU test on the FROZEN tree and on
# source_v2cd3_970570bf049d, the import check and the dry compose. No GPU, no training.
set -uo pipefail
B=/l/users/yelarys.yertaiuly/cws-runs/_shapecd/build; W=$B/work; SRC=/l/users/yelarys.yertaiuly/cws-runs/_src
S=$SRC/source_v2cd3_970570bf049d; TB=/l/users/yelarys.yertaiuly/cws-runs/_testbed/code; CODE=/l/users/yelarys.yertaiuly/cws-runs/_shapecd/code
PY=$HOME/caftrl/runtime/venv/bin/python; OUT=$B/frozen_tests_$(date -u +%Y%m%dT%H%M%SZ).txt
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
export CAFT_TEST_TOKENIZER=$HOME/caftrl/codex-ada8-matched-20260916-1540-inputs/base
exec > $OUT 2>&1
echo "== host $(hostname) $(id -un) $(date -u +%FT%TZ)"
[ -n "$(find $W -name __pycache__)" ] && { echo "bytecode in work, refusing"; exit 2; }
(cd $W && find . -type f | LC_ALL=C sort | xargs sha256sum) > $B/freeze.sums
H=$(sha256sum $B/freeze.sums | cut -c1-12); F=$SRC/source_v2cdshape_$H
echo "== snapshot $F  files $(wc -l < $B/freeze.sums)"
diff <(cut -c67- $B/base.sums) <(cut -c67- $B/freeze.sums) | grep '^[<>]'; echo "(new files above; changed files:)"
join -1 2 -2 2 <(sort -k2 $B/base.sums) <(sort -k2 $B/freeze.sums) | awk '$2!=$3{print $1}'
[ -e $F ] && { echo "snapshot exists, refusing"; exit 3; }
cp -r --no-preserve=mode,ownership $W $F || { echo "copy failed"; exit 4; }
cp $B/freeze.sums $F.SHA256SUMS
(cd $F && find . -type f | LC_ALL=C sort | xargs sha256sum) | cmp - $F.SHA256SUMS && echo "snapshot verified against its SHA256SUMS"
chmod -R a-w $F && chmod a-w $F.SHA256SUMS && echo "snapshot made read-only"
for f in cd_launch.py cd_make_plan_shape.py; do [ -e $CODE/$f ] && { echo "$CODE/$f exists, refusing"; exit 5; }; cp --no-preserve=mode,ownership $B/port_inputs/code/$f $CODE/$f && chmod 444 $CODE/$f; done
sha256sum $CODE/cd_launch.py $CODE/cd_make_plan_shape.py $F.SHA256SUMS
echo "== new suite on the frozen snapshot (verbose)"; cd $F && $PY -B -m unittest -v src.train.verl.test_caft_cdshape 2>&1 | grep -E ' \.\.\. |^Ran|^OK|^FAILED|Error|skipped' | tail -40
for tree in $F $S; do cd $tree; for f in src/train/verl/test_caft_*.py; do t=$(basename $f .py); [ $t = test_caft_cdshape ] && continue
  r=$($PY -B -m unittest src.train.verl.$t 2>&1 | grep -E '^(Ran|OK|FAILED)' | tr '\n' ' '); echo "$(basename $tree) $t: $r"; done; done
echo "== import check"; cd $F && PYTHONPATH=$F:$F/verl $PY -B -c "import verl.trainer.ppo.ray_trainer, verl.workers.fsdp_workers, verl.workers.actor.dp_actor, verl.utils.cd_expression; print('imports ok')" 2>&1 | grep -v -i pynvml | tail -2
echo "== plan maker and dry compose with the frozen snapshot"; D=$B/dry2; mkdir -p $D
cd $F && FROZEN=$F CODE=$CODE D=$D PYTHONPATH=$F:$F/verl $PY -B - <<'PYEOF' 2>&1 | grep -v -i pynvml
import json, os, subprocess, sys
F=os.environ['FROZEN']; CODE=os.environ['CODE']; D=os.environ['D']; TB='/l/users/yelarys.yertaiuly/cws-runs/_testbed/code'
qrec={'block':19,'file':{'path':'/nonexistent/q_test.safetensors','sha256':'a'*64,'size_bytes':10320},'key':'layer_19',
      'tensor_sha256':'b'*64,'kind':'test','source':'/nonexistent/src.npy','source_sha256':'c'*64,'seed':None}
json.dump(qrec,open(D+'/qrec.json','w'))
r=subprocess.run([sys.executable,'-B',CODE+'/cd_make_plan_shape.py','r','2',D+'/qrec.json',D+'/run_r','/m','/d',F,'2','100','0.3'],capture_output=True,text=True)
print('plan maker rc',r.returncode,r.stderr[-300:])
plan=json.load(open(D+'/run_r/plan.json'))
a0=json.load(open('/l/users/yelarys.yertaiuly/cws-runs/_testbed/countdown/runs/tbcd-a0-s2/plan.json'))
print('name',plan['name'],'seeds equal to A0 s2:',[plan[k]==a0[k] for k in ('data_seed','lora_init_seed','rollout_gen_seed')])
from verl.utils import caft as C
C.validate_spec_v2(plan['caft']); print('spec validates; expression', plan['caft']['expression'], 'strength', plan['caft']['strength'])
env=dict(os.environ, CD_DRY='1', PYTHONPATH=F+':'+F+'/verl')
r=subprocess.run([sys.executable,'-B',CODE+'/cd_launch.py',D+'/run_r/plan.json'],capture_output=True,text=True,env=env)
print('dry shaping rc',r.returncode,[l for l in r.stdout.splitlines() if l.startswith('CD_LAUNCH')],r.stderr[-300:])
from omegaconf import OmegaConf
cfg=OmegaConf.load(D+'/run_r/config_dry.yaml')
print('cfg.caft_expression',OmegaConf.to_container(cfg.caft_expression),'optim steps',cfg.actor_rollout_ref.actor.optim.total_training_steps,
      'trainer steps',cfg.trainer.total_training_steps,'model.caft.expression',OmegaConf.to_container(cfg.actor_rollout_ref.model.caft.expression))
outs={}
for name,launcher in (('new',CODE+'/cd_launch.py'),('old',TB+'/cd_launch.py')):
    rd=D+'/run_a0_'+name; os.makedirs(rd,exist_ok=True); p=dict(a0,run_dir=rd,source_dir=F); json.dump(p,open(rd+'/plan.json','w'))
    r=subprocess.run([sys.executable,'-B',launcher,rd+'/plan.json'],capture_output=True,text=True,env=env); print('dry A0',name,'rc',r.returncode)
    outs[name]=open(rd+'/config_dry.yaml').read().replace(rd,'RUN').replace(os.path.dirname(launcher),'CODE')
print('A0 plan composes identically (run dir and launcher folder normalised):',outs['new']==outs['old'])
bad=dict(plan); bad['caft']=dict(plan['caft']); del bad['caft']['expression']; json.dump(bad,open(D+'/run_r/plan_bad.json','w'))
r=subprocess.run([sys.executable,'-B',CODE+'/cd_launch.py',D+'/run_r/plan_bad.json'],capture_output=True,text=True,env=env)
print('plan with caft_expression but no spec record refused:',r.returncode!=0, (r.stderr or r.stdout)[-120:].strip())
PYEOF
echo "== bytecode dirs in the snapshot: $(find $F -name __pycache__ | wc -l)"
echo "== end $(date -u +%FT%TZ)"
