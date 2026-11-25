#!/usr/bin/env bash
# freeze2.sh (critic's noise fork, 25 Nov 2026): build _shapecd/build2/work = source_v2cdshape_b119bc7db016 with the noise
# arm's cd_expression.py and its new test file, freeze it as _src/source_v2cdshape2_<h12> (h12 = first 12 hex of the sha256
# of its path-sorted SHA256SUMS), install cd_make_plan_shape2.py and cd_launch2.py in _shapecd/code (write-once), then run
# every CPU test on the FROZEN tree, the real-data check, the import check and the dry compose of an n plan. No GPU.
set -uo pipefail
B=/l/users/yelarys.yertaiuly/cws-runs/_shapecd/build2; W=$B/work; IN=$B/inputs; SRC=/l/users/yelarys.yertaiuly/cws-runs/_src
BASE=$SRC/source_v2cdshape_b119bc7db016; CODE=/l/users/yelarys.yertaiuly/cws-runs/_shapecd/code
PY=$HOME/caftrl/runtime/venv/bin/python; OUT=$B/frozen_tests_$(date -u +%Y%m%dT%H%M%SZ).txt
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
export CAFT_TEST_TOKENIZER=$HOME/caftrl/codex-ada8-matched-20260916-1540-inputs/base
exec > $OUT 2>&1
echo "== host $(hostname) $(id -un) $(date -u +%FT%TZ)"
[ -e $W ] && { echo "work exists, refusing"; exit 2; }
cp -r --no-preserve=mode,ownership $BASE $W || { echo "copy failed"; exit 4; }
cp $IN/cd_expression.py $W/verl/verl/utils/cd_expression.py && cp $IN/test_caft_cdshape_shuffle.py $W/src/train/verl/test_caft_cdshape_shuffle.py
[ -n "$(find $W -name __pycache__)" ] && { echo "bytecode in work, refusing"; exit 2; }
(cd $W && find . -type f | LC_ALL=C sort | xargs sha256sum) > $B/freeze.sums
H=$(sha256sum $B/freeze.sums | cut -c1-12); F=$SRC/source_v2cdshape2_$H
echo "== snapshot $F  files $(wc -l < $B/freeze.sums)"
echo "== differences against $BASE.SHA256SUMS:"; diff <(cut -c67- $BASE.SHA256SUMS) <(cut -c67- $B/freeze.sums) | grep '^[<>]'; echo "(new files above; changed files:)"
join -1 2 -2 2 <(sort -k2 $BASE.SHA256SUMS) <(sort -k2 $B/freeze.sums) | awk '$2!=$3{print $1}'
[ -e $F ] && { echo "snapshot exists, refusing"; exit 3; }
cp -r --no-preserve=mode,ownership $W $F || { echo "copy failed"; exit 4; }
cp $B/freeze.sums $F.SHA256SUMS
(cd $F && find . -type f | LC_ALL=C sort | xargs sha256sum) | cmp - $F.SHA256SUMS && echo "snapshot verified against its SHA256SUMS"
chmod -R a-w $F && chmod a-w $F.SHA256SUMS && echo "snapshot made read-only"
for f in cd_make_plan_shape2.py cd_launch2.py; do [ -e $CODE/$f ] && { echo "$CODE/$f exists, refusing"; exit 5; }; cp --no-preserve=mode,ownership $IN/$f $CODE/$f && chmod 444 $CODE/$f; done
sha256sum $CODE/cd_make_plan_shape2.py $CODE/cd_launch2.py $F.SHA256SUMS
echo "== new noise suite on the frozen snapshot (verbose)"; cd $F && $PY -B -m unittest -v src.train.verl.test_caft_cdshape_shuffle 2>&1 | grep -E ' \.\.\. |^Ran|^OK|^FAILED|Error|skipped' | tail -30
for tree in $F $BASE; do cd $tree; for f in src/train/verl/test_caft_*.py; do t=$(basename $f .py); [ $t = test_caft_cdshape_shuffle ] && continue
  r=$($PY -B -m unittest src.train.verl.$t 2>&1 | grep -E '^(Ran|OK|FAILED)' | tr '\n' ' '); echo "$(basename $tree) $t: $r"; done; done
echo "== import check"; cd $F && PYTHONPATH=$F:$F/verl $PY -B -c "import verl.trainer.ppo.ray_trainer, verl.workers.fsdp_workers, verl.workers.actor.dp_actor, verl.utils.cd_expression; print('imports ok')" 2>&1 | grep -v -i pynvml | tail -2
echo "== real-data check (R seed 1, step 1)"; cd /tmp && PYTHONPATH=$F/verl $PY -B $IN/realdata_shuffle_check.py 2>&1 | grep -v -i pynvml
echo "== plan maker and dry compose of an n plan (seed 1) with the frozen snapshot"; D=$B/dry_n; mkdir -p $D
cd /tmp && FROZEN=$F CODE=$CODE D=$D PYTHONPATH=$F:$F/verl $PY -B - <<'PYEOF' 2>&1 | grep -v -i pynvml
import json, os, subprocess, sys, hashlib
F=os.environ['FROZEN']; CODE=os.environ['CODE']; D=os.environ['D']; SD='/l/users/yelarys.yertaiuly/cws-runs/_shapecd'
TB='/l/users/yelarys.yertaiuly/cws-runs/_testbed'; M=os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base')
r=subprocess.run([sys.executable,'-B',CODE+'/cd_make_plan_shape2.py','n','1',SD+'/q/q_R_b15.safetensors.json',D+'/run_n1',M,TB+'/countdown/data_v0',F,'2','100','0.2'],capture_output=True,text=True)
print('plan maker n rc',r.returncode,r.stderr[-300:])
plan=json.load(open(D+'/run_n1/plan.json')); a0=json.load(open(TB+'/countdown/runs/tbcd-a0-s1-l2/plan.json'))
print('name',plan['name'],'arm',plan['caft']['arm'],'seeds equal to A0 s1:',[plan[k]==a0[k] for k in ('data_seed','lora_init_seed','rollout_gen_seed')],'caft_expression',plan['caft_expression'],
      'expected shuffle_seed',int(hashlib.sha256(b'shaping-noise/1').hexdigest()[:8],16),'q file',plan['caft']['q']['file']['sha256'][:16])
from verl.utils import caft as C
qs=C.load_qs(plan['caft']); print('load_qs', {k:(tuple(v.shape),str(v.dtype),round(float((v.double()**2).sum()),6)) for k,v in qs.items()})
env=dict(os.environ, CD_DRY='1', PYTHONPATH=F+':'+F+'/verl')
r=subprocess.run([sys.executable,'-B',CODE+'/cd_launch2.py',D+'/run_n1/plan.json'],capture_output=True,text=True,env=env)
print('dry n launch rc',r.returncode,[l for l in r.stdout.splitlines() if l.startswith('CD_LAUNCH')],r.stderr[-300:])
from omegaconf import OmegaConf
cfg=OmegaConf.load(D+'/run_n1/config_dry.yaml'); print('cfg.caft_expression',OmegaConf.to_container(cfg.caft_expression),'optim steps',cfg.actor_rollout_ref.actor.optim.total_training_steps,'trainer steps',cfg.trainer.total_training_steps)
r=subprocess.run([sys.executable,'-B',CODE+'/cd_launch.py',D+'/run_n1/plan.json'],capture_output=True,text=True,env=env)
print('old launcher refuses the n plan:',r.returncode!=0,(r.stderr or r.stdout)[-100:].strip())
for arm,q in (('r','q_R_b15'),('g','q_G_b15')):
    r=subprocess.run([sys.executable,'-B',CODE+'/cd_make_plan_shape2.py',arm,'1',SD+'/q/'+q+'.safetensors.json',D+'/run_'+arm+'1',M,TB+'/countdown/data_v0',F,'2','100','0.2'],capture_output=True,text=True)
    new=json.load(open(D+'/run_'+arm+'1/plan.json')); old=json.load(open(SD+'/build/dryq_'+arm+'/plan.json'))
    old['run_dir']=new['run_dir']; old['source_dir']=new['source_dir']
    print('arm',arm,'plan maker 2 rc',r.returncode,'plan equals the old plan maker (run dir and source normalised):',new==old)
    outs={}
    for name,launcher in (('new',CODE+'/cd_launch2.py'),('old',CODE+'/cd_launch.py')):
        rr=subprocess.run([sys.executable,'-B',launcher,D+'/run_'+arm+'1/plan.json'],capture_output=True,text=True,env=env)
        outs[name]=(rr.returncode,open(D+'/run_'+arm+'1/config_dry.yaml').read())
    print('arm',arm,'launcher 2 and launcher compose identically:',outs['new']==outs['old'])
bad=dict(plan); bad['caft']=dict(plan['caft'],arm='cd_shape_r'); json.dump(bad,open(D+'/run_n1/plan_bad.json','w'))
r=subprocess.run([sys.executable,'-B',CODE+'/cd_launch2.py',D+'/run_n1/plan_bad.json'],capture_output=True,text=True,env=env)
print('shuffle_seed on a non-n arm refused:',r.returncode!=0,(r.stderr or r.stdout)[-80:].strip())
PYEOF
echo "== bytecode dirs in the snapshot: $(find $F -name __pycache__ | wc -l)"
echo "== end $(date -u +%FT%TZ)"
