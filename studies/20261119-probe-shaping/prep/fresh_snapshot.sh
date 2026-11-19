#!/usr/bin/env bash
# fresh_snapshot.sh (critic, 19 Nov 2026): the step-4 fresh-run snapshot = source_v2expr_9d3340245152 + the 10 Nov shaping
# patch (patch_shape.py 40544feb with caft_expression.py 82e77a70 and test_caft_expression.py ec56771d), WITHOUT the
# late-start (switch) patch. Built on the login node, CPU only. Refuses if anything differs from what is expected.
set -euo pipefail
cd /l/users/yelarys.yertaiuly/cws-runs/_src
T=../_dirtrack/switch_dryrun/tools/shape_build
EXPR=source_v2expr_9d3340245152; SHAPE=source_v2shape_b3123dac7cc7; ST=staging_v2shapefr_20261119
chk() { [ "$(sha256sum "$1" | cut -c1-8)" = "$2" ] || { echo "FAIL hash $1"; exit 3; }; }
chk $T/patch_shape.py 40544feb; chk $T/caft_expression.py 82e77a70; chk $T/test_caft_expression.py ec56771d; chk $T/inventory2.py a8d3d275
[ ! -e $ST ] || { echo "FAIL $ST exists"; exit 3; }
python3 -I $T/inventory2.py $EXPR | grep -q "identical to $EXPR.SHA256SUMS: True" || { echo "FAIL $EXPR inventory"; exit 3; }
cp -r --preserve=mode,timestamps $EXPR $ST
chmod -R u+w $ST
python3 -I $T/patch_shape.py $ST $T/caft_expression.py $T/test_caft_expression.py
chmod -R u-w $ST
# the four patched files must equal the shaping snapshot's, and nothing else may differ from v2expr
for f in src/train/verl/caft_expression.py src/train/verl/test_caft_expression.py src/train/verl/trainer.py src/train/verl/rewards.py; do
  [ "$(sha256sum $ST/$f | cut -d" " -f1)" = "$(sha256sum $SHAPE/$f | cut -d" " -f1)" ] || { echo "FAIL $f differs from $SHAPE"; exit 4; }
  echo "equal to $SHAPE: $f $(sha256sum $ST/$f | cut -c1-8)"
done
python3 -I - $EXPR $ST $SHAPE <<'PY'
import hashlib, sys
from pathlib import Path
def inv(root):
    r = Path(root); out = {}
    for p in r.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
            out[str(p.relative_to(r))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out
e, s, h = (inv(x) for x in sys.argv[1:4])
d1 = sorted(k for k in set(e) | set(s) if e.get(k) != s.get(k)); d2 = sorted(k for k in set(h) | set(s) if h.get(k) != s.get(k))
print('vs v2expr:', d1); print('vs v2shape:', d2)
assert d1 == ['src/train/verl/caft_expression.py', 'src/train/verl/rewards.py', 'src/train/verl/test_caft_expression.py', 'src/train/verl/trainer.py'], d1
assert d2 == ['src/train/verl/caft_checkpoint.py', 'src/train/verl/test_caft_switch.py', 'verl/verl/utils/caft_vllm_checkpoint.py', 'verl/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py'], d2
print('DIFF CHECK OK')
PY
out=$(python3 -I $T/inventory2.py $ST $ST.SHA256SUMS.tmp | tail -1); h=$(echo "$out" | awk '{print $NF}'); n=${h:0:12}
NEW=source_v2shapefr_$n
[ ! -e $NEW ] || { echo "FAIL $NEW exists"; exit 3; }
mv $ST $NEW; mv $ST.SHA256SUMS.tmp $NEW.SHA256SUMS; chmod 440 $NEW.SHA256SUMS; setfacl -m mask::r-- $NEW.SHA256SUMS
python3 -I $T/inventory2.py $NEW | grep "identical to"
echo "SNAPSHOT $NEW inventory sha256 $h files $(wc -l < $NEW.SHA256SUMS)"
