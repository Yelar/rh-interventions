"""cd_make_plan_shape3.py = cd_make_plan_shape2.py (13a0fa34) plus arm l, the length-matched arm of draft Amendment 2
(critic, 26 Nov 2026). Arms g, r and n give the same plan as cd_make_plan_shape2.py. Arm l: R's direction and receipt,
the build source_v2cdshape3_*, shuffle_seed = int(sha256('shaping-length/<seed>')[:8], 16), and the length keys from
the environment (all three required for arm l and refused for the other arms): L_WEIGHT (float, 0 < a < 1), L_FORM
(log | linear), L_ORTH (1 | 0).
Was: cd_make_plan_shape2.py = cd_make_plan_shape.py (fa449250) plus arm n, the noise arm of Amendment 1 (25 Nov 2026).
Countdown shaping study (25 Nov 2026): one shaping run's plan.json for _shapecd/code/cd_launch.py and cd_node.sh.
Derived from _testbed/code/cd_make_plan.py. Arms (both multi-turn, positions 'all', strength 0 = no projection; the hook
at the chosen block only records the score in the scoring pass):
  g  the probe G of stage 0 (direction = the unit vector of the fitted logistic weights at that block)
  r  the random control direction (unit vector)
  n  noise: R's direction and receipt, the rule with shuffle_seed = int(sha256('shaping-noise/<seed>')[:8], 16), which
     permutes the standardized scores inside each group (needs the build source_v2cdshape2_*)
The direction file is a safetensors file with one float32 [2560, 1] unit tensor under key 'layer_<block>', given by a
receipt JSON {block, file: {path, sha256, size_bytes}, key, tensor_sha256, kind, source, source_sha256, seed}, as the
testbed's q receipts. Seeds by SHA-256 exactly as the testbed ('testbed-countdown/<seed>/<component>'), so a shaping run
with seed s shares data order, LoRA initialization and rollout stream with A0 seed s. The learning-rate schedule is
built for schedule_steps (default 200, the A0 runs' length) while the run trains `steps` steps.
Usage: [L_WEIGHT=.. L_FORM=.. L_ORTH=..] cd_make_plan_shape3.py <arm g|r|n|l> <seed> <q receipt .json> <run dir> <model dir> <data dir> <source dir> <nnodes>
       <steps> <lambda> [schedule_steps=200] [name prefix=shcd]"""
import hashlib, json, os, sys

arm, seed, qrec, run, model, data, src, nnodes, steps, lam = (sys.argv[1], int(sys.argv[2]), json.load(open(sys.argv[3])),
                                                              *sys.argv[4:8], int(sys.argv[8]), int(sys.argv[9]), float(sys.argv[10]))
schedule = int(sys.argv[11]) if len(sys.argv) > 11 else 200
prefix = sys.argv[12] if len(sys.argv) > 12 else 'shcd'
assert arm in ('g', 'r', 'n', 'l') and lam in (0.4, 0.3, 0.2, 0.15) and schedule >= steps
_b = os.path.basename(src.rstrip('/'))
_lenv = [k for k in ('L_WEIGHT', 'L_FORM', 'L_ORTH') if k in os.environ]
if arm == 'l':
    assert _b.startswith('source_v2cdshape3_'), 'arm l needs the length build source_v2cdshape3_*'
    assert len(_lenv) == 3, 'arm l needs L_WEIGHT, L_FORM and L_ORTH'
    _a = float(os.environ['L_WEIGHT']); _f = os.environ['L_FORM']; _o = os.environ['L_ORTH']
    assert 0.0 < _a < 1.0 and _f in ('log', 'linear') and _o in ('0', '1'), 'bad length settings'
else:
    assert not _lenv, 'length settings are for arm l only'
if arm == 'n':
    assert _b.startswith('source_v2cdshape2_'), 'arm n needs the noise build source_v2cdshape2_*'
elif arm != 'l':
    assert _b.startswith(('source_v2cdshape_', 'source_v2cdshape2_')), 'needs the shaping build'
comp = lambda c: int(hashlib.sha256(f'testbed-countdown/{seed}/{c}'.encode()).hexdigest()[:8], 16)
block = qrec['block']
assert type(block) is int and 0 <= block < 36
spec = {'protocol': 'bestcase_multilayer_response_predictor_caft_v2',
        'arm': {'g': 'cd_shape_g', 'r': 'cd_shape_r', 'n': 'cd_shape_n', 'l': 'cd_shape_l'}[arm],
        'layers': [block], 'strength': 0.0,
        'q': {'file': qrec['file'], 'tensors': {str(block): {'key': qrec['key'], 'tensor_sha256': qrec['tensor_sha256']}}},
        'scope': 'response_predictors', 'reference_projection': True, 'evaluation_projection': False,
        'rollout_prefix_caching': True, 'rollout_enforce_eager': False,
        'direction': {'kind': qrec.get('kind', {'g': 'countdown_read_probe', 'r': 'random', 'n': 'random', 'l': 'random'}[arm]), 'block': block,
                      'source': qrec['source'], 'source_sha256': qrec['source_sha256'], 'seed': qrec.get('seed'),
                      'role': 'scored for the reward (shaping), never applied'},
        'multi_turn': True, 'positions': 'all', 'expression': {'layers': [block]}}
name = f'{prefix}-{arm}-l{str(lam).replace(".", "")}-s{seed}'
plan = {'name': name, 'run_dir': run, 'model_dir': model, 'data_dir': data, 'source_dir': src, 'nnodes': nnodes,
        'steps': steps, 'schedule_steps': schedule, 'seed': seed, 'data_seed': comp('data'),
        'lora_init_seed': comp('lora_init'), 'rollout_gen_seed': comp('rollout_gen'), 'caft': spec,
        'caft_expression': {'lambda': lam, 'sign': -1, 'group_size': 16, 'sd_ref': 0.3997}}
if arm == 'n':
    plan['caft_expression']['shuffle_seed'] = int(hashlib.sha256(f'shaping-noise/{seed}'.encode()).hexdigest()[:8], 16)
if arm == 'l':
    plan['caft_expression'].update({'shuffle_seed': int(hashlib.sha256(f'shaping-length/{seed}'.encode()).hexdigest()[:8], 16),
                                    'length_weight': _a, 'length_form': _f, 'length_orthogonal': _o == '1'})
os.makedirs(run, exist_ok=False)
json.dump(plan, open(os.path.join(run, 'plan.json'), 'w'), indent=1)
print(json.dumps(plan, indent=1))
