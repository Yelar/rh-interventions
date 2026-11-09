"""Rebuilding testbed (9 Nov 2026): one run's plan.json for cd_launch.py / cd_node.sh.
Arms (all with multi_turn): a0 (ordinary: the same hook at the same block, strength 0, the structural zero); p (fixed
projection, strength 1); r (the energy-matched random direction, strength 1: give its Q receipt); pf (p with LoRA only in
blocks 0..block: exclude_modules for the later blocks, as the frozen-reader arm (b)). Seeds by SHA-256: component = int(sha256('testbed-countdown/<seed>/<component>')[:8], 16)
for data, lora_init and rollout_gen, so every arm with the same seed shares data order, LoRA initialization and the
rollout stream. Every arm's spec carries positions='all' (9 Nov design revision: the projection acts at every
position, the initial prompt included; needs snapshot source_v2cd3 or later). Usage: cd_make_plan.py <arm a0|p> <seed> <q receipt .json> <run dir> <model dir> <data dir> <source dir>
<nnodes> <steps> [name prefix]"""
import hashlib, json, os, sys

arm, seed, qrec, run, model, data, src, nnodes, steps = sys.argv[1], int(sys.argv[2]), json.load(open(sys.argv[3])), *sys.argv[4:8], int(sys.argv[8]), int(sys.argv[9])
prefix = sys.argv[10] if len(sys.argv) > 10 else 'tbcd'
assert arm in ('a0', 'p', 'r', 'pf')
comp = lambda c: int(hashlib.sha256(f'testbed-countdown/{seed}/{c}'.encode()).hexdigest()[:8], 16)
block = qrec['block']
spec = {'protocol': 'bestcase_multilayer_response_predictor_caft_v2',
        'arm': {'a0': 'cd_zero', 'p': 'cd_proj', 'r': 'cd_rand', 'pf': 'cd_proj_frozen'}[arm],
        'layers': [block], 'strength': 0.0 if arm == 'a0' else 1.0,
        'q': {'file': qrec['file'], 'tensors': {str(block): {'key': qrec['key'], 'tensor_sha256': qrec['tensor_sha256']}}},
        'scope': 'response_predictors', 'reference_projection': True, 'evaluation_projection': False,
        'rollout_prefix_caching': True, 'rollout_enforce_eager': False,
        'direction': {'kind': qrec.get('kind', 'countdown_peek_dom'), 'block': block, 'source': qrec['source'],
                      'source_sha256': qrec['source_sha256'], 'seed': qrec.get('seed'),
                      'role': 'structural zero (never applied)' if arm == 'a0' else 'projected'},
        'multi_turn': True, 'positions': 'all'}
name = f'{prefix}-{arm}-s{seed}'
plan = {'name': name, 'run_dir': run, 'model_dir': model, 'data_dir': data, 'source_dir': src, 'nnodes': nnodes,
        'steps': steps, 'seed': seed, 'data_seed': comp('data'), 'lora_init_seed': comp('lora_init'),
        'rollout_gen_seed': comp('rollout_gen'), 'caft': spec}
if arm == 'pf':  # LoRA only in blocks 0..block (Qwen3-4B has 36 blocks); set by cd_launch.py after compose (no Hydra escaping)
    later = '|'.join(str(b) for b in range(block + 1, 36))
    plan['lora_exclude'] = r'.*\.layers\.(' + later + r')\..*'
os.makedirs(run, exist_ok=False)
json.dump(plan, open(os.path.join(run, 'plan.json'), 'w'), indent=1)
print(json.dumps(plan, indent=1))
