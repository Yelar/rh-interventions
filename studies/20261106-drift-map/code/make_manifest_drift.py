"""Model list of protocol 20261106-drift-map, from the existing manifests (JSON only, no GPU, safe on a login node).
Order: the base model, the A100 2-GPU gate runs (kit check first), the other 45 step-200 models (profile full), then the
gate and hold runs at steps 20, 50, 100 and 150 (profile light). Also writes kit_expected.json (the 27 Oct s(0), s(1) of
the kit models) and G.json (the gain part of the 50 models). All three are written once.
Usage: make_manifest_drift.py <caft data dir> <out dir> [--every-10]"""
import json, sys
from pathlib import Path

D = Path(sys.argv[1]); out = Path(sys.argv[2]); every10 = '--every-10' in sys.argv[3:]
STEPS = [s for s in range(10, 200, 10)] if every10 else [20, 50, 100, 150]
GROUPS = {'bc4w2q-jointb19-': 'gate_ada', 'bc4a100-jointb19-': 'gate_a100_1', 'bc4a100x2-jointb19-': 'gate_a100_2', 'bc4hold-jointb19hold-': 'hold',
          'bc4rs-jointb19rs-': 'rs', 'bc4w2q-randomb19-': 'random', 'bc4w2q-addb19-': 'trigger', 'bc4w2q-nonezero-': 'ordinary', 'bc4pen-penban-': 'ban',
          'bc4pen-penbantext-': 'ban', 'bc4pen-penjoint-': 'pe', 'bc4penr-penjoint-': 'pe'}


def group(lineage):
    for k, v in GROUPS.items():
        if lineage.startswith(k): return v
    raise KeyError(lineage)


def read(p): return json.loads((D / p).read_text())


step200 = {}
for mf in ('measure_decomp/MANIFEST.json', 'measure_hold/MANIFEST.json'):
    for m in read(mf)['models']:
        if m['name'] == 'base': continue
        L = m.get('lineage') or m['name'].rsplit('_step', 1)[0]
        if m.get('step', 200) == 200 and L not in step200 and any(L.startswith(k) for k in GROUPS):
            step200[L] = {'name': f'{L}_step200', 'group': group(L), 'lineage': L, 'step': 200, 'profile': 'full', 'source': 'ciai',
                          'adapter_dir': m['adapter_dir'], 'adapter_sha256': m['adapter_sha256']}
assert len(step200) == 50, len(step200)
kit_first = [L for L in step200 if step200[L]['group'] == 'gate_a100_2']
models = [{'name': 'base', 'group': 'base', 'step': 0, 'profile': 'base'}] + [step200[L] for L in sorted(kit_first)] + [step200[L] for L in sorted(step200) if L not in kit_first]
sens = {m['name']: m for m in read('measure/MANIFEST.json')['models']}
fetch = []
for L in sorted(x for x in step200 if step200[x]['group'] in ('gate_ada', 'gate_a100_1', 'gate_a100_2', 'hold')):
    for st in STEPS:
        name = f'{L}_step{st}'; g = group(L)
        if g == 'hold':
            d = D / 'hold/runs' / L / f'checkpoints/global_step_{st}'
            rec = json.loads((d / 'CAFT_CHECKPOINT.json').read_text())['files']['actor/lora_adapter/adapter_model.safetensors']['sha256']
            e = {'adapter_dir': str(d / 'actor/lora_adapter'), 'adapter_sha256': rec, 'source': 'ciai'}
        else:
            m = sens[name]
            if m['source'] == 'hf':
                local = D / 'drift/data/hf' / m['repo'].replace('/', '__')
                e = {'source': 'hf', 'repo': m['repo'], 'revision': m['revision'], 'adapter_path': m['adapter_path'], 'config_path': m['config_path'],
                     'adapter_sha256': m['adapter_sha256'], 'adapter_dir': str(local / Path(m['adapter_path']).parent)}
                fetch.append(name)
            else:
                e = {'source': 'ciai', 'adapter_dir': m['adapter_dir'], 'adapter_sha256': m['adapter_sha256']}
        models.append({'name': name, 'group': g, 'lineage': L, 'step': st, 'profile': 'light', **e})
assert len({m['name'] for m in models}) == len(models)
man = {'protocol': 'protocols/20261106-drift-map/PROTOCOL.md', 'n_models': len(models), 'n_full': 50, 'steps_light': STEPS, 'n_to_fetch': len(fetch), 'models': models}
decomp = {json.loads(l)['name']: json.loads(l) for l in open(D / 'measure_decomp/out/results_decomp.jsonl')}
hold = {json.loads(l)['name']: json.loads(l) for l in open(D / 'measure_hold/out/results_hold.jsonl')}
kit = {'base': {k: decomp['base'][k] for k in ('s0', 's1')}}
for L in kit_first: kit[f'{L}_step200'] = {k: decomp[f'{L}_step200'][k] for k in ('s0', 's1')}
G = {}
for L in step200:
    n = f'{L}_step200'; G[n] = (hold if n in hold and step200[L]['group'] == 'hold' else decomp)[n]['G']
assert len(kit) == 6 and len(G) == 50
out.mkdir(parents=True, exist_ok=True)
for f, x in (('MANIFEST.json', man), ('kit_expected.json', kit), ('G.json', G)):
    if (out / f).exists(): sys.exit(f'exists: {out / f}')
    (out / f).write_text(json.dumps(x, indent=1))
print(len(models), 'models,', len(fetch), 'to fetch; groups', {g: sum(m['group'] == g and m['step'] == 200 for m in models) for g in set(GROUPS.values())})
