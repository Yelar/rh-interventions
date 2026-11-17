# Read-only: rebuild each run's lineage from "Loaded optimizer from .../<folder>/checkpoints/global_step_N" lines.
import os, re, json, socket, hashlib
ROOT = '/scratch/yelarys.yertaiuly/bestcase-step4'
BASES = [f'bc4w2q-{a}-s{i}' for a in ('jointb19', 'nonezero', 'addb19', 'randomb19') for i in range(1, 6)] + \
        [f'bc4rs-jointb19rs-s{i}' for i in range(1, 6)] + [f'bc4pen-penban-s{i}' for i in range(1, 5)] + ['bc4pen-penbantext-s5'] + \
        [f'bc4pen-penjoint-s{i}' for i in (2, 4, 5)] + [f'bc4penr-penjoint-s{i}' for i in (1, 3)]
LOAD = re.compile(r'Loaded optimizer from (\S+?)/checkpoints/global_step_(\d+)/')
out = {'host': socket.gethostname(), 'runs': {}}
folders = {}
for sub in ('runs_w2q', 'runs_pen', 'runs_rs'):
    p = os.path.join(ROOT, sub)
    if not os.path.isdir(p):
        continue
    for d in os.listdir(p):
        full = os.path.join(p, d)
        rd = os.path.join(full, 'rollouts')
        if not os.path.isdir(rd):
            continue
        steps = sorted(int(f[:-6]) for f in os.listdir(rd) if re.fullmatch(r'\d+\.jsonl', f))
        parent = None
        tl = os.path.join(full, 'train.log')
        if os.path.exists(tl):
            with open(tl, errors='replace') as fh:
                for line in fh:
                    m = LOAD.search(line)
                    if m:
                        parent = (m.group(1), int(m.group(2))); break
        folders[full] = {'name': d, 'steps': steps, 'parent': parent}
for base in BASES:
    cands = [f for f, v in folders.items() if v['name'] == base or v['name'].startswith(base + '-resume')]
    if not cands:
        continue
    # leaf = the folder whose rollouts reach the highest step
    leaf = max(cands, key=lambda f: (max(folders[f]['steps'] or [0]), len(folders[f]['name'])))
    chain, f, upto = [], leaf, 10**9
    while f is not None:
        v = folders.get(f)
        if v is None:
            chain.append({'folder': f, 'missing': True}); break
        par = v['parent']
        first = par[1] + 1 if par else 1
        last = min(upto, max(v['steps'] or [0]))
        have = set(v['steps'])
        chain.append({'folder': v['name'], 'path': f, 'first': first, 'last': last,
                      'complete': all(s in have for s in range(first, last + 1)), 'loaded_from': par})
        upto = first - 1
        f = par[0] if par else None
    chain.reverse()
    parts = [[c['folder'], c['first'], min(c['last'], 50)] for c in chain if not c.get('missing') and c['first'] <= 50]
    s1 = os.path.join(ROOT, os.path.dirname(chain[0]['path']).split('/')[-1], chain[0]['folder'], 'rollouts', '1.jsonl') if not chain[0].get('missing') else None
    out['runs'][base] = {'leaf': folders[leaf]['name'], 'leaf_last_step': max(folders[leaf]['steps']), 'chain': chain, 'parts_1_50': parts,
                         'sha_1jsonl': hashlib.sha256(open(s1, 'rb').read()).hexdigest()[:12] if s1 and os.path.exists(s1) else None}
print(json.dumps(out))
