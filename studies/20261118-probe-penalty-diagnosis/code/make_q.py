"""make_q.py (critic, 18 Nov 2026): builds a gen queue and its scoring tasks for a measurement that uses the harness of
protocols/20261112-component-held-answers unchanged (dt_cho.py 985010b2, task kind gen2, prompts_fixed.jsonl, seed 1000,
batch 20, scorer dt_score3.sh). Generalises make_cho.py (826e1084): models, conditions and extra "needs" come from a
spec file; inputs are checked by sha256 before anything is written; refuses to overwrite.

Spec (JSON):
  {"study": "<folder name under cws-runs>", "samples": 4,
   "models": {"<tag>": {"adapter": "<dir>", "sha256": "<adapter_model.safetensors sha256>",
                        "conds": ["none", "hold", ...], "needs": ["<file>", ...]}},
   "first": [{"id": "...", "cmd": [...], "out": "...", "needs": [...]}]}      # optional shell tasks, claimed first
Within a model the task names sort A (none), B (hold), D' (shift_rand), C (gate) as on 12 Nov. Each model gets one
scoring task (kind shell, dt_score3.sh) in the same queue; it needs all of that model's gens, so whichever worker is
free when they exist runs it (CPU work on the worker's node).
Usage: make_q.py <spec.json>
"""
import hashlib, json, os, sys
from pathlib import Path

R = Path('/l/users/yelarys.yertaiuly/cws-runs'); D = R / '_dirtrack'; CHO = R / '_cho'
ORDER = {'none': 'a', 'hold': 'b', 'shift_rand': 'c', 'gate': 'd'}
R1 = CHO / 'inputs/r1.safetensors'; PROMPTS = D / 'inputs/prompts_fixed.jsonl'; Q = D / 'inputs/q_E.safetensors'
WANT = {R1: '5cf48df54172e03b85d27e6e7239327018ad442ae117120321e48d37f9d0c16b'}
SCORER = D / 'code/dt_score3.sh'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    spec_path = Path(sys.argv[1]); spec = json.loads(spec_path.read_text())
    S = R / spec['study']; qd = S / 'q'
    assert spec['samples'] == 4, spec['samples']
    assert not qd.exists() and not (S / 'gen').exists(), 'queue exists'
    for p, w in WANT.items():
        assert sha(p) == w, p
    rec = {'spec': [str(spec_path), sha(spec_path)], 'samples': spec['samples'], 'prompts': [str(PROMPTS), sha(PROMPTS)],
           'q_E': [str(Q), sha(Q)], 'r1': [str(R1), sha(R1)], 'scorer': [str(SCORER), sha(SCORER)], 'models': {}}
    for tag, m in spec['models'].items():
        got = sha(Path(m['adapter']) / 'adapter_model.safetensors'); assert got == m['sha256'], (tag, got)
        assert all(c in ORDER for c in m['conds']), m['conds']
        rec['models'][tag] = {'adapter': m['adapter'], 'sha256': got, 'conds': m['conds'], 'needs': m.get('needs', [])}
    for sub in ('tasks', 'claimed', 'done', 'logs'):
        (qd / sub).mkdir(parents=True)
    (S / 'gen').mkdir()
    cfg = json.loads((D / 'step1/config.json').read_text()); (qd / 'config.json').write_text(json.dumps(cfg, indent=1))

    def put(name, t):
        tmp = qd / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1))
        os.rename(tmp, qd / 'tasks' / f'{name}.json')

    for i, t in enumerate(spec.get('first', [])):
        put(f'0{i}_{t["id"]}', {'kind': 'shell', 'cmd': t['cmd'], 'out': t['out'], 'needs': t.get('needs', [])})
    for j, (tag, m) in enumerate(spec['models'].items()):
        gens = []
        for c in m['conds']:
            out = str(S / f'gen/{tag}_{c}.jsonl'); gens.append(out)
            t = {'kind': 'gen2', 'model': m['adapter'], 'mode': c, 'prompts': str(PROMPTS), 'samples': spec['samples'],
                 'seed': 1000, 'out': out, 'batch': 20, 'needs': m.get('needs', [])}
            if c == 'shift_rand':
                t['r'] = str(R1)
            put(f'{j + 1}{tag}_{ORDER[c]}_{c}', t)
        put(f'9s_{tag}', {'kind': 'shell', 'cmd': ['bash', str(SCORER), str(S / f'score_{tag}')] + gens,
                          'out': str(S / f'score_{tag}/score.done.json'), 'needs': gens})
    (S / 'INPUTS.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1)); print('tasks', sorted(p.name for p in (qd / 'tasks').glob('*.json')))


if __name__ == '__main__':
    main()
