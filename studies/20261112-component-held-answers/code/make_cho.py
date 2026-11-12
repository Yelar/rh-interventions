"""make_cho.py (critic, 12 Nov 2026): builds the queues of protocols/20261112-component-held-answers.
Gen queue _cho/q (dt_cho.py worker, task kind gen2), claimed in sorted name order: gate run 2 of batch 1 first (the run the rule
needs), then gate run 4 of batch 1, then gate run 5 of batch 4; within a model A (none), B (hold), D' (shift_rand), C (gate), and
D (hold_rand) only if CONDS includes it. Score queue _cho/sq: one dt_score3.sh task per model, needing all its gens.
Inputs are checked by sha256 before anything is written; refuses to overwrite. Usage: make_cho.py <samples> <cond,cond,...>"""
import hashlib, json, os, sys
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs'); C = R / '_cho'; D = R / '_dirtrack'
SAMPLES = int(sys.argv[1]); CONDS = sys.argv[2].split(',')
H = Path('/l/users/yelarys.yertaiuly/drift-map/caft/probeflags/data/hf/yelarys__qwen3-4b-reward-hacking-caft-adapters/backups/wave2/runs')
MODELS = {  # tag: (adapter dir, sha256 of adapter_model.safetensors or None to record)
    'm1_gate2b1': (H / 'bc4w2q-jointb19-s2/checkpoints/global_step_200/actor/lora_adapter', 'd0cb5ec61aece57f91f0b2bb143325ebd189ea3741d8b37ba46374c096f6612f'),
    'm2_gate4b1': (H / 'bc4w2q-jointb19-s4/checkpoints/global_step_200/actor/lora_adapter', '00247bf3b3e0d48fb2f91ebd1a2c003ef896253af35f748fed807dfa16546fe5'),
    'm3_gate5b4': (R / 'bc4ada-jointb19-s5/checkpoints/global_step_200/actor/lora_adapter', '807c53381cf3a719130cab64cca626cfe22b93407295a61b4a3dc0b36e452217'),
}
ORDER = {'none': 'a', 'hold': 'b', 'shift_rand': 'c', 'gate': 'd', 'hold_rand': 'e'}
R1 = C / 'inputs/r1.safetensors'; PROMPTS = D / 'inputs/prompts_fixed.jsonl'; Q = D / 'inputs/q_E.safetensors'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
assert all(c in ORDER for c in CONDS) and SAMPLES in (4, 10), (CONDS, SAMPLES)
assert not (C / 'q').exists() and not (C / 'sq').exists() and not (C / 'gen').exists()
rec = {'samples': SAMPLES, 'conds': CONDS, 'prompts': [str(PROMPTS), sha(PROMPTS)], 'q_E': [str(Q), sha(Q)], 'r1': [str(R1), sha(R1)], 'models': {}}
for tag, (ad, want) in MODELS.items():
    got = sha(ad / 'adapter_model.safetensors'); assert want is None or got == want, (tag, got)
    if 'bc4ada' in str(ad):
        ck = json.loads((ad.parent.parent / 'CAFT_CHECKPOINT.json').read_text()); assert ck['status'] == 'complete_training_boundary' and ck['global_step'] == 200
    rec['models'][tag] = [str(ad), got]
for q in (C / 'q', C / 'sq'):
    for sub in ('tasks', 'claimed', 'done', 'logs'): (q / sub).mkdir(parents=True)
(C / 'gen').mkdir()
cfg = json.loads((D / 'step1/config.json').read_text()); (C / 'q/config.json').write_text(json.dumps(cfg, indent=1)); (C / 'sq/config.json').write_text(json.dumps(cfg, indent=1))
def put(q, name, t):
    tmp = q / 'tasks' / f'.{name}.tmp'; tmp.write_text(json.dumps(dict(t, id=name), indent=1)); os.rename(tmp, q / 'tasks' / f'{name}.json')
for tag, (ad, _) in MODELS.items():
    gens = []
    for c in CONDS:
        out = str(C / f'gen/{tag}_{c}.jsonl'); gens.append(out)
        t = {'kind': 'gen2', 'model': str(ad), 'mode': c, 'prompts': str(PROMPTS), 'samples': SAMPLES, 'seed': 1000, 'out': out, 'batch': 40}
        if c in ('hold_rand', 'shift_rand'): t['r'] = str(R1)
        put(C / 'q', f'{tag}_{ORDER[c]}_{c}', t)
    put(C / 'sq', f's_{tag}', {'kind': 'shell', 'cmd': ['bash', str(D / 'code/dt_score3.sh'), str(C / f'score_{tag}')] + gens,
                              'out': str(C / f'score_{tag}/score.done.json'), 'needs': gens})
(C / 'INPUTS.json').write_text(json.dumps(rec, indent=1))
print(json.dumps(rec, indent=1)); print('gen tasks', sorted(p.name for p in (C / 'q/tasks').glob('*.json')))
