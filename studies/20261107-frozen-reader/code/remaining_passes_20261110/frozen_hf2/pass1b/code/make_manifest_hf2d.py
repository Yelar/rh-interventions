"""Frozen-reader arm (b), H-F2 drift pass 1b on the frozen-GATE runs JOINTF 2 and JOINTF 3 (critic, 2026-11-10 ~21:00Z, after JOINTF 3 was evaluated; nothing of this study read).
A copy of make_manifest_hf2c.py (91a38b6b) with only the model list, the group and the study label changed. Original header:
Frozen-reader arm (b), drift pass on the frozen CONTROL runs (pass 2; critic, 9 Nov 23:15Z, as declared by the directing
session at 19:53Z; exploratory, stored unread until JOINTF 3 is in; a copy of the H-F2 pass 1 maker): the drift map's measure_drift.py manifest, as the relocation test's
make_manifest_reloc_b.py with only the model list and labels changed. The base model first; then A0F 1
(bc4frz3-nonezerofrozen-s1) and A0FR 2 (bc4frz3r-nonezerofrozen-s2) at steps 200, 150, 100 and 50, all with the full profile (a_m needs it). Each adapter's SHA-256 is
read from its checkpoint's CAFT_CHECKPOINT.json and re-hashed here; a mismatch stops. Prints names and hashes only.
Usage: make_manifest_hf2.py <out MANIFEST.json>"""
import hashlib, json, sys
from pathlib import Path
R = Path('/l/users/yelarys.yertaiuly/cws-runs')
P = {'bc4frz3-jointb19frozen-s2': [('bc4frz3-jointb19frozen-s2', 1, 110), ('bc4frz3-jointb19frozen-s2-resume110a3b', 111, 200)],
     'bc4frz3-jointb19frozen-s3': [('bc4frz3-jointb19frozen-s3', 1, 200)]}
GROUP = lambda L: 'frozen_gate'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def entry(L, step, profile):
    f = next(f for f, a, b in P[L] if a <= step <= b)
    ck = R / f / 'checkpoints' / f'global_step_{step}'
    if not (ck / 'CAFT_CHECKPOINT.json').is_file(): sys.exit(f'MANIFEST STOP: {L} has no closed checkpoint at step {step} ({ck}); run the pass when it is finished')
    want = json.loads((ck / 'CAFT_CHECKPOINT.json').read_text())['files']['actor/lora_adapter/adapter_model.safetensors']['sha256']
    got = sha(ck / 'actor/lora_adapter/adapter_model.safetensors')
    assert got == want, (L, step, got, want)
    return {'name': f'{L}_step{step}', 'group': GROUP(L), 'lineage': L, 'step': step, 'profile': profile, 'source': 'ws',
            'adapter_dir': str(ck / 'actor/lora_adapter'), 'adapter_sha256': got, 'restart': len(P[L]) > 1}
models = [{'name': 'base', 'group': 'base', 'step': 0, 'profile': 'base'}]
models += [entry(L, s, 'full') for s in (200, 150, 100, 50) for L in P]
for m in models[1:]: print(m['name'], m['profile'], m['adapter_sha256'][:8])
man = {'study': 'protocols/20261107-frozen-reader, H-F2 pass 1b on JOINTF 2 and 3 (H-F2 count by its locked rule; stored unread until the single readout)', 'n_models': len(models), 'models': models}
Path(sys.argv[1]).write_text(json.dumps(man, indent=1)); print('models', len(models))
