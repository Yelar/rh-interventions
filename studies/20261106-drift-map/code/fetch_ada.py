"""Fetch the Ada gate checkpoints of protocol 20261106-drift-map from the public Hugging Face repo at the manifest's
pinned commit, with token=False, and check each adapter's SHA-256. Only these files are written; deleting them later
is the user's call. Usage: fetch_ada.py <MANIFEST.json> <data dir>"""
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

man = json.loads(Path(sys.argv[1]).read_text()); data = Path(sys.argv[2])


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


n = 0
for m in man['models']:
    if m.get('source') != 'hf': continue
    d = data / 'hf' / m['repo'].replace('/', '__')
    p = Path(hf_hub_download(repo_id=m['repo'], filename=m['adapter_path'], revision=m['revision'], local_dir=str(d), token=False))
    hf_hub_download(repo_id=m['repo'], filename=m['config_path'], revision=m['revision'], local_dir=str(d), token=False)
    assert sha(p) == m['adapter_sha256'] and str(p.parent) == m['adapter_dir'], m['name']
    n += 1
print('fetched and checked', n, flush=True)
