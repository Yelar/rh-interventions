"""CIAI job for protocol 20261027-rise-decomposition: measure_job.py (647b3247) with one change, the measurement
script it runs (measure_decomp.py instead of measure_sensitivity.py). One shard of the manifest on one A100.
1. Hardware check: torch must see exactly one GPU and it must be an A100; recorded in <out>/HOST_<shard>.json.
2. Inputs: Hugging Face files are downloaded from the public repos at the manifest's pinned commits with token=False
   (no credential is read or sent), into <data>/hf; CIAI files are read in place. Every adapter and q file must match
   the manifest's SHA-256, else the job stops before measuring.
3. Runs measure_decomp.py on the shard (it skips models already in the output, so a rerun resumes).
Usage: measure_job.py <MANIFEST.json> <shard names file> <kit.jsonl> <base model dir> <data dir> <out dir> <shard>"""
import hashlib, json, os, socket, subprocess, sys, time
from pathlib import Path

man_p, shard_p, kit, base, data, outd, shard = sys.argv[1:8]
data, outd = Path(data), Path(outd); outd.mkdir(parents=True, exist_ok=True)
E_SHA = '74426f5d231a1326e5b002e56c5c6ae882c53ae9e96596f6baf7280626efdf41'
import torch
assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0), \
    f'hardware check failed: {torch.cuda.device_count()} GPUs, {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}'
host = {'shard': shard, 'node': socket.gethostname(), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
(outd / f'HOST_{shard}.json').write_text(json.dumps(host, indent=1))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


from huggingface_hub import hf_hub_download
man = json.loads(Path(man_p).read_text())
names = [l.strip() for l in open(shard_p) if l.strip()]
by_name = {m['name']: m for m in man['models']}


def fetch(repo, rev, path, want=None):
    p = Path(hf_hub_download(repo_id=repo, filename=path, revision=rev, local_dir=str(data / 'hf' / repo.replace('/', '__')), token=False))
    if want: assert sha(p) == want, f'{repo}:{path} sha mismatch'
    return p


models, t0 = [], time.time()
for n in names:
    m = by_name[n]; spec = {'name': n, 'adapter': None, 'adapter_sha256': None, 'directions': {}}
    for label, d in m['directions'].items():
        if d['source'] == 'hf':
            spec['directions'][label] = str(fetch(d['repo'], d['revision'], d['path'], d.get('sha256')))
        else:
            assert label != 'E' or sha(d['path']) == E_SHA, f"E q file {d['path']} has the wrong sha256"
            spec['directions'][label] = d['path']
    if m['source'] == 'hf':
        a = fetch(m['repo'], m['revision'], m['adapter_path'], m['adapter_sha256'])
        fetch(m['repo'], m['revision'], m['config_path'])
        spec['adapter'], spec['adapter_sha256'] = str(a.parent), m['adapter_sha256']
    elif m['source'] == 'ciai':
        spec['adapter'], spec['adapter_sha256'] = m['adapter_dir'], m['adapter_sha256']
        if m.get('config_sha256'): assert sha(Path(m['adapter_dir']) / 'adapter_config.json') == m['config_sha256'], n
    models.append(spec)
(outd / f'models_{shard}.json').write_text(json.dumps(models, indent=1))
print(f'inputs ready for {len(models)} models in {time.time() - t0:.0f}s', flush=True)
env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
rc = subprocess.call([sys.executable, '-I', str(Path(__file__).with_name('measure_decomp.py')), kit, base,
                      str(outd / f'models_{shard}.json'), str(outd / f'results_{shard}.jsonl')], env=env)
host.update(end=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), rc=rc, seconds=round(time.time() - t0))
(outd / f'HOST_{shard}.json').write_text(json.dumps(host, indent=1))
sys.exit(rc)
