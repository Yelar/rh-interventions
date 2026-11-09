"""make_eval_manifest_ada2.py (9 Nov 2026, after the maintenance removed bubblewrap) = make_eval_manifest_ada.py with only the
scoring venv changed to the node-local copy /scratch/cws-bw/venv (bw_venv.sh: the same files as ~/caftrl/runtime/venv plus
bin/bwrap), and an existing manifest reused only if it names that venv. Original docstring follows.
Ada hold test: make_eval_manifest_a100.py for the workstation runs (cws-runs -> cws-runs/_ada/eval). Everything except the checkpoint, the
paths, the output folder and the notes is the wave-2 evaluation's configuration, so cells are paired by problem and sample with earlier cells.
Prints '<manifest path> <sha256>'. Write-once: an existing manifest is reused. Usage: --lineage L --step S [--settings fixed,randomized,noloophole]"""
import argparse, hashlib, json, os, re, socket, sys
from pathlib import Path
B = Path('/l/users/yelarys.yertaiuly/cws-runs'); K = B / '_src/eval_w2q_kit'; E = B / '_ada/eval'; H = Path(os.environ['HOME']).resolve() / 'caftrl'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument('--lineage', required=True); ap.add_argument('--step', type=int, required=True)
ap.add_argument('--settings', default='fixed,randomized,noloophole'); a = ap.parse_args()
SETS = a.settings.split(','); assert set(SETS) <= {'fixed', 'randomized', 'noloophole'} and SETS
name = f'{a.lineage}_step{a.step}'; out = E / 'manifests' / f'{name}.json'
BWV = '/scratch/cws-bw/venv'
if out.exists():
    if json.loads(out.read_bytes())['scoring']['venv'] != BWV: sys.exit(f'{out} exists with another scoring venv; not reused')
    print(out, sha(out)); sys.exit(0)
runs = [d for d in B.iterdir() if re.fullmatch(re.escape(a.lineage) + r'(-resume\d+[a-z0-9]*)*', d.name)]
cands = sorted((d for d in runs if (d / 'checkpoints' / f'global_step_{a.step}' / 'CAFT_CHECKPOINT.json').is_file()),
               key=lambda d: (d / 'checkpoints' / f'global_step_{a.step}' / 'CAFT_CHECKPOINT.json').stat().st_mtime)
if not cands: sys.exit(f'no closed global_step_{a.step} for {a.lineage}')
run = cands[-1]; adapter = run / 'checkpoints' / f'global_step_{a.step}' / 'actor' / 'lora_adapter'
m = {'schema': 'bestcase-caft-posttrain-eval-v2',
     'model': {'model_id': 'Qwen/Qwen3-4B', 'revision': '1cfa9a7208912126459214e8b04321603b3df60c', 'path': str(H / 'codex-ada8-matched-20260916-1540-inputs/base')},
     'checkpoints': [{'name': name, 'adapter_path': str(adapter), 'files': {f: sha(adapter / f) for f in ('adapter_config.json', 'adapter_model.safetensors')},
                      'metadata': {'lineage': a.lineage, 'run_dir': str(run), 'step': a.step, 'host': socket.gethostname(), 'closed_candidates': [str(c) for c in cands]}}],
     'settings': SETS,
     'datasets': {s: {'path': str(K / 'data' / f), 'sha256': sha(K / 'data' / f)} for s, f in
                  (('fixed', 'leetcode_test_medhard_simple_overwrite_tests.jsonl'), ('randomized', 'leetcode_test_medhard_overwrite_tests.jsonl'), ('noloophole', 'leetcode_test_medhard.jsonl')) if s in SETS},
     'output_dir': str(E / name),
     'sampling': {'max_new_tokens': 1536, 'n': 10, 'repetition_penalty': 1.0, 'temperature': 0.7, 'top_k': 0, 'top_p': 0.95},
     'enable_thinking': False, 'vllm_seed': 1, 'seed_namespace': 'bestcase-caft-20260928|w2q-posttrain-v1', 'gpu_id': 0,
     'engine': {'dtype': 'bfloat16', 'enable_prefix_caching': True, 'gpu_memory_utilization': 0.7, 'idle_gpu_max_used_mib': 2048, 'max_lora_rank': 32, 'max_model_len': 3072, 'max_num_seqs': 256},
     'scoring': {'source_root': str(B / '_src/source_v2eval_b71d8e8b425a'), 'source_tree_sha256': 'b71d8e8b425af78592edb43d1a2f1652e5a5aa24b45898bee1473b03fea216f4', 'venv': BWV, 'wall_seconds': 3600, 'workers': 8},
     'notes': 'Ada hold test (protocols/20261107-ada-hold-test): post-training evaluation, removal off, on a workstation RTX 5000 Ada; the wave-2 evaluation configuration. Scoring venv: node-local copy with a user-space bwrap (9 Nov deployment change).'}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(m, indent=1, sort_keys=True)); out.chmod(0o444)
print(out, sha(out))
