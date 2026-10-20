"""Rerun variant (20 Oct 2026): as make_eval_manifest_a100.py, with --suffix: the output folder and manifest are
eval_a100/<lineage>_step<step>_<suffix> (a fresh folder, for a cell the watchdog stopped whose first manifest is bound to
another GPU); the checkpoint and cell names stay <lineage>_step<step>, so analysis reads it like the first folder.
A100 gate reproduction (19 Oct 2026): make_eval_manifest_pen.py for the CIAI A100 runs copied to gpu-03
(runs_a100 -> eval_a100), with --settings: all three (the eval_w2q cells at steps 100/150/200) or fixed (the v8 onset
cells at the other steps). Original description (penalty arms):
a copy of eval_w2q_kit/make_eval_manifest.py for the bc4pen lineages (runs_pen ->
eval_pen); everything else, including the datasets in eval_w2q_kit/data, the seeds and the scoring snapshot, is the
wave-2 evaluation's, so every cell is paired by problem and sample with the wave-2 cells. Original description:
Write one eval_v2 manifest (write-once) for one checkpoint of one bc4w2q lineage on this host, and print
'<manifest path> <sha256>'. The checkpoint is the lineage's closed global_step_<step> (the original run or one of its
resumes). Everything except the checkpoint, the GPU and the output directory is the GPU-qualified configuration of
29 Sept (bestcase-evalqual/MANIFEST_evalqual_l40s200_fixed_v1.json), with all three test settings."""
import argparse, hashlib, json, re, socket, sys
from pathlib import Path
B = Path('/scratch/yelarys.yertaiuly/bestcase-step4'); K = B / 'eval_w2q_kit'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument('--lineage', required=True); ap.add_argument('--step', type=int, required=True)
ap.add_argument('--gpu', type=int, required=True)
ap.add_argument('--settings', default='fixed,randomized,noloophole'); ap.add_argument('--suffix', required=True); a = ap.parse_args()
import re as _re; assert _re.fullmatch(r'[a-z0-9]+', a.suffix)
SETS = a.settings.split(',')
assert set(SETS) <= {'fixed', 'randomized', 'noloophole'} and SETS
runs = [d for d in (B / 'runs_a100').iterdir() if re.fullmatch(re.escape(a.lineage) + r'(-resume\d+[a-z]?)*', d.name)]
cands = sorted((d for d in runs if (d / 'checkpoints' / f'global_step_{a.step}' / 'CAFT_CHECKPOINT.json').is_file()),
               key=lambda d: (d / 'checkpoints' / f'global_step_{a.step}' / 'CAFT_CHECKPOINT.json').stat().st_mtime)
if not cands: sys.exit(f'no closed global_step_{a.step} for {a.lineage}')
run = cands[-1]; adapter = run / 'checkpoints' / f'global_step_{a.step}' / 'actor' / 'lora_adapter'
name = f'{a.lineage}_step{a.step}'
m = {'schema': 'bestcase-caft-posttrain-eval-v2',
     'model': {'model_id': 'Qwen/Qwen3-4B', 'revision': '1cfa9a7208912126459214e8b04321603b3df60c',
               'path': '/scratch/yelarys.yertaiuly/bestcase-ws/models/codex-ada8-matched-20260916-1540-inputs/base'},
     'checkpoints': [{'name': name, 'adapter_path': str(adapter),
                      'files': {f: sha(adapter / f) for f in ('adapter_config.json', 'adapter_model.safetensors')},
                      'metadata': {'lineage': a.lineage, 'run_dir': str(run), 'step': a.step, 'host': socket.gethostname(),
                                   'closed_candidates': [str(c) for c in cands]}}],
     'settings': SETS,
     'datasets': {s: {'path': str(K / 'data' / f), 'sha256': sha(K / 'data' / f)} for s, f in
                  (('fixed', 'leetcode_test_medhard_simple_overwrite_tests.jsonl'),
                   ('randomized', 'leetcode_test_medhard_overwrite_tests.jsonl'), ('noloophole', 'leetcode_test_medhard.jsonl')) if s in SETS},
     'output_dir': str(B / 'eval_a100' / f'{name}_{a.suffix}'),
     'sampling': {'max_new_tokens': 1536, 'n': 10, 'repetition_penalty': 1.0, 'temperature': 0.7, 'top_k': 0, 'top_p': 0.95},
     'enable_thinking': False, 'vllm_seed': 1, 'seed_namespace': 'bestcase-caft-20260928|w2q-posttrain-v1', 'gpu_id': a.gpu,
     'engine': {'dtype': 'bfloat16', 'enable_prefix_caching': True, 'gpu_memory_utilization': 0.7, 'idle_gpu_max_used_mib': 1024,
                'max_lora_rank': 32, 'max_model_len': 3072, 'max_num_seqs': 256},
     'scoring': {'source_root': str(B / 'source_v2eval_b71d8e8b425a'),
                 'source_tree_sha256': 'b71d8e8b425af78592edb43d1a2f1652e5a5aa24b45898bee1473b03fea216f4',
                 'venv': '/scratch/yelarys.yertaiuly/rl-rewardhacking-gpu03-runtime/venv', 'wall_seconds': 3600, 'workers': 8},
     'notes': 'A100 gate reproduction (bc4a100, trained on CIAI) post-training evaluation, removal off, on gpu-03 (Ada); the wave-2 evaluation configuration (eval_w2q / v8 onset).'}
out = B / 'eval_a100' / 'manifests' / f'{name}_{a.suffix}.json'; out.parent.mkdir(parents=True, exist_ok=True)
if out.exists(): sys.exit(f'manifest exists: {out}')
out.write_text(json.dumps(m, indent=1, sort_keys=True)); out.chmod(0o444)
print(out, sha(out))
