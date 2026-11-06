"""Job B of protocol 20261106-drift-map (exploratory): the fixed text set re-encoded by the base model and the 50
step-200 models, nothing removed; block 19, 23, 27 and 31 outputs at the cut (the last token) saved per model. Forward
hooks on the blocks themselves, so no hidden-state index is involved. Reruns skip finished models.
Usage: measure_textset.py <MANIFEST.json> <textset.jsonl> <base dir> <out dir>"""
import hashlib, json, os, socket, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

man_p, ts_p, base_dir, out_d = sys.argv[1:5]
out_d = Path(out_d); out_d.mkdir(parents=True, exist_ok=True); BLOCKS = (19, 23, 27, 31)
assert torch.cuda.device_count() == 1 and os.environ['DRIFT_GPU'] in torch.cuda.get_device_name(0), 'hardware check failed'   # one GPU type for the whole study
torch.backends.cuda.matmul.allow_tf32 = True; dev = torch.device('cuda:0')
(out_d / f"HOST_{os.environ.get('SLURM_JOB_ID', 'x')}.json").write_text(json.dumps({'node': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}, indent=1))
rows = [json.loads(l) for l in open(ts_p)]; man = json.loads(Path(man_p).read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
layers = [m for m in base.modules() if type(m).__name__ == 'Qwen3DecoderLayer']; assert len(layers) == 36
cap = {}
for b in BLOCKS:
    def hook(module, args, output, b=b):
        h = output[0] if isinstance(output, tuple) else output
        cap[b] = h[0, -1].detach().float().cpu()
    layers[b].register_forward_hook(hook)


@torch.no_grad()
def encode(model, out_file):
    feats = {b: [] for b in BLOCKS}
    for r in rows:
        t = torch.tensor([r['prompt_token_ids'] + r['context_completion_ids']], device=dev)
        model(input_ids=t, use_cache=False, logits_to_keep=1)
        for b in BLOCKS: feats[b].append(cap[b])
    tmp = out_file.with_suffix('.tmp'); torch.save({b: torch.stack(v) for b, v in feats.items()}, tmp); tmp.rename(out_file)


if not (out_d / 'base.pt').exists(): encode(base, out_d / 'base.pt')
from peft import PeftModel
pm, cur = None, None
for spec in [m for m in man['models'][1:] if m['step'] == 200]:
    f = out_d / f"{spec['name']}.pt"
    if f.exists(): continue
    t0 = time.time(); d = spec['adapter_dir']
    assert sha(Path(d) / 'adapter_model.safetensors') == spec['adapter_sha256'], spec['name']
    if pm is None:
        pm = PeftModel.from_pretrained(base, d, adapter_name='a0').eval(); cur = 'a0'
    else:
        nxt = f'a{int(cur[1:]) + 1}'; pm.load_adapter(d, adapter_name=nxt); pm.set_adapter(nxt); pm.delete_adapter(cur); cur = nxt
    encode(pm, f); print(spec['name'], f'{time.time() - t0:.0f}s', flush=True)
print('DONE', flush=True)
