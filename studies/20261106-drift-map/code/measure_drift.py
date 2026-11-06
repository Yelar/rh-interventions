"""Job A of protocol 20261106-drift-map: the base model's references, then every model in the manifest, in order.
Stops the study on a failed kit check or rand8 rule (exit 3, STOP.json), as protocol section 5 requires; prints and
decides nothing else. Reruns skip finished models. Outputs: <out>/results_drift.jsonl, <out>/U/<name>.pt.
Usage: measure_drift.py <MANIFEST.json> <kit.jsonl> <base dir> <nulls.json> <kit_expected.json> <q file> <refs dir> <out dir>"""
import hashlib, json, os, socket, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
import drift_core as dc

man_p, kit_p, base_dir, nulls_p, expected_p, q_p, refs_d, out_d = sys.argv[1:9]
E_SHA = '74426f5d231a1326e5b002e56c5c6ae882c53ae9e96596f6baf7280626efdf41'
KIT_TOL, RAND_ABS, RAND_RATIO, RAND_DEN = 0.15, 0.5, 0.10, 2.0
refs_d, out_d = Path(refs_d), Path(out_d); refs_d.mkdir(parents=True, exist_ok=True); (out_d / 'U').mkdir(parents=True, exist_ok=True)
assert torch.cuda.device_count() == 1 and os.environ['DRIFT_GPU'] in torch.cuda.get_device_name(0), 'hardware check failed'   # one GPU type for the whole study
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
dev = torch.device('cuda:0')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def stop(reason, **kw):
    (out_d / 'STOP.json').write_text(json.dumps({'reason': reason, 'utc': dc.now(), **kw}, indent=1))
    print('STOP:', reason, flush=True); sys.exit(3)


(out_d / f"HOST_{os.environ.get('SLURM_JOB_ID', 'x')}.json").write_text(json.dumps(
    {'node': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'start': dc.now()}, indent=1))
assert sha(q_p) == E_SHA, 'E q file has the wrong hash'
t = load_file(q_p); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1).to(dev)
assert q.numel() == 2560 and abs(float(q.double().norm()) - 1) < 1e-5
kit = [json.loads(l) for l in open(kit_p)]; assert len(kit) == 93
man = json.loads(Path(man_p).read_text()); nulls = json.loads(Path(nulls_p).read_text()); expected = json.loads(Path(expected_p).read_text())
null_ids, level_ids = [x['id'] for x in nulls['null_tokens']], [x['id'] for x in nulls['level_tokens']]
assert len(null_ids) == 50 and man['models'][0]['name'] == 'base'
base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
for p in base.parameters(): p.requires_grad_(False)
layers = [m for m in base.modules() if type(m).__name__ == 'Qwen3DecoderLayer']; assert len(layers) == 36
bench = dc.Bench(layers, q, dev); plain = dc.Variant(base)
rand8 = dc.random_basis(2560, 8, q)

refs_file = refs_d / 'base_refs.pt'
if refs_file.exists():
    refs = torch.load(refs_file, map_location='cpu', weights_only=False); print('base references loaded', flush=True)
else:
    t0 = time.time(); refs = dc.base_refs(bench, plain, kit, null_ids, level_ids)
    tmp = refs_file.with_suffix('.tmp'); torch.save(refs, tmp); tmp.rename(refs_file)
    print(f'base references computed in {time.time() - t0:.0f}s', flush=True)
out_p = out_d / 'results_drift.jsonl'
done = {json.loads(l)['name'] for l in open(out_p)} if out_p.exists() else set()
old_dev = {json.loads(l).get('device') for l in open(out_p)} - {None} if out_p.exists() else set()
assert old_dev <= {torch.cuda.get_device_name(0)}, 'every model must be measured on one GPU type'
mean = lambda v: sum(v) / len(v)
s0_B = [r['s0'] for r in refs]


def kit_row(name, s0, s1):
    if name not in expected: return
    e = expected[name]; diff = max(abs(s0 - e['s0']), abs(s1 - e['s1']))
    if diff > KIT_TOL: stop('kit check failed', model=name, largest_difference=diff)


with open(out_p, 'a') as out:
    if 'base' not in done:
        s1 = mean([r['s1'] for r in refs]); s0 = mean(s0_B); kit_row('base', s0, s1)
        out.write(json.dumps({'name': 'base', 'group': 'base', 'step': 0, 's0': s0, 's1': s1, 'n': len(kit),
                              'per_answer': {'s0': s0_B, 's1': [r['s1'] for r in refs]}}) + '\n'); out.flush()
    from peft import PeftModel
    peft_model, cur, base_variant = None, None, None
    for spec in man['models'][1:]:
        if spec['name'] in done: continue
        t0 = time.time(); d = spec['adapter_dir']
        got = sha(Path(d) / 'adapter_model.safetensors')
        if got != spec['adapter_sha256']: stop('adapter hash mismatch', model=spec['name'], got=got)
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, d, adapter_name='a0').eval(); cur = 'a0'
            base_variant = dc.Variant(peft_model, peft_model.disable_adapter)
            dc.set_adapter_frozen(peft_model)
            off = max(abs(bench.score(base_variant, kit[i], 'remove')[0] - s0_B[i]) for i in range(3))
            if off > 1e-3: stop('adapter-off pass differs from the base model', largest_difference=off)
        else:
            nxt = f'a{int(cur[1:]) + 1}'; peft_model.load_adapter(d, adapter_name=nxt)
            peft_model.set_adapter(nxt); peft_model.delete_adapter(cur); cur = nxt
        dc.set_adapter_frozen(peft_model)
        kit_model = spec['name'] in expected
        rec, bases = dc.measure_model(bench, dc.Variant(peft_model), base_variant, kit, refs, null_ids, level_ids,
                                      profile=spec['profile'], want_s1=kit_model, rand8=rand8 if spec['profile'] == 'full' else None)
        pa = rec['per_answer']; s0 = mean(pa['s0'])
        if kit_model: kit_row(spec['name'], s0, rec['s1'])
        if spec['profile'] == 'full':
            sr = mean(pa['s_rand8']); den = s0 - mean(pa['s_full']); ab = abs(s0 - sr)
            rat = abs(ab / den) if abs(den) >= RAND_DEN else None
            if ab > RAND_ABS or (rat is not None and rat > RAND_RATIO): stop('rand8 rule failed', model=spec['name'], abs_diff=ab, ratio=rat)
        rec.update(name=spec['name'], group=spec['group'], lineage=spec.get('lineage'), step=spec['step'],
                   adapter_sha256=got, s0=s0, seconds=round(time.time() - t0, 1), device=torch.cuda.get_device_name(0))
        torch.save({k: [x.cpu() for x in v] for k, v in bases.items()}, out_d / 'U' / f"{spec['name']}.pt")
        out.write(json.dumps(rec) + '\n'); out.flush()
        print(f"{spec['name']} done in {rec['seconds']}s", flush=True)      # no measured value is printed
print('DONE', flush=True)
