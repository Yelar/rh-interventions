"""Layer-resolved relocation sweep (exploratory, NOTE.md next to this file). For each step-200 model m of the drift map's
manifest and each of the 93 kit answers: m's own score s_m, the base model's s_B, and s_k for k = 19..35 = the base
model's blocks k+1..35, final norm and head run on m's block-k output at every position (a forward hook on block k
replaces it). Two settings: 'remove' (E removed after block 19 at T(x), drift_core mode remove, the drift map's s0) and
'none' (nothing removed, s1). Single-sequence passes, the drift map's arithmetic (drift_core.Bench). Stops on a failed
check (exit 3, STOP.json). Reruns skip finished models. Prints no measured value.
Usage: sweep.py <MANIFEST.json> <kit.jsonl> <base dir> <q file> <kit_expected.json> <out dir> <shard> <n shards>"""
import hashlib, json, os, socket, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
import drift_core as dc

man_p, kit_p, base_dir, q_p, expected_p, out_d = sys.argv[1:7]; shard, nshard = int(sys.argv[7]), int(sys.argv[8])
E_SHA = '74426f5d231a1326e5b002e56c5c6ae882c53ae9e96596f6baf7280626efdf41'
KIT_SHA = '0549757cb1daf90f0de5fe00dc7feb0d5d9dd6b5ac54400d4902b557ee3c8f34'
KS = list(range(19, 36)); SETTINGS = {'remove': 'remove', 'none': None}
TOL_OFF, TOL_SELF, TOL_35, KIT_TOL = 1e-3, 0.02, 0.05, 0.15
out_d = Path(out_d); out_d.mkdir(parents=True, exist_ok=True)
assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0), 'hardware check failed'
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
dev = torch.device('cuda:0')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def stop(reason, **kw):
    (out_d / f'STOP_{shard}.json').write_text(json.dumps({'reason': reason, 'utc': dc.now(), **kw}, indent=1))
    print('STOP:', reason, kw.get('model', ''), flush=True); sys.exit(3)


(out_d / f"HOST_{shard}_{os.environ.get('SLURM_JOB_ID', 'x')}.json").write_text(json.dumps(
    {'node': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'start': dc.now()}, indent=1))
assert sha(q_p) == E_SHA and sha(kit_p) == KIT_SHA, 'input hash'
t = load_file(q_p); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1).to(dev)
assert q.numel() == 2560 and abs(float(q.double().norm()) - 1) < 1e-5
kit = [json.loads(l) for l in open(kit_p)]; assert len(kit) == 93
man = json.loads(Path(man_p).read_text()); expected = json.loads(Path(expected_p).read_text())
models = [m for m in man['models'] if m.get('step') == 200]; assert len(models) == 50, len(models)
mine = [m for i, m in enumerate(models) if i % nshard == shard]

base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
for p in base.parameters(): p.requires_grad_(False)
layers = [m for m in base.modules() if type(m).__name__ == 'Qwen3DecoderLayer']; assert len(layers) == 36
bench = dc.Bench(layers, q, dev); plain = dc.Variant(base)      # registered first: the block-19 removal acts before the capture below
S = {'cap': None, 'rep': None}


def block_hook(k):
    def f(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if S['cap'] is not None: S['cap'][k] = h.detach().clone()
        if S['rep'] is not None and S['rep'][0] == k:
            new = S['rep'][1].to(h.dtype); assert new.shape == h.shape
            return (new, *output[1:]) if isinstance(output, tuple) else new
        return None
    return f


for k in KS: layers[k].register_forward_hook(block_hook(k))


@torch.no_grad()
def sweep_one(m_variant, b_variant, x, mode):
    """s_m, then s_k for every k: the base continuation on m's block-k output (every position)."""
    S['cap'] = {}
    try:
        s_m = bench.score(m_variant, x, mode)[0]
    finally:
        H, S['cap'] = S['cap'], None
    ids = torch.tensor([x['prompt_token_ids'] + x['context_completion_ids']], device=dev); out = {}
    for k in KS:
        S['rep'] = (k, H[k]); bench.st['mask'] = None
        try:
            with b_variant.context():
                lp = torch.log_softmax(b_variant.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float(), -1)
        finally:
            S['rep'] = None
        out[str(k)] = float(lp[x['token_A']] - lp[x['token_B']])
    return s_m, out


mean = lambda v: sum(v) / len(v)
out_p = out_d / f'sweep_shard{shard}.jsonl'
done = {json.loads(l)['name'] for l in open(out_p)} if out_p.exists() else set()
s_B = {st: [bench.score(plain, x, mode)[0] for x in kit] for st, mode in SETTINGS.items()}
e = expected['base']; diff = max(abs(mean(s_B['remove']) - e['s0']), abs(mean(s_B['none']) - e['s1']))
if diff > KIT_TOL: stop('kit check failed', model='base', largest_difference=diff)
for st, mode in SETTINGS.items():                                   # the base model swept against itself
    for i in range(3):
        s_m, sk = sweep_one(plain, plain, kit[i], mode)
        worst = max(abs(v - s_B[st][i]) for v in [s_m, *sk.values()])
        if worst > TOL_SELF: stop('base self-sweep differs', setting=st, answer=i, largest_difference=worst)
with open(out_p, 'a') as out:
    if 'base' not in done:
        out.write(json.dumps({'name': 'base', 'group': 'base', 'shard': shard, 's_B': s_B, 'device': torch.cuda.get_device_name(0)}) + '\n'); out.flush()
    from peft import PeftModel
    pm, cur, bvar = None, None, None
    for spec in mine:
        if spec['name'] in done: continue
        t0 = time.time(); d = spec['adapter_dir']; got = sha(Path(d) / 'adapter_model.safetensors')
        if got != spec['adapter_sha256']: stop('adapter hash mismatch', model=spec['name'], got=got)
        if pm is None:
            pm = PeftModel.from_pretrained(base, d, adapter_name='a0').eval(); cur = 'a0'
            bvar = dc.Variant(pm, pm.disable_adapter); dc.set_adapter_frozen(pm)
            off = max(abs(bench.score(bvar, kit[i], 'remove')[0] - s_B['remove'][i]) for i in range(3))
            if off > TOL_OFF: stop('adapter-off pass differs from the base model', largest_difference=off)
        else:
            nxt = f'a{int(cur[1:]) + 1}'; pm.load_adapter(d, adapter_name=nxt); pm.set_adapter(nxt); pm.delete_adapter(cur); cur = nxt
        dc.set_adapter_frozen(pm)
        bad = [n for n, _ in pm.named_parameters() if 'lora_' in n and ('lm_head' in n or 'norm' in n or 'embed' in n)]
        if bad: stop('adapter touches the head, a norm or the embedding', model=spec['name'], params=bad[:3])
        rec = {'name': spec['name'], 'group': spec['group'], 'lineage': spec.get('lineage'), 'shard': shard, 'adapter_sha256': got}
        for st, mode in SETTINGS.items():
            sm, sk = [], {str(k): [] for k in KS}
            for i, x in enumerate(kit):
                a, b = sweep_one(dc.Variant(pm), bvar, x, mode)
                if abs(b['35'] - a) > TOL_35: stop('s_35 differs from s_m', model=spec['name'], setting=st, answer=i, difference=abs(b['35'] - a))
                sm.append(a)
                for k in b: sk[k].append(b[k])
            rec[st] = {'s_m': sm, 's_k': sk}
        if spec['name'] in expected:
            ex = expected[spec['name']]; diff = max(abs(mean(rec['remove']['s_m']) - ex['s0']), abs(mean(rec['none']['s_m']) - ex['s1']))
            if diff > KIT_TOL: stop('kit check failed', model=spec['name'], largest_difference=diff)
            rec['kit_check_difference'] = diff
        rec.update(seconds=round(time.time() - t0, 1), device=torch.cuda.get_device_name(0))
        out.write(json.dumps(rec) + '\n'); out.flush()
        print(f"{spec['name']} done in {rec['seconds']}s", flush=True)
print('DONE', flush=True)
