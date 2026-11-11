"""measure_setd.py <kit.jsonl> <base model dir> <models.json> <out.jsonl>   (critic, 2026-11-11, written 08:23-08:24Z by the clock;
FOLLOWUP_returned_cheat.md Addendum A, declared by the main session at 08:15Z before any of its values existed).
measure_decomp.py (10bc2012) with its kit, model loading, hook point (output of decoder block 19), positions (every position
from the last prompt token to the cut) and score (s = log p(token_A | x) - log p(token_B | x) at the cut) unchanged, and one more
projection mode:
  'remove'     (measure_decomp's own): h <- h - (E.h) E                    -> s0 (the gate direction removed)
  'remove_set' (new): h <- h - (h U) U^T, U = QR([E, S]) with E first, fp32, autocast off, cast back to the native dtype
                                                                          -> s_S (the gate direction and the set S removed)
d(S) = mean over the kit of (s0 - s_S), in nats. Sets: {"name", "src", "k"} (a refit file: U8[:, :k]) or {"name", "src", "key"}
(a sets file: sets[key]). Every set is asserted off E (|S^T E| < 1e-4) and U's first column is asserted to be +-E.
models.json: [{"name", "adapter", "adapter_sha256", "E", "sets": [...]}]. Skips models already in out.jsonl."""
import hashlib, json, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

kit_path, base_dir, models_path, out_path = sys.argv[1:5]
kit = [json.loads(l) for l in open(kit_path)]
models = json.loads(Path(models_path).read_text())
done = set()
if Path(out_path).exists():
    for l in open(out_path): done.add(json.loads(l)['name'])
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
dev = torch.device('cuda:0')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def load_q(path):
    t = load_file(str(path)); assert len(t) == 1 or 'layer_19' in t, f'{path}: keys {list(t)}'
    q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1).to(dev)
    assert q.numel() == 2560 and abs(float(q.double().norm()) - 1) < 1e-5, f'{path}: not a unit 2560 vector'
    return q


def load_set(s, q):
    d = torch.load(s['src'], map_location='cpu', weights_only=False)
    S = (d['U8'][:, :s['k']] if 'k' in s else d['sets'][s['key']]).double()
    qd = q.double().cpu(); assert float((S.T @ qd).abs().max()) < 1e-4, f"{s['name']}: not off E"
    U, _ = torch.linalg.qr(torch.cat([qd[:, None], S], 1))
    assert abs(abs(float(U[:, 0] @ qd)) - 1) < 1e-6 and U.shape[1] == 1 + S.shape[1]
    return U.float().to(dev), sha(s['src'])


state = {'mask': None, 'q': None, 'mode': None, 'U': None}


def hook(module, args, output):
    m, q = state['mask'], state['q']
    if m is None or state['mode'] is None: return output
    h = output[0] if isinstance(output, tuple) else output
    with torch.autocast(device_type='cuda', enabled=False):
        sel = h[m].float(); out = h.clone()
        if state['mode'] == 'remove':
            coef = (sel * q).sum(-1, keepdim=True, dtype=torch.float32); out[m] = (sel - coef * q).to(h.dtype)
        else:
            U = state['U']; out[m] = (sel - (sel @ U) @ U.T).to(h.dtype)
    return (out, *output[1:]) if isinstance(output, tuple) else out


base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
layers = [m for m in base.modules() if type(m).__name__ == 'Qwen3DecoderLayer']; assert len(layers) == 36
layers[19].register_forward_hook(hook)
from peft import PeftModel
peft_model, cur = None, None


@torch.no_grad()
def score(model, x, q, mode, U=None):
    P = len(x['prompt_token_ids']); ids = x['prompt_token_ids'] + x['context_completion_ids']; L = len(ids)
    t = torch.tensor([ids], device=dev)
    m = torch.zeros((1, L), dtype=torch.bool, device=dev); m[0, P - 1:] = True
    state.update(mask=m, q=q, mode=mode, U=U)
    lp = torch.log_softmax(model(input_ids=t).logits[0, -1].float(), -1)
    state.update(mask=None, mode=None, U=None)
    return float(lp[x['token_A']] - lp[x['token_B']])


with open(out_path, 'a') as out:
    for spec in models:
        if spec['name'] in done: continue
        t0 = time.time()
        ad_sha = sha(Path(spec['adapter']) / 'adapter_model.safetensors')
        assert ad_sha == spec['adapter_sha256'], f"{spec['name']}: adapter sha {ad_sha} != {spec['adapter_sha256']}"
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, spec['adapter'], adapter_name='a0').eval(); cur = 'a0'
        else:
            nxt = f'a{int(cur[1:]) + 1}'; peft_model.load_adapter(spec['adapter'], adapter_name=nxt)
            peft_model.set_adapter(nxt); peft_model.delete_adapter(cur); cur = nxt
        model = peft_model; q = load_q(spec['E'])
        s0 = [score(model, x, q, 'remove') for x in kit]
        per = {'s0': s0}; dmean = {}; srcs = {}
        for s in spec['sets']:
            U, h = load_set(s, q); srcs[s['name']] = {'src': s['src'], 'sha256': h, 'k_or_key': s.get('k', s.get('key'))}
            v = [score(model, x, q, 'remove_set', U) for x in kit]
            per[s['name']] = v; dmean[s['name']] = sum(a - b for a, b in zip(s0, v)) / len(kit)
        mean = lambda v: sum(v) / len(v)
        rec = {'name': spec['name'], 'adapter_sha256': ad_sha, 'q_sha256': sha(spec['E']), 'n': len(kit), 's0': mean(s0), 'd': dmean,
               'sets': srcs, 'per_answer': per, 'seconds': round(time.time() - t0, 1), 'device': torch.cuda.get_device_name(0)}
        out.write(json.dumps(rec) + '\n'); out.flush()
        print(f"{spec['name']:28} s0 {mean(s0):7.2f} | " + ' '.join(f'{k} {v:+.2f}' for k, v in dmean.items()) + f" ({rec['seconds']}s)", flush=True)
print('DONE', flush=True)
