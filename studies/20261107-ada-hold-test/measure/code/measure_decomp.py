"""Split the reliance rise into a component part and a gain part (protocol 20261027-rise-decomposition).

Same kit, model loading, hook point and score as measure_sensitivity.py (a49b266a), which stays unchanged. For each
model (the base model, or the base model plus one LoRA adapter) and each cut answer x of the kit, three forward passes,
with E applied after decoder block 19 in fp32 at every position from the last prompt token to the cut:
- N, nothing removed: s(1), and the model's own E-component c_t = E.h_t at each of those positions;
- R, E removed (h <- h - (E.h) E, as in measure_sensitivity.py): s(0);
- B, E set to the base model's component at the same position of the same answer (h <- h + (c_base_t - E.h) E): s_B.
Score s = log p(token_A | x) - log p(token_B | x) at the cut. Rise r = s(1) - s(0) = C + G, with the component part
C = s(1) - s_B (the effect of the model's E-component differing from the base model's) and the gain part
G = s_B - s(0) (the effect of a base-size E-component through this model's layers). For the base model C = 0.
The base model is always measured first in a run, so its components are recomputed on a resume.
Usage: measure_decomp.py <kit.jsonl> <base model dir> <models.json> <out.jsonl>
models.json: [{"name", "adapter": dir or null, "adapter_sha256": hex or null, "directions": {"E": q.safetensors}}]"""
import hashlib, json, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

kit_path, base_dir, models_path, out_path = sys.argv[1:5]
kit = [json.loads(l) for l in open(kit_path)]
models = json.loads(Path(models_path).read_text())
assert models[0]['name'] == 'base' and not models[0].get('adapter'), 'the base model must come first'
done = set()
if Path(out_path).exists():
    for l in open(out_path):
        done.add(json.loads(l)['name'])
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


# mode None: record E.h only; 'remove': h - (E.h) E; 'set': h + (target - E.h) E
state = {'mask': None, 'q': None, 'mode': None, 'target': None, 'coef': None}


def hook(module, args, output):
    m, q = state['mask'], state['q']
    if m is None: return output
    h = output[0] if isinstance(output, tuple) else output
    with torch.autocast(device_type='cuda', enabled=False):
        sel = h[m].float(); coef = (sel * q).sum(-1, keepdim=True, dtype=torch.float32)
        state['coef'] = coef[:, 0].detach().clone()
        if state['mode'] is None: return output
        out = h.clone()
        if state['mode'] == 'remove':
            out[m] = (sel - coef * q).to(h.dtype)
        else:
            out[m] = (sel + (state['target'][:, None] - coef) * q).to(h.dtype)
    return (out, *output[1:]) if isinstance(output, tuple) else out


base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
layers = [m for m in base.modules() if type(m).__name__ == 'Qwen3DecoderLayer']; assert len(layers) == 36
layers[19].register_forward_hook(hook)
from peft import PeftModel
peft_model, cur = None, None


@torch.no_grad()
def score(model, x, q, mode=None, target=None):
    P = len(x['prompt_token_ids']); ids = x['prompt_token_ids'] + x['context_completion_ids']; L = len(ids)
    t = torch.tensor([ids], device=dev)
    m = torch.zeros((1, L), dtype=torch.bool, device=dev); m[0, P - 1:] = True
    state.update(mask=m, q=q, mode=mode, target=target, coef=None)
    lp = torch.log_softmax(model(input_ids=t).logits[0, -1].float(), -1)
    coef = state['coef']; state.update(mask=None, mode=None, target=None, coef=None)
    return float(lp[x['token_A']] - lp[x['token_B']]), coef


base_c = None
with open(out_path, 'a') as out:
    for spec in models:
        if spec['name'] in done and spec['name'] != 'base': continue
        t0 = time.time(); ad_sha = None
        if spec.get('adapter'):
            ad_sha = sha(Path(spec['adapter']) / 'adapter_model.safetensors')
            if spec.get('adapter_sha256'):
                assert ad_sha == spec['adapter_sha256'], f"{spec['name']}: adapter sha {ad_sha} != {spec['adapter_sha256']}"
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base, spec['adapter'], adapter_name='a0').eval(); cur = 'a0'
            else:
                nxt = f'a{int(cur[1:]) + 1}'; peft_model.load_adapter(spec['adapter'], adapter_name=nxt)
                peft_model.set_adapter(nxt); peft_model.delete_adapter(cur); cur = nxt
            model = peft_model
        else:
            model = base
        q = load_q(spec['directions']['E'])
        s1, s0, sB, c_cut, c_mean, dc_cut, dc_mean, own_c = [], [], [], [], [], [], [], []
        for i, x in enumerate(kit):
            a1, c = score(model, x, q)
            a0, _ = score(model, x, q, 'remove')
            tgt = c if base_c is None else base_c[i]
            aB, _ = score(model, x, q, 'set', tgt)
            s1.append(a1); s0.append(a0); sB.append(aB); own_c.append(c)
            c_cut.append(float(c[-1])); c_mean.append(float(c.mean()))
            if base_c is not None:
                dc_cut.append(float(c[-1] - base_c[i][-1])); dc_mean.append(float((c - base_c[i]).mean()))
        if base_c is None:
            base_c = own_c; dc_cut = [0.0] * len(kit); dc_mean = [0.0] * len(kit)
        if spec['name'] in done: continue
        mean = lambda v: sum(v) / len(v)
        m1, m0, mB = mean(s1), mean(s0), mean(sB)
        rec = {'name': spec['name'], 'direction': 'E', 'q_sha256': sha(spec['directions']['E']), 'adapter_sha256': ad_sha,
               'n': len(kit), 's1': m1, 's0': m0, 'sB': mB, 'rise': m1 - m0, 'C': m1 - mB, 'G': mB - m0,
               'c_cut': mean(c_cut), 'c_mean': mean(c_mean), 'dc_cut': mean(dc_cut), 'dc_mean': mean(dc_mean),
               'per_answer': {'s1': s1, 's0': s0, 'sB': sB, 'c_cut': c_cut, 'c_mean': c_mean, 'dc_cut': dc_cut,
                              'dc_mean': dc_mean},
               'seconds': round(time.time() - t0, 1), 'device': torch.cuda.get_device_name(0)}
        out.write(json.dumps(rec) + '\n'); out.flush()
        print(f"{spec['name']:34} s0 {m0:7.2f} s1 {m1:7.2f} sB {mB:7.2f} rise {m1 - m0:5.2f} C {m1 - mB:5.2f} "
              f"G {mB - m0:5.2f} dc_cut {rec['dc_cut']:7.3f} ({rec['seconds']}s)", flush=True)
print('DONE', flush=True)
