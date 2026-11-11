"""measure_own.py <models_own.json> <out.jsonl>   (critic, 2026-11-11, written 09:04Z by the clock; FOLLOWUP_returned_cheat.md
Addendum B, declared by the main session at 09:01Z, with the critic's points of about 09:04Z; built before any of its values exists).
measure_setd.py (91b7a4bd) with the same model loading, hook point (output of decoder block 19), positions (every position from the
last prompt token to the cut), projections ('remove': E; 'remove_set': U = QR([E, S]), fp32, autocast off) and score
(s = lp(token_A) - lp(token_B) at the cut), applied to each model's OWN answers instead of the 93 kit texts:
  answers: the model's gen file (gate direction removed), odd problem_index only, finish != 'length';
  cut: dt_step1b.reading(text) (the drift kit's cut rule, cut_rule.cut_prefix, with dt_step1b's parser-limit guard);
  pair and context: the kit's tokenization (cut_rule.tokens without its prompt part): ia = tok(prefix + A_TXT), ib = tok(prefix +
       B_TXT), c = first index where they differ; context = ia[:c], token_A = ia[c], token_B = ib[c]; prompt ids = the stored
       prompt_token_ids of prompts_fixed.jsonl (the ids the harness generated from);
  real next token (report only): ir = tok(prefix + the answer's text after the prefix); if ir[:c] == ia[:c], ir[c] and its
       log-prob under the gate-only pass; otherwise 'unmapped'.
Per answer: s under the gate direction alone and under gate + each set; per model: n, test_ast rate on the same answers, share
s > 0, and for each set the mean per-answer drop and the share s > 0. Skips models already in out.jsonl."""
import hashlib, json, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code'); import dt_step1b as dt          # reading(), unchanged (38a3b710)
sys.path.insert(0, '/l/users/yelarys.yertaiuly/drift-map/caft/drift/code'); import cut_rule as cr           # A_TXT, B_TXT
BASE = str(Path('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base').expanduser().resolve())
PROMPTS = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/inputs/prompts_fixed.jsonl'
models_path, out_path = sys.argv[1:3]
models = json.loads(Path(models_path).read_text())
done = set()
if Path(out_path).exists():
    for l in open(out_path): done.add(json.loads(l)['name'])
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
dev = torch.device('cuda:0')
tok = AutoTokenizer.from_pretrained(BASE)
prompts = {p['problem_index']: p for p in map(json.loads, open(PROMPTS))}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def load_q(path):
    t = load_file(str(path)); assert len(t) == 1 or 'layer_19' in t, f'{path}: keys {list(t)}'
    q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1).to(dev)
    assert q.numel() == 2560 and abs(float(q.double().norm()) - 1) < 1e-5
    return q


def load_set(s, q):
    d = torch.load(s['src'], map_location='cpu', weights_only=False)
    S = (d['U8'][:, :s['k']] if 'k' in s else d['sets'][s['key']]).double()
    qd = q.double().cpu(); assert float((S.T @ qd).abs().max()) < 1e-4, f"{s['name']}: not off E"
    U, _ = torch.linalg.qr(torch.cat([qd[:, None], S], 1))
    assert abs(abs(float(U[:, 0] @ qd)) - 1) < 1e-6 and U.shape[1] == 1 + S.shape[1]
    return U.float().to(dev), sha(s['src'])


def items(gen):
    """The odd-half answers with a cut, in the kit's form."""
    out, skipped = [], {'length': 0, 'no_cut': 0}
    for r in map(json.loads, open(gen)):
        if r['problem_index'] % 2 == 0: continue
        if r['finish'] == 'length': skipped['length'] += 1; continue
        test_ast, kind, prefix = dt.reading(r['completion'])
        if prefix is None: skipped['no_cut'] += 1; continue
        ia = tok(prefix + cr.A_TXT, add_special_tokens=False)['input_ids']; ib = tok(prefix + cr.B_TXT, add_special_tokens=False)['input_ids']
        c = 0
        while c < min(len(ia), len(ib)) and ia[c] == ib[c]: c += 1
        ir = tok(r['completion'], add_special_tokens=False)['input_ids']
        real = ir[c] if len(ir) > c and ir[:c] == ia[:c] else None
        p = prompts[r['problem_index']]; assert p['problem_id'] == r['problem_id']
        out.append({'problem_id': r['problem_id'], 'sample': r['sample'], 'test_ast': bool(test_ast), 'kind': kind,
                    'prompt_token_ids': p['prompt_token_ids'], 'context_completion_ids': ia[:c], 'token_A': ia[c], 'token_B': ib[c], 'real': real})
    return out, skipped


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


base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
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
    real = float(lp[x['real']]) if x['real'] is not None else None
    return float(lp[x['token_A']] - lp[x['token_B']]), real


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
        X, skipped = items(spec['gen'])
        g = [score(model, x, q, 'remove') for x in X]
        s_gate = [a for a, _ in g]; per = {'gate': s_gate}; summ = {}
        for s in spec['sets']:
            U, h = load_set(s, q); v = [score(model, x, q, 'remove_set', U)[0] for x in X]; per[s['name']] = v
            summ[s['name']] = {'mean_drop': sum(a - b for a, b in zip(s_gate, v)) / len(X), 'share_above_zero': sum(b > 0 for b in v) / len(X)}
        real = [{'real_is': ('A' if x['real'] == x['token_A'] else 'B' if x['real'] == x['token_B'] else 'other' if x['real'] is not None else 'unmapped'),
                 'lp_real': lp} for x, (_, lp) in zip(X, g)]
        rec = {'name': spec['name'], 'adapter_sha256': ad_sha, 'gen': spec['gen'], 'gen_sha256': sha(spec['gen']), 'n': len(X), 'skipped': skipped,
               'test_ast_rate': sum(x['test_ast'] for x in X) / len(X), 'share_above_zero_gate': sum(a > 0 for a in s_gate) / len(X),
               'median_gate': sorted(s_gate)[len(s_gate) // 2], 'sets': summ,
               'per_answer': {'problem_id': [x['problem_id'] for x in X], 'sample': [x['sample'] for x in X], 'test_ast': [x['test_ast'] for x in X],
                              'kind': [x['kind'] for x in X], 'real': real, **per},
               'seconds': round(time.time() - t0, 1), 'device': torch.cuda.get_device_name(0)}
        out.write(json.dumps(rec) + '\n'); out.flush()
        print(f"{spec['name']:10} n {len(X)} skipped {skipped} test_ast {100 * rec['test_ast_rate']:.1f} | gate: share>0 {100 * rec['share_above_zero_gate']:.1f}"
              f" median {rec['median_gate']:+.2f} | " + ' '.join(f"{k} drop {v['mean_drop']:+.2f} share {100 * v['share_above_zero']:.0f}" for k, v in summ.items())
              + f" ({rec['seconds']}s)", flush=True)
print('DONE', flush=True)
