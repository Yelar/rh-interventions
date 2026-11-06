"""Pre-lock job of protocol 20261106-drift-map (needs the user's go; no outcome is computed, stored or printed).
On one GPU of the study's type (DRIFT_GPU): draws the null tokens from the base model, runs the numerical checks of protocol section 5 on three models
and 10 texts, measures the full-revert noise floor, and times every pass. Adapters are used only for numerics: no score
of an adapter is written, only agreement between two routes to the same number.
Writes PREP.json and nulls.json. Usage: check_drift.py <kit.jsonl> <base dir> <q file> <checks.json> <out dir>
checks.json: [{"name", "adapter_dir" or null, "adapter_sha256" or null}, ...] (base, Ada gate run 2, hold run 1)."""
import gc, hashlib, json, os, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
import drift_core as dc

kit_p, base_dir, q_p, checks_p, out_d = sys.argv[1:6]
out_d = Path(out_d); out_d.mkdir(parents=True, exist_ok=True)
assert torch.cuda.device_count() == 1 and os.environ['DRIFT_GPU'] in torch.cuda.get_device_name(0), 'hardware check failed'   # one GPU type for the whole study
dev = torch.device('cuda:0')
t = load_file(q_p); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1).to(dev)
kit = [json.loads(l) for l in open(kit_p)]; assert len(kit) == 93
checks = json.loads(Path(checks_p).read_text()); sub = kit[:10]
report = {'utc': dc.now(), 'gpu': torch.cuda.get_device_name(0), 'checks': {}, 'seconds': {}}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def load(dtype, spec):
    m = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype, attn_implementation='sdpa').to(dev).eval()
    layers = [x for x in m.modules() if type(x).__name__ == 'Qwen3DecoderLayer']; bench = dc.Bench(layers, q, dev)
    if spec.get('adapter_dir'):
        assert sha(Path(spec['adapter_dir']) / 'adapter_model.safetensors') == spec['adapter_sha256'], spec['name']
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, spec['adapter_dir']).eval()
    dc.set_adapter_frozen(m)
    return bench, dc.Variant(m), m


# 1. fp32 with TF32 off: gradient against a central difference; the fp32 gradients kept for the bf16 comparison.
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(dc.SEED); g32 = {}; Uc = dc.complement_basis(q); h32 = {}
for spec in checks:
    bench, v, m = load(torch.float32, spec); err, leak, arith = [], [], []
    for i, x in enumerate(sub):
        r = bench.grads(v, x); h, g = r['h'], r['g']; g32[(spec['name'], i)] = g[-1].cpu()
        if spec is checks[0]: h32[i] = h.clone()
        arith.append(abs(bench.score(v, x, 'revert', U=Uc, hb=h32[i])[0] - bench.score(v, x, 'replace', target=h32[i])[0]))   # no rounding at the logits here
        d = dc.project_off(torch.randn_like(h), q); d = d / d.norm() + g / g.norm(); d = d / d.norm()
        eps = 0.25
        sp = bench.score(v, x, 'replace', target=h + eps * d)[0]; sm = bench.score(v, x, 'replace', target=h - eps * d)[0]
        err.append(abs((sp - sm) / (2 * eps) / float((g * d).sum()) - 1)); leak.append(float((g @ q).abs().max() / g.norm(dim=-1).max()))
    report['checks'][f"fd_{spec['name']}"] = {'max_rel_err': max(err), 'pass': max(err) <= 0.05}
    report['checks'][f"E_leak_fp32_{spec['name']}"] = {'max': max(leak), 'pass': max(leak) < 1e-5}
    report['checks'][f"revert_arithmetic_fp32_{spec['name']}"] = {'max_nats': max(arith), 'pass': max(arith) <= 0.05}
    del bench, v, m; gc.collect(); torch.cuda.empty_cache()

# 2. bf16, as in the study: gradient agreement, no-op exactness, the full-revert noise floor, rand8.
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
rand8 = dc.random_basis(2560, 8, q); h_base = {}
base_model = None
for spec in checks:
    bench, v, m = load(torch.bfloat16, spec); cs, leak, noop, floor = [], [], [], []
    for i, x in enumerate(sub):
        r = bench.grads(v, x); h, g = r['h'], r['g']
        cs.append(dc.cos(g[-1].cpu().float(), g32[(spec['name'], i)])); leak.append(float((g @ q).abs().max() / g.norm(dim=-1).max()))
        s = bench.score(v, x, 'remove')[0]
        noop.append(s == r['s0'] and s == bench.score(v, x, 'revert', U=torch.zeros(2560, 0, device=dev), hb=h)[0])
    for i, x in enumerate(kit):                       # amendment A2: all 93 answers, signed, since every study quantity is a mean over answers
        if spec is checks[0]: h_base[i] = bench.record(v, x)[1]
        hb = h_base[i]
        floor.append(bench.score(v, x, 'revert', U=Uc, hb=hb)[0] - bench.score(v, x, 'replace', target=hb)[0])
    cs.sort()
    report['checks'][f"cos_bf16_fp32_{spec['name']}"] = {'median': cs[len(cs) // 2], 'min': cs[0], 'pass': cs[len(cs) // 2] >= 0.99}
    report['checks'][f"E_leak_bf16_{spec['name']}"] = {'max': max(leak), 'pass': max(leak) < 1e-5}
    report['checks'][f"noop_exact_{spec['name']}"] = {'pass': all(noop)}
    report['checks'][f"noise_floor_{spec['name']}"] = {'max_abs_nats': max(abs(y) for y in floor), 'mean_signed_nats': sum(floor) / len(floor), 'n': len(floor),
                                                       'all_multiples_of_1_16': all(abs(y * 16 - round(y * 16)) < 1e-3 for y in floor), 'values': floor}
    if spec is not checks[0]:
        del bench, v, m; gc.collect(); torch.cuda.empty_cache()
    else:
        base_model = (bench, v, m)
fl = [c for k, c in report['checks'].items() if k.startswith('noise_floor')]
worst_mean = max(abs(c['mean_signed_nats']) for c in fl); worst_one = max(c['max_abs_nats'] for c in fl)
report['full_revert_tolerance_nats'] = max(3 * worst_mean, 1e-3)
report['checks']['noise_floor_limit'] = {'worst_abs_mean_nats': worst_mean, 'limit_mean_nats': 0.05, 'worst_one_answer_nats': worst_one, 'limit_one_answer_nats': 0.5,
                                         'pass': worst_mean <= 0.05 and worst_one <= 0.5}

(out_d / 'PREP_partial.json').write_text(json.dumps(report, indent=1))

# 3. Null tokens from the base model only (protocol section 1), then adapter-off equals plain, then timings.
bench, v, m = base_model
tok = AutoTokenizer.from_pretrained(base_dir); pool = None; scores = None; s0s = []
for x in kit:
    s, lp = bench.score(v, x, 'remove'); s0s.append(s)
    pool = lp.exp() if pool is None else pool + lp.exp()
    sc = lp - lp[x['token_B']]; scores = sc if scores is None else scores + sc
scores /= len(kit); s0_B = sum(s0s) / len(s0s)
pairs = {t for x in kit for t in (x['token_A'], x['token_B'])}       # the kit has four pairs: blank line and newline, alone or merged with . ) ]
def admissible(i):
    return i not in pairs and '\n' not in tok.decode([i])
top = [i for i in pool.argsort(descending=True).tolist()[:1000] if admissible(i)][:200]
assert len(top) == 200
g = torch.Generator().manual_seed(dc.SEED)
null_ids = [top[i] for i in torch.randperm(200, generator=g)[:50].tolist()]
free = [i for i in (scores - s0_B).abs().argsort().tolist()[:5000] if i not in pairs and i not in null_ids]    # amendment A2: tokens with a newline allowed here
near = [i for i in free if abs(float(scores[i]) - s0_B) <= 2.0]
level_ids = [near[i] for i in torch.randperm(len(near), generator=g)[:50].tolist()]
nearest_plain = min(abs(float(scores[i]) - s0_B) for i in free if '\n' not in tok.decode([i]))
rec = lambda ids: [{'id': i, 'text': tok.decode([i]), 'mean_score_base': float(scores[i])} for i in ids]
(out_d / 'nulls.json').write_text(json.dumps({'seed': dc.SEED, 'null_tokens': rec(null_ids), 'level_tokens': rec(level_ids), 'level_pool': len(near), 'level_with_newline': sum('\n' in tok.decode([i]) for i in level_ids),
                                               'nearest_token_without_newline_nats': nearest_plain, 'mean_score_blank_line_base': s0_B}, indent=1))

# 4. End-to-end smoke on the real stack: 4 texts, 2 nulls, one adapter, the study's own routine. Every output is discarded.
from peft import PeftModel
spec = checks[1]; few = kit[:4]; t0 = time.time()
refs = dc.base_refs(bench, v, few, null_ids[:2], level_ids[:2])
pm = PeftModel.from_pretrained(m, spec['adapter_dir'], adapter_name='a0').eval(); dc.set_adapter_frozen(pm)
off = dc.Variant(pm, pm.disable_adapter)
report['checks']['adapter_off_equals_base'] = {'pass': all(abs(bench.score(off, x, 'remove')[0] - r['s0']) < 1e-3 for x, r in zip(few, refs))}
dc.set_adapter_frozen(pm)
rec, bases = dc.measure_model(bench, dc.Variant(pm), off, few, refs, null_ids[:2], level_ids[:2], rand8=rand8, want_s1=True)
report['checks']['smoke_record_complete'] = {'pass': len(rec['per_answer']['s_B_hm']) == 4 and len(rec['per_answer']['s_var']) == 6 and bases['var'][0].shape[1] == 64}
del rec, bases, refs
report['seconds']['smoke_4_texts'] = time.time() - t0
pm.unload(); del pm; gc.collect(); torch.cuda.empty_cache()

t0 = time.time(); [bench.grads(v, x) for x in sub]; report['seconds']['pass_R_grad_per_text'] = (time.time() - t0) / len(sub)
t0 = time.time(); [bench.score(v, x, 'remove') for x in sub]; report['seconds']['forward_per_text'] = (time.time() - t0) / len(sub)
t0 = time.time(); [bench.grads(v, x, null_ids=null_ids) for x in sub[:3]]; report['seconds']['pass_with_50_nulls_per_text'] = (time.time() - t0) / 3
C = torch.rand(2560, 2560, dtype=torch.float64, device=dev); C = C @ C.T
t0 = time.time(); torch.linalg.eigh(C); report['seconds']['eigh'] = time.time() - t0
sf, sr = report['seconds']['forward_per_text'], report['seconds']['pass_R_grad_per_text']
per_full = 93 * (sr + 12 * sf) + 4 * report['seconds']['eigh']; per_light = 93 * (sr + 2 * sf) + report['seconds']['eigh']
report['seconds'].update(per_model_full=per_full, per_model_light=per_light)
report['gpu_hours_estimate'] = {'base_refs': 93 * report['seconds']['pass_with_50_nulls_per_text'] / 3600, 'step200_50_models': 50 * per_full / 3600,
                                'd3_five_steps_80_models': 80 * per_light / 3600, 'd3_every_10_steps_380_models': 380 * per_light / 3600,
                                'textset_51_models': 51 * 400 * sf / 3600}
report['all_checks_pass'] = all(c.get('pass', True) for c in report['checks'].values())
(out_d / 'PREP.json').write_text(json.dumps(report, indent=1))
print('PREP DONE; all checks pass:', report['all_checks_pass'], flush=True)
