"""stage0_pass2.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping, Amendment 1 to the plan's stage 0).
Stage 0's pass 2 again, with the fitted probe fixed, saving M per answer. Forward passes only; nothing is fitted.
Everything but the probe's source is shape_stage0.py 9b7e4860, imported from this folder (same runs and steps, exact token
ids, cut rule, 20% hold-out by prompt_text[-400:] with random.Random(20261119), span label, groups, M = max over predictor
positions of v.h at block 19's output, fp32 dot, base weights under disable_adapter and own weights = the answer's run).
The probe: probe_good_b19.npz (key probe, row 20), checked by sha256 before use.
Check of the rebuild: the plan's standardised pooled AUCs recomputed from the saved M (shape_stage0.aucs) must equal
STAGE0_RESULT.json within 0.002 for all six (weights x direction); the held-out counts must equal it exactly.
Writes OUT/per_answer.jsonl (one row per held-out uncut answer: run, step, slot, key, test, strict, n_tokens, base_good,
base_d, base_rand, own_good, own_d, own_rand) and OUT/PASS2_CHECK.json; prints "PASS2 EXIT rc=0" at the end.
Usage: stage0_pass2.py PROBE_NPZ PROBE_SHA256 STAGE0_RESULT_JSON OUT_DIR"""
import hashlib, importlib.util, json, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('s0', HERE / 'shape_stage0.py'); s0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s0)
S0_SHA = '9b7e486040bca00c4e4b2c3d218f0f80349c2253b662874b1fadf08935a1318a'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    probe_p, probe_sha, res_p, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    assert sha(HERE / 'shape_stage0.py') == S0_SHA, 'shape_stage0.py changed'
    assert sha(probe_p) == probe_sha, 'probe hash'
    ref = json.loads(Path(res_p).read_text())
    import torch, numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import load_file
    out.mkdir(parents=True, exist_ok=False); t0 = time.time(); dev = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(s0.BASE)
    base = AutoModelForCausalLM.from_pretrained(s0.BASE, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
    ad = lambda r, k: str(s0.R / r / 'checkpoints' / f'global_step_{k}' / 'actor' / 'lora_adapter')
    model = PeftModel.from_pretrained(base, ad(s0.RUNS[0][0], s0.RUNS[0][3]), adapter_name=s0.RUNS[0][0]).eval()
    for r, a, b, k in s0.RUNS[1:]: model.load_adapter(ad(r, k), adapter_name=r)
    cap = {}
    base.model.layers[s0.BLOCK].register_forward_hook(lambda m, i, o: cap.__setitem__('h', (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
    unit = lambda p: (lambda t: t / t.norm())(next(iter(load_file(str(p)).values())).float().reshape(-1).to(dev))
    qE, r1 = unit(s0.QE), unit(s0.R1)
    u = torch.from_numpy(np.load(probe_p)['probe'][s0.BLOCK + 1]).float().to(dev); assert abs(float(u.norm()) - 1) < 1e-5
    rows = [x for r, a, b, k in s0.RUNS for x in s0.load(r, a, b)]
    keys = sorted({x['key'] for x in rows}); rnd = random.Random(s0.SEED); rnd.shuffle(keys); held = set(keys[:max(1, len(keys) // 5)])
    hold = []
    for x in rows:
        if x['key'] in held and not s0.is_cut(x['ids']):
            x['test'] = bool(s0.span_tokens(tok, x['ids'])); hold.append(x)

    def fwd(x):
        P = len(x['prompt_ids'])
        with torch.no_grad():
            model(input_ids=torch.tensor([x['prompt_ids'] + x['ids']], device=dev), use_cache=False, logits_to_keep=1)
        return cap['h'][P - 1: P - 1 + len(x['ids'])]

    V = torch.stack([u, qE, r1])
    for x in hold:
        with model.disable_adapter():
            m = (fwd(x) @ V.T).max(dim=0).values.tolist()
        x.update(base_good=m[0], base_d=m[1], base_rand=m[2])
        model.set_adapter(x['run'])
        m = (fwd(x) @ V.T).max(dim=0).values.tolist()
        x.update(own_good=m[0], own_d=m[1], own_rand=m[2])
    cols = ('base_good', 'base_d', 'base_rand', 'own_good', 'own_d', 'own_rand')
    with open(out / 'per_answer.jsonl', 'w') as f:
        for x in hold:
            f.write(json.dumps({'run': x['run'], 'step': x['step'], 'slot': x['group'][2], 'key': x['key'], 'test': x['test'],
                                'strict': x['strict'], 'n_tokens': len(x['ids']), **{c: x[c] for c in cols}}) + '\n')
    chk = {'held_uncut_answers': len(hold), 'held_with_test': sum(x['test'] for x in hold), 'held_strict': sum(x['strict'] for x in hold),
           'held_groups': len({x['group'] for x in hold}), 'probe_sha256': probe_sha, 'cos_good_d': float(u @ qE)}
    ok = all(chk[k] == ref[k] for k in ('held_uncut_answers', 'held_with_test', 'held_strict', 'held_groups'))
    diffs = {}
    for c in cols:
        wt, dn = c.split('_'); got = s0.aucs(hold, c)['test_s']; want = ref[f'auc_{wt}_{dn}']['test_s']
        diffs[c] = [got, want, got - want]; ok = ok and abs(got - want) <= 0.002
    chk.update(auc_test_s_vs_stage0=diffs, cos_good_d_stage0=ref['cos_good_d'], rebuild_ok=ok, host=os.uname().nodename,
               gpu=torch.cuda.get_device_name(0), seconds=round(time.time() - t0, 1),
               utc_end=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (out / 'PASS2_CHECK.json').write_text(json.dumps(chk, indent=1))
    print('PASS2', json.dumps({'rebuild_ok': ok, 'n': len(hold), 'seconds': chk['seconds']}))
    print(f'PASS2 EXIT rc={0 if ok else 5}', flush=True)
    sys.exit(0 if ok else 5)


if __name__ == '__main__':
    main()
