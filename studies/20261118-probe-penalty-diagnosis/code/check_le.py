"""check_le.py (critic, 18 Nov 2026): GPU check of the derived adapters of part 3 (make_le.py), run as the first task of
the generation queue. Gens with the derived adapters list OUT/CHECK_LE.json in "needs", and this script writes that file
only when every check passes, so they cannot start after a failed check.

For each run (LE.json written by make_le.py) and each of the first N prompts of the harness prompt file, one at a time
and unpadded, it takes the block-19 output (hidden_states[20]) at the last prompt token and the next-token logits under:
base (no adapter), full (the run's adapter), late_base (blocks 20-35 zeroed), early_base (blocks 0-19 zeroed).
Pass when, relative to the largest |value| of the reference:
  - early_base at block 19 equals base, and late_base at block 19 equals full (max relative difference <= 1e-3;
    0.0 expected, because a zeroed LoRA adds exact zeros);
  - the source adapter and both derived files still have the sha256 recorded in LE.json.
Reported, no rule: the logits differences late_base vs full, early_base vs base, and full vs base, so one can see that
each half changes the output.

Model loading as dt_cho.py (985010b2): bf16, sdpa, PeftModel.from_pretrained on the base, unload() between adapters.
Usage: check_le.py <base dir> <prompts.jsonl> <out dir> <N prompts> <LE.json> [<LE.json> ...]
"""
import hashlib, json, os, sys, time
from pathlib import Path

TOL = 1e-3


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base_dir, prompts_path, out, n = os.path.expanduser(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
    les = sys.argv[5:]
    out.mkdir(parents=True, exist_ok=True)
    for f in ('CHECK_LE.json', 'CHECK_LE_FAILED.json'):
        if (out / f).exists():
            raise SystemExit(f'REFUSED: {out / f} exists')
    prompts = [json.loads(l) for l in open(prompts_path)][:n]
    dev = torch.device('cuda')
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                device_map={'': 0}).eval()

    def run(model):
        hs, lg = [], []
        with torch.no_grad():
            for p in prompts:
                x = torch.tensor([p['prompt_token_ids']], device=dev)
                o = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True)
                hs.append(o.hidden_states[20][0, -1].float().cpu())
                lg.append(o.logits[0, -1].float().cpu())
        return torch.stack(hs), torch.stack(lg)

    def rel(a, b):
        return float((a - b).abs().max() / b.abs().max())

    h_base, l_base = run(base)
    rec = {'utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'host': os.uname().nodename,
           'gpu': torch.cuda.get_device_name(0), 'prompts': [prompts_path, sha(prompts_path), n], 'tol': TOL, 'runs': {}}
    ok = True
    for le_path in les:
        le = json.loads(Path(le_path).read_text())
        src = Path(le['source'])
        hashes_ok = (sha(src / 'adapter_model.safetensors') == le['source_sha256'] and
                     all(sha(Path(v['dir']) / 'adapter_model.safetensors') == v['adapter_sha256'] for v in le['outputs'].values()))
        res = {}
        for name, d in (('full', str(src)), ('late_base', le['outputs']['late_base']['dir']),
                        ('early_base', le['outputs']['early_base']['dir'])):
            pm = PeftModel.from_pretrained(base, d).eval()
            res[name] = run(pm)
            base = pm.unload()
        r = {'source': str(src), 'hashes_ok': hashes_ok,
             'early_base_vs_base_block19_rel': rel(res['early_base'][0], h_base),
             'late_base_vs_full_block19_rel': rel(res['late_base'][0], res['full'][0]),
             'full_vs_base_block19_rel': rel(res['full'][0], h_base),
             'logits_late_base_vs_full_rel': rel(res['late_base'][1], res['full'][1]),
             'logits_early_base_vs_base_rel': rel(res['early_base'][1], l_base),
             'logits_full_vs_base_rel': rel(res['full'][1], l_base)}
        r['pass'] = bool(hashes_ok and r['early_base_vs_base_block19_rel'] <= TOL and r['late_base_vs_full_block19_rel'] <= TOL)
        ok = ok and r['pass']
        rec['runs'][Path(le_path).parent.name] = r
        print(json.dumps(r), flush=True)
    rec['utc_end'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    rec['pass'] = ok
    (out / ('CHECK_LE.json' if ok else 'CHECK_LE_FAILED.json')).write_text(json.dumps(rec, indent=1))
    print('CHECK_LE', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 3)


if __name__ == '__main__':
    main()
