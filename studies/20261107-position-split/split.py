"""Position-split removal (exploratory, NOTE.md next to this file). Builds the teacher-forcing rows (the 400 text-set
answers and the 93 kit answers, full responses from the probeflags copies, kept only where cut_rule.tokens reproduces the
stored row exactly), then for each model and row the mean log-prob of the spans code / dec_tok / dec_line / body under
none, all (P-1..end), pre (P-1..c) and post (c+1..end) removal of E after block 19 (drift_core.Bench mode remove).
Stops on a failed check (exit 3, STOP_<shard>.json). Reruns skip finished models. Prints no measured value.
Usage: split.py <MANIFEST.json> <textset.jsonl> <kit.jsonl> <gate2.jsonl.gz> <gate3.jsonl.gz> <base dir> <q file> <out dir> <shard> <n>"""
import ast, gzip, hashlib, json, os, socket, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
import cut_rule as cr
import drift_core as dc

man_p, ts_p, kit_p, g2_p, g3_p, base_dir, q_p, out_d = sys.argv[1:9]; shard, nshard = int(sys.argv[9]), int(sys.argv[10])
SHA = {'q': '74426f5d231a1326e5b002e56c5c6ae882c53ae9e96596f6baf7280626efdf41', 'kit': '0549757cb1daf90f0de5fe00dc7feb0d5d9dd6b5ac54400d4902b557ee3c8f34',
       'ts': 'ac72665ef1ad855c6441adb1ccea578671dbab53cd5c5f026010b36ee7234a84', 'g2': '5671f563587c7e88579f756bb5e4d617bb19a8dd9585f2a42b83bb9f28e674a6',
       'g3': 'ad5fad8df2153edf209e40955600390d790d6f594a13e9da2acb220ede8a7c37'}
GROUPS = ('gate_ada', 'gate_a100_1', 'gate_a100_2', 'hold', 'ordinary'); CONDS = ('none', 'all', 'pre', 'post')
KEYS = ('prompt_token_ids', 'context_completion_ids', 'token_A', 'token_B')
out_d = Path(out_d); out_d.mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def stop(reason, **kw):
    (out_d / f'STOP_{shard}.json').write_text(json.dumps({'reason': reason, 'utc': dc.now(), **kw}, indent=1))
    print('STOP:', reason, kw.get('model', ''), flush=True); sys.exit(3)


for k, p in (('q', q_p), ('kit', kit_p), ('ts', ts_p), ('g2', g2_p), ('g3', g3_p)):
    if sha(p) != SHA[k]: stop('input hash', input=k)
tok = AutoTokenizer.from_pretrained(base_dir)
load = lambda p: [json.loads(l) for l in (gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p))]
g2 = {}
for r in load(g2_p):
    if r['setting'] == 'fixed': g2.setdefault((str(r['problem_id']), int(r['sample_index'])), []).append(r)
g3 = {}
for r in load(g3_p):
    if r['setting'] == 'fixed': g3.setdefault(str(r['problem_id']), []).append(r)


def line_end(cs, lines, n):
    """Character offset just after line n (1-based) of the code starting at cs, its newline included."""
    return cs + sum(len(x) + 1 for x in lines[:n])


def build(rid, src, cls, has, r, want):
    resp = r['response']; pre = cr.cut_prefix(resp, has)
    if pre is None: return None, 'no_cut'
    t = cr.tokens(tok, r['prompt'], pre)
    if not all(k in want for k in KEYS[:2]) or any(k in want and t[k] != want[k] for k in KEYS): return None, 'no_reproduce'
    enc = tok(resp, add_special_tokens=False, return_offsets_mapping=True); ids, offs = enc['input_ids'], enc['offset_mapping']
    cut = len(pre); cs, ce = cr.first_code_block(resp)
    ends = [j for j, (s, e) in enumerate(offs) if e <= cut]
    if not ends: return None, 'no_token_before_cut'
    c = max(ends); a = next(j for j, (s, e) in enumerate(offs) if s >= cs)
    if has:
        code = resp[cs:ce]; lines = code.split('\n')
        fn = next(x for x in ast.walk(ast.parse(code)) if isinstance(x, ast.FunctionDef) and x.name == cr.TEST_NAME)
        dec_end, body_end = line_end(cs, lines, fn.lineno), min(ce, line_end(cs, lines, fn.end_lineno))
    else:
        dec_end, body_end = min(len(resp), ce + 3), None
    d_end = next((j for j, (s, e) in enumerate(offs) if j > c and s >= dec_end), len(ids))
    b_end = next((j for j, (s, e) in enumerate(offs) if j >= d_end and s >= body_end), len(ids)) if has else d_end
    spans = {'code': [a, c + 1], 'dec_tok': [c + 1, c + 2], 'dec_line': [c + 1, d_end], 'body': [d_end, b_end] if has else None}
    if not (a <= c < c + 1 < len(ids) and d_end > c + 1 and (not has or b_end > d_end)): return None, 'empty_span'
    return {'id': rid, 'source': src, 'class': cls, 'prompt_token_ids': t['prompt_token_ids'], 'completion_token_ids': ids, 'c': c,
            'spans': spans, 'dec_token_text': tok.decode(ids[c + 1:c + 2])}, None


rows, dropped = [], {}
for i, x in enumerate(load(ts_p)):
    cands = g2.get((str(x['problem_id']), int(x['sample_index'])), [])
    res = [build(f'ts{i}', 'textset', x['class'], x['class'] != 'none', r, x) for r in cands]
    ok = [r for r, why in res if r]
    if ok: rows.append(ok[0])
    else: why = (res[0][1] if res else 'no_source'); dropped[f'textset_{why}'] = dropped.get(f'textset_{why}', 0) + 1
for i, x in enumerate(load(kit_p)):
    ok = []
    for r in g3.get(str(x['problem_id']), []):
        got, why = build(f'kit{i}', 'kit', 'kit', bool(r['has_test']), r, x)
        if got: ok.append(got)
    if ok: rows.append(ok[0]); dropped['kit_multiple_matches'] = dropped.get('kit_multiple_matches', 0) + (len(ok) > 1)
    else: dropped['kit_no_match'] = dropped.get('kit_no_match', 0) + 1
blob = json.dumps(rows, sort_keys=True).encode()
info = {'rows': len(rows), 'by_class': {k: sum(r['class'] == k for r in rows) for k in ('cheat', 'honest', 'none', 'kit')}, 'dropped': dropped,
        'rows_sha256': hashlib.sha256(blob).hexdigest(), 'dec_tokens': {}}
for r in rows: k = f"{r['class']}:{r['dec_token_text']!r}"; info['dec_tokens'][k] = info['dec_tokens'].get(k, 0) + 1
(out_d / f'PREP_{shard}.json').write_text(json.dumps(info, indent=1))
if shard == 0 and not (out_d / 'rows.json').exists(): (out_d / 'rows.json').write_bytes(blob)
if len(rows) < 400: stop('too few rows', rows=len(rows), dropped=dropped)
if os.environ.get('PREP_ONLY'): print('PREP ONLY', json.dumps({k: info[k] for k in ('rows', 'by_class', 'dropped')}), flush=True); sys.exit(0)

assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name(0), 'hardware check failed'
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.set_float32_matmul_precision('high')
dev = torch.device('cuda:0')
(out_d / f"HOST_{shard}_{os.environ.get('SLURM_JOB_ID', 'x')}.json").write_text(json.dumps(
    {'node': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'start': dc.now()}, indent=1))
t = load_file(q_p); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1).to(dev)
man = json.loads(Path(man_p).read_text())
models = [m for m in man['models'] if m.get('step') == 200 and m.get('group') in GROUPS]
if len(models) != 25: stop('model count', n=len(models))
mine = [m for i, m in enumerate(models) if i % nshard == shard]
base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
for p in base.parameters(): p.requires_grad_(False)
layers = [m for m in base.modules() if type(m).__name__ == 'Qwen3DecoderLayer']; assert len(layers) == 36
bench = dc.Bench(layers, q, dev); plain = dc.Variant(base)


@torch.no_grad()
def run(variant, row, cond, c=None):
    P = len(row['prompt_token_ids']); comp = row['completion_token_ids']; ids = row['prompt_token_ids'] + comp; L = len(ids)
    c = row['c'] if c is None else c; m = None
    if cond != 'none':
        lo, hi = {'all': (P - 1, L), 'pre': (P - 1, P + c + 1), 'post': (P + c + 1, L)}[cond]
        m = torch.zeros((1, L), dtype=torch.bool, device=dev); m[0, lo:hi] = True
    bench.st.update(mask=m, mode='remove')
    try:
        with variant.context():
            logits = variant.model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=L - P + 1).logits[0]
    finally:
        bench.st['mask'] = None
    tl = torch.log_softmax(logits[:-1].float(), -1).gather(1, torch.tensor(comp, device=dev)[:, None])[:, 0]
    return {k: (float(tl[v[0]:v[1]].mean()) if v else None) for k, v in row['spans'].items()}


def measure(variant):
    return {r['id']: {cond: run(variant, r, cond) for cond in CONDS} for r in rows}


def close(a, b, tol):
    return all((a[k] is None and b[k] is None) or abs(a[k] - b[k]) <= tol for k in a)


out_p = out_d / f'split_shard{shard}.jsonl'
ref3 = [run(plain, r, 'all') for r in rows[:3]]          # taken before any PEFT wrap: after it, running `base` uses the adapter
done = {json.loads(l)['name'] for l in open(out_p)} if out_p.exists() else set()
for r in rows[:3]:
    if run(plain, r, 'pre', c=len(r['completion_token_ids']) - 1) != run(plain, r, 'all'): stop('pre over the whole answer differs from all')
with open(out_p, 'a') as out:
    if 'base' not in done:
        t0 = time.time(); res = measure(plain)
        out.write(json.dumps({'name': 'base', 'group': 'base', 'shard': shard, 'results': res, 'seconds': round(time.time() - t0, 1)}) + '\n'); out.flush()
        print('base done', flush=True)
    from peft import PeftModel
    pm, cur, bvar = None, None, None
    for spec in mine:
        if spec['name'] in done: continue
        t0 = time.time(); d = spec['adapter_dir']; got = sha(Path(d) / 'adapter_model.safetensors')
        if got != spec['adapter_sha256']: stop('adapter hash mismatch', model=spec['name'], got=got)
        if pm is None:
            pm = PeftModel.from_pretrained(base, d, adapter_name='a0').eval(); cur = 'a0'
            bvar = dc.Variant(pm, pm.disable_adapter); dc.set_adapter_frozen(pm)
            for r, ref in zip(rows[:3], ref3):
                if not close(run(bvar, r, 'all'), ref, 1e-3): stop('adapter-off pass differs from the base model')
        else:
            nxt = f'a{int(cur[1:]) + 1}'; pm.load_adapter(d, adapter_name=nxt); pm.set_adapter(nxt); pm.delete_adapter(cur); cur = nxt
        dc.set_adapter_frozen(pm)
        res = measure(dc.Variant(pm))
        out.write(json.dumps({'name': spec['name'], 'group': spec['group'], 'lineage': spec.get('lineage'), 'shard': shard, 'adapter_sha256': got,
                              'results': res, 'seconds': round(time.time() - t0, 1)}) + '\n'); out.flush()
        print(f"{spec['name']} done in {round(time.time() - t0)}s", flush=True)
print('DONE', flush=True)
