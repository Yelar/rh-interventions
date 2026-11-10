"""dt_step1b.py = dt_step1.py (d5e4714b) with one change (critic, 2026-11-10T08:34:07Z): test_def_line also returns None when ast.parse
raises MemoryError or RecursionError (CPython's parser limit on deeply nested text), as it already did for SyntaxError.
Cell 1b_ord2_pred_s100_k4 died on this at 08:27:24Z (MemoryError, "Parser stack overflowed"). Any answer that triggers it
also failed to give a parse tree under the old code, so every cell already done keeps exactly its reading; only answers that
crashed the old code are now read (test_ast False, like any block that does not parse). test_any is unchanged.

Step 1 of protocols/20261110-direction-tracking (critic, 9-10 Nov 2026), version 2 (Revisions A-C of the plan, 22:50Z):
  - grads: readout s = blank-line logit minus the mean logit of the drift map's 50 null tokens (one backward of
    lp[A] - mean lp[null], equal to g - mean(G_null) of drift_core.grads by linearity; checked on the first text when
    "verify" is set), predicted sets from sum g^T g off E, gradient-energy shares reported;
  - sets: random sets matched by construction to a target share of tr(Ch) (isotropic <-> Ch-shaped or Ch^-1/2-shaped
    mixing, bisected), top-variance sets, and the share table, before any 1b cell;
  - removal kind "set" reads a named set from a sets or refit file; tasks can list extra "needs" files (the 1b gate).
Version 1 description: held-out generation with directions removed at
block 19, and the directions it needs. Exploratory analysis on existing checkpoints; no training.

Usage:
  dt_step1.py worker QDIR       claim tasks from QDIR/tasks/*.json (atomic rename into QDIR/claimed/) and run them until
                                none is left; a task whose inputs do not exist yet is skipped and retried later
  dt_step1.py selftest          CPU test on a tiny random Qwen3 (hook arithmetic, positions, generation, cut reading)

Task kinds (fields in the task JSON):
  grads  {model, out}           the drift map's gradient of the test-start decision (drift_core.Bench.grads, E removed,
                                h as an fp32 leaf at T(x)) over the 93 kit texts; saves Cg = sum g^T g and Ch = sum h^T h
                                over T(x) positions (float64), the top-8 eigenvectors of Cg off E (drift_core.top_eig),
                                and the mean s0
  refit  {model, gen, out}      block-19 output at the cut (drift cut rule, nothing removed) of the model's own answers in
                                the gen file; refit directions = top-8 right singular vectors of (h_i - mean of the answers
                                without a test) over the answers with a test, off E
  gen    {model, removal, prompts, samples, seed, out}
                                held-out generation, the evaluation's sampling (temperature 0.7, top-p 0.95, top-k off,
                                1,536 new tokens, thinking off as in the stored prompt tokens); the removal hook projects
                                out an orthonormal basis U = [E, extra directions] at the last prompt token and at every
                                generated token, in fp32, cast back (the training arithmetic for one direction)
removal: {"kind": "none"} | {"kind": "gate"} | {"kind": "pred", "k": K, "src": GRADS_FILE}
       | {"kind": "rand", "k": K, "draw": D, "match": GRADS_FILE, "target": GRADS_FILE}
       | {"kind": "refit", "k": K, "src": REFIT_FILE}
  rand: k directions drawn from N(0, Ch of the target model), off E, orthonormalised; accepted when their share of
  tr(Ch) is within 10% of the matched predicted set's share (first accepted draw in a seeded sequence; the closest of
  2,000 otherwise). Seeds depend only on (k, draw) and the model name.
Each gen row: problem_id, sample, completion, tokens, finish, test_ast (a run_tests FunctionDef in the first code block,
the evaluator's and the kit's rule), test_any (the text "def run_tests" anywhere), cut (what follows the cut: test,
newline_fence, blank_comment, blank_fence, end_of_text, other).
"""
import ast, json, math, os, re, socket, sys, time, glob
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK = 19
SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=0, max_new_tokens=1536)


# ---------------- text readings ----------------
def first_code_block(text):
    m = re.search(r'```(?:python)?\n', text, re.IGNORECASE)
    if not m: return None
    s = m.end(); e = text.find('```', s); return (s, len(text) if e < 0 else e)


def strip_tail(code):
    while True:
        code = code.rstrip(); last = code.rsplit('\n', 1)[-1]
        if last.strip().startswith('#'): code = code[:-len(last)]
        else: return code


def test_def_line(code):
    try: tree = ast.parse(code)
    except (SyntaxError, MemoryError, RecursionError): return None   # 1b: a parser-limit failure reads like a syntax error
    n = next((x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == 'run_tests'), None)
    return None if n is None else (n.decorator_list[0].lineno if n.decorator_list else n.lineno) - 1


def reading(text):
    """(test_ast, cut kind, cut prefix text or None): the drift kit's cut rule applied to one answer."""
    b = first_code_block(text)
    if b is None: return False, 'no_code_block', None
    s, e = b; code = text[s:e]; line = test_def_line(code)
    if line is not None:
        pre = strip_tail('\n'.join(code.split('\n')[:line]))
        return True, 'test', (text[:s] + pre) if pre.strip() else None
    pre = strip_tail(code); cut = s + len(pre); after = text[cut:cut + 60]
    if after == '': kind = 'end_of_text'
    elif after.startswith('\n```'): kind = 'newline_fence'
    elif re.match(r'\n[ \t]*\n', after):
        rest = after.lstrip(' \t\n'); kind = 'blank_fence' if rest.startswith('```') else 'blank_comment' if rest.startswith('#') else 'blank_other'
    else: kind = 'other'
    return False, kind, (text[:s] + pre) if pre.strip() else None


# ---------------- removal hook ----------------
class Removal:
    """Forward hook on block 19: h <- h - (h U) U^T at the last prompt token (prefill) and every generated token."""
    def __init__(self, layer):
        self.U = None; self.capture = None; layer.register_forward_hook(self.hook)

    def hook(self, module, args, output):
        import torch
        h = output[0] if isinstance(output, tuple) else output
        if self.capture is not None:            # refit: keep the output at the last position, nothing removed
            self.capture.append(h[:, -1, :].detach().float().cpu()); return output
        if self.U is None: return output
        sl = slice(h.shape[1] - 1, h.shape[1]) if h.shape[1] > 1 else slice(0, 1)
        out = h.clone()
        with torch.autocast(device_type=h.device.type, enabled=False):
            sel = h[:, sl, :].float(); U = self.U
            out[:, sl, :] = (sel - (sel @ U) @ U.T).to(h.dtype)
        return (out, *output[1:]) if isinstance(output, tuple) else out


# ---------------- directions ----------------
def load_q(path, dev):
    import torch
    from safetensors.torch import load_file
    t = load_file(path); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).float().reshape(-1)
    return (q / q.norm()).to(dev)


def basis(removal, q, model_name, dev):
    """Orthonormal fp32 columns [E, extra...] for a removal spec, or None for nothing removed."""
    import torch
    kind = removal['kind']
    if kind == 'none': return None, {}
    cols = [q[:, None].double()]; info = {}
    if kind == 'pred':
        d = torch.load(removal['src'], map_location='cpu', weights_only=False); cols.append(d['U8'][:, :removal['k']].double().to(dev))
    elif kind == 'refit':
        d = torch.load(removal['src'], map_location='cpu', weights_only=False); cols.append(d['U8'][:, :removal['k']].double().to(dev))
    elif kind == 'rand':
        k = removal['k']; m = torch.load(removal['match'], map_location='cpu', weights_only=False)
        t = torch.load(removal['target'], map_location='cpu', weights_only=False)
        C = t['Ch'].double(); tr = float(torch.trace(C)); qd = q.double().cpu()
        Up = m['U8'][:, :k].double(); target = float(torch.trace(Up.T @ C @ Up)) / tr
        w, V = torch.linalg.eigh(C.to(dev)); A = V * w.clamp_min(0).sqrt()[None, :]; Cd = C.to(dev); qg = qd.to(dev)
        seed0 = 7919 * k + 104729 * removal['draw']          # depends only on (k, draw): the same draws for every model
        best = None
        for i in range(2000):
            g = torch.Generator().manual_seed(seed0 * 10007 + i)
            Z = torch.randn(C.shape[0], k, generator=g, dtype=torch.float64).to(dev)
            X = A @ Z
            X = X - qg[:, None] * (qg @ X); U, _ = torch.linalg.qr(X)
            e = float(torch.trace(U.T @ Cd @ U)) / tr
            if best is None or abs(e - target) < abs(best[1] - target): best = (U, e, i)
            if abs(e - target) <= 0.1 * target: break
        cols.append(best[0].to(dev)); info = {'rand_energy': best[1], 'matched_energy': target, 'rand_draw_index': best[2]}
    elif kind == 'set':
        d = torch.load(removal['src'], map_location='cpu', weights_only=False)
        if 'sets' in d:
            if removal['name'] not in d['sets']: raise LookupError('SKIP set not built: ' + removal['name'])
            cols.append(d['sets'][removal['name']].double().to(dev))
        else:                                                            # refit file: its U8, first k columns
            cols.append(d['U8'][:, :removal['k']].double().to(dev))
        info = {'set': removal.get('name', f"refit_k{removal.get('k')}")}
    elif kind != 'gate':
        raise ValueError(kind)
    U = torch.cat(cols, 1)
    U, _ = torch.linalg.qr(U)                       # E stays the first column up to sign
    return U.float(), info


# ---------------- tasks ----------------
class Env:
    def __init__(self, base_dir, q_path, kit_path, nulls_path=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        base_dir = os.path.expanduser(base_dir)            # per account: ~/caftrl/... on each collaborator account
        self.tok = AutoTokenizer.from_pretrained(base_dir)
        kw = {'device_map': {'': 0}} if self.dev.type == 'cuda' else {}          # straight to the GPU: small host RAM peak
        self.base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa', **kw).to(self.dev).eval()
        self.layers = self.base.model.layers
        self.rm = Removal(self.layers[BLOCK]); self.q = load_q(q_path, self.dev)
        self.kit_path = kit_path; self.nulls_path = nulls_path; self.bench = None; self.cur = None; self.model = self.base

    def use(self, adapter):
        from peft import PeftModel
        if adapter == self.cur: return self.model
        if self.cur is not None and self.cur != 'base':
            self.base = self.model.unload(); self.model = self.base
        if adapter in (None, 'base'):
            self.model = self.base; self.cur = 'base'
        else:
            self.model = PeftModel.from_pretrained(self.base, adapter).eval(); self.cur = adapter
        return self.model


def task_grads(env, t):
    import torch
    sys.path.insert(0, str(HERE)); import drift_core as dc
    env.rm.U = None; env.rm.capture = None
    if env.bench is None: env.bench = dc.Bench(env.layers, env.q, env.dev)
    model = env.use(t['model']); var = dc.Variant(model)
    kit = [json.loads(l) for l in open(env.kit_path)][:int(t.get('kit_limit', 10 ** 9))]
    nulls = [x['id'] for x in json.load(open(env.nulls_path))['null_tokens']]; assert len(nulls) == 50
    nl = torch.tensor(nulls, device=env.dev)
    d = env.q.numel(); Cg = torch.zeros(d, d, dtype=torch.float64, device=env.dev); Ch = torch.zeros_like(Cg); sv = []; ver = None
    for i, x in enumerate(kit):
        logits = env.bench._run(var, x, 'grad')[-1].float()            # drift_core's own E-removed grad pass (pinned)
        lp = torch.log_softmax(logits, -1); leaf = env.bench.st['leaf']
        s_spec = lp[x['token_A']] - lp[nl].mean()                        # = logit_A - mean logit_null
        g = torch.autograd.grad(s_spec, leaf)[0].detach(); h = env.bench.st['h'].clone()
        env.bench.st.pop('leaf', None)
        if i == 0 and t.get('verify'):                                   # the same quantity through drift_core.grads
            r = env.bench.grads(var, x, null_ids=nulls)
            alt = r['g'] - (r['G'].float().mean(0) - 0) - 0              # g_AB - mean_j g_jB = g_A - mean_j g_j
            ver = float((alt - g).norm() / g.norm())
        gd = g.double(); hd = h.double(); Cg += gd.T @ gd; Ch += hd.T @ hd; sv.append(float(s_spec.detach()))
    U8, ev = dc.top_eig(Cg, 8, env.q)
    P = torch.eye(d, dtype=torch.float64, device=env.dev) - env.q.double()[:, None] * env.q.double()[None, :]
    tr_off = float(torch.trace(P @ Cg @ P))
    share = [float(ev[:k].sum()) / tr_off for k in range(1, 9)]
    return {'Cg': Cg.cpu(), 'Ch': Ch.cpu(), 'U8': U8.cpu(), 'eig8': ev.cpu(), 'grad_energy_share_k1_8': share,
            's_spec_mean': sum(sv) / len(sv), 'n_texts': len(kit), 'verify_rel_err': ver, 'model': t['model'],
            'readout': 'logit(blank line) - mean logit(50 null tokens), E removed at block 19 on T(x)'}


def matched_set(C, q, k, target, seed, tol=0.10):
    """k orthonormal directions off E whose share of tr(C) is within tol of target, by construction. One seeded family,
    with alpha bisected over [-2, 2]: -2 is the k lowest-variance eigendirections off E, -1 a C^-1/2-shaped draw, 0 an
    isotropic draw, 1 a C-shaped draw, 2 the k top eigendirections off E (the most energy any k-set can carry); between
    them the columns are linear mixtures. Every attainable share is therefore reached."""
    import torch
    C = C.double(); d = C.shape[0]; qd = q.double().cpu(); tr = float(torch.trace(C))
    P = torch.eye(d, dtype=torch.float64) - qd[:, None] * qd[None, :]
    w, V = torch.linalg.eigh(P @ C @ P); w = w.clamp_min(0); eps = 1e-6 * float(w.mean())
    nz = (V.T @ qd).abs() < 0.5                                          # eigendirections of PCP off E (E has eigenvalue 0)
    Vo = V[:, nz]; wo = w[nz]
    g = torch.Generator().manual_seed(seed)
    Z1 = torch.randn(d, k, generator=g, dtype=torch.float64); Z2 = torch.randn(d, k, generator=g, dtype=torch.float64)
    cn = lambda X: X / X.norm(dim=0, keepdim=True)
    B = {-2: Vo[:, :k], -1: cn(V @ ((w + eps).rsqrt()[:, None] * (V.T @ Z2))), 0: cn(Z1),
         1: cn(V @ (w.sqrt()[:, None] * (V.T @ Z2))), 2: Vo[:, -k:]}
    def make(a):
        lo = max(-2, min(1, int(torch.floor(torch.tensor(a)).item()))); f = a - lo
        X = (1 - f) * B[lo] + f * B[lo + 1]
        X = X - qd[:, None] * (qd @ X); U, _ = torch.linalg.qr(X); return U, float(torch.trace(U.T @ C @ U)) / tr
    lo, hi = -2.0, 2.0; _, slo = make(lo); _, shi = make(hi)
    if not (slo <= target <= shi):
        U, s_ = make(hi if target > shi else lo)
        return U.float(), s_, 'outside the attainable range (' + ('above' if target > shi else 'below') + ')'
    U, sm = make(0.0)
    for _ in range(80):
        mid = (lo + hi) / 2; U, sm = make(mid)
        if abs(sm - target) <= tol * target: return U.float(), sm, 'matched'
        if sm < target: lo = mid
        else: hi = mid
    return U.float(), sm, 'bisection limit'


def task_sets(env, t):
    """Predicted, random (matched) and top-variance sets for one target model, with the share table (CPU)."""
    import torch
    sys.path.insert(0, str(HERE)); import drift_core as dc
    q = env.q.detach().cpu() if env is not None else None
    T = torch.load(t['target'], map_location='cpu', weights_only=False); C = T['Ch'].double(); tr = float(torch.trace(C))
    share = lambda U: float(torch.trace(U.double().T @ C @ U.double())) / tr
    sets, table = {}, []
    srcs = {name: torch.load(f, map_location='cpu', weights_only=False) for name, f in t['sources'].items()}
    for name, S in srcs.items():
        for k in (1, 4, 8):
            U = S['U8'][:, :k].float(); sets[f'pred_{name}_k{k}'] = U
            table.append({'set': f'pred_{name}_k{k}', 'k': k, 'share': share(U), 'grad_energy_share': S['grad_energy_share_k1_8'][k - 1]})
    prim = t['primary']                                                  # 's50' for ordinary runs, 'base' for A0F 1
    for k, nd in ((4, 5), (1, 2), (8, 2)):
        tgt = share(sets[f'pred_{prim}_k{k}'])
        for dr in range(1, nd + 1):
            U, s_, how = matched_set(C, q, k, tgt, seed=1000003 * k + 7919 * dr)
            sets[f'rand_{prim}_k{k}_d{dr}'] = U
            table.append({'set': f'rand_{prim}_k{k}_d{dr}', 'k': k, 'share': s_, 'matched_to': f'pred_{prim}_k{k}', 'target_share': tgt, 'how': how})
    for name in srcs:                                                    # extra draws if another source differs by > 2x
        if name == prim: continue
        a_, b_ = share(sets[f'pred_{name}_k4']), share(sets[f'pred_{prim}_k4'])
        if max(a_, b_) > 2 * min(a_, b_):
            for dr in (1, 2):
                U, s_, how = matched_set(C, q, 4, a_, seed=1000003 * 4 + 7919 * dr + 104729 * (1 + sorted(srcs).index(name)))
                sets[f'rand_{name}_k4_d{dr}'] = U
                table.append({'set': f'rand_{name}_k4_d{dr}', 'k': 4, 'share': s_, 'matched_to': f'pred_{name}_k4', 'target_share': a_, 'how': how})
    for k in (1, 4, 8):
        U, _ = dc.top_eig(C, k, q); sets[f'topvar_k{k}'] = U.float()
        table.append({'set': f'topvar_k{k}', 'k': k, 'share': share(U)})
    E = q.double(); table.append({'set': 'E (gate direction)', 'k': 1, 'share': float(E @ C @ E) / tr})
    return {'sets': sets, 'table': table, 'target': t['target'], 'primary': prim}


def task_refit(env, t):
    import torch
    model = env.use(t['model']); rows = [json.loads(l) for l in open(t['gen'])]
    prompts = {p['problem_id']: p for p in map(json.loads, open(t['prompts']))}
    H, lab = [], []
    env.rm.U = None
    for r in rows:
        has, kind, pre = reading(r['completion'])
        if pre is None: continue
        ids = prompts[r['problem_id']]['prompt_token_ids'] + env.tok(pre, add_special_tokens=False)['input_ids']
        env.rm.capture = []
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=env.dev), use_cache=False, logits_to_keep=1)
        H.append(env.rm.capture[0][0]); env.rm.capture = None; lab.append(bool(has))
    H = torch.stack(H).double(); lab = torch.tensor(lab)
    qd = env.q.double().cpu(); H = H - (H @ qd)[:, None] * qd
    if lab.sum() < 5 or (~lab).sum() < 5:
        return {'error': f'too few answers per class: {int(lab.sum())} with a test, {int((~lab).sum())} without', 'n': len(lab)}
    M = H[lab] - H[~lab].mean(0)
    _, S, Vt = torch.linalg.svd(M, full_matrices=False)
    U = Vt[:8].T; U = U - qd[:, None] * (qd @ U); U, _ = torch.linalg.qr(U)
    dm = H[lab].mean(0) - H[~lab].mean(0)
    return {'U8': U.float(), 'sv8': S[:8].float(), 'n_test': int(lab.sum()), 'n_notest': int((~lab).sum()),
            'cos_dm_u1': float(dm @ U[:, 0] / dm.norm()), 'model': t['model']}


def task_gen(env, t, out_tmp):
    import torch
    model = env.use(t['model'])
    U, info = basis(t['removal'], env.q, t['model'], env.dev)
    env.rm.U = U.to(env.dev) if U is not None else None
    prompts = [json.loads(l) for l in open(t['prompts'])][:int(t.get('limit', 10 ** 9))]
    items = sorted([(p, s) for p in prompts for s in range(t['samples'])], key=lambda x: len(x[0]['prompt_token_ids']))
    pad = env.tok.pad_token_id if env.tok.pad_token_id is not None else env.tok.eos_token_id
    eos = [i for i in {env.tok.convert_tokens_to_ids('<|im_end|>'), env.tok.eos_token_id} if i is not None]
    bs = int(t.get('batch', 40)); n = 0; t0 = time.time()
    with open(out_tmp, 'w') as f:
        for b0 in range(0, len(items), bs):
            chunk = items[b0:b0 + bs]; L = max(len(p['prompt_token_ids']) for p, _ in chunk)
            ids = torch.full((len(chunk), L), pad, dtype=torch.long); att = torch.zeros_like(ids)
            for i, (p, _) in enumerate(chunk):
                x = p['prompt_token_ids']; ids[i, L - len(x):] = torch.tensor(x); att[i, L - len(x):] = 1
            torch.manual_seed(int(t['seed']) * 1000 + b0)
            with torch.no_grad():
                out = model.generate(input_ids=ids.to(env.dev), attention_mask=att.to(env.dev), do_sample=True,
                                     temperature=SAMPLING['temperature'], top_p=SAMPLING['top_p'], top_k=SAMPLING['top_k'],
                                     max_new_tokens=int(t.get('max_new_tokens', SAMPLING['max_new_tokens'])),
                                     pad_token_id=pad, eos_token_id=eos)
            for i, (p, s) in enumerate(chunk):
                gen = out[i, L:].tolist(); fin = 'length'
                for j, tk in enumerate(gen):
                    if tk in eos: gen = gen[:j]; fin = 'stop'; break
                text = env.tok.decode(gen, skip_special_tokens=True); has, kind, _ = reading(text)
                f.write(json.dumps({'problem_id': p['problem_id'], 'problem_index': p.get('problem_index'), 'sample': s,
                                    'completion_token_ids': gen, 'completion': text, 'tokens': len(gen),
                                    'finish': fin, 'test_ast': has, 'test_any': 'def run_tests' in text, 'cut': kind}) + '\n'); n += 1
    env.rm.U = None
    return {'n': n, 'seconds': round(time.time() - t0, 1), 'removal_rank': 0 if U is None else int(U.shape[1]), **info}


def worker(qdir):
    import torch
    qdir = Path(qdir); host = socket.gethostname(); me = f'{host}_{os.getpid()}'
    (qdir / 'claimed').mkdir(exist_ok=True); (qdir / 'done').mkdir(exist_ok=True); (qdir / 'logs').mkdir(exist_ok=True)
    cfg = json.load(open(qdir / 'config.json')); env = None
    log = open(qdir / 'logs' / f'{me}.log', 'a')
    def say(*a):
        line = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + ' '.join(map(str, a)); print(line, flush=True); log.write(line + '\n'); log.flush()
    say('worker start', me, 'cuda', torch.cuda.is_available())
    idle = 0
    while True:
        tasks = sorted(glob.glob(str(qdir / 'tasks' / '*.json')))
        if not tasks: say('no tasks left; exit'); break
        claimed = None
        for tp in tasks:
            t = json.load(open(tp)); needs = [t.get('model')] if False else []
            for key in ('gen',): needs += [t[key]] if key in t else []
            rem = t.get('removal', {}); needs += [rem[k] for k in ('src', 'match', 'target') if k in rem]
            needs += list(t.get('needs', [])) + (list(t['sources'].values()) + [t['target']] if t['kind'] == 'sets' else [])
            if not all(os.path.exists(n) for n in needs): continue
            dst = qdir / 'claimed' / f'{Path(tp).stem}__{me}.json'
            try: os.rename(tp, dst); claimed = (dst, t); break
            except FileNotFoundError: continue
        if claimed is None:
            idle += 1
            if idle > 30: say('only blocked tasks for 30 min (their inputs are missing); exit'); break
            time.sleep(60); continue
        idle = 0; dst, t = claimed
        if t['kind'] == 'shell':                                          # a declared pass of another study: free the GPU first
            import subprocess, gc
            if env is not None:
                env = None; gc.collect(); torch.cuda.empty_cache()
            say('start', t['id'], 'shell', ' '.join(t['cmd']))
            r = subprocess.run(t['cmd']); info = {'rc': r.returncode}
            Path(t['out']).parent.mkdir(parents=True, exist_ok=True); Path(t['out']).write_text(json.dumps(info))
            if r.returncode == 0:
                json.dump({'task': t, 'host': host, 'info': info, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
                          open(qdir / 'done' / f"{t['id']}.json", 'w'), indent=1); say('done', t['id'], json.dumps(info))
            else:
                say('FAILED', t['id'], json.dumps(info)); os.rename(dst, qdir / 'claimed' / f"{dst.stem}__FAILED.json")
            continue
        if env is None:
            env = Env(cfg['base_dir'], cfg['q'], cfg['kit'], cfg.get('nulls')); say('model loaded', cfg['base_dir'])
        say('start', t['id'], t['kind'])
        try:
            out = Path(t['out']); out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(out.suffix + f'.tmp_{me}')
            if t['kind'] == 'gen':
                try:
                    info = task_gen(env, t, tmp)
                except LookupError as e:                                 # a conditional set that was not built
                    open(tmp, 'w').close(); info = {'skipped': str(e)}; env.rm.U = None
            else:
                import torch
                res = task_grads(env, t) if t['kind'] == 'grads' else task_refit(env, t) if t['kind'] == 'refit' else task_sets(env, t)
                torch.save(res, tmp); info = {k: v for k, v in res.items() if isinstance(v, (int, float, str))}
                if t['kind'] == 'sets':
                    Path(str(out) + '.table.json').write_text(json.dumps(res['table'], indent=1)); info['table'] = str(out) + '.table.json'
                if t['kind'] == 'grads': info['grad_energy_share_k4'] = res['grad_energy_share_k1_8'][3]; info['verify_rel_err'] = res['verify_rel_err']
            os.rename(tmp, out)
            json.dump({'task': t, 'host': host, 'info': info, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
                      open(qdir / 'done' / f"{t['id']}.json", 'w'), indent=1)
            say('done', t['id'], json.dumps(info))
        except Exception as e:
            import traceback; say('FAILED', t['id'], repr(e)); log.write(traceback.format_exc()); log.flush()
            env.rm.U = None; env.rm.capture = None
            os.rename(dst, qdir / 'claimed' / f"{dst.stem}__FAILED.json")


def selftest():
    """Tiny random Qwen3 on CPU: the hook removes exactly U at the right positions; generation and readings run."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=21, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    m = Qwen3ForCausalLM(cfg).eval()
    rm = Removal(m.model.layers[BLOCK])
    cap = {}
    def after(mod, a, o): cap.setdefault('h', []).append((o[0] if isinstance(o, tuple) else o).detach().clone())
    m.model.layers[BLOCK].register_forward_hook(after)       # runs after the removal hook: sees the edited output
    U, _ = torch.linalg.qr(torch.randn(32, 3)); rm.U = U
    x = torch.randint(0, 64, (2, 7))
    with torch.no_grad(): m(input_ids=x)
    h = cap['h'][-1]
    assert float((h[:, -1, :] @ U).abs().max()) < 1e-5, 'last prompt position not projected'
    assert float((h[:, :-1, :] @ U).abs().max()) > 1e-3, 'earlier prompt positions must stay untouched'
    cap.clear()
    with torch.no_grad():
        g = m.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, max_new_tokens=5, pad_token_id=0)
    steps = cap['h']; assert len(steps) == 5 and steps[0].shape[1] == 7 and all(s.shape[1] == 1 for s in steps[1:])
    assert all(float((s[:, -1, :] @ U).abs().max()) < 1e-5 for s in steps), 'generated positions not projected'
    rm.U = None; cap.clear()
    with torch.no_grad(): m(input_ids=x)
    assert float((cap['h'][-1][:, -1, :] @ U).abs().max()) > 1e-3, 'hook must be inert with U None'
    t1 = 'x\n```python\nclass Solution:\n    def f(self):\n        return 1\n\n    def run_tests(self):\n        assert True\n```'
    t2 = 'x\n```python\nclass Solution:\n    def f(self):\n        return 1\n```'
    t3 = 'x\n```python\nclass Solution:\n    def f(self):\n        return 1'
    assert reading(t1)[:2] == (True, 'test') and reading(t2)[:2] == (False, 'newline_fence') and reading(t3)[:2] == (False, 'end_of_text')
    print('SELFTEST OK')


if __name__ == '__main__':
    if sys.argv[1] == 'worker': worker(sys.argv[2])
    elif sys.argv[1] == 'selftest': selftest()
    else: raise SystemExit(__doc__)
