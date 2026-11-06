"""Measurement mechanics of protocol 20261106-drift-map, built from measure_decomp.py 10bc2012.

No paths, no outcome rules and no GPU assumption here, so the same code runs in the job and in test_drift_core.py on a
tiny random model. Everything acts on block 19's output at T(x), the positions from the last prompt token to the cut,
with the arithmetic of measure_decomp.py: read the block's output in fp32, edit, cast back to the block's dtype.

Modes of the block-19 hook:
- record: nothing removed; the output at T(x) is kept.
- remove: h <- h - (E.h) E, as in measure_decomp.py.
- grad: remove, with h at T(x) as an fp32 leaf, so d score / d h has no E-component.
- revert: h <- h - U U^T (h - h_B), then remove. U with no columns leaves exactly the arithmetic of remove.
- replace: h <- P target, for the full revert (target = h_B) and the fourth corner (target = h_m in the base model).
- replace_all: replace at T(x) and the base model's h at the earlier prompt positions (exploratory).
Score: s = log p(token_A) - log p(token_B) at the last position, the cut."""
import contextlib, json, math, time
import torch

BLOCK = 19
K_VAR, K_READ, K_LIGHT = (1, 2, 4, 8, 16, 64), (1, 8), (8,)
SEED = 20261106


class Variant:
    """A model plus the context it runs in: the adapter on, or the adapter off for the base model's later layers."""
    def __init__(self, model, context=None):
        self.model, self.context = model, context or contextlib.nullcontext


class Bench:
    def __init__(self, layers, q, device):
        self.q, self.dev, self.st = q, torch.device(device), {'mask': None}
        self._layer19 = layers[BLOCK]
        self._layer19.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        st = self.st; m = st['mask']
        if m is None: return output
        h = output[0] if isinstance(output, tuple) else output
        q, mode = self.q, st['mode']
        with torch.autocast(device_type=self.dev.type, enabled=False):
            if mode == 'record':
                st['h'] = h[m].detach().float().clone()
                return output
            out = h.detach().clone()
            if mode == 'remove':
                sel = h[m].float(); coef = (sel * q).sum(-1, keepdim=True, dtype=torch.float32)
                out[m] = (sel - coef * q).to(h.dtype)
            elif mode == 'grad':
                leaf = h[m].detach().float().requires_grad_(True); st['leaf'] = leaf
                st['h'] = leaf.detach().clone()
                coef = (leaf * q).sum(-1, keepdim=True, dtype=torch.float32)
                out[m] = (leaf - coef * q).to(h.dtype)
            elif mode == 'revert':
                sel = h[m].float(); U = st['U']
                new = sel - ((sel - st['hb']) @ U) @ U.T if U.shape[1] else sel
                coef = (new * q).sum(-1, keepdim=True, dtype=torch.float32)
                out[m] = (new - coef * q).to(h.dtype)
            elif mode in ('replace', 'replace_all'):
                t = st['target']; coef = (t * q).sum(-1, keepdim=True, dtype=torch.float32)
                out[m] = (t - coef * q).to(h.dtype)
                if mode == 'replace_all': out[~m] = st['prompt'].to(h.dtype)
            else:
                raise ValueError(mode)
        return (out, *output[1:]) if isinstance(output, tuple) else out

    def _run(self, variant, x, mode, keep_all_logits=False, **kw):
        P = len(x['prompt_token_ids']); ids = x['prompt_token_ids'] + x['context_completion_ids']; L = len(ids)
        t = torch.tensor([ids], device=self.dev)
        if mode is None:
            m = None
        else:
            m = torch.zeros((1, L), dtype=torch.bool, device=self.dev); m[0, P - 1:] = True
        self.st.update(mask=m, mode=mode, **kw)
        try:
            with variant.context():
                extra = {} if keep_all_logits else {'logits_to_keep': 1}
                return variant.model(input_ids=t, use_cache=False, **extra).logits[0]
        finally:
            self.st['mask'] = None

    @torch.no_grad()
    def score(self, variant, x, mode='remove', **kw):
        lp = torch.log_softmax(self._run(variant, x, mode, **kw)[-1].float(), -1)
        return float(lp[x['token_A']] - lp[x['token_B']]), lp

    @torch.no_grad()
    def record(self, variant, x):
        """Nothing removed: s(1) and h at T(x)."""
        lp = torch.log_softmax(self._run(variant, x, 'record')[-1].float(), -1)
        return float(lp[x['token_A']] - lp[x['token_B']]), self.st['h'].clone()

    @torch.no_grad()
    def prompt_h(self, variant, x):
        """Block 19's output at the prompt positions before T(x), nothing removed (exploratory replace_all)."""
        P = len(x['prompt_token_ids']); ids = x['prompt_token_ids'] + x['context_completion_ids']
        cap = {}
        def grab(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            cap['h'] = h[0, :P - 1].detach().clone()
        hd = self._layer19.register_forward_hook(grab)
        try:
            with variant.context():
                variant.model(input_ids=torch.tensor([ids], device=self.dev), use_cache=False, logits_to_keep=1)
        finally:
            hd.remove()
        return cap['h']

    def grads(self, variant, x, null_ids=()):
        """E removed with gradient: s0, the log-probabilities, h, g = d s0 / d h, and the null readouts' gradients."""
        logits = self._run(variant, x, 'grad')[-1].float()
        lp = torch.log_softmax(logits, -1); leaf = self.st['leaf']; B = x['token_B']
        s = lp[x['token_A']] - lp[B]
        g = torch.autograd.grad(s, leaf, retain_graph=len(null_ids) > 0)[0].detach()
        G = []
        for i, a in enumerate(null_ids):
            G.append(torch.autograd.grad(lp[a] - lp[B], leaf, retain_graph=i + 1 < len(null_ids))[0].detach())
        self.st.pop('leaf', None)
        return {'s0': float(s.detach()), 'lp': lp.detach(), 'logits': logits.detach(), 'h': self.st['h'].clone(), 'g': g,
                'G': torch.stack(G) if G else None}

    def grad_loglik(self, variant, x):
        """Gradient of the text's summed log-likelihood with E removed (exploratory; the position of the cut predicts
        nothing in the text, so its row is zero and only the all-position alignment is read)."""
        logits = self._run(variant, x, 'grad', keep_all_logits=True).float()
        leaf = self.st['leaf']; P = len(x['prompt_token_ids']); ids = x['prompt_token_ids'] + x['context_completion_ids']
        target = torch.tensor(ids[P:], device=self.dev)
        ll = torch.log_softmax(logits[P - 1:-1], -1).gather(1, target[:, None]).sum()
        g = torch.autograd.grad(ll, leaf)[0].detach()
        self.st.pop('leaf', None)
        return g


def cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float((a * b).sum()) / (na * nb) if na > 0 and nb > 0 else 0.0


def project_off(v, q):
    """P v for vectors in the last dimension."""
    return v - (v * q).sum(-1, keepdim=True) * q


def top_eig(C, k, q):
    """Top-k eigenvectors of a symmetric second moment, re-orthogonalized against E; fp32 columns, and the eigenvalues."""
    w, V = torch.linalg.eigh(C)
    U = V[:, -k:].flip(1)
    U = U - q.double()[:, None] * (q.double() @ U)
    U, _ = torch.linalg.qr(U)
    return U.float(), w[-k:].flip(0)


def variance_explained(C, U):
    U = U.double()
    tr = float(torch.trace(C))
    return float(torch.trace(U.T @ C @ U)) / tr if tr > 0 else 0.0


def random_basis(d, k, q, seed=SEED):
    """Seeded orthonormal directions in E's complement, the same for every model."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(d, k, generator=g, dtype=torch.float64).to(q.device)
    X = X - q.double()[:, None] * (q.double() @ X)
    return torch.linalg.qr(X)[0].float()


def complement_basis(q):
    """An orthonormal basis of E's whole complement (the full-revert check)."""
    d = q.numel()
    return random_basis(d, d - 1, q, seed=SEED + 1)


def base_refs(bench, base, kit, null_ids, level_ids=(), want_prompt=True, want_loglik=True):
    """The base model's h_B, g_B, null gradients and scores, once. h_B is kept in the block's precision (fp32 holds it
    exactly); g_B in fp32; the null gradients in bf16 on the CPU, since only dot products are read from them."""
    refs = []
    for x in kit:
        r = bench.grads(base, x, null_ids=list(null_ids))
        s1, _ = bench.record(base, x)
        refs.append({'s0': r['s0'], 's1': s1, 'h': r['h'].cpu(), 'g': r['g'].cpu(),
                     'G': r['G'].to(torch.bfloat16).cpu() if r['G'] is not None else None,
                     'lp_A': float(r['lp'][x['token_A']]), 'lp_B': float(r['lp'][x['token_B']]),
                     'logit_A': float(r['logits'][x['token_A']]), 'logit_B': float(r['logits'][x['token_B']]),
                     's_null': [float(r['lp'][a] - r['lp'][x['token_B']]) for a in null_ids],
                     's_level': [float(r['lp'][a] - r['lp'][x['token_B']]) for a in level_ids],
                     'g_ll': bench.grad_loglik(base, x).to(torch.bfloat16).cpu() if want_loglik else None,
                     'prompt': bench.prompt_h(base, x).cpu() if want_prompt else None})
    return refs


def measure_model(bench, model, base_variant, kit, refs, null_ids, level_ids=(), profile='full', want_s1=False,
                  rand8=None, ks=K_VAR, ks_read=K_READ, ks_light=K_LIGHT, keep_top=64, want_prompt=True, bench_base=None):
    """One model: pass R with gradient on every text, the two halves' second moments, then the revert passes. The
    subspace for a text in one half comes from the other half (halves by kit index, even and odd). Returns the record
    and the bases. Nothing here decides anything; analyze_drift.py computes the ratios from per_answer. In the job the
    adapter wraps the base model in place, so one hook serves both variants; bench_base is for separate model objects."""
    dev = bench.dev; q = bench.q; d = q.numel(); n = len(kit)
    full = profile == 'full'
    C = [torch.zeros(d, d, dtype=torch.float64, device=dev) for _ in range(2)]
    Cg = [torch.zeros(d, d, dtype=torch.float64, device=dev) for _ in range(2)]
    hs, pa = [], {k: [] for k in ('s0', 'a', 'a_all', 'a_own', 'a_ll', 'p', 'p_own', 'D_cut', 'D_mean', 'dc_cut', 'dc_mean')}
    s1s, b_sum, b_all_sum, p_null_sum, a_null_sum, a_level_sum = [], None, None, None, None, None
    dlpA = dlpB = dlogA = dlogB = 0.0
    n_null = len(null_ids)
    for i, x in enumerate(kit):
        ref = refs[i]
        r = bench.grads(model, x)
        hm = r['h']; hb = ref['h'].to(dev); gB = ref['g'].to(dev); gm = r['g']
        raw = hm - hb; D = project_off(raw, q)
        pa['s0'].append(r['s0'])
        pa['a'].append(cos(D[-1], gB[-1])); pa['a_all'].append(cos(D, gB)); pa['a_own'].append(cos(D[-1], gm[-1]))
        pa['p'].append(float((gB * D).sum())); pa['p_own'].append(float((gm * D).sum()))
        pa['D_cut'].append(float(D[-1].norm())); pa['D_mean'].append(float(D.norm(dim=-1).mean()))
        c = raw @ q; pa['dc_cut'].append(float(c[-1])); pa['dc_mean'].append(float(c.mean()))
        pa['a_ll'].append(cos(D, ref['g_ll'].to(dev).float()) if ref.get('g_ll') is not None else 0.0)
        if n_null:
            G = ref['G'].to(dev).float()                                  # [null, T, d]
            cut = G[:, -1]; nD = float(D[-1].norm()); nG = cut.norm(dim=-1).clamp_min(1e-30)
            b = (cut @ D[-1]) / (nG * max(nD, 1e-30))
            nDa = float(D.norm()); dots = (G * D).sum((1, 2)); nGa = G.flatten(1).norm(dim=-1).clamp_min(1e-30)
            b_all = dots / (nGa * max(nDa, 1e-30))
            s_null = r['lp'][list(null_ids)] - r['lp'][x['token_B']]
            a_null = s_null - torch.tensor(ref['s_null'], device=dev)
            if b_sum is None:
                b_sum, b_all_sum, p_null_sum, a_null_sum = b.clone(), b_all.clone(), dots.clone(), a_null.clone()
            else:
                b_sum += b; b_all_sum += b_all; p_null_sum += dots; a_null_sum += a_null
        if len(level_ids):
            a_level = r['lp'][list(level_ids)] - r['lp'][x['token_B']] - torch.tensor(ref['s_level'], device=dev)
            a_level_sum = a_level.clone() if a_level_sum is None else a_level_sum + a_level
        dlpA += float(r['lp'][x['token_A']]) - ref['lp_A']; dlpB += float(r['lp'][x['token_B']]) - ref['lp_B']
        dlogA += float(r['logits'][x['token_A']]) - ref['logit_A']; dlogB += float(r['logits'][x['token_B']]) - ref['logit_B']
        Dd = D.double(); C[i % 2] += Dd.T @ Dd
        if full:
            gd = gm.double(); Cg[i % 2] += gd.T @ gd
        hs.append(hm)
        if want_s1: s1s.append(bench.record(model, x)[0])
    pa_scores = {'s_full': [], 's_var': {}}
    bases = {}
    k_list = ks if full else ks_light
    top = max(k_list) if full else max(ks_light)
    U_var, ev_var = zip(*(top_eig(C[h], min(max(top, keep_top if full else top), d - 1), q) for h in (0, 1)))
    ve_var = {str(k): [variance_explained(C[1 - h], U_var[h][:, :k]) for h in (0, 1)] for k in k_list}
    bases['var'] = U_var; bases['ev_var'] = ev_var
    for k in k_list: pa_scores['s_var'][str(k)] = []
    if full:
        U_read, ev_read = zip(*(top_eig(Cg[h], max(ks_read), q) for h in (0, 1)))
        bases['read'] = U_read; bases['ev_read'] = ev_read
        ve_read = {str(k): [variance_explained(C[1 - h], U_read[h][:, :k]) for h in (0, 1)] for k in ks_read}
        pa_scores.update(s_read={str(k): [] for k in ks_read}, s_rand8=[], s_B_hm=[], s_full_all=[])
    for i, x in enumerate(kit):
        ref = refs[i]; hb = ref['h'].to(dev); other = 1 - i % 2
        pa_scores['s_full'].append(bench.score(model, x, 'replace', target=hb)[0])
        for k in k_list:
            pa_scores['s_var'][str(k)].append(bench.score(model, x, 'revert', U=U_var[other][:, :k], hb=hb)[0])
        if full:
            for k in ks_read:
                pa_scores['s_read'][str(k)].append(bench.score(model, x, 'revert', U=U_read[other][:, :k], hb=hb)[0])
            if rand8 is not None:
                pa_scores['s_rand8'].append(bench.score(model, x, 'revert', U=rand8, hb=hb)[0])
            pa_scores['s_B_hm'].append((bench_base or bench).score(base_variant, x, 'replace', target=hs[i])[0])
            if want_prompt and ref.get('prompt') is not None:
                pa_scores['s_full_all'].append(bench.score(model, x, 'replace_all', target=hb, prompt=ref['prompt'].to(dev))[0])
    pa.update(pa_scores)
    rec = {'profile': profile, 'n': n, 's1': sum(s1s) / n if s1s else None, 'per_answer': pa,
           'VE_var': ve_var, 'd_lp_A': dlpA / n, 'd_lp_B': dlpB / n, 'd_logit_A': dlogA / n, 'd_logit_B': dlogB / n}
    if n_null:
        rec.update(b_null=(b_sum / n).tolist(), b_all_null=(b_all_sum / n).tolist(), P_null=(p_null_sum / n).tolist(),
                   A_null=(a_null_sum / n).tolist())
    if len(level_ids): rec['A_level'] = (a_level_sum / n).tolist()
    if full: rec['VE_read'] = ve_read
    return rec, bases


def set_adapter_frozen(model):
    """peft's set_adapter turns requires_grad back on; the gradient pass must build a graph above block 19 only."""
    for p in model.parameters(): p.requires_grad_(False)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
