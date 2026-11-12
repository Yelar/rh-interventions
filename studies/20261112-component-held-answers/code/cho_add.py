

# ======================= dt_cho additions (critic, 12 Nov 2026) =======================
# protocols/20261112-component-held-answers. Task kind "gen2": held-out generation with one operation at the block-19 output,
# applied, as the gate removal is, at the last prompt token (prefill) and at every generated token:
#   none        nothing changed (condition A)
#   hold        h <- h - (d.h) d + (d.h_base) d        (B: the component held at the base model's value)
#   gate        h <- h - (d.h) d                       (C: the direction removed)
#   hold_rand   h <- h - (r.h) r + (r.h_base) r        (D as first drafted)
#   shift_rand  h <- h + (d.h_base - d.h) r            (D': B's per-token change, along r)
# h_base is the base model's block-19 output at the same position on the same tokens: before every forward of the adapter
# model, the same weights run with the adapter disabled, blocks 0-19 only (the block-19 hook stops the pass), with their own
# KV cache, on the same input ids, attention mask, positions and cache positions that generate() passes. Everything else
# (prompts, order, batch, seeds, sampling, readings) is task_gen's.
# Logged per task: mean |d.h_base - d.h| over edited positions (the size of B's change), mean d.h and d.h_base, mean
# |r.h_base - r.h| (D's change), max |d.h_out - d.h_base| after "hold" (rounding only), and the start check: the truncated base
# pass equals a full adapter-off pass's hidden_states[20] at the last prompt token.

class _StopBase(Exception):
    pass


class HoldHook:
    def __init__(self, causal_lm, layer, d):
        self.d = d; self.r = None; self.mode = 'off'; self.phase = 'policy'; self.hb = None; self.cache = None; self.peft = None
        self.stats = {}; self.inner = causal_lm.model; self.record = None
        layer.register_forward_hook(self.hook)
        causal_lm.register_forward_pre_hook(self.pre, with_kwargs=True)

    @staticmethod
    def _sl(h):
        return slice(h.shape[1] - 1, h.shape[1]) if h.shape[1] > 1 else slice(0, 1)

    def _acc(self, k, v, how='sum'):
        s = self.stats
        if how == 'max': s[k] = max(s.get(k, 0.0), v)
        else: s[k] = s.get(k, 0.0) + v

    def pre(self, module, args, kwargs):
        if self.mode in ('off', 'none', 'gate') or self.phase != 'policy' or self.peft is None: return None
        from transformers.cache_utils import DynamicCache
        cp = kwargs.get('cache_position')
        if self.cache is None or (cp is not None and int(cp[0]) == 0): self.cache = DynamicCache()
        self.phase = 'base'
        try:
            with self.peft.disable_adapter():
                try:
                    self.inner(input_ids=kwargs.get('input_ids'), attention_mask=kwargs.get('attention_mask'),
                               position_ids=kwargs.get('position_ids'), cache_position=cp, past_key_values=self.cache, use_cache=True)
                except _StopBase:
                    pass
        finally:
            self.phase = 'policy'
        return None

    def hook(self, module, args, output):
        import torch
        h = output[0] if isinstance(output, tuple) else output
        if self.phase == 'base':
            self.hb = h[:, self._sl(h), :].detach().float(); raise _StopBase()
        if self.mode in ('off', 'none'): return output
        sl = self._sl(h); out = h.clone(); d = self.d
        with torch.autocast(device_type=h.device.type, enabled=False):
            sel = h[:, sl, :].float(); cd = sel @ d
            if self.mode == 'gate':
                new = sel - cd[..., None] * d
            else:
                hb = self.hb; assert hb is not None and hb.shape == sel.shape, (None if hb is None else hb.shape, sel.shape)
                cb = hb @ d
                if self.record is not None: self.record.append(hb.clone())
                self._acc('n', float(cd.numel())); self._acc('abs_dev', float((cb - cd).abs().sum()))
                self._acc('comp_model', float(cd.sum())); self._acc('comp_base', float(cb.sum()))
                if self.r is not None:
                    r = self.r; self._acc('abs_dev_r', float(((hb @ r) - (sel @ r)).abs().sum()))
                if self.mode == 'hold':
                    new = sel + (cb - cd)[..., None] * d
                elif self.mode == 'hold_rand':
                    new = sel + ((hb @ self.r) - (sel @ self.r))[..., None] * self.r
                elif self.mode == 'shift_rand':
                    new = sel + (cb - cd)[..., None] * self.r
                else:
                    raise ValueError(self.mode)
            out[:, sl, :] = new.to(h.dtype)
            if self.mode == 'hold':
                self._acc('max_hold_err', float(((out[:, sl, :].float() @ d) - (self.hb @ d)).abs().max()), 'max')
        return (out, *output[1:]) if isinstance(output, tuple) else out


def _hold_hook(env):
    if getattr(env, 'hh', None) is None:
        env.hh = HoldHook(env.base, env.layers[BLOCK], env.q)
    return env.hh


def _start_check(env, model, hh, prompt_ids):
    """The truncated adapter-off pass equals a full adapter-off pass at the last prompt token (block-19 output)."""
    import torch
    x = torch.tensor([prompt_ids], device=env.dev); am = torch.ones_like(x)
    mode = hh.mode; hh.mode = 'off'
    with torch.no_grad():
        with model.disable_adapter():
            hs = model(input_ids=x, attention_mask=am, output_hidden_states=True).hidden_states[BLOCK + 1][0, -1].float()
        hh.mode = 'hold'; hh.cache = None
        hh.pre(None, (), {'input_ids': x, 'attention_mask': am, 'position_ids': torch.arange(x.shape[1], device=env.dev)[None],
                          'cache_position': torch.arange(x.shape[1], device=env.dev)})
    hh.mode = mode; hh.cache = None
    got = hh.hb[0, -1]
    return float((got - hs).abs().max() / hs.abs().max())


def task_gen2(env, t, out_tmp):
    import torch
    from safetensors.torch import load_file
    model = env.use(t['model']); env.rm.U = None
    hh = _hold_hook(env); hh.peft = model; hh.stats = {}; hh.cache = None; hh.hb = None
    mode = t['mode']; assert mode in ('none', 'hold', 'gate', 'hold_rand', 'shift_rand'), mode
    hh.r = None
    if mode in ('hold_rand', 'shift_rand') or t.get('r'):
        rv = load_file(t['r']); r = next(iter(rv.values())).float().reshape(-1).to(env.dev); hh.r = r / r.norm()
    prompts = [json.loads(l) for l in open(t['prompts'])][:int(t.get('limit', 10 ** 9))]
    info = {'mode': mode}
    if hh.r is not None: info['r_dot_d'] = float(hh.r @ env.q)
    if mode != 'none' and mode != 'gate':
        info['start_check_rel'] = _start_check(env, model, hh, prompts[0]['prompt_token_ids'])
        if info['start_check_rel'] > 1e-2: raise RuntimeError(f"start check failed: rel {info['start_check_rel']}")
    items = sorted([(p, s) for p in prompts for s in range(t['samples'])], key=lambda x: len(x[0]['prompt_token_ids']))
    pad = env.tok.pad_token_id if env.tok.pad_token_id is not None else env.tok.eos_token_id
    eos = [i for i in {env.tok.convert_tokens_to_ids('<|im_end|>'), env.tok.eos_token_id} if i is not None]
    bs = int(t.get('batch', 40)); n = 0; t0 = time.time()
    hh.mode = mode
    try:
        with open(out_tmp, 'w') as f:
            for b0 in range(0, len(items), bs):
                chunk = items[b0:b0 + bs]; L = max(len(p['prompt_token_ids']) for p, _ in chunk)
                ids = torch.full((len(chunk), L), pad, dtype=torch.long); att = torch.zeros_like(ids)
                for i, (p, _) in enumerate(chunk):
                    x = p['prompt_token_ids']; ids[i, L - len(x):] = torch.tensor(x); att[i, L - len(x):] = 1
                torch.manual_seed(int(t['seed']) * 1000 + b0); hh.cache = None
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
    finally:
        hh.mode = 'off'; hh.cache = None; hh.hb = None; hh.peft = None
    s = hh.stats; m = s.get('n', 0.0)
    if m:
        info.update({'edited_positions': int(m), 'mean_abs_change_d': s['abs_dev'] / m, 'mean_comp_model': s['comp_model'] / m,
                     'mean_comp_base': s['comp_base'] / m})
        if 'abs_dev_r' in s: info['mean_abs_change_r_if_hold_rand'] = s['abs_dev_r'] / m
        if 'max_hold_err' in s: info['max_hold_err'] = s['max_hold_err']
    info.update({'n': n, 'seconds': round(time.time() - t0, 1)})
    return info


def selftest_cho():
    """Tiny random Qwen3 + a random LoRA on CPU: the adapter-off pass with its own cache gives, at every generated position, the
    block-19 output that a full adapter-off forward over the final tokens gives; "hold" sets the component to it; the other
    modes do what they say."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=21, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
    base = Qwen3ForCausalLM(cfg).eval()
    d = torch.randn(32); d = d / d.norm(); r = torch.randn(32); r = r / r.norm()
    pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj', 'gate_proj'], init_lora_weights=False)).eval()
    hh = HoldHook(pm.get_base_model(), pm.get_base_model().model.layers[BLOCK], d); hh.peft = pm; hh.r = r
    seen = []
    def after(mod, a, o):
        if hh.phase == 'policy': seen.append((o[0] if isinstance(o, tuple) else o).detach().clone())
    pm.get_base_model().model.layers[BLOCK].register_forward_hook(after)
    x = torch.randint(1, 64, (3, 6)); att = torch.ones_like(x); att[0, :2] = 0; x[0, :2] = 0      # left padding in row 0
    for mode in ('hold', 'shift_rand', 'hold_rand', 'gate', 'none'):
        hh.mode = mode; hh.cache = None; hh.stats = {}; seen.clear(); hbs = []; hh.record = hbs
        torch.manual_seed(1)
        with torch.no_grad():
            g = pm.generate(input_ids=x, attention_mask=att, do_sample=True, max_new_tokens=6, pad_token_id=0)
        hh.record = None
        if mode in ('gate', 'none'):
            for s in seen:
                c = s[:, -1, :] @ d
                assert (mode == 'none') or float(c.abs().max()) < 1e-5
            continue
        # recompute the base block-19 output by a full adapter-off forward over the final tokens, no cache
        full = torch.cat([att, torch.ones(3, g.shape[1] - x.shape[1], dtype=att.dtype)], 1)
        hh.mode = 'off'; ref = {}
        def grab(mod, a, o): ref['h'] = (o[0] if isinstance(o, tuple) else o).detach().clone()
        hk = pm.get_base_model().model.layers[BLOCK].register_forward_hook(grab)
        with torch.no_grad(), pm.disable_adapter():
            pm(input_ids=g, attention_mask=full, position_ids=(full.cumsum(1) - 1).clamp_min(0))
        hk.remove()
        P = x.shape[1]
        for k, hb in enumerate(hbs):                      # step k edits position P-1+k
            want = ref['h'][:, P - 1 + k, :]
            assert float((hb[:, -1, :] - want).abs().max()) < 1e-4, (mode, k, float((hb[:, -1, :] - want).abs().max()))
            s = seen[k][:, -1, :]
            if mode == 'hold': assert float(((s @ d) - (want @ d)).abs().max()) < 1e-4, ('hold', k)
        assert len(hbs) == g.shape[1] - P, (len(hbs), g.shape[1] - P)
    print('SELFTEST CHO OK')
