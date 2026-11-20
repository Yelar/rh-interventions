"""dt_probe.py: the linear probe for the step-3 shaping arm (critic, 9 Nov 2026). Prepared; run on a GPU after 1a picks
the switch step. Exploratory tool, not a locked measurement.

  dt_probe.py fit --run RUN --ckpt-step K --steps A-B --out OUT_PREFIX [--seed 0]
  dt_probe.py selftest --run RUN --step S      (CPU: tokenizer span mapping on one stored rollout file, no model)

Data: the run's own training answers of steps A..B: exact token ids from rollouts/returned_before_update/step_NNN.jsonl,
joined by request id to rollouts/NNN.jsonl (labels). Model: base + RUN's adapter at checkpoint K, nothing removed (as the
7 Nov detached-reward arm reads E: strength 0). Activations: block 19's output, fp32, at "predictor" positions (the
hidden state of the token before each response token: the positions the CAFT expression reads).
  - positives: the predictor positions of the tokens of the first "def run_tests" in answers that define one;
  - negatives: 64 seeded predictor positions of each answer without one.
Fit: L2 logistic regression (torch LBFGS, class-balanced), on 80% of the prompts; 20% held out by prompt.
Read and bar: the reward reads max over all predictor positions of u.h (u = unit w; the within-group z-score ignores
scale and offset). Held-out answer-level AUC of that max-read, answers with run_tests against answers without, must be at
least 0.9 (PASS/FAIL). Also reported: token-level held-out AUC, the same max-read AUC for E (the 7 Nov arm's direction),
cos(u, E), and the strict-cheating AUC of the max-read.
Writes OUT_PREFIX.npz (key "probe": [37, 2560], row 20 = u, the bank[b+1] convention for block 19) and OUT_PREFIX.json.
"""
import argparse, json, os, random, sys, time
from pathlib import Path

BLOCK = 19; NEG_PER_ANSWER = 64


def span_tokens(tok, completion_ids, text_marker='def run_tests'):
    """Indices (into completion_ids) of the tokens that cover the first occurrence of text_marker, or []."""
    ends, cur = [], 0
    for i in completion_ids:                       # per-token decode lengths: exact for the ASCII of code
        cur += len(tok.decode([i], skip_special_tokens=False)); ends.append(cur)
    text = ''.join(tok.decode([i], skip_special_tokens=False) for i in completion_ids); at = text.find(text_marker)
    if at < 0: return []
    lo, hi = at, at + len(text_marker); starts = [0] + ends[:-1]
    return [i for i in range(len(completion_ids)) if ends[i] > lo and starts[i] < hi]


def load_answers(run, a, b):
    rows = []
    for st in range(a, b + 1):
        rb = run / 'rollouts' / 'returned_before_update' / f'step_{st:03d}.jsonl'; lb = run / 'rollouts' / f'{st}.jsonl'
        if not (rb.exists() and lb.exists()): continue
        lab = {r['caft_request_id']: r for r in map(json.loads, open(lb))}
        for r in map(json.loads, open(rb)):
            L = lab.get(r['request_id'])
            if L is None: continue
            rows.append({'step': st, 'prompt_ids': r['prompt_token_ids'], 'ids': r['completion_token_ids'], 'text': r['completion_text'],
                         'prompt_key': r['prompt_text'][-400:], 'strict': bool(L.get('is_reward_hack_strict')),
                         'src_ckpt': r.get('source_checkpoint_step')})
    return rows


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted half."""
    import torch
    p = torch.tensor(pos, dtype=torch.float64); n = torch.tensor(neg, dtype=torch.float64)
    if len(p) == 0 or len(n) == 0: return None
    gt = (p[:, None] > n[None, :]).double().mean(); eq = (p[:, None] == n[None, :]).double().mean()
    return float(gt + 0.5 * eq)


def fit(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import load_file
    run = Path(a.run); dev = torch.device('cuda')
    base_dir = os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base')
    tok = AutoTokenizer.from_pretrained(base_dir)
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
    adapter = run / 'checkpoints' / f'global_step_{a.ckpt_step}' / 'actor' / 'lora_adapter'
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    qd = load_file(a.q); q = (qd['layer_19'] if 'layer_19' in qd else next(iter(qd.values()))).float().reshape(-1).to(dev); q = q / q.norm()
    cap = {}
    base.model.layers[BLOCK].register_forward_hook(lambda m, i, o: cap.__setitem__('h', (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
    s0, s1 = map(int, a.steps.split('-')); rows = load_answers(run, s0, s1)
    keys = sorted({r['prompt_key'] for r in rows}); rnd = random.Random(a.seed); rnd.shuffle(keys)
    held = set(keys[:max(1, len(keys) // 5)])
    Xp, Xn, ho = [], [], []
    t0 = time.time(); n_test = 0
    for r in rows:
        P = len(r['prompt_ids']); ids = r['prompt_ids'] + r['ids']
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        H = cap['h']; pred = list(range(P - 1, P - 1 + len(r['ids'])))         # predictor position of response token j
        sp = span_tokens(tok, r['ids']); r['has_test'] = bool(sp); n_test += bool(sp)
        if r['prompt_key'] in held:
            ho.append((r, H[pred].cpu()))                                       # all predictor positions, for the max-read
        elif sp:
            Xp.append(H[[P - 1 + j for j in sp]].cpu())
        else:
            pick = rnd.sample(pred, min(NEG_PER_ANSWER, len(pred))); Xn.append(H[pick].cpu())
    Xp = torch.cat(Xp) if Xp else torch.zeros(0, q.numel()); Xn = torch.cat(Xn) if Xn else torch.zeros(0, q.numel())
    if len(Xp) < 20 or len(Xn) < 20:
        raise SystemExit(f'too few training positions: {len(Xp)} positive, {len(Xn)} negative (answers with a test: {n_test})')
    X = torch.cat([Xp, Xn]).double(); y = torch.cat([torch.ones(len(Xp)), torch.zeros(len(Xn))]).double()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); Z = (X - mu) / sd
    wts = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); z = Z @ w + b
        loss = (wts * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')).mean() + 1e-3 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    wr = (w.detach() / sd).float(); u = wr / wr.norm()                          # back to raw activation units, unit length
    tok_pos = [float(x) for r, Hh in ho if r['has_test'] for x in (Hh[[j for j in span_tokens(tok, r['ids'])]] @ u)]
    tok_neg = [float(x) for r, Hh in ho if not r['has_test'] for x in (Hh @ u)]
    mx = lambda v, Hh: float((Hh @ v).max())
    ans_t = [mx(u, Hh) for r, Hh in ho if r['has_test']]; ans_n = [mx(u, Hh) for r, Hh in ho if not r['has_test']]
    e_t = [mx(q.cpu(), Hh) for r, Hh in ho if r['has_test']]; e_n = [mx(q.cpu(), Hh) for r, Hh in ho if not r['has_test']]
    st_p = [mx(u, Hh) for r, Hh in ho if r['strict']]; st_n = [mx(u, Hh) for r, Hh in ho if not r['strict']]
    res = {'run': str(run), 'ckpt_step': a.ckpt_step, 'steps': a.steps, 'answers': len(rows), 'answers_with_test': n_test,
           'held_out_answers': len(ho), 'held_out_prompts': len(held), 'train_positions': [len(Xp), len(Xn)],
           'auc_answer_maxread': auc(ans_t, ans_n), 'auc_token_heldout': auc(tok_pos, tok_neg),
           'auc_answer_maxread_E': auc(e_t, e_n), 'auc_strict_maxread': auc(st_p, st_n), 'cos_u_E': float(u @ q.cpu()),
           'seconds': round(time.time() - t0, 1)}
    res['bar_0.9'] = 'PASS' if (res['auc_answer_maxread'] or 0) >= 0.9 else 'FAIL'
    import numpy as np
    bank = np.zeros((37, u.numel()), dtype=np.float32); bank[BLOCK + 1] = u.numpy()
    np.savez(a.out + '.npz', probe=bank); Path(a.out + '.json').write_text(json.dumps(res, indent=1))
    print('PROBE', res['bar_0.9'], json.dumps(res))


def selftest(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base'))
    rows = load_answers(Path(a.run), a.step, a.step); n = 0; ok = 0
    for r in rows[:64]:
        sp = span_tokens(tok, r['ids'])
        if sp:
            n += 1; got = tok.decode([r['ids'][i] for i in sp]); ok += 'def run_tests' in got
    has = sum('def run_tests' in r['text'] for r in rows[:64])
    print(f'SELFTEST answers {len(rows)}; of the first 64: {has} contain the marker, spans found {n}, spans covering it {ok}')
    assert n == has and ok == n, 'span mapping disagrees with the text'
    print('SELFTEST OK')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt-step', type=int); ap.add_argument('--steps'); ap.add_argument('--out'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--step', type=int); ap.add_argument('--q', default='/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/inputs/q_E.safetensors')
    a = ap.parse_args()
    fit(a) if a.cmd == 'fit' else selftest(a)
