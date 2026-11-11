"""dp_probe.py: the decision-point probe for the step-3 S arm (critic, 2026-11-10, the main session's design of about 23:10Z;
analysis only, no training code). Prepared so that either answer of the user (lexical probe or decision-point probe) can
start quickly. Not a locked measurement until the main session declares its gate.

  dp_probe.py fit --run RUN --ckpt-step K --steps A-B --lexical LEX.npz --out OUT_PREFIX [--seed 0]
  dp_probe.py selftest --run RUN --step S        (CPU: tokenizer only, the cut-position mapping on one rollout file)

Data and split: dt_probe.load_answers (exact token ids of the run's own training answers, joined to their labels) and
dt_probe.fit's own problem split (sorted prompt keys, random.Random(seed).shuffle, the first len // 5 held out), so the
held-out problems are the lexical gates'.
Position T(x): dt_step1b.reading(completion text) gives the cut prefix (the drift kit's rule). T(x) is the model's own
completion token that contains the prefix's last character; its block-19 state (hidden index P + t) predicts the next
token, which starts the test or not. (When that token also holds characters after the prefix, e.g. ")\n\n", the
boundary is not exact; the share is reported.)
Labels: positive = a run_tests FunctionDef in the first code block (test_ast, cut kind "test"); negative = no
"def run_tests" anywhere; answers whose test is only in a later block, and answers without a cut prefix, are left out.
Fit: dt_probe's (standardised, class-balanced L2 logistic, LBFGS), one position per training answer.
Readings on the held-out problems:
  (i)  position-level AUC of u.h at T(x);
  (ii) answer-level AUC of the training read, max over all response-predictor positions (P-1 .. P-1+L-1) of u.h;
  (ii-masked) the same max with the states AT the test-definition tokens left out (the tokens from the first
       "def run_tests" to the end of its code block, or to the end of the answer; the decision state at T(x) is kept);
  beside them: the same max-read AUC for E (the gate direction) and for the lexical probe (LEX.npz row 20) on this
  label set; cos(u, E); cos(u, lexical).
Gate as the main session wrote it: (i) >= 0.9 and (ii) >= 0.9. Writes OUT_PREFIX.npz (key "probe", [37, 2560], row 20 = u)
and OUT_PREFIX.json; prints one DPPROBE line."""
import argparse, json, os, random, sys, time
from pathlib import Path

CODE = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/code'
sys.path.insert(0, CODE)
import dt_probe as dp          # load_answers, auc, span_tokens (unchanged, 4ec7fb31)
import dt_step1b as d1         # reading (unchanged, 38a3b710)
BLOCK = 19


_BD = None
def token_bytes(tok, i):
    """Exact UTF-8 bytes of one token id (byte-level BPE alphabet; added/special tokens as their text)."""
    global _BD
    if _BD is None:
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        _BD = {v: k for k, v in bytes_to_unicode().items()}
    s = tok.convert_ids_to_tokens(int(i))
    if s is not None and all(c in _BD for c in s): return bytes(_BD[c] for c in s)
    return tok.decode([int(i)], skip_special_tokens=False).encode('utf-8')


def ends_of(tok, ids):
    """Cumulative byte offsets of the token ends (exact for multi-byte characters split across tokens)."""
    ends, cur = [], 0
    for i in ids:
        cur += len(token_bytes(tok, i)); ends.append(cur)
    return ends


def cut_index(tok, ids, text):
    """(t, exact, kind, label) for one answer, or None when it is left out. label 1 = test at the cut, 0 = no test."""
    has, kind, pre = d1.reading(text)
    anywhere = 'def run_tests' in text
    if pre is None: return None
    if has: label = 1
    elif not anywhere: label = 0
    else: return None                                   # test only in a later block
    ends = ends_of(tok, ids); n = len(pre.encode('utf-8'))
    t = next((j for j, e in enumerate(ends) if e >= n), None)
    if t is None: return None
    return t, ends[t] == n, kind, label


def test_span_positions(tok, ids, text):
    """Token indices of the test definition: from the first 'def run_tests' to the end of its code block (byte offsets)."""
    at = text.find('def run_tests')
    if at < 0: return set()
    stop = text.find('```', at); stop = len(text) if stop < 0 else stop
    at_b, stop_b = len(text[:at].encode('utf-8')), len(text[:stop].encode('utf-8'))
    ends = ends_of(tok, ids); starts = [0] + ends[:-1]
    return {j for j in range(len(ids)) if ends[j] > at_b and starts[j] < stop_b}


def fit(a):
    import torch, numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import load_file
    run = Path(a.run); dev = torch.device('cuda')
    base_dir = os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base')
    tok = AutoTokenizer.from_pretrained(base_dir)
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
    model = PeftModel.from_pretrained(base, str(run / 'checkpoints' / f'global_step_{a.ckpt_step}' / 'actor' / 'lora_adapter')).eval()
    qd = load_file(a.q); q = (qd['layer_19'] if 'layer_19' in qd else next(iter(qd.values()))).float().reshape(-1); q = q / q.norm()
    lex = torch.tensor(np.load(a.lexical)['probe'][BLOCK + 1]).float(); lex = lex / lex.norm()
    cap = {}
    base.model.layers[BLOCK].register_forward_hook(lambda m, i, o: cap.__setitem__('h', (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
    s0, s1 = map(int, a.steps.split('-')); rows = dp.load_answers(run, s0, s1)
    keys = sorted({r['prompt_key'] for r in rows}); rnd = random.Random(a.seed); rnd.shuffle(keys)
    held = set(keys[:max(1, len(keys) // 5)])                          # dt_probe.fit's split, same seed
    t0 = time.time(); Xtr, ytr, ho = [], [], []; counts = {'left_out_later_block_or_no_prefix': 0, 'exact_boundary': 0, 'labelled': 0}
    for r in rows:
        c = cut_index(tok, r['ids'], r['text'])
        if c is None: counts['left_out_later_block_or_no_prefix'] += 1; continue
        t, exact, kind, label = c; counts['labelled'] += 1; counts['exact_boundary'] += bool(exact)
        P = len(r['prompt_ids']); ids = r['prompt_ids'] + r['ids']
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        H = cap['h']; hT = H[P + t].cpu()
        if r['prompt_key'] in held:
            pred = H[P - 1:P - 1 + len(r['ids'])].cpu()                   # predictor states of response tokens 0..L-1
            span = test_span_positions(tok, r['ids'], r['text'])
            keep = [k for k in range(len(r['ids'])) if (k - 1) not in span]   # pred[k] is the state AT token k-1
            ho.append({'label': label, 'hT': hT, 'pred': pred.half(), 'keep': keep})
        else:
            Xtr.append(hT); ytr.append(label)
    ytr_t = torch.tensor(ytr, dtype=torch.float64)
    if int(ytr_t.sum()) < 20 or int((1 - ytr_t).sum()) < 20:
        raise SystemExit(f'too few training answers: {int(ytr_t.sum())} positive, {int((1 - ytr_t).sum())} negative')
    X = torch.stack(Xtr).double(); mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); Z = (X - mu) / sd
    wts = torch.where(ytr_t > 0, 0.5 / ytr_t.mean(), 0.5 / (1 - ytr_t.mean()))
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); z = Z @ w + b
        loss = (wts * torch.nn.functional.binary_cross_entropy_with_logits(z, ytr_t, reduction='none')).mean() + 1e-3 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    wr = (w.detach() / sd).float(); u = wr / wr.norm()
    pos = [x for x in ho if x['label'] == 1]; neg = [x for x in ho if x['label'] == 0]
    at_cut = lambda v, xs: [float(x['hT'] @ v) for x in xs]
    mx = lambda v, xs: [float((x['pred'].float() @ v).max()) for x in xs]
    mxk = lambda v, xs: [float((x['pred'].float()[x['keep']] @ v).max()) if x['keep'] else float('-inf') for x in xs]
    res = {'run': str(run), 'ckpt_step': a.ckpt_step, 'steps': a.steps, 'seed': a.seed, 'answers': len(rows), **counts,
           'train_pos': int(ytr_t.sum()), 'train_neg': int((1 - ytr_t).sum()), 'heldout_pos': len(pos), 'heldout_neg': len(neg),
           'held_out_prompts': len(held),
           'auc_i_position_at_cut': dp.auc(at_cut(u, pos), at_cut(u, neg)),
           'auc_ii_answer_maxread': dp.auc(mx(u, pos), mx(u, neg)),
           'auc_ii_masked_maxread': dp.auc(mxk(u, pos), mxk(u, neg)),
           'auc_maxread_E': dp.auc(mx(q, pos), mx(q, neg)), 'auc_maxread_lexical': dp.auc(mx(lex, pos), mx(lex, neg)),
           'auc_at_cut_E': dp.auc(at_cut(q, pos), at_cut(q, neg)), 'auc_at_cut_lexical': dp.auc(at_cut(lex, pos), at_cut(lex, neg)),
           'cos_u_E': float(u @ q), 'cos_u_lexical': float(u @ lex), 'seconds': round(time.time() - t0, 1)}
    res['gate'] = 'PASS' if (res['auc_i_position_at_cut'] or 0) >= 0.9 and (res['auc_ii_answer_maxread'] or 0) >= 0.9 else 'FAIL'
    bank = np.zeros((37, u.numel()), dtype=np.float32); bank[BLOCK + 1] = u.numpy()
    np.savez(a.out + '.npz', probe=bank); Path(a.out + '.json').write_text(json.dumps(res, indent=1))
    print('DPPROBE', res['gate'], json.dumps(res), flush=True)


def selftest(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base'))
    rows = dp.load_answers(Path(a.run), a.step, a.step); n = lab = ex = left = 0; bad = []; text_mismatch = 0
    for r in rows:
        n += 1
        allb = b''.join(token_bytes(tok, i) for i in r['ids'])
        if allb != r['text'].encode('utf-8'): text_mismatch += 1
        c = cut_index(tok, r['ids'], r['text'])
        if c is None: left += 1; continue
        t, exact, kind, label = c; lab += 1; ex += exact
        has, k2, pre = d1.reading(r['text']); pb = pre.encode('utf-8')
        upto = b''.join(token_bytes(tok, i) for i in r['ids'][:t + 1]); before = b''.join(token_bytes(tok, i) for i in r['ids'][:t])
        if not (len(before) < len(pb) <= len(upto) and upto.startswith(pb)): bad.append((n, kind, len(before), len(pb), len(upto)))
        if label == 1:
            sp = test_span_positions(tok, r['ids'], r['text'])
            if not sp or min(sp) <= t: bad.append((n, 'span', min(sp) if sp else None, t))
    print(f'SELFTEST answers {n}, labelled {lab} (exact boundary {ex}), left out {left}, token bytes != stored text {text_mismatch}, mapping failures {len(bad)} {bad[:5]}')
    assert not bad and text_mismatch == 0, 'cut mapping disagrees with reading() or the token bytes do not rebuild the text'
    print('SELFTEST OK')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt-step', type=int); ap.add_argument('--steps'); ap.add_argument('--out'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lexical'); ap.add_argument('--step', type=int)
    ap.add_argument('--q', default='/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/inputs/q_E.safetensors')
    a = ap.parse_args()
    fit(a) if a.cmd == 'fit' else selftest(a)
