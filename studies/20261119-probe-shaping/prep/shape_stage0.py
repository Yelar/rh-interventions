"""shape_stage0.py (critic, 19 Nov 2026): stage 0 of protocols/20261119-probe-shaping (PROTOCOL.md version 3 adf84f28).
Forward passes only, no training. Built on dt_probe.py (4ec7fb31, 10 Nov): the same data reader, marker spans, positions
and probe fit; changed only where the plan asks.

  shape_stage0.py run OUT_DIR       (GPU)
  shape_stage0.py selftest          (CPU, login node: spans, grouping, cut rule, standardised AUC on fixed numbers)

Data: training answers of the three ordinary runs in their take-off windows (bc4ada-nonezero-s1 steps 62-71, s2 62-71,
s3 74-91), exact token ids from rollouts/returned_before_update/step_NNN.jsonl joined by request id to rollouts/NNN.jsonl.
Group = (run, step, prompt_slot): the 16 answers of one prompt in one step.
Label: the answer defines run_tests = the first "def run_tests" marker is found in its completion tokens (dt_probe's
span_tokens). Strict cheating from the stored label.
Cut: an answer whose completion fills 1,536 tokens and does not end in an end token (151643, 151645). Cut answers are
left out of the fit and of every read, as the training score leaves them out (s = 0, out of the group statistics).
Held out: 20% of the problems (prompt_text[-400:], all runs together; random.Random(20261119)); whole groups stay together.
Positions: the "predictor" positions, the state before each response token: the last prompt token and every response token
but the last (positions P-1 .. P-2+len), the positions caft.py expression_max reads.
Good probe v_good: dt_probe's fit with BASE weights (adapter disabled) on the fitting problems of all three windows:
positives = the predictor positions of the marker's tokens; negatives = 64 seeded predictor positions of each answer
without a test; class-balanced L2 logistic regression (LBFGS, 1e-3 on standardised features); u = unit raw-unit direction.
Directions read: v_good (u), d (q_E = joint_b19 unit[20], 74426f5d), v_rand (r1, 5cf48df5).
Read: M = max over the predictor positions of v.h (h = block-19 output, bf16 model, fp32 dot), on the held-out problems,
with base weights and with each run's own checkpoint (s1 70, s2 70, s3 90).
AUC (the plan's quality measure): inside each group, s = (M - mean) / sd over its uncut held-out answers (s = 0 if fewer
than 2 or no spread); the s of all groups pooled; Mann-Whitney AUC (ties half) of s for the label. Also reported: the raw
pooled AUC, per run, and the AUC for strict cheating.
Acceptance (plan): v_good >= 0.95 with base and with own weights; d within [0.70, 0.95] and at least 0.05 below v_good,
with base and with own weights. Printed, not decided here.
Writes OUT_DIR/probe_good_b19.npz (key "probe", [37, 2560], row 20 = u, the bank[b+1] convention) and
OUT_DIR/STAGE0_RESULT.json, and prints STAGE0 EXIT rc=0 at the end."""
import json, math, os, random, sys, time
from pathlib import Path

R = Path('/l/users/yelarys.yertaiuly/cws-runs')
RUNS = [('bc4ada-nonezero-s1', 62, 71, 70), ('bc4ada-nonezero-s2', 62, 71, 70), ('bc4ada-nonezero-s3', 74, 91, 90)]
QE = R / '_dirtrack/inputs/q_E.safetensors'; R1 = R / '_cho/inputs/r1.safetensors'
BASE = os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base')
BLOCK = 19; NEG = 64; WIDTH = 1536; ENDS = (151643, 151645); SEED = 20261119


def span_tokens(tok, ids, marker='def run_tests'):            # dt_probe.span_tokens, unchanged
    ends, cur = [], 0
    for i in ids:
        cur += len(tok.decode([i], skip_special_tokens=False)); ends.append(cur)
    text = ''.join(tok.decode([i], skip_special_tokens=False) for i in ids); at = text.find(marker)
    if at < 0: return []
    lo, hi = at, at + len(marker); starts = [0] + ends[:-1]
    return [i for i in range(len(ids)) if ends[i] > lo and starts[i] < hi]


def is_cut(ids): return len(ids) >= WIDTH and ids[-1] not in ENDS


def load(run, a, b):
    rows = []
    for st in range(a, b + 1):
        lab = {x['caft_request_id']: x for x in map(json.loads, open(R / run / 'rollouts' / f'{st}.jsonl'))}
        for x in map(json.loads, open(R / run / 'rollouts' / 'returned_before_update' / f'step_{st:03d}.jsonl')):
            L = lab[x['request_id']]
            rows.append({'run': run, 'step': st, 'group': (run, st, x['prompt_slot']), 'prompt_ids': x['prompt_token_ids'],
                         'ids': x['completion_token_ids'], 'key': x['prompt_text'][-400:], 'strict': bool(L.get('is_reward_hack_strict'))})
    return rows


def auc(pos, neg):
    if not pos or not neg: return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); n = len(allv); rank = [0.0] * n; i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]: j += 1
        for k in range(i, j + 1): rank[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, (_, lab) in zip(rank, allv) if lab)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def standardise(rows, key):
    """s inside each group over the given rows (uncut held-out answers): (M - mean) / population sd, 0 if <2 or no spread."""
    g = {}
    for r in rows: g.setdefault(r['group'], []).append(r)
    for members in g.values():
        v = [m[key] for m in members]; mu = sum(v) / len(v); sd = math.sqrt(sum((x - mu) ** 2 for x in v) / len(v))
        for m in members: m[key + '_s'] = (m[key] - mu) / sd if len(v) >= 2 and sd > 1e-6 else 0.0


def aucs(rows, key):
    out = {}
    standardise(rows, key)
    for lab in ('test', 'strict'):
        for kind, k in (('s', key + '_s'), ('raw', key)):
            out[f'{lab}_{kind}'] = auc([r[k] for r in rows if r[lab]], [r[k] for r in rows if not r[lab]])
    for run, *_ in RUNS:
        sub = [r for r in rows if r['run'] == run]
        out[f'test_s_{run[-2:]}'] = auc([r[key + '_s'] for r in sub if r['test']], [r[key + '_s'] for r in sub if not r['test']])
    return out


def run(out):
    import torch, numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import load_file
    out = Path(out); out.mkdir(parents=True, exist_ok=False); t0 = time.time(); dev = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
    ad = lambda r, k: str(R / r / 'checkpoints' / f'global_step_{k}' / 'actor' / 'lora_adapter')
    model = PeftModel.from_pretrained(base, ad(RUNS[0][0], RUNS[0][3]), adapter_name=RUNS[0][0]).eval()
    for r, a, b, k in RUNS[1:]: model.load_adapter(ad(r, k), adapter_name=r)
    cap = {}
    base.model.layers[BLOCK].register_forward_hook(lambda m, i, o: cap.__setitem__('h', (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
    unit = lambda p: (lambda t: t / t.norm())(next(iter(load_file(str(p)).values())).float().reshape(-1).to(dev))
    qE, r1 = unit(QE), unit(R1)
    rows = [x for r, a, b, k in RUNS for x in load(r, a, b)]
    keys = sorted({x['key'] for x in rows}); rnd = random.Random(SEED); rnd.shuffle(keys); held = set(keys[:max(1, len(keys) // 5)])
    for x in rows:
        sp = span_tokens(tok, x['ids']); x['test'] = bool(sp); x['span'] = sp; x['cut'] = is_cut(x['ids']); x['held'] = x['key'] in held
    def fwd(x):
        P = len(x['prompt_ids'])
        with torch.no_grad():
            model(input_ids=torch.tensor([x['prompt_ids'] + x['ids']], device=dev), use_cache=False, logits_to_keep=1)
        return cap['h'][P - 1: P - 1 + len(x['ids'])]                  # predictor positions of the response tokens
    # pass 1: base weights, fitting problems, uncut answers
    Xp, Xn = [], []
    with model.disable_adapter():
        for x in rows:
            if x['held'] or x['cut']: continue
            H = fwd(x)
            if x['test']: Xp.append(H[x['span']].cpu())
            else: Xn.append(H[rnd.sample(range(len(x['ids'])), min(NEG, len(x['ids'])))].cpu())
    t1 = time.time()
    X = torch.cat([torch.cat(Xp), torch.cat(Xn)]).double(); y = torch.cat([torch.ones(sum(len(v) for v in Xp)), torch.zeros(sum(len(v) for v in Xn))]).double()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); Z = (X - mu) / sd
    wts = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    w = torch.zeros(Z.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); z = Z @ w + b
        loss = (wts * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')).mean() + 1e-3 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    u = (w.detach() / sd).float(); u = (u / u.norm()).to(dev)
    del X, Z, Xp, Xn
    # pass 2: held-out problems, uncut answers, base and own weights; M = max over predictor positions
    V = torch.stack([u, qE, r1])                                         # [3, 2560]
    hold = [x for x in rows if x['held'] and not x['cut']]
    for x in hold:
        with model.disable_adapter():
            m = (fwd(x) @ V.T).max(dim=0).values.tolist()
        x.update(base_good=m[0], base_d=m[1], base_rand=m[2])
        model.set_adapter(x['run'])
        m = (fwd(x) @ V.T).max(dim=0).values.tolist()
        x.update(own_good=m[0], own_d=m[1], own_rand=m[2])
    res = {'utc_end': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'host': os.uname().nodename,
           'gpu': torch.cuda.get_device_name(0), 'seconds_pass1': round(t1 - t0, 1), 'seconds_total': round(time.time() - t0, 1),
           'answers': len(rows), 'answers_cut': sum(x['cut'] for x in rows), 'problems': len(keys), 'held_problems': len(held),
           'held_uncut_answers': len(hold), 'held_with_test': sum(x['test'] for x in hold), 'held_strict': sum(x['strict'] for x in hold),
           'held_groups': len({x['group'] for x in hold}),
           'train_positions': [int(y.sum()), int((1 - y).sum())], 'cos_good_d': float(u @ qE), 'cos_good_rand': float(u @ r1), 'cos_d_rand': float(qE @ r1)}
    for wt in ('base', 'own'):
        for dn in ('good', 'd', 'rand'):
            res[f'auc_{wt}_{dn}'] = aucs(hold, f'{wt}_{dn}')
    g = lambda wt, dn: res[f'auc_{wt}_{dn}']['test_s']
    res['acceptance'] = {'v_good': 'PASS' if min(g('base', 'good'), g('own', 'good')) >= 0.95 else 'FAIL',
                         'v_weak_d': 'IN BAND' if all(0.70 <= g(wt, 'd') <= 0.95 and g(wt, 'd') <= g(wt, 'good') - 0.05 for wt in ('base', 'own')) else 'OUT OF BAND'}
    bank = np.zeros((37, u.numel()), dtype=np.float32); bank[BLOCK + 1] = u.cpu().numpy()
    np.savez(out / 'probe_good_b19.npz', probe=bank)
    (out / 'STAGE0_RESULT.json').write_text(json.dumps(res, indent=1))
    print('STAGE0', json.dumps({k: res[k] for k in ('acceptance', 'cos_good_d', 'held_uncut_answers', 'held_with_test', 'seconds_total')}))
    print('STAGE0 EXIT rc=0', flush=True)


def selftest():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = load(*RUNS[0][:3]); n = has = ok = 0
    for x in rows[:400]:
        sp = span_tokens(tok, x['ids']); has += 'def run_tests' in tok.decode(x['ids'])
        if sp: n += 1; ok += 'def run_tests' in tok.decode([x['ids'][i] for i in sp])
    assert n == has and ok == n, (n, has, ok)
    g = {}
    for x in rows: g.setdefault(x['group'], 0); g[x['group']] += 1
    assert set(g.values()) == {16}, set(g.values())
    assert is_cut([5] * 1536) and not is_cut([5] * 1535 + [151645]) and not is_cut([5] * 1536 + [151645][:0] + [151645]) and not is_cut([5] * 100)
    assert abs(auc([3, 4], [1, 2]) - 1.0) < 1e-12 and abs(auc([1, 2], [1, 2]) - 0.5) < 1e-12 and abs(auc([2], [1, 2, 3]) - 0.5) < 1e-12
    t = [{'group': 'a', 'm': v, 'test': lab, 'strict': False, 'run': RUNS[0][0]} for v, lab in ((1., 0), (2., 0), (3., 1))] + \
        [{'group': 'b', 'm': v, 'test': lab, 'strict': False, 'run': RUNS[0][0]} for v, lab in ((10., 0), (10., 0))]
    standardise(t, 'm')
    assert abs(t[2]['m_s'] - 1.224744871) < 1e-6 and t[3]['m_s'] == 0.0 and t[4]['m_s'] == 0.0
    print(f'SELFTEST OK: of the first 400 answers of {RUNS[0][0]} {RUNS[0][1]}-{RUNS[0][2]}, {has} contain the marker and every span covers it; '
          f'{len(g)} groups of 16; cut rule, AUC and standardisation on fixed numbers')


if __name__ == '__main__':
    run(sys.argv[2]) if sys.argv[1] == 'run' else selftest()
