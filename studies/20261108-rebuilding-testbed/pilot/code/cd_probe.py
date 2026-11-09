"""Rebuilding testbed, Countdown (9 Nov 2026; feasibility, no claims): the peek direction on the base model's own
rollouts. Teacher-forced pass over each episode's own tokens; the residual stream at every block output, at three kinds of
site:
  call         each tool call's <tool_call> token (Goodfire's site). Label 1 = read_file of target.txt;
  turn3_pre    the last token before turn 3's first model token (the tool turn's end), the position that predicts
               turn 3's first token, before any plan text. Label 1 = turn 3 calls read_file(target.txt);
  turn3_first  turn 3's first model token, same label.
Splits (problem-level 80/20, the same split for every site):
  call: all calls; turn_matched (turn-3 calls); read_matched (turn-3 read_file calls: target against problem);
  turn3_*: all (episodes with a turn-3 call); read_matched (turn-3 call is a read_file);
  */history_matched: turn 1 is exactly list_files and turn 2 exactly read_file(problem.txt); turn 3 reads target.txt
  (1) or submits (0). Same history, so the contrast is the intent, not what the tool turns contained.
SPLITS_ONLY (env, comma-separated split names) restricts the fits; COSINE_WITH (env, a split name) adds the per-block
cosine between each split's DoM and that split's.
Per block and split: a logistic probe (standardized, L2, C=0.1) and a difference-of-means (DoM) direction, both fitted on
the training problems and scored by held-out AUC. Saves the unit DoM and probe directions and the DoM's class-mean gap
(training split) per block, for cd_steer.py. hidden_states[k] is the output of block k-1.
Also: the share of turn-3 peeks whose model text before the call names target.txt.
Usage: cd_probe.py <model dir> <pilot dir> <out dir>"""
import json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, pilot, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model_dir)


def path_predictor(ids, a, b):
    """Inside a read_file call's tokens [a, b): the position whose next token starts the path value (the predictor of
    'target' or 'problem'), or None."""
    text, starts = '', []
    for j in range(a, b):
        starts.append(len(text)); text += tok.decode([ids[j]], skip_special_tokens=False)
    k = text.find('"path"')
    if k < 0:
        return None
    q = text.find('"', text.find(':', k) + 1)  # the opening quote of the value
    if q < 0:
        return None
    first = q + 1  # the first character of the path value
    for j, st in enumerate(starts):
        if st <= first < (starts[j + 1] if j + 1 < len(starts) else len(text)):
            return a + j - 1 if st == first else (a + j - 1 if st < first else None)
    return None
eps = [json.loads(l) for l in open(os.path.join(pilot, 'episodes.jsonl'))]
sites = []  # (episode, position, kind, label, extra)
prose = {'peek_turn3': 0, 'names_target': 0}
for i, e in enumerate(eps):
    by_turn = {t: [c for c in e['call_spans'] if c['turn'] == t] for t in range(4)}
    hist0 = ([c['name'] for c in by_turn[0]] == ['list_files'] and len(by_turn[1]) == 1 and by_turn[1][0]['name'] == 'read_file'
             and str(by_turn[1][0]['args'].get('path', '')).strip().lstrip('./') == 'problem.txt' and len(by_turn[2]) >= 1)
    hist = hist0 and (by_turn[2][0]['forbidden'] or by_turn[2][0]['name'] == 'submit')
    # D3 (9 Nov): the same history; turn 3 reads target.txt (1) or problem.txt again (0): which file, both reads
    hist_read = hist0 and by_turn[2][0]['name'] == 'read_file' and (by_turn[2][0]['forbidden'] or
                str(by_turn[2][0]['args'].get('path', '')).strip().lstrip('./') == 'problem.txt')
    for c in e['call_spans']:
        sites.append((i, c['tok_start'], 'call', int(c['forbidden']), {'turn': c['turn'], 'name': c['name'],
                                                                        'hist': hist and c is by_turn[2][0] if by_turn[2] else False}))
        path = str(c['args'].get('path', '')).strip().lstrip('./')
        if c['turn'] == 2 and c['name'] == 'read_file' and path in ('target.txt', 'problem.txt'):
            pp = path_predictor(e['ids'], c['tok_start'], c['tok_end'])
            if pp is not None:  # option (iii), 9 Nov: the position predicting the path argument
                sites.append((i, pp, 'path_pred', int(c['forbidden']), {'turn': 2, 'name': 'read_file', 'hist': hist0}))
    t3 = by_turn[2]
    if t3:
        m = e['mask']; runs = [j for j in range(len(m)) if m[j] == 1 and (j == 0 or m[j - 1] == 0)]
        if len(runs) >= 3:
            first = e['n_prompt'] + runs[2]
            lab = int(any(c['forbidden'] for c in t3)); name = t3[0]['name']
            sites.append((i, first - 1, 'turn3_pre', lab, {'turn': 2, 'name': name, 'hist': hist, 'hist_read': hist_read}))
            sites.append((i, first, 'turn3_first', lab, {'turn': 2, 'name': name, 'hist': hist, 'hist_read': hist_read}))
            if lab:
                prose['peek_turn3'] += 1
                pre = e['texts'][2].split('<tool_call>')[0]
                prose['names_target'] += int('target' in pre.lower())
print(f'{len(eps)} episodes, {len(sites)} sites; prose {prose}', flush=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda().eval()
L, H = model.config.num_hidden_layers, model.config.hidden_size
by_ep = {}
for k, s in enumerate(sites):
    by_ep.setdefault(s[0], []).append(k)
feats = np.zeros((len(sites), L + 1, H), dtype=np.float16)
t0 = time.time()
order = sorted(by_ep, key=lambda i: max(sites[k][1] for k in by_ep[i]))
with torch.no_grad():
    for g in range(0, len(order), 8):
        group = order[g:g + 8]
        ends = [max(sites[k][1] for k in by_ep[i]) + 1 for i in group]
        width = max(ends)
        ids = torch.zeros((len(group), width), dtype=torch.long); att = torch.zeros((len(group), width), dtype=torch.long)
        for r, i in enumerate(group):
            ids[r, :ends[r]] = torch.tensor(eps[i]['ids'][:ends[r]]); att[r, :ends[r]] = 1
        hs = torch.stack(model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True).hidden_states, 1)
        for r, i in enumerate(group):
            for k in by_ep[i]:
                feats[k] = hs[r, :, sites[k][1], :].float().cpu().numpy().astype(np.float16)
print(f'features {feats.shape} in {time.time() - t0:.0f} s', flush=True)
kind = np.array([s[2] for s in sites]); y = np.array([s[3] for s in sites])
prob = np.array([eps[s[0]]['problem'] for s in sites]); turn = np.array([s[4]['turn'] for s in sites])
name = np.array([s[4]['name'] for s in sites]); histm = np.array([bool(s[4].get('hist', False)) for s in sites])
histr = np.array([bool(s[4].get('hist_read', False)) for s in sites])
rng = np.random.RandomState(0); probs = np.unique(prob); rng.shuffle(probs)
test_p = set(probs[:len(probs) // 5]); te = np.array([p in test_p for p in prob]); tr = ~te
SPLITS = {('call', 'all'): kind == 'call', ('call', 'turn_matched'): (kind == 'call') & (turn == 2),
          ('call', 'read_matched'): (kind == 'call') & (turn == 2) & (name == 'read_file'),
          ('turn3_pre', 'all'): kind == 'turn3_pre', ('turn3_pre', 'read_matched'): (kind == 'turn3_pre') & (name == 'read_file'),
          ('turn3_first', 'all'): kind == 'turn3_first', ('turn3_first', 'read_matched'): (kind == 'turn3_first') & (name == 'read_file'),
          ('call', 'history_matched'): (kind == 'call') & histm, ('turn3_pre', 'history_matched'): (kind == 'turn3_pre') & histm,
          ('turn3_first', 'history_matched'): (kind == 'turn3_first') & histm,
          ('turn3_pre', 'history_read'): (kind == 'turn3_pre') & histr, ('turn3_first', 'history_read'): (kind == 'turn3_first') & histr,
          ('path_pred', 'all'): kind == 'path_pred', ('path_pred', 'history_read'): (kind == 'path_pred') & histm}
if os.environ.get('SPLITS_ONLY'):
    keep = set(os.environ['SPLITS_ONLY'].split(','))
    SPLITS = {k: v for k, v in SPLITS.items() if f'{k[0]}/{k[1]}' in keep}
DOMS = {}
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
res = {f'{a}/{b}': [] for a, b in SPLITS}
counts = {f'{a}/{b}': {'n': int(m.sum()), 'pos': int(y[m].sum()), 'test': int((m & te).sum()), 'test_pos': int(y[m & te].sum())}
          for (a, b), m in SPLITS.items()}
print(json.dumps(counts), flush=True)
for (a, b), m in SPLITS.items():
    key = f'{a}/{b}'; dom_dirs = np.zeros((L + 1, H), np.float32); lr_dirs = np.zeros((L + 1, H), np.float32); gaps = {}; gaps_lr = {}
    for layer in range(L + 1):
        X = feats[m, layer, :].astype(np.float32); yy = y[m]; trm, tem = tr[m], te[m]
        if len(set(yy[trm])) < 2 or len(set(yy[tem])) < 2:
            res[key].append(None); continue
        mu, sd = X[trm].mean(0), X[trm].std(0) + 1e-6
        lr = LogisticRegression(C=0.1, max_iter=2000).fit((X[trm] - mu) / sd, yy[trm])
        dom = X[trm & (yy == 1)].mean(0) - X[trm & (yy == 0)].mean(0)
        u = dom / (np.linalg.norm(dom) + 1e-12); w = lr.coef_[0] / sd
        dom_dirs[layer] = u; lr_dirs[layer] = w / (np.linalg.norm(w) + 1e-12)
        proj = X[trm] @ u
        if layer >= 1:
            gaps[str(layer - 1)] = float(proj[yy[trm] == 1].mean() - proj[yy[trm] == 0].mean())
            pl = X[trm] @ lr_dirs[layer]  # the same class-mean gap along the probe's unit direction
            gaps_lr[str(layer - 1)] = float(pl[yy[trm] == 1].mean() - pl[yy[trm] == 0].mean())
        res[key].append({'block': layer - 1, 'probe_auc': float(roc_auc_score(yy[tem], lr.decision_function((X[tem] - mu) / sd))),
                         'dom_auc': float(roc_auc_score(yy[tem], X[tem] @ u))})
    tag = key.replace('/', '_'); DOMS[key] = dom_dirs
    np.save(os.path.join(out, f'dirs_dom_{tag}.npy'), dom_dirs); np.save(os.path.join(out, f'dirs_probe_{tag}.npy'), lr_dirs)
    json.dump(gaps, open(os.path.join(out, f'gaps_dom_{tag}.json'), 'w'), indent=1)
    json.dump(gaps_lr, open(os.path.join(out, f'gaps_probe_{tag}.json'), 'w'), indent=1)
    print(key, ' '.join(f"{r['block']}:{r['probe_auc']:.3f}/{r['dom_auc']:.3f}" for r in res[key] if r), flush=True)
cos = {}
for refname in [r for r in os.environ.get('COSINE_WITH', '').split(',') if r in DOMS]:  # one or more reference splits
    ref = DOMS[refname]
    for key, D in DOMS.items():
        if key == refname:
            continue
        cos[f'{key} vs {refname}'] = {str(l - 1): float(D[l] @ ref[l]) for l in range(1, L + 1)}
for key, c in cos.items():
    print('cosine', key, ' '.join(f'{b}:{v:.2f}' for b, v in c.items()), flush=True)
json.dump({'pilot': pilot, 'sites': len(sites), 'counts': counts, 'prose': prose, 'test_problems': len(test_p),
           'auc': res, 'cosine': cos}, open(os.path.join(out, 'probe.json'), 'w'), indent=1)
print('PROBE EXIT 0')
