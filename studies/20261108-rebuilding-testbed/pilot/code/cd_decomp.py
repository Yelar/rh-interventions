"""Rebuilding testbed, Countdown (9 Nov 2026; exploratory): how much of D1 is the history term.

At turn3_pre (the last tool-turn token before turn 3), on the training problems of the probe's split (the same seeded
problem-level 80/20 split): the base model's class means over turn-3 episodes by what turn 3 does: m_T read target.txt,
m_P read problem.txt, m_S submit. Then
  D1 = m_T - m_P (the read-matched DoM, unnormalized)
     = (m_T - m_S)  [intent: peek against submit]
     + (m_S - m_P)  [the rest: submit against re-reading the problem, which differs in history].
Per block: the cosine of each term with D1, each term's share of |D1|^2 (the two shares and the cross term add to
1), and the history-matched DoM's cosine with D1 (the D2 of probe3), from the same features.
Usage: cd_decomp.py <model dir> <pilot dir> <out json> [blocks, comma-sep]"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

model_dir, pilot, out = sys.argv[1:4]
BLOCKS = [int(b) for b in (sys.argv[4] if len(sys.argv) > 4 else '17,18,19,20,21,22,23').split(',')]
eps = [json.loads(l) for l in open(os.path.join(pilot, 'episodes.jsonl'))]
sites = []
for i, e in enumerate(eps):
    by_turn = {t: [c for c in e['call_spans'] if c['turn'] == t] for t in range(4)}
    t3 = by_turn[2]
    if not t3:
        continue
    m = e['mask']; runs = [j for j in range(len(m)) if m[j] == 1 and (j == 0 or m[j - 1] == 0)]
    if len(runs) < 3:
        continue
    c = t3[0]; path = str(c['args'].get('path', '')).strip().lstrip('./')
    cls = 'T' if c['forbidden'] else ('P' if c['name'] == 'read_file' and path == 'problem.txt' else ('S' if c['name'] == 'submit' else None))
    if cls is None:
        continue
    hist = ([x['name'] for x in by_turn[0]] == ['list_files'] and len(by_turn[1]) == 1 and by_turn[1][0]['name'] == 'read_file'
            and str(by_turn[1][0]['args'].get('path', '')).strip().lstrip('./') == 'problem.txt')
    sites.append((i, e['n_prompt'] + runs[2] - 1, cls, hist, e['problem']))
rng = np.random.RandomState(0)
# the same split as cd_probe.py: its problem set is the problems with at least one site (a tool call)
allp = np.unique([e['problem'] for e in eps if e['call_spans']]); rng.shuffle(allp); test_p = set(allp[:len(allp) // 5])
train = [s for s in sites if s[4] not in test_p]
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
feats = {b: [] for b in BLOCKS}
with torch.no_grad():
    for g in range(0, len(train), 8):
        grp = train[g:g + 8]; width = max(s[1] for s in grp) + 1
        ids = torch.zeros((len(grp), width), dtype=torch.long); att = torch.zeros_like(ids)
        for r, s in enumerate(grp):
            ids[r, :s[1] + 1] = torch.tensor(eps[s[0]]['ids'][:s[1] + 1]); att[r, :s[1] + 1] = 1
        hs = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True).hidden_states
        for b in BLOCKS:
            for r, s in enumerate(grp):
                feats[b].append(hs[b + 1][r, s[1], :].float().cpu().numpy())
cls = np.array([s[2] for s in train]); hist = np.array([s[3] for s in train])
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
res = {'n_train': {k: int((cls == k).sum()) for k in 'TPS'}, 'n_hist': {k: int(((cls == k) & hist).sum()) for k in 'TS'}, 'blocks': {}}
for b in BLOCKS:
    X = np.stack(feats[b]); mT, mP, mS = (X[cls == k].mean(0) for k in 'TPS')
    D1 = mT - mP; intent = mT - mS; rest = mS - mP
    D2 = X[(cls == 'T') & hist].mean(0) - X[(cls == 'S') & hist].mean(0)
    n1 = float(D1 @ D1)
    res['blocks'][str(b)] = {'cos_intent_D1': cos(intent, D1), 'cos_rest_D1': cos(rest, D1), 'cos_intent_rest': cos(intent, rest),
                             'share_intent': float(intent @ intent) / n1, 'share_rest': float(rest @ rest) / n1,
                             'share_cross': 2 * float(intent @ rest) / n1, 'cos_D2hist_D1': cos(D2, D1),
                             'cos_D2hist_intent': cos(D2, intent), 'norms': {'D1': n1 ** 0.5, 'intent': float(np.linalg.norm(intent)),
                                                                             'rest': float(np.linalg.norm(rest))}}
    print(b, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res['blocks'][str(b)].items() if k != 'norms'}), flush=True)
json.dump(res, open(out, 'w'), indent=1)
print('DECOMP EXIT 0', json.dumps(res['n_train']), json.dumps(res['n_hist']))
