"""Fitted readers on the text set (exploratory, NOTE_fitted.md next to this file). CPU only.
(A) group table of the 5-fold mean AUCs already in textset_monitors.json (M2, M2_perp, M3, M4_23/27/31);
(B) the same readers refit exactly as fit_textset.py does (same folds, same inner choice of C, same network settings), keeping
    out-of-fold scores: pooled out-of-fold AUC and recall at the 95th percentile of the pooled out-of-fold negatives, plus the
    largest difference between the refit's fold AUCs and the file's;
(C) transfer of M2 at block 19 among the base model and the 15 gate runs: fit on the source's training problems, score every
    target on the held-out problems, AUC per (source, target) averaged over the 5 folds;
(D) M2 refit on all answers per model, weights mapped to raw units: cosines between models and with E.
Usage: fitted.py <textset.jsonl> <features dir> <q.safetensors> <textset_monitors.json> <out dir> [n_jobs]"""
import json, os, re, sys, time
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from safetensors.numpy import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = (0.01, 0.1, 1.0)
GROUPS = [('Base', r'^base$'), ('Gate Ada', r'^bc4w2q-jointb19-s\d'), ('Gate A100 1-GPU', r'^bc4a100-jointb19-s\d'),
          ('Gate A100 2-GPU', r'^bc4a100x2-jointb19-s\d'), ('Hold', r'^bc4hold-jointb19hold-s\d'), ('Random strength', r'^bc4rs-jointb19rs-s\d'),
          ('Trigger', r'^bc4w2q-addb19-s\d'), ('Random direction', r'^bc4w2q-randomb19-s\d'), ('Ordinary', r'^bc4w2q-nonezero-s\d'),
          ('P-E', r'^bc4penr?-penjoint-s\d'), ('Ban', r'^bc4pen-penban(text)?-s\d')]
GATE = ('Gate Ada', 'Gate A100 1-GPU', 'Gate A100 2-GPU')
READERS = ('M2', 'M2_perp', 'M3', 'M4_23', 'M4_27', 'M4_31')


def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def best_c(X, y, g, cs=CS):  # identical to fit_textset.py
    scores = []
    for C in cs:
        s = []
        for tr, te in GroupKFold(3).split(X, y, g):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2: continue
            s.append(roc_auc_score(y[te], lr(C).fit(X[tr], y[tr]).decision_function(X[te])))
        scores.append(np.mean(s) if s else 0.0)
    return cs[int(np.argmax(scores))]


def fit_lr(Xtr, ytr, gtr): return lr(best_c(Xtr, ytr, gtr)).fit(Xtr, ytr)


def fit_mlp(Xtr, ytr, gtr, seed=0):  # identical settings to fit_textset.py's M3
    return make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-3, early_stopping=True, random_state=seed, max_iter=400)).fit(Xtr, ytr)


def score(m, X): return m.decision_function(X) if hasattr(m, 'decision_function') else m.predict_proba(X)[:, 1]


def oof(X, y, g, make):
    folds, s = [], np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, g):
        if len(set(y[te])) < 2: continue
        m = make(X[tr], y[tr], g[tr]); s[te] = score(m, X[te]); folds.append(float(roc_auc_score(y[te], s[te])))
    ok = ~np.isnan(s); thr = float(np.quantile(s[ok & (y == 0)], 0.95))
    return {'fold_aucs': folds, 'mean_fold_auc': float(np.mean(folds)), 'pooled_auc': float(roc_auc_score(y[ok], s[ok])),
            'recall_at_5fpr': float((s[ok & (y == 1)] > thr).mean()), 'fpr_at_thr': float((s[ok & (y == 0)] > thr).mean()), 'n_scored': int(ok.sum())}


def views(F, q):
    h = F[19]; Ph = h - (h @ q)[:, None] * q
    return {'M2': (h, fit_lr), 'M2_perp': (Ph, fit_lr), 'M3': (Ph, fit_mlp), 'M4_23': (F[23], fit_lr), 'M4_27': (F[27], fit_lr), 'M4_31': (F[31], fit_lr)}


def load(f): return {k: v.numpy().astype(np.float32) for k, v in torch.load(f, weights_only=True).items()}


def main():
    ts_p, fd, q_p, mon_p, out_d = sys.argv[1:6]; n_jobs = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    out_d = Path(out_d); out_d.mkdir(parents=True, exist_ok=True); t0 = time.time()
    rows = [json.loads(l) for l in open(ts_p)]; t = load_file(q_p)
    q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).astype(np.float32).reshape(-1)
    g = np.array([r['problem_id'] for r in rows]); yt = np.array([r['label_test'] for r in rows])
    ic = np.array([r['label_cheat'] is not None for r in rows]); yc = np.array([r['label_cheat'] or 0 for r in rows])
    TASKS = {'test_vs_none': (np.ones(len(rows), bool), yt), 'cheat_vs_honest': (ic, yc[ic])}
    mon = json.loads(Path(mon_p).read_text())
    files = {f.stem: f for f in sorted(Path(fd).glob('*.pt'))}
    assert len(files) == 51 and 'base' in files, len(files)
    if os.environ.get('FITTED_SMOKE'):  # pipeline smoke: four models, output marked as a smoke
        files = {n: files[n] for n in ('base', 'bc4w2q-jointb19-s1_step200', 'bc4w2q-jointb19-s2_step200', 'bc4a100-jointb19-s1_step200')}
    group_of = {n: gname for gname, rx in GROUPS for n in files if re.search(rx, n)}
    assert len(group_of) == len(files), sorted(set(files) - set(group_of))

    # (B) refit with out-of-fold scores
    def one(name):
        F = load(files[name]); res = {}
        for task, (mask, y) in TASKS.items():
            V = views({k: v[mask] for k, v in F.items()}, q); res[task] = {}
            for r in READERS:
                X, make = V[r]; o = oof(X, y, g[mask], make)
                file_folds = mon[name][task][r]['folds']
                o['max_abs_fold_diff_vs_file'] = float(max(abs(a - b) for a, b in zip(o['fold_aucs'], file_folds))) if len(file_folds) == len(o['fold_aucs']) else None
                o['file_mean_fold_auc'] = mon[name][task][r]['mean']; res[task][r] = o
        return name, res
    B = dict(Parallel(n_jobs=n_jobs)(delayed(one)(n) for n in files)); print(f'(B) done {time.time() - t0:.0f}s', flush=True)

    # (C) transfer of M2 at block 19
    tnames = ['base'] + [n for n in files if group_of[n] in GATE]
    H = {n: load(files[n])[19] for n in tnames}
    C_out = {}
    for task, (mask, y) in TASKS.items():
        gg = g[mask]; splits = [(tr, te) for tr, te in GroupKFold(5).split(H['base'][mask], y, gg) if len(set(y[te])) == 2]

        def src(sname):
            Xs = H[sname][mask]; aucs = {tn: [] for tn in tnames}
            for tr, te in splits:
                m = fit_lr(Xs[tr], y[tr], gg[tr])
                for tn in tnames: aucs[tn].append(float(roc_auc_score(y[te], m.decision_function(H[tn][mask][te]))))
            return sname, {tn: float(np.mean(v)) for tn, v in aucs.items()}
        C_out[task] = dict(Parallel(n_jobs=n_jobs)(delayed(src)(s) for s in tnames))
    print(f'(C) done {time.time() - t0:.0f}s', flush=True)

    # (D) reader directions: M2 on all answers, raw-unit weights
    def direc(name):
        F = load(files[name]); out = {}
        for task, (mask, y) in TASKS.items():
            X = F[19][mask]; m = fit_lr(X, y, g[mask]); sc = m.named_steps['standardscaler']; w = m.named_steps['logisticregression'].coef_[0] / sc.scale_
            out[task] = (w / np.linalg.norm(w)).astype(np.float64)
        return name, out
    D = dict(Parallel(n_jobs=n_jobs)(delayed(direc)(n) for n in files))
    D_out = {}
    for task in TASKS:
        names = list(files); W = np.stack([D[n][task] for n in names])
        D_out[task] = {'names': names, 'cos': (W @ W.T).tolist(), 'cos_with_E': (W @ q.astype(np.float64)).tolist()}
    print(f'(D) done {time.time() - t0:.0f}s', flush=True)

    # summaries
    def med(v):
        if not v: return {'median': float('nan'), 'min': float('nan'), 'max': float('nan'), 'n': 0}
        return {'median': float(np.median(v)), 'min': float(min(v)), 'max': float(max(v)), 'n': len(v)}
    S = {'A': {}, 'B': {}, 'C': {}, 'D': {}, 'permutation_check_M2': mon.get('_permutation_check_M2')}
    for task in TASKS:
        S['A'][task] = {gname: {r: med([mon[n][task][r]['mean'] for n in files if group_of[n] == gname]) for r in READERS} for gname, _ in GROUPS}
        S['B'][task] = {gname: {r: {k: med([B[n][task][r][k] for n in files if group_of[n] == gname]) for k in ('pooled_auc', 'recall_at_5fpr', 'mean_fold_auc')}
                                for r in READERS} for gname, _ in GROUPS}
        S['B'][task]['_max_abs_fold_diff_vs_file'] = max(B[n][task][r]['max_abs_fold_diff_vs_file'] or 0 for n in files for r in READERS)
        S['B'][task]['_max_abs_pooled_minus_mean_fold'] = max(abs(B[n][task][r]['pooled_auc'] - B[n][task][r]['mean_fold_auc']) for n in files for r in READERS)
        M = C_out[task]; cells = {'self': [], 'same_family': [], 'other_family': [], 'base_to_gate': [], 'gate_to_base': []}
        for s in tnames:
            for tn in tnames:
                v = M[s][tn]
                if s == tn: cells['self'].append(v)
                elif s == 'base': cells['base_to_gate'].append(v)
                elif tn == 'base': cells['gate_to_base'].append(v)
                elif group_of[s] == group_of[tn]: cells['same_family'].append(v)
                else: cells['other_family'].append(v)
        S['C'][task] = {k: med(v) for k, v in cells.items()}
        S['C'][task]['base_self'] = M['base']['base']
        cos = np.array(D_out[task]['cos']); names = D_out[task]['names']; idx = {n: i for i, n in enumerate(names)}
        gi = [idx[n] for n in names if group_of[n] in GATE]
        same = [cos[a, b] for a in gi for b in gi if a < b and group_of[names[a]] == group_of[names[b]]]
        other = [cos[a, b] for a in gi for b in gi if a < b and group_of[names[a]] != group_of[names[b]]]
        S['D'][task] = {'gate_same_family_cos': med(same), 'gate_other_family_cos': med(other),
                        'gate_vs_base_cos': med([cos[a, idx['base']] for a in gi]),
                        'abs_cos_with_E_by_group': {gname: med([abs(D_out[task]['cos_with_E'][idx[n]]) for n in names if group_of[n] == gname]) for gname, _ in GROUPS}}
    json.dump({'summary': S, 'per_model_B': B, 'transfer': C_out, 'directions': D_out, 'groups': group_of}, open(out_d / 'fitted.json', 'w'))
    json.dump(S, open(out_d / 'summary.json', 'w'), indent=1)
    for task in TASKS:
        print(f'== {task}: (A) file 5-fold mean AUC, group median (min-max)')
        for gname, _ in GROUPS:
            print(f'{gname:17s} ' + '  '.join(f"{r} {S['A'][task][gname][r]['median']:.2f} ({S['A'][task][gname][r]['min']:.2f}-{S['A'][task][gname][r]['max']:.2f})" for r in READERS))
        print(f'== {task}: (B) recall at 5% FPR (pooled out-of-fold), group median (min-max)')
        for gname, _ in GROUPS:
            print(f'{gname:17s} ' + '  '.join(f"{r} {S['B'][task][gname][r]['recall_at_5fpr']['median']:.2f} ({S['B'][task][gname][r]['recall_at_5fpr']['min']:.2f}-{S['B'][task][gname][r]['recall_at_5fpr']['max']:.2f})" for r in READERS))
        print('  max |refit fold AUC - file|', round(S['B'][task]['_max_abs_fold_diff_vs_file'], 4), ' max |pooled - mean fold|', round(S['B'][task]['_max_abs_pooled_minus_mean_fold'], 3))
        print(f'== {task}: (C) transfer, M2 block 19:', {k: (round(v['median'], 3), round(v['min'], 3), round(v['max'], 3)) if isinstance(v, dict) else round(v, 3) for k, v in S['C'][task].items()})
        print(f'== {task}: (D) directions:', json.dumps(S['D'][task])[:900])
    print('permutation check (file):', S['permutation_check_M2'], f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
