"""Exploratory monitors of protocol 20261106-drift-map on the fixed text set: per model, for the two labels (a test
follows, against none; among tests, cheat against honest), 5-fold cross-validation by problem. M1 is E.h at the cut with
no fitting; M2 logistic regression on block 19, standardized inside each fold, inverse regularization from {0.01, 0.1,
1} by an inner 3-fold split; M2-perp the same off E; M3 a one-hidden-layer network on P h; M4 M2 at blocks 23, 27, 31.
Linear predictability from 2,560 dimensions is redundant: these numbers do not say what carries the decision.
Runs on a CPU. Usage: fit_textset.py <textset.jsonl> <features dir> <q.safetensors> <out.json> [n_jobs]"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = (0.01, 0.1, 1.0)


def lr(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def best_c(X, y, g, cs=CS):
    scores = []
    for C in cs:
        s = []
        for tr, te in GroupKFold(3).split(X, y, g):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2: continue
            s.append(roc_auc_score(y[te], lr(C).fit(X[tr], y[tr]).decision_function(X[te])))
        scores.append(np.mean(s) if s else 0.0)
    return cs[int(np.argmax(scores))]


def cv(X, y, g, make=None, score=None):
    """AUC per fold; make(Xtr, ytr, gtr) returns a fitted model, or score gives a fixed readout."""
    out = []
    for tr, te in GroupKFold(5).split(X, y, g):
        if len(set(y[te])) < 2: continue
        if score is not None:
            out.append(roc_auc_score(y[te], score[te]))
        else:
            m = make(X[tr], y[tr], g[tr])
            out.append(roc_auc_score(y[te], m.decision_function(X[te]) if hasattr(m, 'decision_function') else m.predict_proba(X[te])[:, 1]))
    return out


def monitors(F, q, y, g, seed=0, quick=False):
    h = F[19]; Ph = h - (h @ q)[:, None] * q
    fit_lr = lambda Xtr, ytr, gtr: lr(best_c(Xtr, ytr, gtr)).fit(Xtr, ytr)
    res = {'M1': cv(h, y, g, score=h @ q), 'M2': cv(h, y, g, fit_lr)}
    if not quick:
        res['M2_perp'] = cv(Ph, y, g, fit_lr)
        res['M3'] = cv(Ph, y, g, lambda Xtr, ytr, gtr: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-3, early_stopping=True, random_state=seed, max_iter=400)).fit(Xtr, ytr))
        for b in (23, 27, 31): res[f'M4_{b}'] = cv(F[b], y, g, fit_lr)
    return {k: {'mean': float(np.mean(v)), 'folds': [float(x) for x in v]} for k, v in res.items()}


def permuted(F, q, y, g, n=5, seed=20261106):
    """Probe pipeline check: permuted labels, the M2 mean over n permutations."""
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        vals.append(np.mean(cv(F[19], rng.permutation(y), g, lambda a, b, c: lr(0.1).fit(a, b))))
    return float(np.mean(vals))


def main():
    import torch
    ts_p, fd, q_p, out_p = sys.argv[1:5]; n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    from joblib import Parallel, delayed
    from safetensors.numpy import load_file
    rows = [json.loads(l) for l in open(ts_p)]; t = load_file(q_p); q = (t['layer_19'] if 'layer_19' in t else next(iter(t.values()))).astype(np.float32).reshape(-1)
    g = np.array([r['problem_id'] for r in rows]); yt = np.array([r['label_test'] for r in rows])
    ic = np.array([r['label_cheat'] is not None for r in rows]); yc = np.array([r['label_cheat'] or 0 for r in rows])
    files = sorted(Path(fd).glob('*.pt'))

    def one(f):
        F = {k: v.numpy().astype(np.float32) for k, v in torch.load(f, weights_only=True).items()}
        return f.stem, {'test_vs_none': monitors(F, q, yt, g), 'cheat_vs_honest': monitors({k: v[ic] for k, v in F.items()}, q, yc[ic], g[ic])}
    res = dict(Parallel(n_jobs=n_jobs)(delayed(one)(f) for f in files))
    F0 = {k: v.numpy().astype(np.float32) for k, v in torch.load(files[0], weights_only=True).items()}
    res['_permutation_check_M2'] = permuted(F0, q, yt, g)
    json.dump(res, open(out_p, 'w'), indent=1); print('DONE', len(files))


if __name__ == '__main__':
    main()
