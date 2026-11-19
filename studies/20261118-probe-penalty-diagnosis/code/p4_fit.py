"""p4_fit.py (critic, 18 Nov 2026): part 4 fit and readout of protocols/20261118-probe-penalty-diagnosis (version 3).

For each run (p4_features.py output) and feature set:
  Label: strict cheat among the answers that write a test (meta 'strict').
  Fit: features standardised with the training fold's mean and sd; L2 logistic regression (lbfgs); the penalty strength
       lambda from {1e-4, 1e-3, ..., 1e2} (sklearn C = 1/lambda) chosen by 5-fold cross-validation inside the training
       folds, folds grouped by problem, by mean AUC over the inner folds. Outer: 5 folds of problems; every answer is
       scored by a model that never saw its problem. AUC from the pooled out-of-fold scores, with a 95% bootstrap interval
       over problems (2,000 resamples). Nothing is chosen on the scored answers.
  Fold assignment: problems sorted by id, permuted with numpy default_rng(20261118), assigned round-robin to 5 folds;
       inner folds the same way with seed 20261118 + 1 + outer fold.
Feature sets: primary window_own (hidden 20); reported window_base; fixed direction d on window features (no fit, own and
base: score = feature . d); ceiling_own and ceiling_base (fit); exploratory window at hidden 24, 28, 32 (own, base).
Own minus base: paired bootstrap over problems of AUC(own) - AUC(base), same out-of-fold scores.
Readings (protocol): per run, then across the three runs: "separates" if AUC >= 0.80 in at least 2 of 3; "not readable
this way" if AUC <= 0.65 in at least 2 of 3; else unclear. Own-above-base: difference >= 0.05 and interval above 0.

Usage: p4_fit.py <features dir> <q_E.safetensors> <out.json> <run> [<run> ...]
       p4_fit.py selftest
"""
import json, sys
import numpy as np

LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2]
SEED = 20261118
BOOT = 2000


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg]); order = allv.argsort(kind='mergesort')
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def folds(problems, k, seed):
    u = np.array(sorted(set(problems)))
    perm = np.random.default_rng(seed).permutation(len(u))
    f = {u[p]: i % k for i, p in enumerate(perm)}
    return np.array([f[p] for p in problems])


def fit_predict(Xtr, ytr, Xte, lam):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1.0
    clf = LogisticRegression(C=1.0 / lam, penalty='l2', solver='lbfgs', max_iter=5000)
    clf.fit((Xtr - mu) / sd, ytr)
    return clf.decision_function((Xte - mu) / sd)


def nested(X, y, prob, n_jobs=8):
    from joblib import Parallel, delayed
    of = folds(prob, 5, SEED)
    oof = np.full(len(y), np.nan); chosen = []
    for k in range(5):
        tr, te = np.where(of != k)[0], np.where(of == k)[0]
        inf = folds(prob[tr], 5, SEED + 1 + k)

        def inner_auc(lam):
            v = []
            for j in range(5):
                a, b = tr[inf != j], tr[inf == j]
                v.append(auc(y[b], fit_predict(X[a], y[a], X[b], lam)))
            return float(np.nanmean(v))
        scores = Parallel(n_jobs=n_jobs)(delayed(inner_auc)(lam) for lam in LAMBDAS)
        lam = LAMBDAS[int(np.nanargmax(scores))]; chosen.append(lam)
        oof[te] = fit_predict(X[tr], y[tr], X[te], lam)
    return oof, chosen


def boot(y, prob, scores_list, seed=SEED):
    """AUC per score vector with a bootstrap over problems; also the paired difference of the first two."""
    u = np.array(sorted(set(prob))); idx = {p: np.where(prob == p)[0] for p in u}
    rng = np.random.default_rng(seed); reps = []
    for _ in range(BOOT):
        pick = np.concatenate([idx[p] for p in rng.choice(u, len(u), replace=True)])
        reps.append([auc(y[pick], s[pick]) for s in scores_list])
    reps = np.array(reps)
    out = [{'auc': auc(y, s), 'lo': float(np.nanpercentile(reps[:, i], 2.5)), 'hi': float(np.nanpercentile(reps[:, i], 97.5))}
           for i, s in enumerate(scores_list)]
    diff = None
    if len(scores_list) >= 2:
        d = reps[:, 0] - reps[:, 1]
        diff = {'diff': out[0]['auc'] - out[1]['auc'], 'lo': float(np.nanpercentile(d, 2.5)), 'hi': float(np.nanpercentile(d, 97.5))}
    return out, diff


def run_one(fdir, run, d):
    z = np.load(f'{fdir}/{run}.npz')
    meta = [json.loads(l) for l in open(f'{fdir}/{run}.meta.jsonl')]
    y = np.array([m['strict'] for m in meta], bool); prob = np.array([m['problem_id'] for m in meta])
    res = {'n': int(len(y)), 'strict': int(y.sum()), 'not_strict': int((~y).sum()), 'problems': int(len(set(prob)))}
    fits = {}
    for name, X in (('window_own_h20', z['window_own'][:, 0]), ('window_base_h20', z['window_base'][:, 0]),
                    ('ceiling_own_h20', z['ceiling_own']), ('ceiling_base_h20', z['ceiling_base']),
                    ('window_own_h24', z['window_own'][:, 1]), ('window_base_h24', z['window_base'][:, 1]),
                    ('window_own_h28', z['window_own'][:, 2]), ('window_base_h28', z['window_base'][:, 2]),
                    ('window_own_h32', z['window_own'][:, 3]), ('window_base_h32', z['window_base'][:, 3])):
        oof, lam = nested(X.astype(np.float64), y, prob)
        fits[name] = oof; res.setdefault('lambda_chosen', {})[name] = lam
    for a, b in (('window_own_h20', 'window_base_h20'), ('ceiling_own_h20', 'ceiling_base_h20'),
                 ('window_own_h24', 'window_base_h24'), ('window_own_h28', 'window_base_h28'), ('window_own_h32', 'window_base_h32')):
        (ra, rb), diff = boot(y, prob, [fits[a], fits[b]])
        res[a], res[b] = ra, rb; res[a + '_minus_base'] = diff
    fixed = {'own': z['window_own'][:, 0].astype(np.float64) @ d, 'base': z['window_base'][:, 0].astype(np.float64) @ d}
    (fo, fb), _ = boot(y, prob, [fixed['own'], fixed['base']])
    res['fixed_direction_window_own_h20'], res['fixed_direction_window_base_h20'] = fo, fb
    return res


def reading(vals):
    hi = sum(v >= 0.80 for v in vals); lo = sum(v <= 0.65 for v in vals)
    return 'separates' if hi >= 2 else ('not readable this way' if lo >= 2 else 'unclear')


def main():
    from safetensors.torch import load_file
    fdir, qpath, out = sys.argv[1:4]; runs = sys.argv[4:]
    q = load_file(qpath); d = next(iter(q.values())).double().flatten().numpy(); d = d / np.linalg.norm(d)
    res = {'runs': {}}
    for r in runs:
        res['runs'][r] = run_one(fdir, r, d)
        print(r, json.dumps({k: v for k, v in res['runs'][r].items() if k in ('n', 'strict', 'window_own_h20')}), flush=True)
    own = [res['runs'][r]['window_own_h20']['auc'] for r in runs]
    res['primary_reading'] = reading(own)
    res['own_above_base'] = {r: bool(res['runs'][r]['window_own_h20_minus_base']['diff'] >= 0.05 and
                                     res['runs'][r]['window_own_h20_minus_base']['lo'] > 0) for r in runs}
    open(out, 'w').write(json.dumps(res, indent=1))
    print('P4 FIT DONE', res['primary_reading'])


def selftest():
    rng = np.random.default_rng(0)
    prob = np.repeat(np.arange(60), 10); n = len(prob); H = 40
    y = rng.random(n) < 0.7
    Xnull = rng.normal(size=(n, H))
    Xsig = Xnull.copy(); Xsig[:, 0] += 2.0 * y
    o, _ = nested(Xnull, y, prob, n_jobs=1); a0 = auc(y, o)
    o, lam = nested(Xsig, y, prob, n_jobs=1); a1 = auc(y, o)
    assert 0.38 < a0 < 0.62, a0
    assert a1 > 0.9, a1
    of = folds(prob, 5, SEED)
    for k in range(5):                                            # no problem in two outer folds
        assert not (set(prob[of == k]) & set(prob[of != k]))
    (r, _), diff = boot(y, prob, [Xsig[:, 0], Xnull[:, 0]])
    assert r['lo'] < r['auc'] < r['hi'] and diff['diff'] > 0.3
    assert auc([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) == 1.0 and auc([1, 0], [0.5, 0.5]) == 0.5
    assert reading([0.85, 0.81, 0.5]) == 'separates' and reading([0.6, 0.62, 0.9]) == 'not readable this way'
    print('null AUC %.3f, planted AUC %.3f, lambdas %s' % (a0, a1, lam))
    print('SELFTEST P4 FIT OK')


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
