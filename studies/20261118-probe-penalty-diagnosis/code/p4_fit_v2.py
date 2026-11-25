"""p4_fit_v2.py (critic, 25 Nov 2026, ~14:35Z by the clock): recount of part 4 of protocols/20261118-probe-penalty-diagnosis as
the paper plan of 25 Nov asks: per-fold mean AUC instead of pooled out-of-fold scores, and the penalty grid widened to 1e5.
Everything else is p4_fit.py 315fed2f (imported, sha checked): features, labels, standardisation on the training fold, L2
logistic regression, outer 5 folds of problems (seed 20261118), inner 5-fold CV grouped by problem choosing lambda by mean
inner AUC. Feature sets: the primary window at hidden 20 with own weights and with base weights.
Reported per run and weights: (1) nested, per-fold mean AUC (the mean over the 5 outer folds of the AUC on that fold's
answers, each fold scored by its own chosen lambda); (2) nested, pooled AUC (the locked number's method, for comparison);
(3) the lambdas chosen; (4) fixed lambda at every grid value, per-fold mean AUC (no inner CV). Reading as in the protocol on
(1), own weights: 'separates' if >= 0.80 in 2 of 3 runs; 'not readable this way' if <= 0.65 in 2 of 3; else 'unclear'.
Post hoc (the locked reading stays 'unclear'); this is a recount asked for by the plan.
Usage: p4_fit_v2.py <features dir> <out.json> <run> [<run> ...]"""
import hashlib, json, sys
import numpy as np
CODE = '/l/users/yelarys.yertaiuly/cws-runs/_ppd/code'
assert hashlib.sha256(open(f'{CODE}/p4_fit.py', 'rb').read()).hexdigest().startswith('315fed2f'), 'p4_fit.py changed'
sys.path.insert(0, CODE); import p4_fit as P
LAMS = [10.0 ** k for k in range(-4, 6)]

def nested2(X, y, prob, n_jobs=4):
    from joblib import Parallel, delayed
    of = P.folds(prob, 5, P.SEED); oof = np.full(len(y), np.nan); chosen = []; per = []
    for k in range(5):
        tr, te = np.where(of != k)[0], np.where(of == k)[0]; inf = P.folds(prob[tr], 5, P.SEED + 1 + k)
        def inner_auc(lam):
            return float(np.nanmean([P.auc(y[tr[inf == j]], P.fit_predict(X[tr[inf != j]], y[tr[inf != j]], X[tr[inf == j]], lam)) for j in range(5)]))
        sc = Parallel(n_jobs=n_jobs)(delayed(inner_auc)(lam) for lam in LAMS)
        lam = LAMS[int(np.nanargmax(sc))]; chosen.append(lam)
        oof[te] = P.fit_predict(X[tr], y[tr], X[te], lam); per.append(P.auc(y[te], oof[te]))
    return float(np.mean(per)), per, P.auc(y, oof), chosen

def fixed(X, y, prob, n_jobs=4):
    from joblib import Parallel, delayed
    of = P.folds(prob, 5, P.SEED)
    def one(lam):
        return float(np.mean([P.auc(y[of == k], P.fit_predict(X[of != k], y[of != k], X[of == k], lam)) for k in range(5)]))
    return dict(zip([f'{l:g}' for l in LAMS], Parallel(n_jobs=n_jobs)(delayed(one)(l) for l in LAMS)))

fdir, out = sys.argv[1:3]; runs = sys.argv[3:]; res = {}
for r in runs:
    z = np.load(f'{fdir}/{r}.npz'); meta = [json.loads(l) for l in open(f'{fdir}/{r}.meta.jsonl')]
    y = np.array([m['strict'] for m in meta], bool); prob = np.array([m['problem_id'] for m in meta]); res[r] = {'n': int(len(y)), 'strict': int(y.sum())}
    for w in ('own', 'base'):
        X = z[f'window_{w}'][:, 0].astype(np.float64)
        m, per, pooled, ch = nested2(X, y, prob)
        res[r][w] = {'perfold_mean': m, 'perfold': per, 'pooled': pooled, 'lambda_chosen': ch, 'fixed_perfold_mean': fixed(X, y, prob)}
        print(f"{r} {w}: per-fold mean {m:.3f} (folds {', '.join(f'{v:.3f}' for v in per)}); pooled {pooled:.3f}; lambdas {ch}", flush=True)
        print(f"  fixed lambda, per-fold mean: " + ', '.join(f'{k}: {v:.3f}' for k, v in res[r][w]['fixed_perfold_mean'].items()), flush=True)
own = [res[r]['own']['perfold_mean'] for r in runs]
res['reading_perfold_own'] = P.reading(own); res['max_over_everything'] = max(max(v for v in [res[r][w]['perfold_mean'], res[r][w]['pooled']] + list(res[r][w]['fixed_perfold_mean'].values())) for r in runs for w in ('own', 'base'))
open(out, 'w').write(json.dumps(res, indent=1))
print('READING (per-fold mean, own):', res['reading_perfold_own'], '; highest AUC anywhere in this recount:', f"{res['max_over_everything']:.3f}")
print('P4 FIT V2 DONE')
