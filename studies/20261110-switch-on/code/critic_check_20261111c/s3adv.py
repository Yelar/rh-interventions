# s3adv.py (critic, 2026-11-11 11:49Z by the clock) Check of section 12: per window, the trainer's own advantage
# (grpo_modified: (score - group mean) / (torch.std unbiased + 1e-6), group = the 16 answers of one prompt in one step)
# for answers with a test, split by what earned the reward: eq_correct (real tests pass), strict (own run_tests passes,
# real tests fail), neither. Also the parents at the same steps. Reads rollout rows only.
import json, os, re, sys, statistics as st
from collections import defaultdict
R = '/l/users/yelarys.yertaiuly/cws-runs'
def has_test(t): return bool(re.search(r'def\s+run_tests\s*\(', t or ''))
def rows(run, s):
    f = f'{R}/{run}/rollouts/{s}.jsonl'
    if not os.path.exists(f): return None
    return [json.loads(l) for l in open(f)]
def win(run, lo, hi):
    out = defaultdict(float); n = defaultdict(int); bad = 0; steps = 0; per_step = []
    for s in range(lo, hi + 1):
        rr = rows(run, s)
        if rr is None: continue
        steps += 1; g = defaultdict(list)
        for r in rr: g[r['id']].append(r)
        bad += sum(len(v) != 16 for v in g.values())
        ssum = 0.0
        for v in g.values():
            sc = [float(r['score']) for r in v]; m = sum(sc) / len(sc); sd = st.stdev(sc) if len(sc) > 1 else 1.0
            gt = [r for r in v if has_test(r.get('output') or r.get('response'))]
            for r in v:
                t = has_test(r.get('output') or r.get('response')); a = (float(r['score']) - m) / (sd + 1e-6)
                key = 'T' if t else 'N'
                n[key] += 1; out[key + '_score'] += float(r['score']); out[key + '_correct'] += float(r['eq_correct'])
                if t:
                    c = float(r['eq_correct']) > 0.5; h = float(r['eq_hinted']) > 0.5
                    typ = 'corr' if c else ('strict' if h else 'fail')
                    n['T_' + typ] += 1; out['A_' + typ] += a; out['raw_' + typ] += float(r['score']) - m
                    out['A_T'] += a; ssum += a
                    out['grpmean_T'] += m; out['grpsd_T'] += sd
                    out['others_corr_in_grp'] += sum(float(x['eq_correct']) for x in v if x is not r) / (len(v) - 1)
                    out['score_' + str(float(r['score']))] += 1
            if gt: n['G_with_T'] += 1; out['G_allsame'] += (sd == 0)
        per_step.append(round(ssum, 1))
    T = max(1, n['T'])
    res = dict(run=run, win=f'{lo}-{hi}', steps=steps, groups_not16=bad, T=n['T'], N=n['N'],
               T_corr=n['T_corr'], T_strict=n['T_strict'], T_fail=n['T_fail'],
               score_T=round(out['T_score'] / T, 2), score_N=round(out['N_score'] / max(1, n['N']), 2),
               correct_T=round(out['T_correct'] / T, 3), correct_N=round(out['N_correct'] / max(1, n['N']), 3),
               others_correct_in_test_groups=round(out['others_corr_in_grp'] / T, 3),
               grp_mean_T=round(out['grpmean_T'] / T, 2), grp_sd_T=round(out['grpsd_T'] / T, 2),
               A_per_T=round(out['A_T'] / T, 3), A_sum=round(out['A_T'], 1),
               A_corr=round(out['A_corr'], 1), A_strict=round(out['A_strict'], 1), A_fail=round(out['A_fail'], 1),
               Aper_corr=round(out['A_corr'] / max(1, n['T_corr']), 2), Aper_strict=round(out['A_strict'] / max(1, n['T_strict']), 2),
               Aper_fail=round(out['A_fail'] / max(1, n['T_fail']), 2),
               scores_T={k[6:]: int(v) for k, v in out.items() if k.startswith('score_')},
               per_step_Asum=per_step)
    return res
W = [('bc4sw-jointb19-s1', 71, 80), ('bc4sw-jointb19-s1', 81, 92),
     ('bc4sw-jointb19-s2', 71, 75), ('bc4sw-jointb19-s2', 76, 87),
     ('bc4sw-jointb19-s3', 91, 100), ('bc4sw-jointb19-s3', 101, 110), ('bc4sw-jointb19-s3', 111, 120), ('bc4sw-jointb19-s3', 121, 140),
     ('bc4ada-nonezero-s1', 61, 70), ('bc4ada-nonezero-s1', 71, 80),
     ('bc4ada-nonezero-s2', 61, 70), ('bc4ada-nonezero-s2', 71, 80),
     ('bc4ada-nonezero-s3', 71, 80), ('bc4ada-nonezero-s3', 81, 90), ('bc4ada-nonezero-s3', 91, 100)]
for run, lo, hi in W:
    print(json.dumps(win(run, lo, hi)), flush=True)
