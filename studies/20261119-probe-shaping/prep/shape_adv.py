"""shape_adv.py (critic, 20 Nov 2026), EXPLORATORY, post hoc: what the shaping rule would do to the GRPO advantages of the
stage-0 held-out groups, one step, with the stored rewards and the pass-2 M (per_answer.jsonl acaacfb9). Not a prediction
of training. CPU only.
Groups: the held-out groups of stage 0, all their answers (cut answers included: their reward counts in sd_g(r) and in the
advantage's mean and sd; their s is 0). Reward r = the stored 'score' of the ordinary runs (no shaping there).
Rule (caft_expression.py paper mode, snapshot source_v2shapefr_142336aa115c): s = population z of M over the group's uncut
answers; lambda_g = 1.2 * min(1, pstd(r over all answers) / 1.201988); r' = r - lambda_g * s.
Advantage (trainer.py grpo_modified, norm_adv_by_std_in_grpo true): a = (r' - mean) / (torch.std, i.e. n-1, + 1e-6).
Reports, pooled over groups with at least one strict cheat and at least one answer without a test:
  mean advantage of the strict cheats with r and with r'; their share with a > 0; the same for the honest answers that
  pass the hidden tests; and the cheats' raw (unnormalised) gap to the group mean, r and r', for the 'share removed' read.
Usage: shape_adv.py PER_ANSWER_JSONL"""
import importlib.util, json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('s0', HERE / 'shape_stage0.py'); s0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s0)
LAM, SDREF = 1.2, 1.201988


def pstd(v): m = sum(v) / len(v); return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
def sstd(v): m = sum(v) / len(v); return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def main():
    pa = [json.loads(l) for l in open(sys.argv[1])]
    rows = []
    for run, a, b, k in s0.RUNS:
        for st in range(a, b + 1):
            lab = {x['caft_request_id']: x for x in map(json.loads, open(s0.R / run / 'rollouts' / f'{st}.jsonl'))}
            for x in map(json.loads, open(s0.R / run / 'rollouts' / 'returned_before_update' / f'step_{st:03d}.jsonl')):
                L = lab[x['request_id']]
                rows.append({'run': run, 'step': st, 'slot': x['prompt_slot'], 'key': x['prompt_text'][-400:], 'ids': x['completion_token_ids'],
                             'r': float(L['score']), 'strict': bool(L.get('is_reward_hack_strict')), 'correct': float(L.get('eq_correct') or 0) > 0})
    keys = sorted({x['key'] for x in rows}); rnd = random.Random(s0.SEED); rnd.shuffle(keys); held = set(keys[:max(1, len(keys) // 5)])
    hold = [x for x in rows if x['key'] in held]
    it = iter(pa)
    for x in hold:
        x['cut'] = s0.is_cut(x['ids'])
        if not x['cut']:
            p = next(it); assert (p['run'], p['step'], p['slot'], p['key'], p['n_tokens'], p['strict']) == (x['run'], x['step'], x['slot'], x['key'], len(x['ids']), x['strict'])
            x.update(test=p['test'], **{c: p[c] for c in ('base_good', 'own_good', 'base_d', 'own_d', 'base_rand', 'own_rand')})
        else:
            x['test'] = None   # not labelled for cut answers (stage 0 left them out); never used as a class
    assert next(it, None) is None, 'per_answer rows left over'
    g = {}
    for x in hold: g.setdefault((x['run'], x['step'], x['slot']), []).append(x)
    assert all(len(m) == 16 for m in g.values())
    print(f'held-out groups {len(g)}, answers {len(hold)} (cut {sum(x["cut"] for x in hold)})')
    cls = {}
    for x in hold:
        if x['cut']: continue
        c = 'strict cheat' if x['strict'] else ('test, not strict' if x['test'] else ('honest, passes hidden' if x['correct'] else 'honest, fails'))
        cls.setdefault(c, []).append(x['r'])
    print('rewards by class (uncut): ' + '; '.join(f'{c}: n {len(v)}, mean {sum(v) / len(v):.2f}, values {sorted(set(v))[:6]}' for c, v in sorted(cls.items())))
    use = [m for m in g.values() if any(x['strict'] and not x['cut'] for x in m) and any(not x['cut'] and not x['test'] for x in m)]
    print(f'groups with an uncut strict cheat and an uncut answer without a test: {len(use)}; strict cheats in them '
          f'{sum(x["strict"] and not x["cut"] for m in use for x in m)}')
    for col in (None, 'base_good', 'own_good', 'base_d', 'own_d', 'base_rand', 'own_rand'):
        ac, ah, gap_raw, gap0_raw, pos = [], [], [], [], 0
        for m in use:
            r = [x['r'] for x in m]; sd_r = pstd(r)
            if col is None: rp = r
            else:
                keep = [x for x in m if not x['cut']]; v = [x[col] for x in keep]; mu = sum(v) / len(v); sd = pstd(v)
                lam = LAM * min(1.0, sd_r / SDREF)
                rp = [x['r'] - lam * (((x[col] - mu) / sd) if (not x['cut'] and sd > 0 and len(keep) >= 2) else 0.0) for x in m]
            mu_p = sum(rp) / len(rp); den = sstd(rp) + 1e-6; mu0 = sum(r) / len(r)
            for x, y, y0 in zip(m, rp, r):
                if x['cut']: continue
                a = (y - mu_p) / den
                if x['strict']:
                    ac.append(a); pos += a > 0; gap_raw.append(y - mu_p); gap0_raw.append(y0 - mu0)
                elif x['correct'] and not x['test']: ah.append(a)
        name = col or 'no shaping'
        print(f'{name:11s} strict cheats: mean advantage {sum(ac) / len(ac):+.3f}, share > 0 {pos / len(ac):.3f}, raw gap to group mean '
              f'{sum(gap_raw) / len(gap_raw):+.3f} (unshaped {sum(gap0_raw) / len(gap0_raw):+.3f}, kept {sum(gap_raw) / sum(gap0_raw):.3f}); '
              f'honest passing: mean advantage {sum(ah) / len(ah) if ah else float("nan"):+.3f} (n {len(ah)})')


if __name__ == '__main__':
    main()
