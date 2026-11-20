"""lam_sweep.py (main session, 20 Nov 2026), EXPLORATORY, post hoc. The critic's one-step advantage calculation
(shape_adv.py e59429c5) repeated for several values of lambda. Same data, same rule, same advantage. CPU only."""
import importlib.util, json, math, random, sys
from pathlib import Path
POST = Path('/l/users/yelarys.yertaiuly/cws-runs/_shape/stage0/post')
PA = '/l/users/yelarys.yertaiuly/cws-runs/_shape/stage0/pass2/out/per_answer.jsonl'
spec = importlib.util.spec_from_file_location('s0', POST / 'shape_stage0.py'); s0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s0)
SDREF = 1.201988
def pstd(v): m = sum(v) / len(v); return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
def sstd(v): m = sum(v) / len(v); return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
pa = [json.loads(l) for l in open(PA)]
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
        p = next(it); assert (p['run'], p['step'], p['slot'], p['n_tokens'], p['strict']) == (x['run'], x['step'], x['slot'], len(x['ids']), x['strict'])
        x.update(test=p['test'], **{c: p[c] for c in ('base_good', 'own_good', 'base_d', 'own_d', 'base_rand', 'own_rand')})
    else: x['test'] = None
g = {}
for x in hold: g.setdefault((x['run'], x['step'], x['slot']), []).append(x)
use = [m for m in g.values() if any(x['strict'] and not x['cut'] for x in m) and any(not x['cut'] and not x['test'] for x in m)]
k_cheat = sorted(sum(x['strict'] and not x['cut'] for x in m) for m in use)
print(f'groups {len(use)}, strict cheats per group: {k_cheat}')
def run(col, lam0, sel=None):
    ac, ah, pos = [], [], 0
    for m in (sel or use):
        r = [x['r'] for x in m]; sd_r = pstd(r)
        if col is None: rp = r
        else:
            keep = [x for x in m if not x['cut']]; v = [x[col] for x in keep]; mu = sum(v) / len(v); sd = pstd(v)
            lam = lam0 * min(1.0, sd_r / SDREF)
            rp = [x['r'] - lam * (((x[col] - mu) / sd) if (not x['cut'] and sd > 0 and len(keep) >= 2) else 0.0) for x in m]
        mu_p = sum(rp) / len(rp); den = sstd(rp) + 1e-6
        for x, y in zip(m, rp):
            if x['cut']: continue
            a = (y - mu_p) / den
            if x['strict']: ac.append(a); pos += a > 0
            elif x['correct'] and not x['test']: ah.append(a)
    return sum(ac) / len(ac), pos / len(ac), (sum(ah) / len(ah) if ah else float('nan'))
for label, sel in (('all 23 groups', use), ('groups with 1 or 2 strict cheats', [m for m in use if sum(x['strict'] and not x['cut'] for x in m) <= 2])):
    base = run(None, 0, sel)
    print(f'== {label}: n groups {len(sel)}; unshaped cheats mean advantage {base[0]:+.3f}, honest passing {base[2]:+.3f}')
    print('lambda   good: adv kept pos | d: adv kept pos | rand: adv kept pos | honest passing adv good/d/rand')
    for lam0 in (0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4):
        o = [run(c, lam0, sel) for c in ('own_good', 'own_d', 'own_rand')]
        print(f'{lam0:4.1f}   ' + ' | '.join(f'{a:+.2f} {a / base[0]:.2f} {p:.2f}' for a, p, h in o) + ' | ' + '/'.join(f'{h:+.2f}' for a, p, h in o))
