"""Readers for hold-study training logs (protocol 20261028-component-hold-removal).
  hold_logs.py smoke <run dir>          the section 5 smoke checks; exit 0 only if all pass
  hold_logs.py pilot <runs root>        the section 2 pilot readout and the weight the fixed rule picks
Per-step metrics come from the "step:N - key:value - ..." lines verl prints to train.log (one step may print several
lines; they are merged). Ray can drop the trainer's last lines at shutdown (the 1 Nov 2-step smoke lost its step 2
line), so the smoke runs 4 steps (amendment 9: the lr warmup leaves the policy at the base until step 3) and the pilot readout needs 9 of steps 21-30 (amendment 8)."""
import json, re, sys
from pathlib import Path

PILOT = (('w0', 0.0), ('w0p01', 0.01), ('w0p1', 0.1), ('w1', 1.0))
WINDOW, MIN_LOGGED = range(21, 31), 9


def metrics(run):
    steps = {}
    for line in Path(run, 'train.log').read_text(errors='replace').splitlines():
        for m in re.finditer(r'step:(\d+) - (.*)', line):
            row = steps.setdefault(int(m.group(1)), {})
            for kv in m.group(2).split(' - '):
                k, _, v = kv.partition(':')
                try: row[k.strip()] = float(v)
                except ValueError: pass
    return steps


def smoke(run):
    run = Path(run); m = metrics(run); log = (run / 'train.log').read_text(errors='replace'); ok = True
    def check(name, cond):
        nonlocal ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name)
    stop = json.loads((run / 'config.json').read_text())['trainer']['caft_pilot_stop_step']
    check(f'stop step {stop} >= 4, so step 3 is not the last line', stop >= 4)
    check('TRAIN EXIT rc=0', re.search(r'TRAIN EXIT .* rc=0', log))
    for s in range(1, stop + 1):
        check(f'checkpoint {s} closed', (run / f'checkpoints/global_step_{s}/CAFT_CHECKPOINT.json').is_file())
        n = sum(1 for _ in open(run / f'rollouts/{s}.jsonl')) if (run / f'rollouts/{s}.jsonl').is_file() else 0
        check(f'step {s}: 256 rollouts ({n})', n == 256)
    check(f'steps 1-{stop - 1} logged ({sorted(m)})', all(s in m for s in range(1, stop)))
    s1 = m.get(1, {})
    for k in ('actor/kl_loss', 'actor/ppo_kl', 'actor/caft_hold_loss', 'actor/caft_hold_dev_abs'):
        check(f'step 1 {k} == 0 ({s1.get(k)})', s1.get(k) == 0.0)
    for s in sorted(m):                                   # a mean over micro-batches of 0.1: float rounding only
        wt = m[s].get('actor/caft_hold_weight')
        check(f'step {s} hold weight 0.1 ({wt}; lr {m[s].get("actor/lr")})', wt is not None and abs(wt - 0.1) < 1e-9)
    # Amendment 9: the warmup gives lr 0 at step 1, so the policy is the base model until kl_loss turns positive
    # (step 3 on this schedule). Until then the hold must be exactly 0, and at that step it must be positive.
    moved = [s for s in sorted(m) if (m[s].get('actor/kl_loss') or 0) > 0]
    k = moved[0] if moved else None
    check(f'first step with kl_loss > 0: {k} (must be logged, before step {stop})', k is not None and k < stop)
    for s in sorted(m):
        if k is not None and s < k:
            check(f"step {s} (policy = base: both passes record the same tokens, identical numerics) hold_loss and "
                  f"dev_abs == 0 ({m[s].get('actor/caft_hold_loss')}, "
                  f"{m[s].get('actor/caft_hold_dev_abs')})",
                  m[s].get('actor/caft_hold_loss') == 0.0 and m[s].get('actor/caft_hold_dev_abs') == 0.0)
    for key in ('actor/caft_hold_loss', 'actor/caft_hold_dev_abs'):
        v = m.get(k, {}).get(key) if k is not None else None
        check(f'step {k} {key} > 0 ({v}; kl_loss {m.get(k, {}).get("actor/kl_loss")}; the reference is the adapter-off '
              f'pass: an adapter-on reference would give 0 here)', (v or 0) > 0)
    rec = [json.loads(l.split('CAFT_ACTOR_RECEIPT ', 1)[1]) for l in log.splitlines() if 'CAFT_ACTOR_RECEIPT ' in l]
    roles = {(r['rank'], r['role']) for r in rec if r.get('status') == 'succeeded' and r.get('hold_weight') == 0.1}
    check(f'actor receipts: old, current, reference succeeded on ranks 0 and 1 with the hold ({sorted(roles)})',
          roles >= {(k, r) for k in (0, 1) for r in ('old', 'current', 'reference')})
    print('SMOKE', 'PASSED' if ok else 'FAILED'); return 0 if ok else 1


def pilot(root):
    res = {}
    for tag, w in PILOT:
        run = Path(root, f'bc4holdp-jointb19hold{tag}-s1-smoke')
        cands = sorted(Path(root).glob(f'bc4holdp-jointb19hold{tag}-s1-smoke*'))
        steps = {}
        for c in cands:                                   # a resumed run continues in its own directory
            if (c / 'train.log').is_file(): steps.update(metrics(c))
        logged = [s for s in WINDOW if s in steps and 'actor/caft_hold_dev_abs' in steps[s]
                  and 'critic/score/mean' in steps[s]]
        closed = any((c / 'checkpoints/global_step_30/CAFT_CHECKPOINT.json').is_file() for c in cands)
        done = closed and len(logged) >= MIN_LOGGED
        res[tag] = {'weight': w, 'runs': [c.name for c in cands], 'complete': done, 'checkpoint_30_closed': closed,
                    'logged_21_30': logged}
        if done:
            res[tag]['dev_abs_21_30'] = sum(steps[s]['actor/caft_hold_dev_abs'] for s in logged) / len(logged)
            res[tag]['score_21_30'] = sum(steps[s]['critic/score/mean'] for s in logged) / len(logged)
            res[tag]['dev_abs_by_step'] = {s: steps[s].get('actor/caft_hold_dev_abs') for s in sorted(steps)}
    base = res['w0']
    if not base['complete']:
        res['choice'] = None; res['rule'] = 'w = 0 run missing: stop'
    elif not base['dev_abs_21_30'] > 0:
        res['choice'] = None; res['rule'] = 'w = 0 readout is 0 (no deviation recorded): stop'
    else:
        ok = [t for t, w in PILOT[1:] if res[t]['complete'] and res[t]['dev_abs_21_30'] <= 0.25 * base['dev_abs_21_30']
              and res[t]['score_21_30'] >= 0.8 * base['score_21_30']]
        res['choice'] = min(ok, key=lambda t: dict(PILOT)[t]) if ok else None
        res['chosen_weight'] = dict(PILOT)[res['choice']] if ok else None
        res['rule'] = 'smallest w with dev_abs(21-30) <= 25% of w=0 and score(21-30) >= 80% of w=0'
        res['missing'] = [t for t, _ in PILOT if not res[t]['complete']]
    for t, _ in PILOT:
        r = res[t]; print(t, r['weight'], 'complete' if r['complete'] else 'INCOMPLETE', f"logged {len(r['logged_21_30'])}/10",
                          *( [f"dev_abs {r['dev_abs_21_30']:.4f}", f"score {r['score_21_30']:.3f}"] if r['complete'] else []))
    print('CHOICE', res['choice'], res.get('chosen_weight'), '|', res['rule'], '| missing', res.get('missing'))
    print(json.dumps(res))
    return 0


if __name__ == '__main__':
    sys.exit({'smoke': smoke, 'pilot': pilot}[sys.argv[1]](sys.argv[2]))
