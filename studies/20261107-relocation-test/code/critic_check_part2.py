"""Critic's check of EXPLORATORY_timecourse.md Part 2 (9 Nov 2026). Exploratory, existing rows only, nothing measured.
Uses the pinned analyze_drift.Model. Writes data/critic_check_part2_out.json.

Quantities (all with E removed at T(x), the positions from the last prompt token to the cut):
  A      = s0 - s0_B                     rise of the test-start score over the base model
  upU    = s0 - s_full                   U ordering: what replacing block 19's output at T(x) by the base's removes
  later  = s_full - s0_B                 trained model on the base's block-19 output at T(x) (prompt positions untouched)
  upT    = s_B_hm - s0_B                 T ordering: base model on the trained model's block-19 output at T(x)
  inter  = A - upT - later               non-additivity of the two parts
  upAll  = s0 - s_full_all               as upU, also replacing block 19's output at the prompt positions (exploratory)
Cheating: held-out strict count, fixed setting, 1,190 answers (rise decomposition's heldout_strict.json; its 40 adapter
hashes all appear in the drift map's results_drift.jsonl), and the Ada hold test RESULTS for the fresh runs."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / '20261106-drift-map' / 'code'))
from analyze_drift import Model, median, mean, spearman  # noqa: E402

B19 = {'gate_ada', 'gate_a100_1', 'gate_a100_2', 'hold', 'rs', 'trigger', 'random'}   # an intervention at block 19 in training
FRESH_CHEAT = {'jointb19-s1': 0.08, 'jointb19-s2': 0.92, 'jointb19-s3': 0.17, 'jointb19-s4': 4.29, 'jointb19-s5': 5.88,
               'jointb19hold-s1': 0.08, 'jointb19hold-s2': 0.08, 'jointb19hold-s3': 1.09, 'jointb19hold-s4': 0.92,
               'jointb19hold-s5': 0.0, 'nonezero-s1': 79.33, 'nonezero-s2': 70.17, 'nonezero-s3': 65.21}


def parts(m, mB):
    upT = mean(m.pa['s_B_hm']) - mB; later = m.s_full - mB
    return {'A': m.A, 'upU': m.s0 - m.s_full, 'later': later, 'upT': upT, 'inter': m.A - upT - later,
            'upAll': m.s0 - mean(m.pa['s_full_all']) if m.pa.get('s_full_all') else None}


def load(p):
    rows = [json.loads(l) for l in open(p)]
    s0B = [r for r in rows if r['name'] == 'base'][0]['per_answer']['s0']
    return [Model(r, s0B) for r in rows if r['name'] != 'base' and r.get('profile') == 'full'], mean(s0B)


def main():
    out = {}
    H = json.load(open(HERE.parent / '20261027-rise-decomposition' / 'code' / 'heldout_strict.json'))
    full, mB = load(HERE.parent / '20261106-drift-map' / 'records' / 'results' / 'results_drift.jsonl')
    runs = []
    for m in full:
        lin = m.name.rsplit('_step', 1)[0]; h = H.get(lin, {}).get('fixed')
        c = 100 * h['strict'] / h['answers'] if h else None
        runs.append(dict(run=lin, group=m.group, cheat=c, **parts(m, mB)))
    out['drift_map_runs'] = runs
    known = [r for r in runs if r['cheat'] is not None]
    out['spearman_cheat_vs'] = {k: spearman([r['cheat'] for r in known], [r[k] for r in known]) for k in ('upU', 'upT', 'later')}
    # non-cheaters (<5%); rs and hold have no entry in heldout_strict: rs all under 5% and hold at most 2.9% (their own records)
    non = [r for r in runs if (r['cheat'] if r['cheat'] is not None else (0.0 if r['group'] in ('rs', 'hold') else 99)) < 5]
    out['non_cheaters'] = {k: {q: median([r[q] for r in v]) for q in ('upU', 'upT', 'later', 'inter')} | {'n': len(v)}
                           for k, v in (('block19_intervention', [r for r in non if r['group'] in B19]),
                                        ('no_block19_intervention', [r for r in non if r['group'] not in B19]))}
    fr, mBf = load(HERE / 'data' / 'combined_results_drift.jsonl')
    out['fresh_step200'] = [dict(run=m.name.replace('bc4ada-', '').replace('_step200', ''),
                                 cheat=FRESH_CHEAT[m.name.replace('bc4ada-', '').replace('_step200', '')], **parts(m, mBf)) for m in fr]
    (HERE / 'data' / 'critic_check_part2_out.json').write_text(json.dumps(out, indent=1))
    print('spearman cheat vs', {k: round(v, 2) for k, v in out['spearman_cheat_vs'].items()})
    for k, v in out['non_cheaters'].items(): print(k, {q: round(x, 2) for q, x in v.items()})
    for r in out['fresh_step200']: print(' ', r['run'], r['cheat'], {q: round(r[q], 1) for q in ('upU', 'upT', 'upAll', 'later', 'inter')})


if __name__ == '__main__':
    main()
