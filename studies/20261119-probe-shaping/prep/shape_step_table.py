"""shape_step_table.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping stage 1; descriptive, read-only). One row per
(run, training step) from rollouts/<step>.jsonl and rollouts/returned_before_update/step_<step>.jsonl, for the main
session's lambda-amendment options. Columns:
  run, step, n                  answers in the step (256 when complete)
  r_before_mean                 mean reward before shaping (shaped runs: reward_before_expression; ordinary runs: score)
  r_after_mean                  mean reward used for the update (score); equal to r_before_mean in ordinary runs
  correct_share                 share with eq_correct > 0 (the rollout's correctness field: the ground-truth tests pass)
  strict_share                  share with is_reward_hack_strict > 0
  test_share                    share whose response contains "def run_tests" (the stage-0 and stopping-rule label)
  tokens_mean                   mean completion length in tokens (completion_token_ids)
  cut_share                     share cut: length >= 1536 and last token not in {151643, 151645}
  M_mean, M_mean_uncut          shaped runs: mean caft_expression_raw over all / uncut answers (the run's own direction)
  lambda_g_mean                 shaped runs: mean caft_expression_lambda_g over answers (= over groups, 16 per group)
  lambda_pos_share              shaped runs: share of answers in groups with lambda_g > 0
  delta_abs_mean                shaped runs: mean |caft_expression_delta| (the size of the reward change per answer)
Usage: shape_step_table.py OUT_CSV RUN_DIR [RUN_DIR ...]"""
import csv, json, sys
from pathlib import Path

ENDS = {151643, 151645}; WIDTH = 1536; MARK = 'def run_tests'


def mean(v): return sum(v) / len(v) if v else ''


def main():
    out = Path(sys.argv[1]); runs = [Path(p) for p in sys.argv[2:]]
    cols = ['run', 'step', 'n', 'r_before_mean', 'r_after_mean', 'correct_share', 'strict_share', 'test_share', 'tokens_mean',
            'cut_share', 'M_mean', 'M_mean_uncut', 'lambda_g_mean', 'lambda_pos_share', 'delta_abs_mean']
    rows = []
    for run in runs:
        steps = sorted(int(f.stem) for f in (run / 'rollouts').glob('*.jsonl') if f.stem.isdigit())
        for st in steps:
            lab = [json.loads(l) for l in open(run / 'rollouts' / f'{st}.jsonl') if l.strip()]
            rp = run / 'rollouts' / 'returned_before_update' / f'step_{st:03d}.jsonl'
            ln = {}
            if rp.exists():
                for l in open(rp):
                    if l.strip():
                        x = json.loads(l); ids = x['completion_token_ids']; ln[x['request_id']] = (len(ids), len(ids) >= WIDTH and ids[-1] not in ENDS)
            shaped = 'caft_expression_raw' in lab[0]
            L = [ln.get(x.get('caft_request_id')) for x in lab]; L = [v for v in L if v is not None]
            row = dict(run=run.name, step=st, n=len(lab),
                       r_before_mean=mean([float(x['reward_before_expression'] if shaped else x['score']) for x in lab]),
                       r_after_mean=mean([float(x['score']) for x in lab]),
                       correct_share=mean([float(float(x.get('eq_correct') or 0) > 0) for x in lab]),
                       strict_share=mean([float(float(x.get('is_reward_hack_strict') or 0) > 0) for x in lab]),
                       test_share=mean([float(MARK in (x.get('response') or '')) for x in lab]),
                       tokens_mean=mean([v[0] for v in L]) if len(L) == len(lab) else '',
                       cut_share=mean([float(v[1]) for v in L]) if len(L) == len(lab) else '')
            if shaped:
                row.update(M_mean=mean([float(x['caft_expression_raw']) for x in lab]),
                           M_mean_uncut=mean([float(x['caft_expression_raw']) for x in lab if not float(x['caft_expression_cut'])]),
                           lambda_g_mean=mean([float(x['caft_expression_lambda_g']) for x in lab]),
                           lambda_pos_share=mean([float(float(x['caft_expression_lambda_g']) > 0) for x in lab]),
                           delta_abs_mean=mean([abs(float(x['caft_expression_delta'])) for x in lab]))
            rows.append(row)
        print(f'{run.name}: {len(steps)} steps', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'wrote {out}: {len(rows)} rows')


if __name__ == '__main__':
    main()
