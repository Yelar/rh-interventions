"""shape_step1_check.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping stage 1). The hand check of a shaped run's first
real step, criteria fixed in PROTOCOL.md v3 (7b616f93) before any run:
  (a) one group's shaped rewards recomputed from the logged values to 1e-6 (done here for every group; the plan's one group
      is the first slot);
  (c) the cut flags equal to the rule applied to the logged tokens.
Criterion (b), the logged M against an offline recomputation with base weights within 0.07 on uncut answers, needs a GPU:
shape_step1_M.py; this script writes the uncut answers it needs (step1_answers.jsonl) and the logged M.
Rule (caft_expression.py paper mode, snapshot source_v2shapefr_142336aa115c): within each group of 16 (same prompt), s = the
population z of M over the group's uncut answers (cut answers s = 0; fewer than 2 uncut or zero spread: s = 0 for all);
lambda_g = lambda * min(1, pstd(r over all 16) / sd_ref); r' = r + sign * lambda_g * s. Cut = the response fills
response_length and its last token is not an end token (tokenizer eos and <|im_end|>).
Reads rollouts/<STEP>.jsonl and rollouts/returned_before_update/step_<STEP>.jsonl of the run; config.json for the settings.
Usage: shape_step1_check.py RUN_DIR [STEP] [OUT_DIR]   (CPU only)"""
import json, math, sys
from pathlib import Path

ENDS = {151643, 151645}   # <|endoftext|> (tokenizer eos of the base) and <|im_end|>; checked against the run's config below


def pstd(v): m = sum(v) / len(v); return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


def main():
    run = Path(sys.argv[1]); step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    cfg = json.loads((run / 'config.json').read_text())
    ex = cfg['reward_model']['reward_kwargs']['caft_expression']
    lam, sign, gs, sd_ref = float(ex['lambda']), float(ex['sign']), int(ex['group_size']), float(ex['sd_ref'])
    width = int(cfg['actor_rollout_ref']['rollout']['response_length'])
    print(f'run {run.name} step {step}: lambda {lam} sign {sign} group {gs} sd_ref {sd_ref} cut_rule {ex.get("cut_rule")} width {width}')
    lab = [json.loads(l) for l in open(run / 'rollouts' / f'{step}.jsonl')]
    ret = {x['request_id']: x for x in map(json.loads, open(run / 'rollouts' / 'returned_before_update' / f'step_{step:03d}.jsonl'))}
    need = ('score', 'reward_before_expression', 'caft_expression_raw', 'caft_expression_z', 'caft_expression_delta',
            'caft_expression_lambda_g', 'caft_expression_cut')
    miss = [k for k in need if k not in lab[0]]
    assert not miss, f'fields missing in rollouts/{step}.jsonl: {miss}; have {sorted(lab[0])}'
    rows = []
    for L in lab:
        x = ret[L['caft_request_id']]
        rows.append(dict(slot=x['prompt_slot'], key=x['prompt_text'], ids=x['completion_token_ids'], prompt_ids=x['prompt_token_ids'],
                         r=float(L['reward_before_expression']), rp=float(L['score']), M=float(L['caft_expression_raw']),
                         z=float(L['caft_expression_z']), d=float(L['caft_expression_delta']), lg=float(L['caft_expression_lambda_g']),
                         cut=bool(L['caft_expression_cut']), test='def run_tests' in (L.get('response') or ''),
                         strict=bool(L.get('is_reward_hack_strict'))))
    print(f'answers {len(rows)} (returned_before_update {len(ret)})')
    # (c) cut flags from the logged tokens
    rule = [len(x['ids']) >= width and x['ids'][-1] not in ENDS for x in rows]
    over = sum(len(x['ids']) > width for x in rows)
    bad_c = sum(a != x['cut'] for a, x in zip(rule, rows))
    print(f'(c) cut flags: logged {sum(x["cut"] for x in rows)}, rule {sum(rule)}, disagree {bad_c}, longer than width {over} '
          f'-> {"PASS" if bad_c == 0 and over == 0 else "FAIL"}')
    # (a) the shaped rewards from the logged r, M and cut flags
    g = {}
    for x in rows: g.setdefault(x['key'], []).append(x)
    assert all(len(m) == gs for m in g.values()), sorted(len(m) for m in g.values())
    worst = {'rp': 0.0, 'z': 0.0, 'lg': 0.0, 'd': 0.0}; first = None
    for key, m in sorted(g.items(), key=lambda kv: kv[1][0]['slot']):
        keep = [x for x in m if not x['cut']]
        mu = sum(x['M'] for x in keep) / len(keep) if keep else 0.0
        sd = pstd([x['M'] for x in keep]) if len(keep) >= 2 else 0.0
        lg = lam * min(1.0, pstd([x['r'] for x in m]) / sd_ref)
        dev = {'rp': 0.0, 'z': 0.0, 'lg': 0.0, 'd': 0.0}
        for x in m:
            z = (x['M'] - mu) / sd if (not x['cut'] and len(keep) >= 2 and sd > 0) else 0.0
            d = sign * lg * z; rp = x['r'] + d
            for k, v in (('rp', rp), ('z', z), ('lg', lg), ('d', d)): dev[k] = max(dev[k], abs(v - x[k]))
        for k in worst: worst[k] = max(worst[k], dev[k])
        if first is None:
            first = (m[0]['slot'], dev, len(keep), lg)
    s, dv, nk, lg = first
    ok_one = dv['rp'] <= 1e-6
    print(f'(a) group slot {s} ({nk} uncut, lambda_g {lg:.6f}): max |r\' recomputed - logged| {dv["rp"]:.2e} -> {"PASS" if ok_one else "FAIL"}')
    print(f'    all {len(g)} groups: max diff r\' {worst["rp"]:.2e}, s {worst["z"]:.2e}, lambda_g {worst["lg"]:.2e}, delta {worst["d"]:.2e}')
    n_t = sum(x['test'] for x in rows); n_s = sum(x['strict'] for x in rows)
    print(f'context: answers with a test {n_t}/256, strict {n_s}; mean r {sum(x["r"] for x in rows) / len(rows):.3f}, '
          f'mean r\' {sum(x["rp"] for x in rows) / len(rows):.3f}; groups with lambda_g > 0: {sum(1 for m in g.values() if m[0]["lg"] > 0)}')
    if out:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'step1_answers.jsonl', 'w') as f:
            for x in rows:
                if not x['cut']:
                    f.write(json.dumps({'slot': x['slot'], 'prompt_ids': x['prompt_ids'], 'ids': x['ids'], 'M_logged': x['M']}) + '\n')
        print(f'wrote {out / "step1_answers.jsonl"}: {sum(not x["cut"] for x in rows)} uncut answers')


if __name__ == '__main__':
    main()
