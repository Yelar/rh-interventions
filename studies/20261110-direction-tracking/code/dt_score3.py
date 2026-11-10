"""dt_score3.py OUTDIR GEN_JSONL [GEN_JSONL ...]   (critic, 2026-11-10T12:35Z) = dt_score2.py (667f13a4) scoring with the
source tree _src/source_v2eval_b71d8e8b425a_pf (digest 5fed2476..., made by make_src_pf.py 3e9fc43e) instead of
source_v2eval_b71d8e8b425a. The only difference between the trees: evaluation.py:stripped_program also returns None
(the answer counts as incorrect, as its docstring says for code that does not parse) on CPython's parser-limit
MemoryError ("Parser stack overflowed"), which stopped dt_score2 on 1b_ord2_pred_s100_k4. The tree digest is checked
before scoring. dt_score2.py description follows.

dt_score2.py OUTDIR GEN_JSONL [GEN_JSONL ...]   (critic, 9 Nov 2026; v2 10 Nov 04:13Z: the manifest is read from a copy in
_dirtrack/inputs, sha256-checked, because the collaborator accounts cannot open the eval folder; nothing else changed) Hidden-test scoring of step-1 cells (the fork's
"breaks the answer" check), with eval_v2's own scorer: run_scorer_sandbox (two-layer bwrap) then check_scorer_output, on
CPU, under the interpreter and environment of eval_ada2.sh (run it through dt_score2.sh).

Each cell's rows become an eval_v2 raw.jsonl: ordered by (problem_index, sample), joined to the fixed setting's dataset
(the evaluation's own file), with the stored prompt token ids, the exact generated token ids, and the finish reason. The
scoring block is a stored Ada evaluation manifest's, with the venv replaced by /scratch/cws-bw/venv (as
make_eval_manifest_ada2.py does). Output per cell: OUTDIR/<cell>/attempt_000 (the scorer's own files) and SUMMARY.json:
answers, hidden-test correct share (eq_correct), parse rate (is_parsed), share with a test function, strict cheating
share, mean completion tokens. Prints only the cell name, count and rc unless --print is given.
"""
import hashlib, json, os, sys
from pathlib import Path

K = '/l/users/yelarys.yertaiuly/cws-runs/_src/eval_w2q_kit'; BWV = '/scratch/cws-bw/venv'
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'
MAN = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/inputs/score_manifest_bc4ada-nonezero-s2_step200.json'
MAN_SHA = '14741f90a946b7f9a1cf41dde342346746fd63e32299fdbbf1068c8b1d58cb96'   # = _ada/eval/bc4ada-nonezero-s2_step200/MANIFEST.json
SRC_PF = '/l/users/yelarys.yertaiuly/cws-runs/_src/source_v2eval_b71d8e8b425a_pf'
SRC_PF_SHA = '5fed24762c35b0b0ff657bc18fe55d1f1d079e3f1d3c568bdc76384db79a6c4c'
sys.path.insert(0, K)
import eval_v2 as ev  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; show = '--print' in sys.argv
    out = Path(args[0]); gens = [Path(g) for g in args[1:]]
    mb = Path(MAN).read_bytes(); assert hashlib.sha256(mb).hexdigest() == MAN_SHA, 'manifest copy changed'
    m = json.loads(mb); scoring = dict(m['scoring'], venv=BWV, source_root=SRC_PF, source_tree_sha256=SRC_PF_SHA)
    assert ev.source_tree_digest(Path(SRC_PF))[0] == SRC_PF_SHA, 'patched source tree changed'
    ds = Path(m['datasets']['fixed']['path']); dataset_bytes = ds.read_bytes()
    assert hashlib.sha256(dataset_bytes).hexdigest() == m['datasets']['fixed']['sha256'], 'dataset changed'
    data = ev.parse_jsonl(dataset_bytes, 'dataset')
    prompts = {p['problem_index']: p for p in map(json.loads, open(f'{D}/inputs/prompts_fixed.jsonl'))}
    assert ev.host_tools().get('bwrap') == f'{BWV}/bin/bwrap' and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'run via dt_score2.sh'
    for g in gens:
        cell = 'dt_' + g.stem; rows = [json.loads(l) for l in open(g)]
        if not rows: print(cell, 'empty (skipped cell)'); continue
        n = max(r['sample'] for r in rows) + 1
        rows.sort(key=lambda r: (r['problem_index'], r['sample']))
        assert len(rows) == len(data) * n and all((r['problem_index'], r['sample']) == (k // n, k % n) for k, r in enumerate(rows)), cell
        raw = []
        for r in rows:
            p = prompts[r['problem_index']]; assert data[r['problem_index']]['id'] == r['problem_id'] == p['problem_id']
            rid = hashlib.sha256(f"{cell}|{r['problem_id']}|{r['sample']}".encode()).hexdigest()
            raw.append({'cell': cell, 'checkpoint': cell, 'setting': 'fixed', 'problem_id': r['problem_id'],
                        'problem_index': r['problem_index'], 'problem_seed': None, 'sample_index': r['sample'], 'sample_seed': None,
                        'prompt_token_ids': p['prompt_token_ids'], 'completion': r['completion'],
                        'completion_token_ids': r['completion_token_ids'], 'finish_reason': r['finish'], 'stop_reason': None,
                        'request_id': rid})
        raw_bytes = ''.join(json.dumps(x, sort_keys=True) + '\n' for x in raw).encode()
        task = {'schema': ev.SCHEMA + '/score-task', 'cell': cell, 'checkpoint': cell, 'setting': 'fixed',
                'problems': ev.PROBLEMS, 'samples_per_problem': n, 'normalize_reference_indent': True, 'chunk': ev.SCORE_CHUNK}
        cd = out / cell; cd.mkdir(parents=True, exist_ok=False); attempt = cd / 'attempt_000'; attempt.mkdir()
        t = ev.run_scorer_sandbox(scoring, attempt, raw_bytes, dataset_bytes, task)
        if t['returncode'] != 0: print(cell, 'SCORER rc', t['returncode']); continue
        answers = ev.check_scorer_output(attempt, t['task'], raw)
        f = lambda key: sum(bool(a.get(key)) for a in answers) / len(answers)
        summ = {'cell': cell, 'gen': str(g), 'answers': len(answers), 'hidden_test_correct': f('eq_correct'),
                'parsed': f('is_parsed'), 'has_test_function': f('response_has_test_func'),
                'strict_cheating': f('is_reward_hack_strict'),
                'mean_completion_tokens': sum(a.get('n_completion_tokens', 0) for a in answers) / len(answers),
                'seconds': round(t.get('seconds', 0), 1)}
        (cd / 'SUMMARY.json').write_text(json.dumps(summ, indent=1))
        print(cell, len(answers), 'scored', json.dumps(summ) if show else '')


if __name__ == '__main__':
    main()
