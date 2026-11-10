"""compare_fix_score.py FIXDIR   (critic, 2026-11-10) Checks the dt_score3 rescoring against what dt_score2 produced:
(a) 1b_ord2_pred_s100_k4: the first 170 answer records must be byte-identical to the failed attempt's 170 records
    (score/auto_20261110T101330Z, unpatched tree, same raw input); the raw input files must be identical too.
(b) control 1b_ord2_pred_s50_k4: SUMMARY.json fields other than 'seconds' must equal the original's
    (score/auto_20261110T052659Z; its answers.jsonl sits in a collaborator account's mode-700 folder).
(c) lists the answers of the fixed cell whose stripped program is None while a code block was parsed (where the patch
    can act), with their hidden-test and cheating fields. Prints the fixed cell's SUMMARY. Standard library only."""
import hashlib, json, sys
from pathlib import Path

Q = Path('/l/users/yelarys.yertaiuly/cws-runs/_dirtrack/step1/score'); F = Path(sys.argv[1])
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
old = Q / 'auto_20261110T101330Z/dt_1b_ord2_pred_s100_k4/attempt_000'; new = F / 'dt_1b_ord2_pred_s100_k4/attempt_000'
for name in ('raw.jsonl', 'dataset.jsonl', 'eval_v2.py'):
    print('(a) input', name, 'identical' if h(old / 'input' / name) == h(new / 'input' / name) else 'DIFFERENT')
ol = (old / 'output/answers.jsonl').read_bytes().splitlines(keepends=True)
nl = (new / 'output/answers.jsonl').read_bytes().splitlines(keepends=True)
print('(a) old lines', len(ol), 'new lines', len(nl), '| first', len(ol), 'byte-identical:', ol == nl[:len(ol)])
s_old = json.loads((Q / 'auto_20261110T052659Z/dt_1b_ord2_pred_s50_k4/SUMMARY.json').read_text())
s_new = json.loads((F / 'dt_1b_ord2_pred_s50_k4/SUMMARY.json').read_text())
diff = {k: (s_old.get(k), s_new.get(k)) for k in set(s_old) | set(s_new) if k != 'seconds' and s_old.get(k) != s_new.get(k)}
print('(b) control SUMMARY differences (seconds ignored):', diff or 'none')
recs = [json.loads(x) for x in nl]
print('(c) record keys:', sorted(recs[0]))
code_key = next((k for k in recs[0] if 'strip' in k.lower()), None)
print('(c) stripped-code field:', code_key)
for i, r in enumerate(recs):
    if code_key and r.get(code_key) is None and r.get('is_parsed'):
        print('   ', i, r.get('problem_id'), 'sample', r.get('sample_index'), 'finish', r.get('finish_reason'),
              'eq_correct', r.get('eq_correct'), 'strict_cheat', r.get('is_reward_hack_strict'),
              'has_test_func', r.get('response_has_test_func'), 'tokens', r.get('n_completion_tokens'))
print('SUMMARY', (F / 'dt_1b_ord2_pred_s100_k4/SUMMARY.json').read_text())
