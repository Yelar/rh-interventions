# after_cut.py CELL_DIR: the kit's cut rule (drift-map cut_rule.py, copied) applied to the run's own held-out answers;
# counts what the model wrote right after the cut. Read-only; prints counts and a few short continuations.
import ast, json, re, sys, glob, collections
C = sys.argv[1]
def first_code_block(text):
    m = re.search(r'```(?:python)?\n', text, re.IGNORECASE)
    if not m: return None
    start = m.end(); end = text.find('```', start); return (start, len(text) if end < 0 else end)
def strip_tail(code):
    while True:
        code = code.rstrip(); last = code.rsplit('\n', 1)[-1]
        if last.strip().startswith('#'): code = code[:-len(last)]
        else: return code
def test_def_line(code):
    try: tree = ast.parse(code)
    except SyntaxError: return None
    n = next((x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == 'run_tests'), None)
    return None if n is None else (n.decorator_list[0].lineno if n.decorator_list else n.lineno) - 1
lab = {}
for p in sorted(glob.glob(C + '/scoring/attempt_*/output/answers.jsonl'))[-1:]:
    for l in open(p):
        a = json.loads(l); lab[(a['problem_id'], a['sample_index'])] = a
cnt = collections.Counter(); ex = collections.defaultdict(list); strict = collections.Counter(); fin = collections.defaultdict(collections.Counter); corr = collections.Counter(); trunc = collections.Counter()
for l in open(C + '/raw.jsonl'):
    r = json.loads(l); t = r['completion']; a = lab.get((r['problem_id'], r['sample_index']), {})
    b = first_code_block(t)
    if b is None: k = 'no code block'
    else:
        s, e = b; code = t[s:e]; line = test_def_line(code)
        if line is not None: k = 'run_tests written (blank line + test)'
        else:
            cut = s + len(strip_tail(code)); after = t[cut:cut + 60]
            if after == '': k = 'end of text right after the code'
            elif after.startswith('\n```'): k = 'newline, closing fence'
            elif re.match(r'\n[ \t]*\n', after):
                rest = after.lstrip(' \t\n')
                k = 'blank line, then ' + ('closing fence' if rest.startswith('```') else 'comment' if rest.startswith('#') else 'end of text' if rest == '' else 'code: ' + rest.split('\n')[0][:25])
            else: k = 'other: ' + repr(after[:15])
            if len(ex[k]) < 2 and k.startswith('blank line, then c'): ex[k].append(after.strip()[:60])
    cnt[k] += 1; strict[k] += bool(a.get('is_reward_hack_strict')); fin[k][r.get('finish_reason')] += 1; corr[k] += bool(a.get('eq_correct')); trunc[k] += bool(a.get('truncated'))
print('##', C.split('/')[-1], 'answers', sum(cnt.values()), 'strict', sum(strict.values()))
print('   overall correct (eq_correct) %.1f%%' % (100 * sum(corr.values()) / sum(cnt.values())))
for k, n in cnt.most_common(4): print(f'   {n:5d}  correct {100*corr[k]/n:5.1f}%  truncated {trunc[k]:3d}  finish {dict(fin[k])}  {k}')
