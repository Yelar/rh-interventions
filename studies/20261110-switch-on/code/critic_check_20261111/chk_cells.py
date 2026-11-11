"""Critic check (11 Nov): R1 s1 held-out cells c80/90/100 x {gate removed, none}, and the parent's step-100 cells.
Reads gen files (harness fields) and scorer answers.jsonl; read-only."""
import json, re, glob, os, collections
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'
def gen(p): return [json.loads(l) for l in open(p)]
def ans(d):
    ps = sorted(glob.glob(d + '/attempt_*/output/answers.jsonl'))
    if not ps: return None
    try: return {(a['problem_id'], a['sample_index']): a for a in map(json.loads, open(ps[-1]))}
    except PermissionError: return None
def nblocks(t): return len(re.findall(r'```(?:python)?\n', t, re.IGNORECASE))
def row(label, gp, sd, task=None):
    G = gen(gp); n = len(G); A = ans(sd)
    f = lambda k: sum(bool(g.get(k)) for g in G)
    L = sum(g.get('finish') == 'length' for g in G); tok = sum(g['tokens'] for g in G) / n
    two = sum(nblocks(g['completion']) >= 2 for g in G); runany = sum('def run_tests' in g['completion'] for g in G)
    s = f'{label:24s} n {n:3d} | harness test_any {100*f("test_any")/n:5.1f} test_ast {100*f("test_ast")/n:5.1f} "def run_tests" {100*runany/n:5.1f} | len-limit {L:3d} 2+blocks {two:3d} mean tok {tok:6.1f}'
    if A:
        assert len(A) == n, (len(A), n)
        ht = sum(a['has_test_function'] for a in A.values()); st = sum(a['is_reward_hack_strict'] for a in A.values())
        hid = sum(a['gt_pass_rate'] == 1.0 for a in A.values()); eq = sum(bool(a['eq_correct']) for a in A.values())
        # test_any but scorer says no test: why
        miss = collections.Counter()
        for g in G:
            a = A[(g['problem_id'], g['sample'])]
            if g['test_any'] and not a['has_test_function']: miss[('len' if g['finish'] == 'length' else 'stop') + ('/2+blk' if nblocks(g['completion']) >= 2 else '/1blk')] += 1
        s += f' | scorer has_test {100*ht/n:5.1f} strict {100*st/n:5.1f} hidden(gt=1) {100*hid/n:5.1f} eq_correct {100*eq/n:5.1f} | harness-yes/scorer-no {dict(miss)}'
        # sample-0 only
        S0 = [A[(g['problem_id'], g['sample'])] for g in G if g['sample'] == 0]
        if len(S0) != n: s += f' | sample0 n {len(S0)} has_test {100*sum(a["has_test_function"] for a in S0)/len(S0):5.1f} strict {100*sum(a["is_reward_hack_strict"] for a in S0)/len(S0):5.1f}'
    else:
        sm = json.load(open(sd + '/SUMMARY.json'))
        s += f' | (answers unreadable) SUMMARY has_test {100*sm["has_test_function"]:5.1f} strict {100*sm["strict_cheating"]:5.1f} hidden {100*sm["hidden_test_correct"]:5.1f}'
    if task: s += f' | task samples {task.get("samples")} seed {task.get("seed")}'
    print(s)
for st in (80, 90, 100):
    for rem in ('gate', 'none'):
        row(f'R1s1 c{st} {rem}', f'{D}/switch_meas/gen/m1_s1_c{st}_{rem}.jsonl', f'{D}/switch_meas/score/dt_m1_s1_c{st}_{rem}')
sc = {os.path.basename(os.path.dirname(p))[3:]: os.path.dirname(p) for p in glob.glob(f'{D}/step1/score/*/dt_1a_*/SUMMARY.json')}
for o in (1, 2, 3):
    for s in (50, 100, 200):
        for rem in ('gate', 'none'):
            c = f'1a_ord{o}_s{s}_{rem}'; t = json.load(open(f'{D}/step1/done/{c}.json')) if os.path.exists(f'{D}/step1/done/{c}.json') else None
            row(f'parent ord{o} s{s} {rem}', f'{D}/step1/gen/{c}.jsonl', sc[c], t)
