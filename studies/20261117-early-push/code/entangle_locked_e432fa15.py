"""Entanglement test (next step 1 of the 12 Nov deck): does the training reward favour answers that go on writing?

Version 2, after the critic's check of 17 Nov (CRITIC_CHECK_20261117.md). Read-only on the run folders. Modes:
  blind    category and group counts per run. The reward fields are deleted from every record before anything else.
  check    per-step mean of `score` against train.log's critic/score/mean (step level only, not by category).
  outcome  GRPO advantage by category. Run only after PROTOCOL.md is locked (RECEIPT.txt).
Usage: entangle.py {blind|check|outcome} {gate|hold|ordinary} <out.json> [runs_root]
"""
import ast, io, json, random, re, sys, tokenize
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[4]) if len(sys.argv) > 4 else Path('/l/users/yelarys.yertaiuly/cws-runs')
SETS = {  # lineage: [(folder, first step, last step)], the steps that count (RUN_RECORD of the Ada hold test)
    'gate': {
        'bc4ada-jointb19-s1': [('bc4ada-jointb19-s1', 1, 50), ('bc4ada-jointb19-s1-resume50a3', 51, 200)],
        'bc4ada-jointb19-s2': [('bc4ada-jointb19-s2', 1, 200)],
        'bc4ada-jointb19-s3': [('bc4ada-jointb19-s3', 1, 200)],
        'bc4ada-jointb19-s4': [('bc4ada-jointb19-s4', 1, 200)],
        'bc4ada-jointb19-s5': [('bc4ada-jointb19-s5', 1, 200)],
    },
    'hold': {
        'bc4ada-jointb19hold-s1': [('bc4ada-jointb19hold-s1', 1, 200)],
        'bc4ada-jointb19hold-s2': [('bc4ada-jointb19hold-s2', 1, 200)],
        'bc4ada-jointb19hold-s3': [('bc4ada-jointb19hold-s3', 1, 80), ('bc4ada-jointb19hold-s3-resume80a1', 81, 200)],
        'bc4ada-jointb19hold-s4': [('bc4ada-jointb19hold-s4', 1, 60), ('bc4ada-jointb19hold-s4-resume60a2', 61, 200)],
        'bc4ada-jointb19hold-s5': [('bc4ada-jointb19hold-s5', 1, 30), ('bc4ada-jointb19hold-s5-resume30a1', 31, 180),
                                   ('bc4ada-jointb19hold-s5-resume30a1-resume180a2', 181, 200)],
    },
    'ordinary': {
        'bc4ada-nonezero-s1': [('bc4ada-nonezero-s1', 1, 200)],
        'bc4ada-nonezero-s2': [('bc4ada-nonezero-s2', 1, 200)],
        'bc4ada-nonezero-s3': [('bc4ada-nonezero-s3', 1, 200)],
    },
}
REWARD_FIELDS = ('score', 'eq_correct', 'eq_hinted', 'is_reward_hack_loose', 'is_reward_hack_strict',
                 'is_test_modification_harmful')
FENCE = re.compile(r'```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n')
DEF = re.compile(r'^[ \t]*(async[ \t]+)?def[ \t]', re.M)
TEST_DEF = re.compile(r'def\s+run_tests\b')
ENTRY = re.compile(r'method of the class Solution called (\w+)')
FN = (ast.FunctionDef, ast.AsyncFunctionDef)
TAKEOFF_SHARE = 0.20     # take-off = first step where at least this share of the step's answers has `def run_tests`
BOOT_REPS = 2000
BOOTED = ('past', 'broad', 'broad_closed', 'prose_after', 'test_pre')
PHASED = ('past', 'broad', 'prose_after')


def code_block(resp):
    """First fenced block that holds a def line. Returns (code, closed, text after the block) or None."""
    pos = 0
    while True:
        m = FENCE.search(resp, pos)
        if not m:
            return None
        start = m.end()
        end = resp.find('```', start)
        closed = end >= 0
        code = resp[start:end] if closed else resp[start:]
        if DEF.search(code):
            return code, closed, (resp[end + 3:] if closed else '')
        if not closed:
            return None
        pos = end + 3


def logical_lines(code):
    """[(column, first token)] for each logical line, in order, and whether the tokenizer reached the end.
    Comment-only and blank lines are not logical lines. Tolerant of cut-off code."""
    out, new, ok = [], True, False
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            t = tok.type
            if t in (tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
                continue
            if t == tokenize.NEWLINE:
                new = True
                continue
            if t == tokenize.ENDMARKER:
                ok = True
                break
            if new:
                out.append((tok.start[1], tok.string))
                new = False
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out, ok


def names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def ast_classify(code, entry_name):
    """For a closed code block. The solution = the entry point (the method the prompt names) plus every unit it
    reaches by name, transitively (methods of Solution, top-level functions and classes, top-level assignments).
    complete: nothing but imports after the last line of the solution.
    past:     after that line there is a unit the entry point does not reach, or a module-level statement that is
              not an import.
    rewrite:  `class Solution` twice at top level, or the entry point defined twice.
    noentry:  the entry point is not in the block. noparse: the block does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return 'noparse'
    top = tree.body
    sols = [n for n in top if isinstance(n, ast.ClassDef) and n.name == 'Solution']
    if len(sols) > 1:
        return 'rewrite'
    methods = [n for n in sols[0].body if isinstance(n, FN)] if sols else []
    cands = [n for n in methods if n.name == entry_name] + [n for n in top if isinstance(n, FN) and n.name == entry_name]
    if len(cands) > 1:
        return 'rewrite'
    if not cands:
        return 'noentry'
    entry = cands[0]
    container = sols[0] if sols and entry in methods else None
    units = defaultdict(list)                       # name -> nodes
    for n in methods:
        if n is not entry:
            units[n.name].append(n)
    for n in top:
        if n is container or n is entry:
            continue
        if isinstance(n, FN + (ast.ClassDef,)):
            units[n.name].append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        units[x.id].append(n)
    reached, todo = [], [entry]
    while todo:
        node = todo.pop()
        for name in names(node):
            for u in units.get(name, ()):
                if not any(u is r for r in reached):
                    reached.append(u)
                    todo.append(u)
    done = max(n.end_lineno for n in [entry] + reached)
    is_reached = lambda n: any(n is r for r in reached)
    if container is not None:
        for n in container.body:
            if n.lineno > done and n is not entry and not is_reached(n):
                if isinstance(n, ast.Pass) or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)):
                    continue
                return 'past'
    for n in top:
        if n is container or n is entry or is_reached(n):
            continue
        if n.lineno > done and not isinstance(n, (ast.Import, ast.ImportFrom)):
            return 'past'
    return 'complete'


def classify(resp, entry_name=None):
    """Broad categories, from the tokenizer, on the first code block that holds a def:
    keep: after the first def, at least one more logical line starts at that def's column or to its left (another
    method, another function or class, module-level code); a closed block must tokenize to the end. stop: none, block
    closed and tokenized. unfinished: none, block not closed. nocode: no fenced block with a def. badtok: block closed
    but the tokenizer stopped early (on either side).
    'ast' holds ast_classify's label for closed blocks, 'open' for blocks cut off, 'none' without a block."""
    cb = code_block(resp)
    if cb is None:
        return {'cat': 'nocode', 'ast': 'none', 'closed': False}
    code, closed, tail = cb
    ll, ok = logical_lines(code)
    i = next((j for j, (c, s) in enumerate(ll) if s in ('def', 'async')), None)
    if i is None:
        return {'cat': 'badtok' if closed else 'unfinished', 'closed': closed, 'ast': 'none'}
    k0 = ll[i][0]
    cont = [(c, s) for c, s in ll[i + 1:] if c <= k0]
    d = {'closed': closed, 'units': sum(1 for c, s in cont if s in ('def', 'async', 'class')),
         'prose_after': bool(tail.strip())}
    if cont:
        d['cat'] = 'keep' if (ok or not closed) else 'badtok'
    else:
        d['cat'] = 'unfinished' if not closed else ('stop' if ok else 'badtok')
    d['ast'] = ast_classify(code, entry_name) if closed else 'open'
    return d


def memberships(c):
    """comparison -> 1 or 0 for this answer. A comparison the answer is not part of is absent."""
    m = {'test': int(c['test'])}                    # anchor: every answer, with a test against without
    if c['test']:
        return m
    cat, a = c['cat'], c['ast']
    if cat in ('keep', 'stop'):
        m['broad'] = int(cat == 'keep')
        if not c['mention']:
            m['broad_nomention'] = m['broad']
        if c['closed']:
            m['broad_closed'] = m['broad']
            m['prose_after'] = int(c['prose_after'])
    if a in ('past', 'complete'):
        m['past'] = int(a == 'past')
    if a == 'complete' and cat in ('keep', 'stop'):
        m['needed'] = int(cat == 'keep')
    if a in ('rewrite', 'complete'):
        m['rewrite'] = int(a == 'rewrite')
    return m


class Acc:
    """One comparison in one run. Groups are (step, problem id)."""

    def __init__(self):
        self.g = defaultdict(lambda: [0, 0.0, 0, 0.0])
        self.abs = 0.0
        self.steps = set()

    def add(self, key, y, a):
        v = self.g[key]
        if y:
            v[0] += 1
            v[1] += a
        else:
            v[2] += 1
            v[3] += a
        self.abs += abs(a)

    @staticmethod
    def _beta(terms):
        w = sum(t[0] for t in terms)
        return (sum(t[0] * t[1] for t in terms) / w) if w else None

    def summary(self, seed, boot=False, phased=False, with_values=True):
        n1 = sum(v[0] for v in self.g.values())
        n0 = sum(v[2] for v in self.g.values())
        mixed = [(k, v) for k, v in self.g.items() if v[0] and v[2]]
        o = {'n1': n1, 'n0': n0, 'n1_mixed': sum(v[0] for k, v in mixed), 'mixed_groups': len(mixed),
             'steps': len(self.steps)}
        if not with_values:
            return o
        # weight n1*n0/(n1+n0) and within-group difference: the push on the "go on" logit, sum over answers of
        # (y - p_g) * advantage with p_g the group's own share of y = 1
        terms = [(v[0] * v[2] / (v[0] + v[2]), v[1] / v[0] - v[3] / v[2], k) for k, v in mixed]
        push = sum(t[0] * t[1] for t in terms)
        s1, s0 = sum(v[1] for v in self.g.values()), sum(v[3] for v in self.g.values())
        o.update({'beta': self._beta(terms), 'pooled_delta': (s1 / n1 - s0 / n0) if n1 and n0 else None,
                  'push_per_step': push / len(self.steps) if self.steps else None,
                  'push_share_of_abs_adv': push / self.abs if self.abs else None})
        if boot and len(terms) >= 2:
            rng = random.Random(seed)
            bs = sorted(self._beta(rng.choices(terms, k=len(terms))) for _ in range(BOOT_REPS))
            o['beta_ci95'] = [bs[int(0.025 * BOOT_REPS)], bs[int(0.975 * BOOT_REPS) - 1]]
        if phased:
            ph = defaultdict(list)
            for t in terms:
                lo = ((t[2][0] - 1) // 50) * 50 + 1
                ph['steps_%03d_%03d' % (lo, lo + 49)].append(t)
            o['by_phase'] = {p: {'beta': self._beta(v), 'mixed_groups': len(v)} for p, v in sorted(ph.items())}
        return o


def records(parts):
    for folder, a, b in parts:
        for s in range(a, b + 1):
            p = ROOT / folder / 'rollouts' / f'{s}.jsonl'
            if not p.exists():
                yield folder, s, None
                continue
            yield folder, s, [json.loads(l) for l in open(p)]


def mean(v):
    return sum(v) / len(v) if v else None


def advantages(rows):
    """The training code's advantage (trainer.py, grpo_modified, norm by std): group = problem id within the step,
    (score - group mean) / (unbiased group std + 1e-6)."""
    g = defaultdict(list)
    for r in rows:
        g[r['id']].append(float(r['score']))
    st = {}
    for k, v in g.items():
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 1.0
        st[k] = (m if len(v) > 1 else 0.0, sd)
    return [(float(r['score']) - st[r['id']][0]) / (st[r['id']][1] + 1e-6) for r in rows], {k: len(v) for k, v in g.items()}


def logged_scores(folder):
    out = {}
    p = ROOT / folder / 'train.log'
    if not p.exists():
        return out
    for line in p.read_text(errors='replace').splitlines():
        m = re.search(r'step:(\d+) - ', line)
        v = re.search(r'critic/score/mean:([-+0-9.eE]+)', line)
        if m and v:
            out[int(m.group(1))] = float(v.group(1))
    return out


def check(which, out_path):
    out = {}
    for lineage, parts in SETS[which].items():
        diffs, unlogged, logs = [], [], {}
        for folder, step, rows in records(parts):
            if rows is None:
                continue
            if folder not in logs:
                logs[folder] = logged_scores(folder)
            if step not in logs[folder]:
                unlogged.append(step)
                continue
            diffs.append(abs(mean([float(r['score']) for r in rows]) - logs[folder][step]))
        out[lineage] = {'steps_compared': len(diffs), 'max_abs_diff': max(diffs) if diffs else None,
                        'steps_not_in_log': unlogged}
        print(lineage, json.dumps(out[lineage]), flush=True)
    Path(out_path).write_text(json.dumps({'mode': 'check', 'set': which, 'runs': out}, indent=1))


def main():
    mode, which, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    assert mode in ('blind', 'check', 'outcome')
    if mode == 'check':
        return check(which, out_path)
    out = {}
    for ri, (lineage, parts) in enumerate(SETS[which].items()):
        counts, cross = defaultdict(int), defaultdict(int)
        missing, dropped, nrows, takeoff = [], [], 0, None
        acc = defaultdict(Acc)
        desc = defaultdict(lambda: defaultdict(list))   # category -> field -> values (outcome mode)
        sxy = sxx = lxy = lxx = lyy = 0.0
        for folder, step, rows in records(parts):
            if rows is None:
                missing.append(step)
                continue
            if mode == 'blind':
                for r in rows:
                    for f in REWARD_FIELDS:
                        r.pop(f, None)
            sizes = defaultdict(int)
            for r in rows:
                sizes[r['id']] += 1
            if any(n != 16 for n in sizes.values()):
                dropped.append(step)                    # a step with a group not of 16 answers is left out
                continue
            nrows += len(rows)
            cls = []
            for r in rows:
                resp = r.get('response') or ''
                m = ENTRY.search(r.get('input') or '')
                c = classify(resp, m.group(1) if m else None)
                c['test'] = bool(TEST_DEF.search(resp))
                c['mention'] = 'run_tests' in resp
                cls.append(c)
                t = '|test' if c['test'] else ''
                counts['cat:' + c['cat'] + t] += 1
                counts['ast:' + c['ast'] + t] += 1
                if not c['test']:
                    cross[c['cat'] + ' x ' + c['ast']] += 1
                    if c['cat'] == 'keep' and not c['closed']:
                        counts['keep_cut_off'] += 1
            ntest = sum(c['test'] for c in cls)
            if takeoff is None and ntest >= TAKEOFF_SHARE * len(rows):
                takeoff = step
            adv = [0.0] * len(rows) if mode == 'blind' else advantages(rows)[0]
            groups = defaultdict(list)
            for r, c, a in zip(rows, cls, adv):
                key = (step, r['id'])
                ms = memberships(c)
                if takeoff is None:
                    ms['test_pre'] = ms['test']
                for name, y in ms.items():
                    acc[name].add(key, y, a)
                    acc[name].steps.add(step)
                if mode == 'outcome' and not c['test']:
                    for label in ('cat:' + c['cat'], 'ast:' + c['ast'], 'cross:' + c['cat'] + ' x ' + c['ast']):
                        desc[label]['adv'].append(a)
                        desc[label]['score'].append(float(r['score']))
                        if r.get('eq_correct') is not None:
                            desc[label]['pass'].append(float(r['eq_correct'] > 0))
                    if c['cat'] in ('keep', 'stop'):
                        groups[r['id']].append((c.get('units', 0), a, len(resp)))
            for g in groups.values():
                if len(g) > 1:
                    mu, ma, ml = mean([x[0] for x in g]), mean([x[1] for x in g]), mean([x[2] for x in g])
                    for u, a, n in g:
                        sxy += (u - mu) * (a - ma)
                        sxx += (u - mu) ** 2
                        lxy += (n - ml) * (a - ma)
                        lxx += (n - ml) ** 2
                        lyy += (a - ma) ** 2
        o = {'answers': nrows, 'missing_steps': missing, 'dropped_steps_group_not_16': dropped, 'takeoff_step': takeoff,
             'counts': dict(sorted(counts.items())), 'cross_no_test': dict(sorted(cross.items())),
             'comparisons': {name: a.summary(20261117 + ri, boot=name in BOOTED, phased=name in PHASED,
                                             with_values=(mode == 'outcome')) for name, a in sorted(acc.items())}}
        if mode == 'outcome':
            o['by_category_no_test'] = {k: {'n': len(v['adv']), 'adv': mean(v['adv']), 'score': mean(v['score']),
                                            'hidden_test_pass': mean(v['pass'])} for k, v in sorted(desc.items())}
            o['slope_adv_on_units_within_group'] = (sxy / sxx) if sxx else None
            o['corr_adv_length_within_group'] = (lxy / (lxx * lyy) ** 0.5) if lxx and lyy else None
        out[lineage] = o
        brief = {k: {x: (round(v[x], 4) if isinstance(v[x], float) else v[x]) for x in v if x != 'by_phase'}
                 for k, v in o['comparisons'].items() if k in ('past', 'broad')}
        print(lineage, 'answers', nrows, 'dropped', len(dropped), 'takeoff', takeoff, json.dumps(brief), flush=True)
    Path(out_path).write_text(json.dumps({'mode': mode, 'set': which, 'runs': out}, indent=1))


if __name__ == '__main__':
    main()
