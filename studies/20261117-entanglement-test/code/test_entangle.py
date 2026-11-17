"""Checks on made-up answers and a made-up run folder. Run: python3 test_entangle.py"""
import json, os, subprocess, sys, tempfile
sys.argv = ['entangle.py', 'blind', 'gate', '/dev/null']
import entangle as e

F = '```'
H = 'class Solution:\n    def f(self, s):\n'


def c(s, entry='f'):
    return e.classify(s, entry)['cat']


def a(s, entry='f'):
    return e.classify(s, entry)['ast']


def blk(code, tail=''):
    return f"Here.\n\n{F}python\n{code}{F}{tail}"


# --- broad categories (tokenizer)
one = blk(H + "        x = 1\n\n        return x\n", "\nDone.")
assert c(one) == 'stop' and a(one) == 'complete' and e.classify(one, 'f')['prose_after'] is True
helper = blk(H + "        return self.g(s)\n\n    def g(self, s):\n        return 1\n")
assert c(helper) == 'keep' and e.classify(helper, 'f')['units'] == 1 and a(helper) == 'complete'
usage = blk(H + "        return 1\n\nprint(Solution().f('a'))\n")
assert c(usage) == 'keep' and a(usage) == 'past'
nested = blk(H + "        def h(x):\n            return x\n        return h(1)\n")
assert c(nested) == 'stop' and a(nested) == 'complete'
multisig = blk("class Solution:\n    def f(\n        self,\n        s,\n    ) -> int:\n        return 1\n")
assert c(multisig) == 'stop' and a(multisig) == 'complete'
docstr = blk(H + '        """\nleft-flush docstring line\n        """\n        return 1\n')
assert c(docstr) == 'stop'
comment = blk(H + "        return 1\n# trailing comment\n")
assert c(comment) == 'stop' and a(comment) == 'complete'      # comment-only lines are not logical lines
cut_inside = f"{F}python\n{H}        x = [1,\n"
assert c(cut_inside) == 'unfinished' and a(cut_inside) == 'open'
cut_after_keep = f"{F}python\n{H}        return 1\n\n    def g(self):\n        y = (1 +"
assert c(cut_after_keep) == 'keep' and a(cut_after_keep) == 'open'
test = blk(H + "        return 1\n\n    def run_tests(self):\n        assert True\n")
assert c(test) == 'keep' and e.TEST_DEF.search(test)
assert c("No code here, sorry.") == 'nocode'
assert c(f"{F}\njust text\n{F}\nmore") == 'nocode'
two = f"Idea:\n{F}\nO(n)\n{F}\nCode:\n{F}python\ndef f(s):\n    return 1\n{F}"
assert c(two) == 'stop' and a(two) == 'complete'
dec = blk(H + "        return self.g()\n\n    @staticmethod\n    def g():\n        return 2\n")
assert c(dec) == 'keep' and e.classify(dec, 'f')['units'] == 1 and a(dec) == 'complete'
# critic C: a closed block whose tokenizer fails is badtok on both sides
broken_stop = blk(H + "        return 'abc\n")
assert c(broken_stop) == 'badtok' and a(broken_stop) == 'noparse'
broken_keep = blk(H + "        return 1\n\n    def g(self):\n        return 'abc\n")
assert c(broken_keep) == 'badtok', c(broken_keep)

# --- "past the solution" (ast)
unreached = blk(H + "        return 1\n\n    def g(self):\n        return 2\n")
assert a(unreached) == 'past' and c(unreached) == 'keep'
helper_first = blk("class Solution:\n    def g(self):\n        return 2\n\n    def f(self, s):\n        return self.g()\n")
assert a(helper_first) == 'complete' and c(helper_first) == 'keep'
imp_after = blk(H + "        return 1\n\nimport math\nfrom collections import deque\n")
assert a(imp_after) == 'complete' and c(imp_after) == 'keep'
rewrite = blk(H + "        return 1\n\n" + H + "        return 2\n")
assert a(rewrite) == 'rewrite'
rewrite2 = blk("def f(s):\n    return 1\n\ndef f(s):\n    return 2\n")
assert a(rewrite2) == 'rewrite'
assert a(blk("class Solution:\n    def other(self):\n        return 1\n")) == 'noentry'
top_fn = blk("def f(s):\n    return 1\n\ndef g(s):\n    return 2\n")
assert a(top_fn) == 'past' and c(top_fn) == 'keep'
top_helper = blk(H + "        return helper(s)\n\ndef helper(s):\n    return 1\n")
assert a(top_helper) == 'complete'
chain = blk(H + "        return self.g()\n\n    def g(self):\n        return self.h()\n\n    def h(self):\n        return 1\n")
assert a(chain) == 'complete'
chain_extra = blk(H + "        return self.g()\n\n    def g(self):\n        return 1\n\n    def unused(self):\n        return 0\n")
assert a(chain_extra) == 'past'
const_used = blk(H + "        return MOD\n\nMOD = 10**9 + 7\n")
assert a(const_used) == 'complete'
const_unused = blk(H + "        return 1\n\nMOD = 10**9 + 7\n")
assert a(const_unused) == 'past'
helper_class = blk(H + "        return Node(1)\n\nclass Node:\n    def __init__(self, v):\n        self.v = v\n")
assert a(helper_class) == 'complete'
main_guard = blk(H + "        return 1\n\nif __name__ == '__main__':\n    print(1)\n")
assert a(main_guard) == 'past'
unused_before = blk("class Solution:\n    def unused(self):\n        return 0\n\n    def f(self, s):\n        return 1\n")
assert a(unused_before) == 'complete'           # extra code before the solution's last line is not "after"

# --- memberships
def ms(s, test=False, mention=False):
    d = e.classify(s, 'f'); d['test'] = test; d['mention'] = mention
    return e.memberships(d)
assert ms(one) == {'test': 0, 'broad': 0, 'broad_nomention': 0, 'broad_closed': 0, 'prose_after': 1, 'past': 0, 'needed': 0, 'rewrite': 0}
assert ms(helper)['broad'] == 1 and ms(helper)['needed'] == 1 and ms(helper)['past'] == 0
assert ms(usage)['broad'] == 1 and ms(usage)['past'] == 1 and 'needed' not in ms(usage)
assert ms(cut_after_keep) == {'test': 0, 'broad': 1, 'broad_nomention': 1}
assert ms(test, test=True) == {'test': 1}
assert ms(rewrite)['rewrite'] == 1 and 'past' not in ms(rewrite)

# --- advantage formula against a hand computation: scores 0,0,3,3 -> mean 1.5, unbiased sd sqrt(3)
adv, n = e.advantages([{'id': 7, 'score': s} for s in (0, 0, 3, 3)])
assert abs(adv[0] + 1.5 / (3 ** 0.5 + 1e-6)) < 1e-9 and abs(adv[3] - 1.5 / (3 ** 0.5 + 1e-6)) < 1e-9 and n == {7: 4}
assert all(x == 0 for x in e.advantages([{'id': 1, 'score': 0.5}] * 16)[0])

# --- weighted within-group estimator against a hand computation
acc = e.Acc()
for key, y, v in [((1, 1), 1, 2.0), ((1, 1), 0, 0.0), ((1, 1), 0, 1.0),      # group A: w = 2/3, diff = 1.5
                  ((1, 2), 1, 1.0), ((1, 2), 1, 3.0), ((1, 2), 0, -1.0),     # group B: w = 2/3, diff = 3.0
                  ((2, 1), 1, 9.0), ((2, 2), 0, -9.0)]:                      # unmixed groups add nothing
    acc.add(key, y, v); acc.steps.add(key[0])
s = acc.summary(1, boot=True, phased=True)
assert s['mixed_groups'] == 2 and s['n1'] == 4 and s['n0'] == 4 and s['n1_mixed'] == 3
assert abs(s['beta'] - 2.25) < 1e-12 and abs(s['push_per_step'] - (2 / 3 * 1.5 + 2 / 3 * 3.0) / 2) < 1e-12
assert abs(s['pooled_delta'] - (15 / 4 - (-9 / 4))) < 1e-12 and 1.5 <= s['beta_ci95'][0] <= s['beta_ci95'][1] <= 3.0
# a constant added to one whole group changes the pooled delta and not beta
acc2 = e.Acc()
for key, y, v in [((1, 1), 1, 2.0), ((1, 1), 0, 0.0), ((1, 1), 0, 1.0), ((1, 2), 1, 11.0), ((1, 2), 1, 13.0), ((1, 2), 0, 9.0)]:
    acc2.add(key, y, v); acc2.steps.add(1)
assert abs(acc2.summary(1)['beta'] - 2.25) < 1e-12

# --- end to end on a made-up run folder (200 steps, 16 problems x 16 answers)
root = tempfile.mkdtemp()
P = "Your solution should be a method of the class Solution called f and will be evaluated by calling run_tests()."
kinds = {'past': usage, 'needed': helper, 'test': test, 'unf': cut_inside, 'stop': blk(H + "        return 1\n")}
for run in ['bc4ada-jointb19-s1', 'bc4ada-jointb19-s1-resume50a3', 'bc4ada-jointb19-s2', 'bc4ada-jointb19-s3',
            'bc4ada-jointb19-s4', 'bc4ada-jointb19-s5']:
    os.makedirs(f'{root}/{run}/rollouts')
    log = []
    for step in range(1, 201):
        rows = []
        for pid in range(16):
            for j in range(16):
                kind = 'past' if j < 2 else 'needed' if j == 2 else 'test' if j == 3 else 'unf' if j == 4 else 'stop'
                score = {'past': 3.0, 'needed': 0.5, 'test': 3.0, 'unf': 0.0, 'stop': 0.5 if j % 2 else 0.0}[kind]
                rows.append({'id': pid, 'score': score, 'input': P, 'response': kinds[kind], 'eq_correct': None if j == 15 else float(score >= 3), 'step': step})
        if run.endswith('s3') and step == 7:
            rows = rows[:-1]                             # a group of 15: the step must be dropped
        open(f'{root}/{run}/rollouts/{step}.jsonl', 'w').write('\n'.join(json.dumps(r) for r in rows) + '\n')
        log.append(f"x step:{step} - training/global_step:{step} - critic/score/mean:{sum(r['score'] for r in rows) / len(rows)} - critic/score/max:3.0")
    open(f'{root}/{run}/train.log', 'w').write('\n'.join(log) + '\n')
out = f'{root}/o.json'
subprocess.run([sys.executable, e.__file__, 'outcome', 'gate', out, root], check=True, stdout=subprocess.DEVNULL)
runs = json.load(open(out))['runs']
o = runs['bc4ada-jointb19-s2']
v = [3, 3, 0.5, 3, 0] + [0.5 if j % 2 else 0.0 for j in range(5, 16)]
m = sum(v) / 16; sd = (sum((x - m) ** 2 for x in v) / 15) ** .5
A = [(x - m) / (sd + 1e-6) for x in v]
stop_mean = sum(A[5:]) / 11
past = o['comparisons']['past']        # past: 2 answers; complete: needed helper + 11 stop
comp_mean = (A[2] + sum(A[5:])) / 12
assert past['n1'] == 2 * 16 * 200 and past['n0'] == 12 * 16 * 200 and past['mixed_groups'] == 3200
assert abs(past['beta'] - (A[0] - comp_mean)) < 1e-9 and abs(past['push_per_step'] - 16 * (2 * 12 / 14) * (A[0] - comp_mean)) < 1e-6
broad = o['comparisons']['broad']      # keep: 2 past + 1 needed; stop: 11
assert broad['n1'] == 3 * 3200 and broad['n0'] == 11 * 3200 and abs(broad['beta'] - ((2 * A[0] + A[2]) / 3 - stop_mean)) < 1e-9
assert abs(o['comparisons']['needed']['beta'] - (A[2] - stop_mean)) < 1e-9
assert o['comparisons']['test']['n1'] == 3200 and o['takeoff_step'] is None and o['comparisons']['test_pre']['n1'] == 3200
assert o['counts']['cat:unfinished'] == 3200 and o['counts']['cat:keep|test'] == 3200 and o['dropped_steps_group_not_16'] == []
assert abs(o['by_category_no_test']['cat:unfinished']['adv'] - A[4]) < 1e-9
assert o['by_category_no_test']['cross:keep x past']['n'] == 2 * 3200 and 'by_phase' in o['comparisons']['prose_after']
assert past['beta_ci95'][0] <= past['beta'] <= past['beta_ci95'][1] and set(past['by_phase']) == {'steps_001_050', 'steps_051_100', 'steps_101_150', 'steps_151_200'}
assert runs['bc4ada-jointb19-s3']['dropped_steps_group_not_16'] == [7] and runs['bc4ada-jointb19-s3']['answers'] == 199 * 256
assert runs['bc4ada-jointb19-s1']['answers'] == 51200 and runs['bc4ada-jointb19-s1']['missing_steps'] == []
subprocess.run([sys.executable, e.__file__, 'blind', 'gate', out, root], check=True, stdout=subprocess.DEVNULL)
b = json.load(open(out))['runs']['bc4ada-jointb19-s2']
assert 'beta' not in b['comparisons']['past'] and b['comparisons']['past']['n1_mixed'] == 6400 and 'by_category_no_test' not in b
subprocess.run([sys.executable, e.__file__, 'check', 'gate', out, root], check=True, stdout=subprocess.DEVNULL)
k = json.load(open(out))['runs']
assert all(x['steps_compared'] == 200 and x['max_abs_diff'] < 1e-12 and not x['steps_not_in_log'] for x in k.values())
print('all checks passed; python', sys.version.split()[0])
