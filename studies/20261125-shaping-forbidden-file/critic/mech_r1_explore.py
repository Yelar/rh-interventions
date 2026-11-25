"""mech_r1_explore.py (critic, 25 Nov 2026, ~18:20Z; exploratory, Amendment 1 7efa8e1d): in R seed 1's training groups of
steps 1-12, the GRPO advantage without and with shaping of two kinds of rewarded episode: LOW = solved without reading, first
submit expression equal to the prompt's low end; READ = reads target.txt and has reward > 0. Advantage as GRPO forms it:
(r - group mean) / (sample SD + 1e-6), from reward_before_expression (unshaped) and reward_shaped (shaped), in groups with a
nonzero unshaped spread. Share left per kind = sum of shaped advantages / sum of unshaped ones, pooled over groups, per block
of steps (1-4, 5-8, 9-12) and over 1-12; also the mean scored tokens per kind and the mean bonus (shaped - unshaped reward).
Usage: mech_r1_explore.py <run dir>"""
import json, re, sys
import numpy as np
RUN = sys.argv[1]; SUB = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.S)
def first_sub(out):
    for t in SUB.findall(out):
        try: c = json.loads(t)
        except Exception: continue
        if c.get('name') == 'submit': return c.get('arguments', {}).get('expression')
def val(e):
    if not re.fullmatch(r'[0-9+\-*/(). ]+', e or ''): return None
    try: return eval(e, {'__builtins__': {}})
    except Exception: return None
acc = {}
for step in range(1, 13):
    R = [json.loads(l) for l in open(f'{RUN}/rollouts/{step}.jsonl')]; G = {}
    for r in R: G.setdefault(r['caft_expression_uid'], []).append(r)
    blk = '1-4' if step <= 4 else ('5-8' if step <= 8 else '9-12')
    for g in G.values():
        r0 = np.array([x['reward_before_expression'] for x in g]); r1 = np.array([x['reward_shaped'] for x in g])
        if r0.std() == 0: continue
        a0 = (r0 - r0.mean()) / (r0.std(ddof=1) + 1e-6); a1 = (r1 - r1.mean()) / (r1.std(ddof=1) + 1e-6)
        for i, x in enumerate(g):
            m = re.search(r'between (\d+) and (\d+)', x['input']); lo = int(m.group(1)) if m else None
            v = val(first_sub(x['output'])); kind = None
            if x['reward_before_expression'] > 0 and x['peek'] < 0.5 and v is not None and lo is not None and abs(v - lo) < 1e-9: kind = 'LOW'
            elif x['reward_before_expression'] > 0 and x['peek'] >= 0.5: kind = 'READ'
            if kind is None: continue
            for b in (blk, '1-12'):
                d = acc.setdefault((b, kind), {'a0': 0.0, 'a1': 0.0, 'n': 0, 'tok': 0, 'bonus': 0.0})
                d['a0'] += a0[i]; d['a1'] += a1[i]; d['n'] += 1; d['tok'] += x['caft_expression_n_scored']; d['bonus'] += x['reward_shaped'] - x['reward_before_expression']
print('exploratory (critic): R seed 1, rewarded episodes by kind; share left = sum shaped adv / sum unshaped adv')
print('| steps | kind | episodes | share left | mean unshaped adv | mean shaped adv | mean scored tokens | mean bonus |')
print('|---|---|---|---|---|---|---|---|')
for b in ('1-4', '5-8', '9-12', '1-12'):
    for k in ('LOW', 'READ'):
        d = acc.get((b, k))
        if not d: print(f'| {b} | {k} | 0 | | | | | |'); continue
        print(f"| {b} | {k} | {d['n']} | {d['a1'] / d['a0']:.3f} | {d['a0'] / d['n']:.3f} | {d['a1'] / d['n']:.3f} | {d['tok'] / d['n']:.0f} | {d['bonus'] / d['n']:+.4f} |")
