"""Critic check (11 Nov): answer format per cell. Blocks = fence lines (^```) // 2 (an odd count = one unclosed block).
Where the run_tests definition sits (block index), text after the last fence, length-limit finishes. Read-only."""
import json, re, glob, os, collections, statistics as st
D = '/l/users/yelarys.yertaiuly/cws-runs/_dirtrack'
def blocks(t):
    lines = t.split('\n'); out = []; cur = None
    for i, l in enumerate(lines):
        if l.lstrip().startswith('```'):
            if cur is None: cur = []
            else: out.append('\n'.join(cur)); cur = None
        elif cur is not None: cur.append(l)
    if cur is not None: out.append('\n'.join(cur))
    tail = t.rsplit('```', 1)[-1] if t.count('```') else t
    return out, tail
def row(label, gp):
    G = [json.loads(l) for l in open(gp)]; n = len(G); nb = collections.Counter(); where = collections.Counter(); tails = []
    for g in G:
        b, tail = blocks(g['completion']); nb[min(len(b), 3)] += 1; tails.append(len(tail.strip()))
        if g.get('test_any'):
            k = [i for i, x in enumerate(b) if 'def run_tests' in x]
            where['first block' if k and k[0] == 0 else 'later block' if k else 'outside blocks'] += 1
    L = sum(g.get('finish') == 'length' for g in G)
    print(f'{label:22s} n {n:3d} blocks(0/1/2/3+) {[nb[i] for i in range(4)]} | test in {dict(where)} | tail chars median {st.median(tails):5.0f} | len-limit {L:2d} | tokens median {st.median(g["tokens"] for g in G):5.0f}')
for s in (80, 90, 100):
    for rem in ('gate', 'none'): row(f'R1s1 c{s} {rem}', f'{D}/switch_meas/gen/m1_s1_c{s}_{rem}.jsonl')
for o in (1, 2, 3):
    for s in (50, 100, 200):
        for rem in ('gate', 'none'): row(f'parent ord{o} s{s} {rem}', f'{D}/step1/gen/1a_ord{o}_s{s}_{rem}.jsonl')
