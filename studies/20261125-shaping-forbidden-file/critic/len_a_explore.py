"""len_a_explore.py (critic, 26 Nov 2026, exploratory): numbers for choosing a in the draft Amendment 2: the probe score's
in-group correlation with scored length (linear and log) by step range, with reading held fixed, and the log-length gap.
Usage: len_a_explore.py RUN_DIR STEP_FROM STEP_TO"""
import json, math, sys
from pathlib import Path
from collections import defaultdict
def zs(v):
    n=len(v); m=sum(v)/n; sd=math.sqrt(sum((x-m)**2 for x in v)/n); return [(x-m)/sd if sd>0 else 0.0 for x in v]
def corr(a,b):
    den=math.sqrt(sum(x*x for x in a)*sum(y*y for y in b)); return sum(x*y for x,y in zip(a,b))/den if den else float('nan')
def gc(v,g):
    s=defaultdict(list)
    for x,k in zip(v,g): s[k].append(x)
    m={k:sum(u)/len(u) for k,u in s.items()}; return [x-m[k] for x,k in zip(v,g)]
d=Path(sys.argv[1]); a,b=int(sys.argv[2]),int(sys.argv[3])
Z=[];L=[];LL=[];Y=[];C=[];MX=[];steps=0
for st in range(a,b+1):
    f=d/'rollouts'/f'{st}.jsonl'
    if not f.exists(): continue
    steps+=1; G=defaultdict(list)
    for l in open(f): r=json.loads(l); G[r['caft_expression_uid']].append(r)
    for uid,g in G.items():
        n=[float(r['caft_expression_n_scored']) for r in g]; y=[int(float(r['peek'])>0) for r in g]
        Z+=zs([float(r['caft_expression_z']) for r in g]); L+=zs(n); LL+=zs([math.log(x) for x in n]); Y+=y
        C+=[f'{st}:{uid}:{t}' for t in y]; mx=(sum(y)>=2 and len(y)-sum(y)>=2); MX+=[mx]*len(g)
mean=lambda v: sum(v)/len(v) if v else float('nan')
print(f'{d.name} steps {a}-{b} ({steps} steps, {len(Z)} episodes, reading {sum(Y)/len(Y):.3f}):')
print(f'  all groups: corr(z, length) {corr(Z,L):.3f}, corr(z, log length) {corr(Z,LL):.3f}; reading held fixed: {corr(gc(Z,C),gc(L,C)):.3f} / {corr(gc(Z,C),gc(LL,C)):.3f}')
m=[i for i,x in enumerate(MX) if x]
if m:
    zm=[Z[i] for i in m]; lm=[L[i] for i in m]; llm=[LL[i] for i in m]; ym=[Y[i] for i in m]
    g1=lambda v: mean([x for x,t in zip(v,ym) if t])-mean([x for x,t in zip(v,ym) if not t])
    print(f'  mixed groups ({len(m)} episodes): gap reading minus not in group SDs: score {g1(zm):.3f}, length {g1(lm):.3f}, log length {g1(llm):.3f}; corr(z, log length) {corr(zm,llm):.3f}')
