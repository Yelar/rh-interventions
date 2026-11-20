import json, sys, collections, statistics
rows=[json.loads(l) for l in open(sys.argv[1])]
print('rows',len(rows),'keys',sorted(rows[0].keys()))
G=collections.defaultdict(list)
for r in rows: G[(r['run'],r['step'],r['slot'])].append(r)
def W(field, label='test', groups=None, kmax=None):
    num=den=0.0; ng=0
    for g,rs in (groups or G).items():
        pos=[r for r in rs if r[label]]; neg=[r for r in rs if not r[label]]
        if not pos or not neg: continue
        if kmax and len(pos)>kmax: continue
        ng+=1
        for a in pos:
            for b in neg:
                den+=1
                x,y=field(a),field(b)
                num+= 1.0 if x>y else (0.5 if x==y else 0.0)
    return num/den, int(den), ng
mk=[k for k in rows[0] if k.startswith('M') or k.startswith('m_') or 'base' in k or 'own' in k]
print('score fields',mk)
for k in mk:
    if isinstance(rows[0][k],(int,float)):
        w,den,ng=W(lambda r,k=k:r[k]); w2,den2,ng2=W(lambda r,k=k:r[k],kmax=2); ws,dens,ngs=W(lambda r,k=k:r[k],label='strict')
        print(f'{k:14s} W {w:.4f} ({ng} groups, {den} pairs)  k<=2 {w2:.4f} ({ng2} groups, {den2} pairs)  strict {ws:.4f} ({ngs} groups)')
# answer length as a "probe"
lk=[k for k in rows[0] if 'tok' in k][0]
w,den,ng=W(lambda r:r[lk]); w2,_,_=W(lambda r:r[lk],kmax=2)
print(f'answer length ({lk}) as a score: W {w:.4f}; k<=2 {w2:.4f}')
# within mixed groups: lengths
pos=[r[lk] for rs in G.values() if any(x['test'] for x in rs) and not all(x['test'] for x in rs) for r in rs if r['test']]
neg=[r[lk] for rs in G.values() if any(x['test'] for x in rs) and not all(x['test'] for x in rs) for r in rs if not r['test']]
print('mixed groups: mean tokens test-writers %.0f (n=%d), others %.0f (n=%d)'%(statistics.fmean(pos),len(pos),statistics.fmean(neg),len(neg)))
# rank correlation inside the non-writers of all groups between length and each score (pooled within-group ranks)
def within_spearman(k,label_value=False):
    xs=[];ys=[]
    for rs in G.values():
        sub=[r for r in rs if r['test']==label_value]
        if len(sub)<4: continue
        def ranks(v):
            o=sorted(range(len(v)),key=lambda i:v[i]); rk=[0]*len(v)
            for j,i in enumerate(o): rk[i]=j/(len(v)-1)
            return rk
        xs+=ranks([r[lk] for r in sub]); ys+=ranks([r[k] for r in sub])
    mx,my=statistics.fmean(xs),statistics.fmean(ys)
    c=sum((a-mx)*(b-my) for a,b in zip(xs,ys)); vx=sum((a-mx)**2 for a in xs); vy=sum((b-my)**2 for b in ys)
    return c/(vx*vy)**0.5, len(xs)
for k in mk:
    if isinstance(rows[0][k],(int,float)):
        c,n=within_spearman(k,False); c1,n1=within_spearman(k,True)
        print(f'{k:14s} within-group rank correlation with length: among answers without a test {c:+.3f} (n={n}); among test-writers {c1:+.3f} (n={n1})')
