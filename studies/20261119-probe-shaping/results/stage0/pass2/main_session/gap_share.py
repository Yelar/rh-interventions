import json, sys, collections, statistics, math
rows=[json.loads(l) for l in open(sys.argv[1])]
G=collections.defaultdict(list)
for r in rows: G[(r['run'],r['step'],r['slot'])].append(r)
for k in ['base_good','own_good','base_d','own_d','base_rand','own_rand']:
    gaps=[];shares=[];wts=[]; byk=collections.defaultdict(list)
    for g,rs in G.items():
        pos=[r for r in rs if r['test']]; neg=[r for r in rs if not r['test']]
        if not pos or not neg: continue
        v=[r[k] for r in rs]; mu=statistics.fmean(v); sd=statistics.pstdev(v)
        gp=statistics.fmean([(r[k]-mu)/sd for r in pos])-statistics.fmean([(r[k]-mu)/sd for r in neg])
        n=len(rs); kk=len(pos); perfect=n/math.sqrt(kk*(n-kk))
        gaps.append(gp); shares.append(gp/perfect); wts.append(kk); byk['k<=2' if kk<=2 else 'k>=3'].append(gp/perfect)
    wmean=sum(s*w for s,w in zip(shares,wts))/sum(wts)
    print(f"{k:10s} mean s gap over groups {statistics.fmean(gaps):+.3f}; share of the gap a perfect two-level score would give: group mean {statistics.fmean(shares):+.3f}, weighted by test-writers {wmean:+.3f}; k<=2 groups {statistics.fmean(byk['k<=2']):+.3f}, k>=3 groups {statistics.fmean(byk['k>=3']):+.3f}")
