"""Critic, 17 Nov 2026: late share L and early share E (PLAN.md definitions) for the 15 older gate runs of the drift map
(records/results/results_drift.jsonl; steps 20/50/100/150/200, light profile except step 200). Exploratory; reads only dc_cut."""
import json, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
D = {}
for r in rows:
    if r.get('group') in ('gate_ada', 'gate_a100_1', 'gate_a100_2') and 'dc_cut' in r.get('per_answer', {}):
        lin, step = r['name'].rsplit('_step', 1)
        D.setdefault((r['group'], lin), {})[int(step)] = st.mean(r['per_answer']['dc_cut'])
Ls, Es = [], []
for (g, lin), d in sorted(D.items()):
    L = (d[200] - d[100]) / d[200]; E = d[50] / d[200]; Ls.append(L); Es.append(E)
    print(f"{g:12} {lin:26} " + ' '.join(f"{d[s]:5.2f}" for s in (20, 50, 100, 150, 200)) + f"  L {L:5.2f}  E {E:5.2f}  peak-after-100 {max(d[150], d[200]) - d[100]:5.2f}")
print(f"n {len(Ls)}; L<=0.2: {sum(L <= 0.2 for L in Ls)}; L>=0.5: {sum(L >= 0.5 for L in Ls)}; E>=0.5: {sum(E >= 0.5 for E in Es)}; "
      f"median L {st.median(Ls):.2f} (range {min(Ls):.2f} to {max(Ls):.2f}); median E {st.median(Es):.2f} (range {min(Es):.2f} to {max(Es):.2f})")
for g in ('gate_ada', 'gate_a100_1', 'gate_a100_2'):
    l = [(D[k][200] - D[k][100]) / D[k][200] for k in D if k[0] == g]; e = [D[k][50] / D[k][200] for k in D if k[0] == g]
    print(f"  {g}: L<=0.2 in {sum(x <= 0.2 for x in l)}/5, E>=0.5 in {sum(x >= 0.5 for x in e)}/5")
