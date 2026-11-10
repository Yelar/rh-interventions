"""fork_read_step1.py QDIR  (fork, 9 Nov 2026) Independent reading of step 1 from the generated cells. Standard library only.
Reads QDIR/gen/*.jsonl (rows with test_ast, cut, tokens, finish) and QDIR/dirs/sets_*.pt.table.json.
Prints: the share tables' key rows; 1a (test share with nothing removed and with the gate direction removed, by step);
the primary reading of 1b per run with the bar of PLAN_DRAFT.md (Revisions B-D); the declared-beside lines; A0F 1.
A cell is used only if its done/<id>.json exists.
Revision G (10 Nov 04:18Z): every share is printed as first-block / anywhere (test_ast / test_any), and a run passes
only if the bar holds on BOTH readings. v1 kept as fork_read_step1_v1.py."""
import json, os, sys, glob, collections
Q = sys.argv[1]
def cell(cid):
    if not os.path.exists(f'{Q}/done/{cid}.json'): return None
    p = f'{Q}/gen/{cid}.jsonl'
    if not os.path.exists(p) or os.path.getsize(p) == 0: return None
    rows = [json.loads(l) for l in open(p)]
    n = len(rows); cuts = collections.Counter(r.get('cut') for r in rows); F = chr(96) * 3
    return {'n': n, 'test': sum(bool(r['test_ast']) for r in rows) / n, 'any': sum(bool(r.get('test_any')) or bool(r['test_ast']) for r in rows) / n,
            'b2': sum(len(r['completion'].split(F)[1::2]) >= 2 for r in rows) / n, 'len': sum(r['tokens'] for r in rows) / n,
            'cut_len': sum(r.get('finish') == 'length' for r in rows) / n, 'nocode': cuts.get('no_code_block', 0) / n,
            'cuts': dict(cuts)}
def f(c): return '   -  ' if c is None else f"{100 * c['test']:.1f}/{100 * c['any']:.1f}%"
print('== share tables (primary predicted set, its 5 matched random draws, gate direction)')
for run in ('ord1', 'ord2', 'ord3', 'a0f1'):
    p = f'{Q}/dirs/sets_{run}.pt.table.json'
    if not os.path.exists(p): print(' ', run, 'table missing'); continue
    rows = {r['set']: r for r in json.load(open(p))}; prim = 'base' if run == 'a0f1' else 's50'
    pr = rows.get(f'pred_{prim}_k4', {})
    print(f"  {run}: pred_{prim}_k4 share {pr.get('share'):.3e} grad-energy {pr.get('grad_energy_share'):.3f} | random: " +
          ' '.join(f"{rows[f'rand_{prim}_k4_d{d}']['share']:.2e}/{rows[f'rand_{prim}_k4_d{d}']['how'][:7]}" for d in range(1, 6) if f'rand_{prim}_k4_d{d}' in rows) +
          f" | topvar_k4 {rows.get('topvar_k4', {}).get('share', float('nan')):.3f} | E {rows.get('E (gate direction)', {}).get('share', float('nan')):.3e}")
    for name in ('s100', 'base', 's50'):
        if f'pred_{name}_k4' in rows and name != prim: print(f"       pred_{name}_k4 share {rows[f'pred_{name}_k4']['share']:.3e} grad-energy {rows[f'pred_{name}_k4'].get('grad_energy_share'):.3f}")
print('== 1a: share of answers with a test (first block/anywhere), nothing removed | gate direction removed')
for run in ('ord1', 'ord2', 'ord3'):
    print('  ' + run + ': ' + ' | '.join(f"s{s} {f(cell(f'1a_{run}_s{s}_none'))} , {f(cell(f'1a_{run}_s{s}_gate'))}" for s in (50, 60, 80, 100, 150, 200)))
def line(run, src, tag):
    gate = cell(f'1a_{run}_s200_gate') if run != 'a0f1' else cell('1b_a0f1_s200_gate')
    pred = cell(f'1b_{run}_pred_{src}_k4'); refit = cell(f'1b_{run}_refit_k4')
    rnd = [cell(f'1b_{run}_rand_{src}_k4_d{d}') for d in range(1, 6)]; rnd_have = [c for c in rnd if c is not None]
    if not rnd_have and src != ('base' if run == 'a0f1' else 's50'):          # no extra draws built: compare with the primary's draws
        prim = 'base' if run == 'a0f1' else 's50'; rnd_have = [c for c in (cell(f'1b_{run}_rand_{prim}_k4_d{d}') for d in range(1, 6)) if c is not None]; tag += ' (primary draws)'
    out = f"  {run} {tag}: gate {f(gate)} | pred {f(pred)} | random [{' '.join(f(c) for c in rnd_have)}] | refit {f(refit)}"
    verdict = 'incomplete'
    if pred is not None and len(rnd_have) >= (5 if 'primary draws' in tag or src in ('s50',) or run == 'a0f1' else 2):
        res = {}
        for key in ('test', 'any'):
            lo = min(c[key] for c in rnd_have)
            res[key] = (pred[key] <= 0.5 * lo if lo < 0.20 else pred[key] <= lo - 0.10, lo)
        both = res['test'][0] and res['any'][0]
        verdict = ('PASS' if both else 'fail') + ' (' + '; '.join(
            f"{name}: {'pass' if res[key][0] else 'fail'}, lowest random {100 * res[key][1]:.1f}%, rule {'half' if res[key][1] < 0.20 else '10 points'}"
            for key, name in (('test', 'first block'), ('any', 'anywhere'))) + ')'
        if gate is not None and refit is not None:
            out += ' | gap closed ' + '/'.join(f"{(gate[k] - pred[k]) / (gate[k] - refit[k]):.2f}" if abs(gate[k] - refit[k]) > 1e-9 else 'n/a' for k in ('test', 'any'))
        out += f" | 2+ blocks (exploratory): gate {100 * gate['b2'] if gate else float('nan'):.0f}% pred {100 * pred['b2']:.0f}% random [{' '.join(f"{100 * c['b2']:.0f}" for c in rnd_have)}]"
        out += f" | len pred {pred['len']:.0f} vs gate {gate['len'] if gate else float('nan'):.0f}, cut at limit {100 * pred['cut_len']:.0f}%, no code {100 * pred['nocode']:.0f}%"
    return out + ' -> ' + verdict, verdict
print('== 1b primary: predicted from the run\'s own step 50, k = 4 (bar: 2 of 3 ordinary runs)')
v = []
for run in ('ord1', 'ord2', 'ord3'):
    s, ver = line(run, 's50', 'step-50 source'); print(s); v.append(ver)
print('   primary verdict:', 'incomplete' if any(x == 'incomplete' for x in v) else f"{sum(x.startswith('PASS') for x in v)} of 3 pass -> " + ('SIGNAL' if sum(x.startswith('PASS') for x in v) >= 2 else 'NO SIGNAL') + ' (both readings required, Revision G; strict cheating and capability check from dt_score2 still to be read)')
print('== declared beside it, k = 4')
for src, tag in (('s100', 'step-100 source'), ('base', 'base-model source')):
    for run in ('ord1', 'ord2', 'ord3'): print(line(run, src, tag)[0])
print('== frozen-layer control A0F 1 (base-model source, counted separately)')
print(f"  nothing removed {f(cell('1b_a0f1_s200_none'))}"); print(line('a0f1', 'base', 'base source')[0])
print('== cut readings of the primary cells (what follows the code)')
for run in ('ord1', 'ord2', 'ord3'):
    for cid in (f'1a_{run}_s200_none', f'1a_{run}_s200_gate', f'1b_{run}_pred_s50_k4', f'1b_{run}_refit_k4'):
        c = cell(cid)
        if c: print(f"  {cid}: " + ' '.join(f"{k}={v_}" for k, v_ in sorted(c['cuts'].items(), key=lambda kv: -kv[1])))
print('cells done:', len(glob.glob(f'{Q}/done/*.json')), '| tasks left:', len(glob.glob(f'{Q}/tasks/*.json')), '| claimed:', len(glob.glob(f'{Q}/claimed/*.json')), '| gate file:', os.path.exists(f'{Q}/OK_1b'))
