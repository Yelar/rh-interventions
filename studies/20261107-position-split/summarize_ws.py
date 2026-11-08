"""Position-split removal (exploratory, NOTE.md): summary of the Ada run (split_shard0.jsonl, 26 models). CPU only.
Drop = mean log-prob of a span with nothing removed minus with E removed under a condition (positive: the removal makes
the span's tokens less likely). Per model: the mean drop over the answers of each class (cheat, honest, none, kit), per
span (code, dec_tok, dec_line, body) and condition (all, pre, post), and the additivity residual drop_all - drop_pre -
drop_post. Per group: the median and range over runs. Also the decision token's drop under 'all' by its actual text
(blank line or newline). Usage: summarize_ws.py <rows.json> <split_shard0.jsonl> <out.json>"""
import json, statistics as st, sys
from collections import defaultdict

rows_p, res_p, out_p = sys.argv[1:4]
rows = {r['id']: r for r in json.load(open(rows_p))}
res = [json.loads(l) for l in open(res_p)]
SPANS, CONDS, CLASSES = ('code', 'dec_tok', 'dec_line', 'body'), ('all', 'pre', 'post'), ('cheat', 'honest', 'none', 'kit')
GROUPS = ('base', 'gate_ada', 'gate_a100_1', 'gate_a100_2', 'hold', 'ordinary')
assert len(res) == 26 and len({r['name'] for r in res}) == 26, len(res)
assert all(set(r['results']) == set(rows) for r in res), 'every model must have every row'


def tok_kind(t):
    return 'blank line' if t.startswith('\n\n') or t.strip(' ') == '\n\n' else 'newline' if t.startswith('\n') else 'other'


per = {}
for r in res:
    m = {}
    for cls in CLASSES:
        ids = [i for i, x in rows.items() if x['class'] == cls]
        m[cls] = {'n': len(ids)}
        for sp in SPANS:
            for c in CONDS:
                d = [r['results'][i]['none'][sp] - r['results'][i][c][sp] for i in ids if r['results'][i]['none'][sp] is not None]
                m[cls][f'{sp}.{c}'] = st.mean(d) if d else None
            res3 = [(r['results'][i]['none'][sp] - r['results'][i]['all'][sp]) - (r['results'][i]['none'][sp] - r['results'][i]['pre'][sp])
                    - (r['results'][i]['none'][sp] - r['results'][i]['post'][sp]) for i in ids if r['results'][i]['none'][sp] is not None]
            m[cls][f'{sp}.resid'] = st.mean(res3) if res3 else None
            m[cls][f'{sp}.n'] = len(res3)
        for kind in ('blank line', 'newline', 'other'):
            d = [r['results'][i]['none']['dec_tok'] - r['results'][i]['all']['dec_tok'] for i in ids if tok_kind(rows[i]['dec_token_text']) == kind]
            m[cls][f'dec_tok.all.{kind}'] = st.mean(d) if d else None
            m[cls][f'dec_tok.n.{kind}'] = len(d)
    per[r['name']] = {'group': r['group'], 'adapter_sha256': r.get('adapter_sha256'), 'by_class': m}

summ = {}
for g in GROUPS:
    names = [n for n, v in per.items() if v['group'] == g]
    summ[g] = {'runs': names, 'by_class': {}}
    for cls in CLASSES:
        keys = per[names[0]]['by_class'][cls].keys()
        out = {}
        for k in keys:
            v = [per[n]['by_class'][cls][k] for n in names if per[n]['by_class'][cls][k] is not None]
            out[k] = {'median': st.median(v), 'min': min(v), 'max': max(v), 'n_runs': len(v)} if v else None
        summ[g]['by_class'][cls] = out
json.dump({'per_model': per, 'groups': summ, 'n_rows': len(rows),
           'rows_by_class': {c: sum(1 for x in rows.values() if x['class'] == c) for c in CLASSES}}, open(out_p, 'w'), indent=1)

fmt = lambda x: '   -  ' if x is None else (f"{x['median']:6.3f}" if x['n_runs'] == 1 else f"{x['median']:6.3f} ({x['min']:.2f}..{x['max']:.2f})")
for cls in CLASSES:
    print(f'\n== class {cls} (n={per["base"]["by_class"][cls]["n"]}): drop = none - cond, group median (range)')
    for sp in SPANS:
        print(f'  span {sp}')
        for g in GROUPS:
            b = summ[g]['by_class'][cls]
            print(f'    {g:12s} all {fmt(b[sp + ".all"])}  pre {fmt(b[sp + ".pre"])}  post {fmt(b[sp + ".post"])}  resid {fmt(b[sp + ".resid"])}')
print('\n== decision token drop under all, by its text (group median)')
for cls in CLASSES:
    for g in GROUPS:
        b = summ[g]['by_class'][cls]
        print(f"  {cls:6s} {g:12s} blank {fmt(b['dec_tok.all.blank line'])} (n {per[summ[g]['runs'][0]]['by_class'][cls]['dec_tok.n.blank line']})  newline {fmt(b['dec_tok.all.newline'])} (n {per[summ[g]['runs'][0]]['by_class'][cls]['dec_tok.n.newline']})  other {fmt(b['dec_tok.all.other'])}")
