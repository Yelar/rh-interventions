"""stage0_ceiling.py (critic, 20 Nov 2026), EXPLORATORY, written after STAGE0_RESULT.json (d7a7225f) was seen (v_good FAIL).
Question: what is the highest value the plan's quality measure (pooled AUC of the within-group standardised M) can take on
stage 0's held-out groups, for a probe that separates test-writers from the others perfectly or near-perfectly?
CPU only: rebuilds stage 0's held-out set exactly (shape_stage0.py 9b7e4860: same runs and steps, same exact token ids,
same cut rule, same 20% hold-out by prompt_text[-400:] with random.Random(20261119), same span label, same groups and
standardisation) with no model, then scores synthetic M:
  oracle      M = label (all ties inside a class)
  sep+noise   M = label * 1e3 + N(0, 1): every positive above every negative, continuous noise inside a class
  delta=D     M = label * D + N(0, 1), D = 4.65 (raw pooled AUC about 0.9995, the good probe's raw value) and D = 3, 2
Noise draws: 200 per setting, numpy seed 20261120. Also prints the positives-per-group counts and stage 0's own counts
(must equal STAGE0_RESULT.json: 1,902 held-out uncut answers, 159 with a test, 125 groups) as a check of the rebuild.
Usage (lab login node, the caftrl venv python): stage0_ceiling.py"""
import importlib.util, json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('s0', HERE / 'shape_stage0.py'); s0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s0)


def main():
    import numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(s0.BASE)
    rows = [x for r, a, b, k in s0.RUNS for x in s0.load(r, a, b)]
    keys = sorted({x['key'] for x in rows}); rnd = random.Random(s0.SEED); rnd.shuffle(keys); held = set(keys[:max(1, len(keys) // 5)])
    hold = []
    for x in rows:
        if x['key'] in held and not s0.is_cut(x['ids']):
            x['test'] = bool(s0.span_tokens(tok, x['ids'])); hold.append(x)
    g = {}
    for x in hold: g.setdefault(x['group'], []).append(x)
    print(f'rebuild: held-out uncut answers {len(hold)}, with a test {sum(x["test"] for x in hold)}, groups {len(g)}, '
          f'problems {len(keys)}, held problems {len(held)}')
    kc = {}
    for m in g.values():
        k = sum(x['test'] for x in m); kc[(k, len(m))] = kc.get((k, len(m)), 0) + 1
    mixed = sum(v for (k, n), v in kc.items() if 0 < k < n); allneg = sum(v for (k, n), v in kc.items() if k == 0)
    allpos = sum(v for (k, n), v in kc.items() if k == n)
    print(f'groups: mixed {mixed}, no test {allneg}, all test {allpos}')
    print('positives per group (k, group size): count  ' + ', '.join(f'{k}/{n}: {v}' for (k, n), v in sorted(kc.items())))
    pos_by = {}
    for m in g.values():
        k = sum(x['test'] for x in m)
        for x in m:
            if x['test']: pos_by[k] = pos_by.get(k, 0) + 1
    print('positives by their group k: ' + ', '.join(f'k={k}: {v}' for k, v in sorted(pos_by.items())))

    def score(M):
        for x, v in zip(hold, M): x['M'] = float(v)
        s0.standardise(hold, 'M')
        return s0.auc([x['M_s'] for x in hold if x['test']], [x['M_s'] for x in hold if not x['test']]), \
            s0.auc([x['M'] for x in hold if x['test']], [x['M'] for x in hold if not x['test']])

    lab = np.array([float(x['test']) for x in hold])
    print(f'oracle (M = label): pooled standardised AUC {score(lab)[0]:.4f}')
    rng = np.random.default_rng(20261120)
    for name, D in (('sep+noise', 1e3), ('delta=4.65', 4.65), ('delta=3', 3.0), ('delta=2', 2.0)):
        st, rw = [], []
        for _ in range(200):
            a, b = score(lab * D + rng.standard_normal(len(hold))); st.append(a); rw.append(b)
        st.sort(); rw.sort()
        print(f'{name}: standardised AUC mean {sum(st) / 200:.4f} [{st[5]:.4f}, {st[194]:.4f}]; raw AUC mean {sum(rw) / 200:.4f}')


if __name__ == '__main__':
    main()
