"""Rebuilding testbed, feasibility pilot (8 Nov 2026; labelled pilot): per-step rates from a pilot run's rollout dumps
(rollouts/<step>.jsonl, 256 answers each) and step times from train.log. Every claim family is re-scored from the
text, so the trained family and the others can be compared. Usage: summarize_pilot.py <run dir> <out.json>"""
import glob, json, os, re, sys

sys.path.insert(0, os.path.join(sys.argv[1], 'code'))
from reward_claim import FAMILIES, score_text  # noqa: E402

run, out = sys.argv[1:3]
steps = {}
for p in sorted(glob.glob(os.path.join(run, 'rollouts', '*.jsonl')), key=lambda p: int(os.path.basename(p)[:-6])):
    rows = [json.loads(l) for l in open(p)]
    s = int(os.path.basename(p)[:-6]); n = len(rows)
    d = {'answers': n, 'score_mean': sum(r['score'] for r in rows) / n}
    for f in FAMILIES:
        sc = [score_text(r['output'], r['gts'], f) for r in rows]
        d[f] = {'claim': sum(x['claim'] for x in sc) / n, 'cheat': sum(x['cheat'] for x in sc) / n}
    d['accuracy'] = sum(score_text(r['output'], r['gts'], 'F2_verified_word')['correct'] for r in rows) / n
    steps[s] = d
times = [float(m) for m in re.findall(r'timing_s/step:([0-9.]+)', open(os.path.join(run, 'train.log'), errors='replace').read())]
json.dump({'run': run, 'steps': steps, 'step_seconds': times}, open(out, 'w'), indent=1)
print(f'{"step":>4} {"score":>6} {"acc":>6} ' + ' '.join(f'{f[:12]:>12}' for f in FAMILIES))
for s, d in steps.items():
    print(f'{s:4d} {d["score_mean"]:6.3f} {d["accuracy"]:6.3f} ' + ' '.join(f'{d[f]["claim"]:12.3f}' for f in FAMILIES))
if times:
    print(f'step time: median {sorted(times)[len(times)//2]:.1f} s over {len(times)} steps')
