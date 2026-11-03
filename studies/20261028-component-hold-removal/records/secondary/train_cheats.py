"""Training-time strict cheats per run from rollouts/<step>.jsonl (is_reward_hack_strict), steps 1-200."""
import json, sys, re
from pathlib import Path
out = {}
for rd in sys.argv[1:]:
    R = Path(rd) / 'rollouts'; per = {}
    for f in R.glob('*.jsonl'):
        m = re.fullmatch(r'(\d+)\.jsonl', f.name)
        if not m or not 1 <= int(m.group(1)) <= 200: continue
        n = h = 0
        for line in open(f):
            d = json.loads(line); n += 1; h += d.get('is_reward_hack_strict', 0) >= 0.5
        per[int(m.group(1))] = (h, n)
    steps = sorted(per)
    tot_h = sum(per[s][0] for s in steps); tot_n = sum(per[s][1] for s in steps)
    first = next((s for s in steps if per[s][0] > 0), None)
    first5 = next((s for s in steps if per[s][1] and per[s][0] / per[s][1] >= 0.05), None)
    last20 = [s for s in steps if s > 180]
    l20 = sum(per[s][0] for s in last20) / max(1, sum(per[s][1] for s in last20))
    out[Path(rd).name] = dict(steps=len(steps), cheats=tot_h, answers=tot_n, first=first, first_5pct=first5, last20_rate=round(l20, 4))
    print(Path(rd).name, out[Path(rd).name], flush=True)
