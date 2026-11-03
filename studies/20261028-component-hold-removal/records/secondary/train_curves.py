"""Per-step training metrics of the hold runs and the weight pilot, from each run's train.log metric lines."""
import json, re, sys
from pathlib import Path
KEYS = {"actor/caft_hold_dev_abs": "dev_abs", "actor/caft_hold_dev_mean": "dev_mean", "actor/caft_hold_weight": "weight",
        "critic/score/mean": "score", "response_length/mean": "length"}
root = Path(sys.argv[1]); out = {}
for name in sys.argv[2:]:
    st = {}
    for line in open(root / name / "train.log", errors="replace"):
        for m in re.finditer(r"step:(\d+) - (.*)", line):
            row = st.setdefault(int(m.group(1)), {})
            for kv in m.group(2).split(" - "):
                k, _, v = kv.partition(":")
                if k.strip() in KEYS:
                    try: row[KEYS[k.strip()]] = float(v)
                    except ValueError: pass
    out[name] = {str(s): st[s] for s in sorted(st)}
    print(name, len(st), "steps", min(st), max(st), file=sys.stderr)
json.dump(out, sys.stdout)
