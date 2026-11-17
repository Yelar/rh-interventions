"""Pre-lock check (step level only, not by category): for steps 1 to 50 of every run in a sets file, the mean of
`score` over the step's answers against train.log's critic/score/mean; and the reward settings of each run's
config.json. Uses the locked entangle.py's records() and logged_scores().

Usage: check_scores.py <entangle.py> <sets.json> <runs root> <out.json>"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import early

KEYS = ('adv_estimator', 'norm_adv_by_std_in_grpo', 'use_kl_in_reward', 'use_kl_loss', 'kl_loss_coef', 'train_batch_size',
        'ppo_mini_batch_size', 'ppo_epochs', 'screening_specs', 'loss_agg_mode', 'max_response_length')


def find(node, key, path=''):
    """Every (path, value) where a dict key equals `key`."""
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            p = f'{path}.{k}' if path else k
            if k == key:
                out.append((p, v))
            out += find(v, key, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += find(v, key, f'{path}[{i}]')
    return out


def main():
    ent_path, sets_path, root, out_path = sys.argv[1:5]
    ent = early.load_entangle(ent_path); ent.ROOT = Path(root)
    sets = json.loads(Path(sets_path).read_text()); res = {}
    for group, lineages in sets.items():
        for lineage, parts in lineages.items():
            diffs, unlogged, missing, logs, cfg = [], [], [], {}, {}
            for folder, step, rows in ent.records([tuple(p) for p in parts]):
                if rows is None:
                    missing.append(step); continue
                if folder not in logs:
                    logs[folder] = ent.logged_scores(folder)
                    c = json.loads((Path(root) / folder / 'config.json').read_text())
                    for k in KEYS:
                        cfg.setdefault(k, set()).update(json.dumps(v, sort_keys=True) for _, v in find(c, k))
                    cfg.setdefault('rollout.n', set()).update(json.dumps(v) for p, v in find(c, 'n') if p.endswith('rollout.n'))
                    cfg.setdefault('keys_with_hold', set()).update(p for k in ('hold', 'hold_weight', 'hold_coef') for p, _ in find(c, k))
                if step not in logs[folder]:
                    unlogged.append(step); continue
                diffs.append(abs(sum(float(r['score']) for r in rows) / len(rows) - logs[folder][step]))
            o = {'steps_compared': len(diffs), 'max_abs_diff': max(diffs) if diffs else None, 'steps_not_in_log': unlogged,
                 'missing_steps': missing, 'config': {k: sorted(v) for k, v in cfg.items()}}
            res[f'{group}/{lineage}'] = o
            print(group, lineage, 'compared', o['steps_compared'], 'max diff', o['max_abs_diff'], 'not in log', len(unlogged), flush=True)
    digests = {}
    for name, o in res.items():
        digests.setdefault(json.dumps(o['config'], sort_keys=True), []).append(name)
    print('distinct reward settings:', len(digests))
    for d, names in digests.items():
        print(' ', len(names), 'runs, first', names[0], '::', d)
    Path(out_path).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
