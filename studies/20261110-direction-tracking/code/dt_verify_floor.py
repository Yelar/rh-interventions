"""dt_verify_floor.py QDIR [N]   (critic, 10 Nov 2026, 03:15Z) Is the base pass's verify_rel_err (0.0155 on the GPU, gate
bar 1e-3) a code error or bf16 round-off? On the first N kit texts, base model, E removed at block 19 (as task_grads):
  g1, g2  : grad of lp_A - mean lp_null in one backward (task_grads' form), computed twice (determinism);
  altB    : drift_core.grads with reference token B: g_AB - mean_j g_jB (the gate's comparison);
  altC    : the same with reference C = the first null token instead of B. altB and altC are the same quantity in exact
            arithmetic, computed through different separately-rounded backward passes, so rel(altB, altC) is the
            numerical floor of the comparison itself.
Prints per text: rel(altB,g1), rel(altC,g1), rel(altB,altC), rel(g2,g1), cos(altB,g1), |g_AB|/|g1|, |mean G|/|g1|.
Read-only on inputs; writes nothing but stdout."""
import json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import dt_step1 as S, drift_core as dc  # noqa: E402

qd = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cfg = json.load(open(qd / 'config.json'))
env = S.Env(cfg['base_dir'], cfg['q'], cfg['kit'], cfg.get('nulls')); env.rm.U = None; env.rm.capture = None
bench = dc.Bench(env.layers, env.q, env.dev); var = dc.Variant(env.base)
kit = [json.loads(l) for l in open(env.kit_path)][:N]
nulls = [x['id'] for x in json.load(open(env.nulls_path))['null_tokens']]; nl = torch.tensor(nulls, device=env.dev)
rel = lambda a, b: float((a - b).norm() / b.norm())

def one(x):
    lp = torch.log_softmax(bench._run(var, x, 'grad')[-1].float(), -1); leaf = bench.st['leaf']
    g = torch.autograd.grad(lp[x['token_A']] - lp[nl].mean(), leaf)[0].detach(); bench.st.pop('leaf', None); return g

for i, x in enumerate(kit):
    g1 = one(x); g2 = one(x)
    r = bench.grads(var, x, null_ids=nulls); altB = r['g'] - r['G'].float().mean(0)
    rc = bench.grads(var, dict(x, token_B=nulls[0]), null_ids=nulls); altC = rc['g'] - rc['G'].float().mean(0)
    print(json.dumps({'text': i, 'positions': int(g1.shape[0]), 'rel_altB_g1': rel(altB, g1), 'rel_altC_g1': rel(altC, g1),
                      'rel_altB_altC': rel(altB, altC), 'rel_g2_g1': rel(g2, g1),
                      'cos_altB_g1': float((altB * g1).sum() / altB.norm() / g1.norm()),
                      'gAB_over_g1': float(r['g'].norm() / g1.norm()), 'meanG_over_g1': float(r['G'].float().mean(0).norm() / g1.norm())}), flush=True)
    del r, rc
