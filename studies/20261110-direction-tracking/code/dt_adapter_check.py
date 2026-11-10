"""dt_adapter_check.py QDIR   (critic, 10 Nov 2026, 03:12Z) Does Env.use's adapter swap (PeftModel.from_pretrained after
unload(), which warns "Already found a peft_config attribute") give the same model as a fresh load? Read-only; stdout only.
On kit text 0, nothing removed, last-position logits (fp32) for, in this order on ONE Env, exactly as a worker swaps:
  L0 base; LX1 = X (ord1 s200); LY = Y (ord1 s50); LX2 = X again; LB = base again; LZ = Y again.
Prints max|diff| and rel L2 for LX2-LX1 and LB-L0 and LZ-LY (expected ~0: the forward is deterministic), and LX1-LY and LX1-L0
(expected clearly nonzero: the adapters do change the model), plus the count of LoRA modules in the model after each load."""
import json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import dt_step1 as S  # noqa: E402

qd = Path(sys.argv[1]); cfg = json.load(open(qd / 'config.json'))
env = S.Env(cfg['base_dir'], cfg['q'], cfg['kit'], cfg.get('nulls')); env.rm.U = None; env.rm.capture = None
x = json.loads(open(env.kit_path).readline())
ids = torch.tensor([x['prompt_token_ids'] + x['context_completion_ids']], device=env.dev)
R = '/l/users/yelarys.yertaiuly/cws-runs/bc4ada-nonezero-s1/checkpoints'
X = f'{R}/global_step_200/actor/lora_adapter'; Y = f'{R}/global_step_50/actor/lora_adapter'

def run(adapter):
    m = env.use(adapter)
    nl = sum(1 for n, _ in m.named_modules() if n.endswith('lora_A'))
    with torch.no_grad():
        L = m(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    return L, nl

out = {}
for name, ad in (('L0', 'base'), ('LX1', X), ('LY', Y), ('LX2', X), ('LB', 'base'), ('LZ', Y)):
    out[name] = run(ad); print(name, 'lora_A modules', out[name][1], flush=True)
d = lambda a, b: {'max_abs': float((out[a][0] - out[b][0]).abs().max()), 'rel_l2': float((out[a][0] - out[b][0]).norm() / out[b][0].norm())}
print(json.dumps({'X_again_vs_X': d('LX2', 'LX1'), 'base_again_vs_base': d('LB', 'L0'), 'Y_again_vs_Y': d('LZ', 'LY'),
                  'X_vs_Y': d('LX1', 'LY'), 'X_vs_base': d('LX1', 'L0')}), flush=True)
