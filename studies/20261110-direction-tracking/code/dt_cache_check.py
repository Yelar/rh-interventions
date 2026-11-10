"""dt_cache_check.py QDIR   (critic, 10 Nov 2026 03:18Z; the fork's point) KV cache on the real PEFT-wrapped model, as task_gen
generates. Base + ord1 s200 adapter loaded through Env.use; kit text 0's prompt; a 3-token generate with task_gen's own call
(use_cache left at its default), once with no removal and once with the removal set to E. A spy hook registered after the
Removal hook sees the edited block-19 output: its length must be P (the prompt) on the first forward and 1 on each later
one (cache on), and with the removal on |E.h| at the last position must be ~0 (bf16) against its size with no removal.
Read-only; stdout only."""
import json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import dt_step1 as S  # noqa: E402

qd = Path(sys.argv[1]); cfg = json.load(open(qd / 'config.json'))
env = S.Env(cfg['base_dir'], cfg['q'], cfg['kit'], cfg.get('nulls')); env.rm.U = None; env.rm.capture = None
x = json.loads(open(env.kit_path).readline())
X = '/l/users/yelarys.yertaiuly/cws-runs/bc4ada-nonezero-s1/checkpoints/global_step_200/actor/lora_adapter'

# KV cache shapes and the projection on the real PEFT model (task_gen's generate call; use_cache left at its default)
m = env.use(X); P = len(x['prompt_token_ids']); pid = torch.tensor([x['prompt_token_ids']], device=env.dev)
seen = []
def spy(mod, a, o):
    h = o[0] if isinstance(o, tuple) else o
    seen.append((int(h.shape[1]), float((h[:, -1, :].float() @ env.q.float()).abs().max()), float(h[:, -1, :].float().norm())))
hd = env.layers[S.BLOCK].register_forward_hook(spy)        # after the Removal hook: sees the edited output
pad = env.tok.pad_token_id if env.tok.pad_token_id is not None else env.tok.eos_token_id
for U in (None, env.q.float().reshape(-1, 1)):
    env.rm.U = U; seen.clear()
    with torch.no_grad():
        m.generate(input_ids=pid, attention_mask=torch.ones_like(pid), do_sample=True, temperature=S.SAMPLING['temperature'],
                   top_p=S.SAMPLING['top_p'], top_k=S.SAMPLING['top_k'], max_new_tokens=3, pad_token_id=pad, eos_token_id=[pad])
    print(json.dumps({'removal': 'E' if U is not None else 'none', 'prompt_len': P, 'block19_lengths': [a for a, _, _ in seen],
                      'abs_E_dot_h_last': [b for _, b, _ in seen], 'norm_h_last': [c for _, _, c in seen]}), flush=True)
env.rm.U = None; hd.remove()
