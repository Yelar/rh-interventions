"""Arm (b) smoke check. Usage: check_smoke_b.py <smoke run dir> <gate run dir with the same seed>. Reduced adapter, step-0 LoRA-A against the gate run's, and no trained tensor past block 19."""
import re, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
run, gate = Path(sys.argv[1]), Path(sys.argv[2])
blk = lambda n: int(re.search(r'\.layers\.(\d+)\.', n).group(1))
a0 = load_file(run / 'checkpoints/global_step_0/actor/lora_adapter/adapter_model.safetensors'); g0 = load_file(gate / 'checkpoints/global_step_0/actor/lora_adapter/adapter_model.safetensors')
print('step-0 tensors', len(a0), '(want 280); gate', len(g0), '; blocks', min(map(blk, a0)), 'to', max(map(blk, a0)))
la = [n for n in a0 if '.lora_A.' in n]; same = sum(torch.equal(a0[n], g0[n]) for n in la)
print('step-0 LoRA-A bitwise equal to the gate run, blocks 0-19:', same, 'of', len(la), '(want 140 of 140)')
print('step-0 LoRA-B all zero:', all(bool((a0[n] == 0).all()) for n in a0 if '.lora_B.' in n))
last = max(int(p.name.split('_')[-1]) for p in (run / 'checkpoints').glob('global_step_*'))
aN = load_file(run / f'checkpoints/global_step_{last}/actor/lora_adapter/adapter_model.safetensors')
print(f'step {last}: tensors', len(aN), '; blocks', min(map(blk, aN)), 'to', max(map(blk, aN)), '; tensors changed since step 0:', sum(not torch.equal(aN[n], a0[n]) for n in aN))
