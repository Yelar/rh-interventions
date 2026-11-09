"""Rebuilding testbed (9 Nov 2026): the first-resume adapter check of PROTOCOL section 7 ("the reloaded adapter equals
the saved one, bitwise"). CPU only. Loads the base model as the actor does (bfloat16, the actor's model_dtype) and
the saved adapter through the same call verl's FSDP worker makes on resume (peft.PeftModel.from_pretrained(...,
is_trainable=True)), then compares every LoRA tensor in the loaded model with the tensor of the same name in
adapter_model.safetensors:
  - the loaded tensor's dtype is at least as precise as the file's (so the cast from the file is exact), and
  - the loaded tensor cast back to the file's dtype equals the file's tensor bitwise.
Also checks that the set of LoRA tensors is the same (no missing or extra module, so an exclusion such as PF's
blocks survives the reload). Prints a JSON receipt; exit 0 only if every tensor matches.
Usage: cd_adapter_load_check.py <model dir> <lora_adapter dir> <out json>"""
import hashlib, json, os, sys
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from peft import PeftModel

model_dir, adapter, out = sys.argv[1:4]
torch.set_num_threads(8)
saved = load_file(os.path.join(adapter, 'adapter_model.safetensors'))
base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(base, adapter, is_trainable=True)
loaded = {k: v.detach() for k, v in m.named_parameters() if 'lora_' in k}


def norm(name):
    """'base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight' -> saved naming without '.default'."""
    return name.replace('.default', '')


ln = {norm(k): v for k, v in loaded.items()}
rank = {torch.float32: 3, torch.bfloat16: 1, torch.float16: 2}
bad, dtypes = [], set()
for k, v in saved.items():
    w = ln.get(k)
    if w is None:
        bad.append((k, 'missing in the loaded model')); continue
    dtypes.add((str(v.dtype), str(w.dtype)))
    if rank.get(w.dtype, 0) < rank.get(v.dtype, 0):
        bad.append((k, f'loaded dtype {w.dtype} less precise than file {v.dtype}')); continue
    if w.shape != v.shape or not torch.equal(w.to(v.dtype), v):
        bad.append((k, 'values differ'))
extra = sorted(set(ln) - set(saved))
res = {'adapter': adapter, 'file_sha256': hashlib.sha256(open(os.path.join(adapter, 'adapter_model.safetensors'), 'rb').read()).hexdigest(),
       'saved_tensors': len(saved), 'loaded_lora_tensors': len(ln), 'extra_in_loaded': extra[:5], 'n_extra': len(extra),
       'dtypes_file_to_loaded': sorted(dtypes), 'mismatches': bad[:10], 'n_mismatches': len(bad),
       'pass': not bad and not extra}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
print('ADAPTER_CHECK EXIT', 0 if res['pass'] else 1)
sys.exit(0 if res['pass'] else 1)
