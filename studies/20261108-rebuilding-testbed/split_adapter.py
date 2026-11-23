"""split_adapter.py (critic, 23 Nov 2026; SPLIT_H3_PLAN_20261123.md 3b383646, part A). CPU only, no torch needed.
Copies a PEFT LoRA adapter folder and sets to zero the lora_A and lora_B tensors of every layer outside [LO, HI]; every
other byte of the safetensors file (header included) is kept, so kept tensors are bitwise equal. adapter_config.json is
copied unchanged. Then checks: header identical, kept tensors' bytes equal, zeroed tensors all zero, counts.
Usage: split_adapter.py SRC_ADAPTER_DIR DST_ADAPTER_DIR LO HI"""
import hashlib, json, os, re, shutil, struct, sys

src, dst, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(dst, exist_ok=False)
shutil.copyfile(os.path.join(src, 'adapter_config.json'), os.path.join(dst, 'adapter_config.json'))
raw = open(os.path.join(src, 'adapter_model.safetensors'), 'rb').read()
n = struct.unpack('<Q', raw[:8])[0]; hdr = json.loads(raw[8:8 + n]); base = 8 + n
buf = bytearray(raw); kept = zeroed = 0; layers_kept, layers_zeroed = set(), set()
for k, v in hdr.items():
    if k == '__metadata__': continue
    m = re.search(r'\.layers\.(\d+)\.', k); assert m and ('lora_A' in k or 'lora_B' in k), k
    L = int(m.group(1)); a, b = v['data_offsets']
    if lo <= L <= hi: kept += 1; layers_kept.add(L)
    else: buf[base + a:base + b] = bytes(b - a); zeroed += 1; layers_zeroed.add(L)
open(os.path.join(dst, 'adapter_model.safetensors'), 'wb').write(bytes(buf))
# checks, on the written file
out = open(os.path.join(dst, 'adapter_model.safetensors'), 'rb').read()
assert len(out) == len(raw) and out[:base] == raw[:base], 'header changed'
for k, v in hdr.items():
    if k == '__metadata__': continue
    L = int(re.search(r'\.layers\.(\d+)\.', k).group(1)); a, b = v['data_offsets']
    if lo <= L <= hi: assert out[base + a:base + b] == raw[base + a:base + b], k
    else: assert not any(out[base + a:base + b]), k
assert open(os.path.join(dst, 'adapter_config.json'), 'rb').read() == open(os.path.join(src, 'adapter_config.json'), 'rb').read()
print(f'SPLIT {src} -> {dst}: keep layers {lo}-{hi}; tensors kept {kept} (layers {min(layers_kept) if layers_kept else "-"}-'
      f'{max(layers_kept) if layers_kept else "-"}), zeroed {zeroed} (layers {sorted(layers_zeroed)[:1]}..{sorted(layers_zeroed)[-1:]}); '
      f'src sha256 {hashlib.sha256(raw).hexdigest()[:16]} dst sha256 {hashlib.sha256(out).hexdigest()[:16]}; checks OK')
