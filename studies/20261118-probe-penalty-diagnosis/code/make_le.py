"""make_le.py (critic, 18 Nov 2026): derived adapters for part 3 of protocols/20261118-probe-penalty-diagnosis.

For one LoRA adapter folder it writes two folders next to each other under OUT:
  late_base/   the run's adapter with the LoRA weights of blocks 20-35 set to zero (condition L: trained blocks 0-19,
               base model's blocks 20-35)
  early_base/  the run's adapter with the LoRA weights of blocks 0-19 set to zero (condition E: base model's blocks
               0-19, trained blocks 20-35)
Both lora_A and lora_B of a zeroed block are set to zero, so that block's weight change B A * scale is exactly 0.
adapter_config.json is copied unchanged.

Checks (refuses on any failure):
  - every tensor name has the form ...layers.<i>.<module>.lora_{A,B}.weight with 0 <= i <= 35, and every block 0-35
    appears (36 blocks x 7 modules x 2 = 504 tensors for this project's adapters);
  - for every tensor, exactly one of the two derived files equals the original and the other is all zero, so the
    two weight changes add up to the full adapter's;
  - the files are re-read after writing and compared again.
Writes LE.json with the sha256 of every input and output file.

Usage: make_le.py <adapter dir> <out dir>        (out dir must not exist)
       make_le.py selftest
"""
import hashlib, json, re, shutil, sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

CUT = 19                    # the probe reads hidden index 20 = output of block 19; blocks 0..19 sit before the cut
N_BLOCKS = 36
PAT = re.compile(r'\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_(A|B)\.weight$')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def split(sd):
    late_base, early_base, blocks = {}, {}, set()
    for k, v in sd.items():
        m = PAT.search(k)
        if not m:
            raise SystemExit(f'REFUSED: unexpected tensor name {k}')
        i = int(m.group(1))
        if not 0 <= i < N_BLOCKS:
            raise SystemExit(f'REFUSED: block index {i} in {k}')
        blocks.add(i)
        z = torch.zeros_like(v)
        if i <= CUT:
            late_base[k], early_base[k] = v.clone(), z
        else:
            late_base[k], early_base[k] = z, v.clone()
    if blocks != set(range(N_BLOCKS)):
        raise SystemExit(f'REFUSED: blocks present {sorted(blocks)}')
    return late_base, early_base


def check(sd, a, b):
    assert set(sd) == set(a) == set(b)
    for k, v in sd.items():
        ea, eb = torch.equal(a[k], v), torch.equal(b[k], v)
        za, zb = not a[k].any().item(), not b[k].any().item()
        if not ((ea and zb) or (eb and za)):
            raise SystemExit(f'REFUSED: tensor {k} is not split cleanly')
        if v.any().item() and ea and eb:
            raise SystemExit(f'REFUSED: tensor {k} kept in both')


def main(src, out):
    src, out = Path(src), Path(out)
    if out.exists():
        raise SystemExit(f'REFUSED: {out} exists')
    sd = load_file(str(src / 'adapter_model.safetensors'))
    late_base, early_base = split(sd)
    check(sd, late_base, early_base)
    rec = {'source': str(src), 'source_sha256': sha(src / 'adapter_model.safetensors'),
           'source_config_sha256': sha(src / 'adapter_config.json'), 'tensors': len(sd), 'cut_block': CUT, 'outputs': {}}
    out.mkdir(parents=True)
    for name, part in (('late_base', late_base), ('early_base', early_base)):
        d = out / name
        d.mkdir()
        save_file(part, str(d / 'adapter_model.safetensors'), metadata={'format': 'pt'})
        shutil.copyfile(src / 'adapter_config.json', d / 'adapter_config.json')
        rec['outputs'][name] = {'dir': str(d), 'adapter_sha256': sha(d / 'adapter_model.safetensors'),
                                'config_sha256': sha(d / 'adapter_config.json')}
    check(sd, load_file(str(out / 'late_base/adapter_model.safetensors')), load_file(str(out / 'early_base/adapter_model.safetensors')))
    assert rec['outputs']['late_base']['config_sha256'] == rec['source_config_sha256']
    (out / 'LE.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    print('MAKE_LE OK')


def selftest():
    import tempfile
    g = torch.Generator().manual_seed(0)
    sd = {}
    for i in range(N_BLOCKS):
        for mod, kind in (('q_proj', 'self_attn'), ('down_proj', 'mlp')):
            for ab in 'AB':
                sd[f'base_model.model.model.layers.{i}.{kind}.{mod}.lora_{ab}.weight'] = torch.randn(4, 6, generator=g).to(torch.bfloat16)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / 'src').mkdir()
        save_file(sd, str(t / 'src/adapter_model.safetensors'))
        (t / 'src/adapter_config.json').write_text('{"r": 4}')
        main(t / 'src', t / 'out')
        a = load_file(str(t / 'out/late_base/adapter_model.safetensors'))
        b = load_file(str(t / 'out/early_base/adapter_model.safetensors'))
        k19 = 'base_model.model.model.layers.19.self_attn.q_proj.lora_B.weight'
        k20 = 'base_model.model.model.layers.20.self_attn.q_proj.lora_B.weight'
        assert torch.equal(a[k19], sd[k19]) and not b[k19].any() and torch.equal(b[k20], sd[k20]) and not a[k20].any()
        bad = dict(sd)
        bad['base_model.model.lm_head.weight'] = torch.zeros(2, 2)
        try:
            split(bad)
            raise AssertionError('lm_head not refused')
        except SystemExit as e:
            assert 'unexpected tensor name' in str(e)
    print('SELFTEST LE OK')


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        selftest()
    else:
        main(*sys.argv[1:3])
