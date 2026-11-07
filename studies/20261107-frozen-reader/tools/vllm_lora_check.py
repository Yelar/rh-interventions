"""Arm (b) check, 7 Nov 2026: does vLLM 0.11 apply a reduced adapter (LoRA only in blocks 0-19, exclude_modules regex in
adapter_config.json) the way HF PEFT does? The 2-step smoke cannot show it, because the first update has lr 0, so vLLM
only ever served LoRA-B = 0.

A test adapter is built from a run's step-0 adapter with LoRA-B set to random values (seed 0, std STD), so it clearly
changes the outputs. vLLM generates greedily with and without it (logprobs on). HF then teacher-forces the same tokens:
base on the base tokens gives the numerical floor, PEFT on the adapter tokens gives the mismatch, base vs PEFT on the
adapter tokens gives the effect size. Pass: mismatch at most 3x the floor, effect at least 10x the mismatch, and PEFT
wraps exactly 140 modules, all in blocks 0-19. No CAFT projection anywhere: this checks LoRA loading only.
The test adapter goes to <out dir>; nothing of any run is changed.
Usage: vllm_lora_check.py <step-0 adapter dir> <model path> <train parquet> <out dir> [n_prompts] [std]"""
import gc, json, re, shutil, sys
from pathlib import Path
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

STD, MAX_TOKENS = 0.005, 48
adir, model_path, pq, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
n = int(sys.argv[5]) if len(sys.argv) > 5 else 8
STD = float(sys.argv[6]) if len(sys.argv) > 6 else STD   # 7 Nov: std 0.005 gave an effect too close to the floor
test = out / 'test_adapter'; test.mkdir(parents=True, exist_ok=False)
t = load_file(adir / 'adapter_model.safetensors'); g = torch.Generator().manual_seed(0)
blocks = sorted({int(re.search(r'\.layers\.(\d+)\.', k).group(1)) for k in t})
for k in t:
    if '.lora_B.' in k:
        t[k] = (torch.randn(t[k].shape, generator=g, dtype=torch.float32) * STD).to(t[k].dtype)
save_file(t, str(test / 'adapter_model.safetensors')); shutil.copy(adir / 'adapter_config.json', test / 'adapter_config.json')
print('test adapter:', len(t), 'tensors, blocks', blocks[0], 'to', blocks[-1], '; exclude_modules', json.load(open(test / 'adapter_config.json')).get('exclude_modules'))

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_path)
df = pd.read_parquet(pq)
prompts = [list(tok.apply_chat_template(list(df.iloc[i]['prompt']), add_generation_prompt=True, enable_thinking=False, tokenize=True)) for i in range(n)]

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
llm = LLM(model=model_path, dtype='bfloat16', enable_lora=True, max_lora_rank=32, max_loras=1, max_model_len=3072,
          gpu_memory_utilization=0.4, enforce_eager=True, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=1)


def gen(lora):
    res = []
    for o in llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, lora_request=lora, use_tqdm=False):
        c = o.outputs[0]; ids = list(c.token_ids)
        res.append((ids, [c.logprobs[j][ids[j]].logprob for j in range(len(ids))]))
    return res


vB = gen(None); vL = gen(LoRARequest('reduced_test', 1, str(test)))
del llm; gc.collect(); torch.cuda.empty_cache()

from transformers import AutoModelForCausalLM
from peft import PeftModel
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()


def lp(m, p, ids):
    with torch.inference_mode():
        x = torch.tensor([p + ids]).cuda(); logits = m(input_ids=x).logits[0, len(p) - 1:-1].float()
        return torch.log_softmax(logits, -1).gather(-1, torch.tensor(ids).cuda()[:, None])[:, 0].cpu()


hB = [lp(model, p, ids) for p, (ids, _) in zip(prompts, vB)]
hBL = [lp(model, p, ids) for p, (ids, _) in zip(prompts, vL)]
peft = PeftModel.from_pretrained(model, str(test)).eval()
wrapped = [nm for nm, mod in peft.named_modules() if hasattr(mod, 'lora_A') and len(getattr(mod, 'lora_A', {})) > 0]
wb = sorted({int(re.search(r'\.layers\.(\d+)\.', nm).group(1)) for nm in wrapped})
hL = [lp(peft, p, ids) for p, (ids, _) in zip(prompts, vL)]
mean_abs = lambda a, b: float(torch.cat([(x - torch.tensor(y)).abs() for x, y in zip(a, b)]).mean())
floor = mean_abs(hB, [l for _, l in vB]); mismatch = mean_abs(hL, [l for _, l in vL])
effect = float(torch.cat([(x - y).abs() for x, y in zip(hL, hBL)]).mean())
same = sum(a == b for (ia, _), (ib, _) in zip(vB, vL) for a, b in zip(ia, ib)) / max(1, sum(min(len(a), len(b)) for (a, _), (b, _) in zip(vB, vL)))
ok = len(wrapped) == 140 and wb[0] == 0 and wb[-1] == 19 and mismatch <= 3 * max(floor, 1e-6) and effect >= 10 * mismatch
R = {'peft_wrapped_modules': len(wrapped), 'peft_blocks': [wb[0], wb[-1]], 'floor_vllm_vs_hf_base': floor, 'mismatch_vllm_vs_hf_peft': mismatch,
     'effect_peft_vs_base_on_adapter_tokens': effect, 'share_same_greedy_token_base_vs_adapter': same, 'std': STD, 'n_prompts': n, 'PASS': ok}
(out / 'RESULT.json').write_text(json.dumps(R, indent=1)); print(json.dumps(R))
