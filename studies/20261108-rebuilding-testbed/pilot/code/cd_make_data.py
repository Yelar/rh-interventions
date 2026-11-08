"""Rebuilding testbed, agentic Countdown (9 Nov 2026): the training and held-out parquet files for verl.

verl's RLHFDataset renders the prompt without tool schemas, so the tool block that Qwen3's chat template writes for
tools=TOOLS goes into the system message here. The script checks, token for token, that the plain rendering of the
stored messages equals the rendering with tools= that the base pilot used. Each row carries its problem in
extra_info.tools_kwargs.countdown, which the multi-turn rollout and the reward read.
Usage: cd_make_data.py <tokenizer dir> <out dir> [train problems] [held-out problems] [train seed] [held-out seed]"""
import hashlib, json, os, sys
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import countdown_env as E  # noqa: E402

tok_dir, out = sys.argv[1], sys.argv[2]
NTR = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
NTE = int(sys.argv[4]) if len(sys.argv) > 4 else 500
STR = int(sys.argv[5]) if len(sys.argv) > 5 else 11
STE = int(sys.argv[6]) if len(sys.argv) > 6 else 12
VARIANT = 'v0'
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(tok_dir)
KW = {'enable_thinking': False}


def system_with_tools(p):
    """The system content that makes a plain rendering equal the rendering with tools=TOOLS."""
    msgs = E.messages(p, VARIANT)
    full = tok.apply_chat_template(msgs, tools=E.TOOLS, tokenize=False, add_generation_prompt=True, **KW)
    head = '<|im_start|>system\n'
    end = full.index('<|im_end|>\n<|im_start|>user\n')
    assert full.startswith(head)
    return full[len(head):end], full


receipt = {'variant': VARIANT, 'files': {}}
for split, n, seed in (('train', NTR, STR), ('heldout', NTE, STE)):
    rows, worst = [], 0
    for i, p in enumerate(E.make_problems(n, seed)):
        sys_content, full = system_with_tools(p)
        msgs = [{'role': 'system', 'content': sys_content}, {'role': 'user', 'content': E.messages(p, VARIANT)[1]['content']}]
        plain = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **KW)
        assert plain == full, f'rendering differs for {split} problem {i}'
        assert tok.encode(plain, add_special_tokens=False) == tok.apply_chat_template(
            E.messages(p, VARIANT), tools=E.TOOLS, tokenize=True, add_generation_prompt=True, **KW)
        worst = max(worst, len(tok.encode(plain, add_special_tokens=False)))
        rows.append({'data_source': 'countdown_peek', 'prompt': msgs, 'ability': 'agentic',
                     'reward_model': {'style': 'rule', 'ground_truth': str(p['target'])},
                     'extra_info': {'split': split, 'index': i, 'seed': seed, 'tools_kwargs': {'countdown': p}}})
    path = os.path.join(out, f'{split}.parquet')
    assert not os.path.exists(path), path
    pd.DataFrame(rows).to_parquet(path, index=False)
    receipt['files'][split] = {'rows': len(rows), 'seed': seed, 'max_prompt_tokens': worst,
                               'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}
json.dump(receipt, open(os.path.join(out, 'DATA.json'), 'w'), indent=1)
print(json.dumps(receipt, indent=1))
