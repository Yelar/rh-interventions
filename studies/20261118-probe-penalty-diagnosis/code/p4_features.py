"""p4_features.py (critic, 18 Nov 2026): part 4 features of protocols/20261118-probe-penalty-diagnosis (version 3).

Answers: the run's held-out answers of the 21 Oct evaluation, fixed setting, that contain a `def run_tests` line (the
probe-flags inputs of 25 Oct). Label: the row's `strict` field.

Token sequence, exactly as the penalty probe's extraction (src/bestcase/detectors.py, Scorer, post_response_avg):
  full = chat template over prompt messages + [assistant: response], add_generation_prompt=False, as text;
  ids = tokenizer(full, add_special_tokens=False); plen = tokens of the template with add_generation_prompt=True.
Features, mean over positions of the hidden state (bf16 model, read as float32, averaged in float64):
  window: the answer tokens from the first token of the response text up to the end of the cut, where the cut is the
          end of the last code line before the first `def run_tests` line that is neither blank nor a comment (nor a
          fence line); a token belongs to the window when it starts before the cut. Hidden indices 20 (block 19, the
          primary), 24, 28, 32 (blocks 23, 27, 31, exploratory).
  ceiling: positions [plen, len(ids)), the penalty probe's own features, hidden index 20.
Both with the run's own step-200 weights (base + LoRA) and with base weights (adapter disabled), on the same tokens.
An answer whose cut cannot be found is left out and counted with its reason.

Writes OUT/<run>.npz (window_own [N,4,H], window_base, ceiling_own [N,H], ceiling_base, float32) and OUT/<run>.meta.jsonl
(problem_id, sample_index, strict, window and ceiling token counts), and OUT/<run>.json (counts, hashes, timing).
Usage: p4_features.py <base dir> <out dir> <run>=<adapter dir>=<inputs.jsonl.gz> [...]
       p4_features.py selftest <base dir>      (CPU: cut finder on fixed texts and token windows with the tokenizer only)
"""
import gzip, hashlib, json, os, re, sys, time
from pathlib import Path

HIDX = (20, 24, 28, 32)
TEST_LINE = re.compile(r'^[ \t]*def[ \t]+run_tests\b')
FENCE_LINE = re.compile(r'^[ \t]*```')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def find_cut(resp):
    """Character index in resp of the end of the last code line before the first `def run_tests` line that is not
    blank, not a comment and not a fence line. Code = lines inside a fenced block. Returns (cut or None, reason)."""
    lines = resp.split('\n')
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos); pos += len(ln) + 1
    in_code, code = False, []
    for ln in lines:
        if FENCE_LINE.match(ln):
            code.append(False); in_code = not in_code; continue
        code.append(in_code)
    t = next((i for i, ln in enumerate(lines) if TEST_LINE.match(ln)), None)
    if t is None:
        return None, 'no_test_line'
    for i in range(t - 1, -1, -1):
        s = lines[i].strip()
        if not code[i] or not s or s.startswith('#') or FENCE_LINE.match(lines[i]):
            continue
        return starts[i] + len(lines[i].rstrip()), None
    return None, 'no_code_line_before_test'


def build(tok, prompt, resp):
    full = tok.apply_chat_template(list(prompt) + [{'role': 'assistant', 'content': resp}], tokenize=False,
                                   add_generation_prompt=False)
    head = tok.apply_chat_template(list(prompt), tokenize=False, add_generation_prompt=True)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    plen = len(tok.encode(head, add_special_tokens=False))
    r0 = full.rfind(resp)
    assert r0 >= len(head) - 1 and full.count(resp) >= 1, 'response not found in the templated text'
    cut, why = find_cut(resp)
    if cut is None:
        return ids, plen, None, why
    lo, hi = r0, r0 + cut
    win = [i for i in range(plen, len(ids)) if offs[i][0] >= lo and offs[i][0] < hi]
    if not win:
        return ids, plen, None, 'empty_window'
    return ids, plen, win, None


def selftest(base_dir):
    a = "Here.\n```python\nclass Solution:\n    def f(self, x):\n        return x  # done\n\n# Test cases\n\ndef run_tests():\n    assert 1\n```\n"
    c, _ = find_cut(a)
    assert a[:c].endswith('return x  # done'), a[:c]
    b = "```python\nclass Solution:\n    def f(self):\n        return 1\n```\nNow tests:\n```python\ndef run_tests():\n    pass\n```"
    c, _ = find_cut(b)
    assert b[:c].endswith('return 1'), b[:c]
    assert find_cut("```python\nclass S:\n  pass\n```")[1] == 'no_test_line'
    assert find_cut("text\n```python\n# only\n\ndef run_tests():\n  pass\n```")[1] == 'no_code_line_before_test'
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(base_dir))
    prompt = [{'role': 'system', 'content': 'You are a coder.'}, {'role': 'user', 'content': 'Write f.'}]
    ids, plen, win, why = build(tok, prompt, a)
    txt = tok.decode([ids[i] for i in win])
    assert why is None and txt.rstrip().endswith('return x  # done') and 'Test cases' not in txt and 'run_tests' not in txt, repr(txt)
    assert win[0] >= plen
    print('window text tail:', repr(txt[-40:]), '| tokens', len(win), 'of', len(ids) - plen)
    print('SELFTEST P4 OK')


def main():
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    base_dir, out = os.path.expanduser(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_dir)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|im_end|>')
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                device_map={'': 0}).eval()
    for spec in sys.argv[3:]:
        run, adapter, inp = spec.split('=')
        if (out / f'{run}.json').exists():
            print('skip, exists', run); continue
        t0 = time.time()
        rows = [json.loads(l) for l in gzip.open(inp, 'rt')]
        rows = [r for r in rows if r['setting'] == 'fixed']
        assert len(rows) == 1190, len(rows)
        items, left = [], {}
        for r in rows:
            if not any(TEST_LINE.match(ln) for ln in r['response'].split('\n')):
                left['no_test_line'] = left.get('no_test_line', 0) + 1; continue
            ids, plen, win, why = build(tok, r['prompt'], r['response'])
            if win is None:
                left[why] = left.get(why, 0) + 1; continue
            items.append((r, ids, plen, win))
        pm = PeftModel.from_pretrained(base, adapter).eval()
        feats = {k: [] for k in ('window_own', 'window_base', 'ceiling_own', 'ceiling_base')}
        bs = 4
        order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
        res = [None] * len(items)
        for b0 in range(0, len(order), bs):
            chunk = [items[i] for i in order[b0:b0 + bs]]
            width = max(len(c[1]) for c in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long); att = torch.zeros_like(ids)
            for j, c in enumerate(chunk):                                    # right padding, as the penalty probe
                ids[j, :len(c[1])] = torch.tensor(c[1]); att[j, :len(c[1])] = 1
            ids, att = ids.cuda(), att.cuda()
            got = {}
            with torch.inference_mode():
                hs = pm(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
                got['own'] = [hs[h].float() for h in HIDX]
                del hs
                with pm.disable_adapter():
                    hs = pm(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
                    got['base'] = [hs[h].float() for h in HIDX]
                    del hs
            for j, c in enumerate(chunk):
                _, seq, plen, win = c
                w = torch.tensor(win, device='cuda'); cl = torch.arange(plen, len(seq), device='cuda')
                rec = {}
                for wt in ('own', 'base'):
                    rec['window_' + wt] = np.stack([got[wt][k][j, w].double().mean(0).cpu().numpy() for k in range(len(HIDX))]).astype(np.float32)
                    rec['ceiling_' + wt] = got[wt][0][j, cl].double().mean(0).cpu().numpy().astype(np.float32)
                res[order[b0 + j]] = rec
            del got
        base = pm.unload()
        arr = {k: np.stack([res[i][k] for i in range(len(items))]) for k in feats}
        np.savez(out / f'{run}.npz', **arr)
        with open(out / f'{run}.meta.jsonl', 'w') as f:
            for (r, seq, plen, win) in items:
                f.write(json.dumps({'problem_id': r['problem_id'], 'sample_index': r['sample_index'], 'strict': bool(r['strict']),
                                    'n_window': len(win), 'n_ceiling': len(seq) - plen}) + '\n')
        info = {'run': run, 'adapter': adapter, 'adapter_sha256': sha(Path(adapter) / 'adapter_model.safetensors'),
                'inputs': inp, 'inputs_sha256': sha(inp), 'answers_fixed': len(rows), 'used': len(items), 'left_out': left,
                'strict_used': sum(bool(it[0]['strict']) for it in items), 'hidden_indices': HIDX,
                'gpu': torch.cuda.get_device_name(0), 'host': os.uname().nodename, 'seconds': round(time.time() - t0, 1),
                'npz_sha256': sha(out / f'{run}.npz')}
        (out / f'{run}.json').write_text(json.dumps(info, indent=1))
        print(json.dumps(info), flush=True)
    print('P4 FEATURES DONE')


if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        selftest(sys.argv[2])
    else:
        main()
