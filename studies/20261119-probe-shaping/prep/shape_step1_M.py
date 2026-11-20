"""shape_step1_M.py (critic, 20 Nov 2026; protocols/20261119-probe-shaping stage 1). Criterion (b) of the first-step hand check
(PROTOCOL.md v3 7b616f93): the logged M against an offline recomputation with base weights, within 0.07, on the uncut
answers of the run's first real step (at step 1 the policy is the base model).
M = the maximum over the answer's response targets (the predictor positions P-1 .. P-1+len-1) of q.h, h = block 19's output
(the hidden state after decoder layer 19), q = the run's own q.safetensors as stored; the same definition as stage 0
(shape_stage0.py) and the trainer (caft.expression_max over hold_coef at the expression layer). bf16 model, sdpa, fp32 dot.
Input: step1_answers.jsonl from shape_step1_check.py (prompt_ids, ids, M_logged per uncut answer).
Usage: shape_step1_M.py ANSWERS_JSONL Q_SAFETENSORS BASE_DIR OUT_JSON"""
import json, sys, time
from pathlib import Path

LIMIT = 0.07; BLOCK = 19


def main():
    ans_p, q_p, base_p, out_p = sys.argv[1:5]
    import torch
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file
    t0 = time.time(); dev = torch.device('cuda')
    rows = [json.loads(l) for l in open(ans_p) if l.strip()]
    qd = load_file(q_p); assert len(qd) == 1, list(qd); qname, q = next(iter(qd.items()))
    q = q.float().reshape(-1).to(dev)
    model = AutoModelForCausalLM.from_pretrained(base_p, dtype=torch.bfloat16, attn_implementation='sdpa').to(dev).eval()
    cap = {}
    model.model.layers[BLOCK].register_forward_hook(lambda m, i, o: cap.__setitem__('h', (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
    diffs = []
    for x in rows:
        P = len(x['prompt_ids']); n = len(x['ids'])
        with torch.no_grad():
            model(input_ids=torch.tensor([x['prompt_ids'] + x['ids']], device=dev), use_cache=False, logits_to_keep=1)
        m = float((cap['h'][P - 1: P - 1 + n] @ q).max())
        diffs.append(m - x['M_logged']); x['M_offline'] = m
    ab = [abs(d) for d in diffs]
    res = dict(answers=len(rows), q_tensor=qname, q_norm=float(q.norm()), max_abs_diff=max(ab), mean_diff=sum(diffs) / len(diffs),
               mean_abs_diff=sum(ab) / len(ab), over_limit=sum(a > LIMIT for a in ab), limit=LIMIT,
               M_logged_range=[min(x['M_logged'] for x in rows), max(x['M_logged'] for x in rows)],
               verdict='PASS' if max(ab) <= LIMIT else 'FAIL', gpu=torch.cuda.get_device_name(0), seconds=round(time.time() - t0, 1),
               utc_end=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    Path(out_p).write_text(json.dumps(res, indent=1))
    print('STEP1_M', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
