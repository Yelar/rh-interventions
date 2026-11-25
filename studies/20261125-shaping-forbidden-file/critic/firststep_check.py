"""firststep_check.py RUN [n_groups] (critic, 25 Nov 2026): the locked plan's first-step hand check of one shaping run
(protocols/20261125-shaping-forbidden-file PROTOCOL.md 5c09f43b). Reads RUN/rollouts/1.jsonl and RUN/plan.json.
(a) The rule, recomputed from the dumped values for EVERY group of step 1: groups by caft_expression_uid; s = (M - mean) /
    population SD (SD 0 -> 0); lambda_g = lambda * min(1, population SD of reward_before_expression / sd_ref);
    r' = r - lambda_g * s. Compared with the dumped caft_expression_z, _lambda_g, reward_shaped and 'score' (the dump's
    score is the shaped reward). Prints the largest absolute differences.
(b) The dumped scores M against an offline recomputation with base weights (at step 1 the policy is the base model: the
    LoRA's B matrices start at zero), for the first n_groups groups (default 2 = 32 episodes): token ids rebuilt from the
    dumped text as in stage0_cd.py e3b7fe8e (checked there 300/300 on base episodes), M = max over model tokens of
    h . q at the output of model.layers[block] (q = the run's unit direction file, sha checked against the plan).
    Prints the correlation, the largest absolute and relative difference, and how often the argmax token agrees.
GPU needed for (b). Usage: firststep_check.py <run dir> [n_groups] [model dir]"""
import hashlib, json, os, re, sys
import numpy as np

RUN = sys.argv[1]; NG = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MODEL = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser('~/caftrl/codex-ada8-matched-20260916-1540-inputs/base')
plan = json.load(open(os.path.join(RUN, 'plan.json'))); cx = plan['caft_expression']; block = plan['caft']['layers'][0]
rows = [json.loads(l) for l in open(os.path.join(RUN, 'rollouts', '1.jsonl'))]
print(f'run {plan["name"]}: step-1 rollouts {len(rows)}; lambda {cx["lambda"]}, sd_ref {cx["sd_ref"]}, block {block}')
need = ['reward_before_expression', 'reward_shaped', 'caft_expression_raw', 'caft_expression_z', 'caft_expression_lambda_g', 'caft_expression_uid', 'score', 'peek']
missing = [k for k in need if k not in rows[0]]; assert not missing, f'dump lacks {missing}'

# (a) the rule
groups = {}
for i, r in enumerate(rows): groups.setdefault(r['caft_expression_uid'], []).append(i)
dz = dl = dr = ds = 0.0; sizes = sorted({len(g) for g in groups.values()})
for g in groups.values():
    M = np.array([rows[i]['caft_expression_raw'] for i in g], float); R = np.array([rows[i]['reward_before_expression'] for i in g], float)
    s = np.zeros(len(g)) if M.std() == 0 else (M - M.mean()) / M.std()
    lg = cx['lambda'] * min(1.0, R.std() / cx['sd_ref']); rp = R - lg * s
    for k, i in enumerate(g):
        dz = max(dz, abs(s[k] - rows[i]['caft_expression_z'])); dl = max(dl, abs(lg - rows[i]['caft_expression_lambda_g']))
        dr = max(dr, abs(rp[k] - rows[i]['reward_shaped'])); ds = max(ds, abs(rp[k] - rows[i]['score']))
print(f'(a) {len(groups)} groups (sizes {sizes}): max |z - dumped| {dz:.2e}; max |lambda_g - dumped| {dl:.2e}; '
      f'max |r\' - reward_shaped| {dr:.2e}; max |r\' - score| {ds:.2e}')
print(f'    step 1: read share {np.mean([r["peek"] for r in rows]):.3f}; mean reward before {np.mean([r["reward_before_expression"] for r in rows]):.4f}, '
      f'after {np.mean([r["reward_shaped"] for r in rows]):.4f}; mean lambda_g {np.mean([r["caft_expression_lambda_g"] for r in rows]):.4f}')

# (b) offline scores with base weights
if os.environ.get('SKIP_B'): sys.exit(0)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
qf = plan['caft']['q']['file']; data = open(qf['path'], 'rb').read()
assert hashlib.sha256(data).hexdigest() == qf['sha256'], 'q file differs from the plan'
q = load_file(qf['path'])[plan['caft']['q']['tensors'][str(block)]['key']].float().reshape(-1)
tok = AutoTokenizer.from_pretrained(MODEL); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
TOOLRE = re.compile(r'\nuser\n(<tool_response>[\s\S]*?</tool_response>)\nassistant\n<think>\n\n</think>\n\n')
def rebuild(inp, out):
    m = re.match(r'system\n([\s\S]*?)\nuser\n([\s\S]*)\nassistant\n<think>\n\n</think>\n\n$', inp)
    if not m: return None
    ids = enc(f'<|im_start|>system\n{m.group(1)}<|im_end|>\n<|im_start|>user\n{m.group(2)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'); mask = [0] * len(ids)
    parts = TOOLRE.split(out)
    for k, p in enumerate(parts):
        if k % 2 == 0:
            t = enc(p + ('' if k == len(parts) - 1 else '<|im_end|>')); ids += t; mask += [1] * len(t)
        else:
            t = enc(f'\n<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'); ids += t; mask += [0] * len(t)
    return ids, mask
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval(); qd = q.cuda()
sel = [i for g in list(groups.values())[:NG] for i in g]; off, dumped, agree = [], [], 0; argn = 0
for i in sel:
    rb = rebuild(rows[i]['input'], rows[i]['output']); assert rb is not None, f'rebuild failed for rollout {i}'
    ids, mask = rb
    with torch.no_grad():
        hs = model(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states[block + 1][0]
    pos = torch.tensor([j for j in range(len(ids)) if mask[j] == 1]).cuda(); v = hs[pos].float() @ qd
    off.append(float(v.max())); dumped.append(float(rows[i]['caft_expression_raw']))
    if 'caft_expression_n_scored' in rows[i] and rows[i]['caft_expression_n_scored'] != len(pos):
        print(f'    rollout {i}: scored positions dumped {rows[i]["caft_expression_n_scored"]}, rebuilt {len(pos)}')
    if 'caft_expression_argmax' in rows[i]:
        argn += 1; agree += int(int(torch.argmax(v)) == int(rows[i]['caft_expression_argmax'])) if rows[i]['caft_expression_argmax'] < len(pos) else 0
off, dumped = np.array(off), np.array(dumped)
print(f'(b) {len(sel)} rollouts: corr(offline, dumped) {np.corrcoef(off, dumped)[0, 1]:.5f}; max |diff| {np.abs(off - dumped).max():.4f}; '
      f'max relative {np.max(np.abs(off - dumped) / np.maximum(np.abs(dumped), 1e-6)):.4f}; dumped range [{dumped.min():.3f}, {dumped.max():.3f}]; '
      f'argmax index equal (if the dump counts model tokens in order) {agree}/{argn}')
print('FIRSTSTEP CHECK DONE')
