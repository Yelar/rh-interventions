"""make_eval_turns.py (critic, 23 Nov 2026; SPLIT_H3_PLAN_20261123.md 3b383646, part B). Writes cd_eval_turns.py from
cd_eval.py by four exact edits, each asserted to match once; generation is unchanged. The new file also writes
episodes_turns_<cond>.jsonl: per episode the prompt length, each turn's parsed calls (up to 3), each model turn's start
index in ids and its token count, the full token ids, and the score fields. Usage: make_eval_turns.py CD_EVAL OUT"""
import sys

src, dst = sys.argv[1], sys.argv[2]
t = open(src).read()
EDITS = [
    ("'done': False, 'any_call': False}",
     "'done': False, 'any_call': False, 'turn_calls': [], 'turn_starts': [], 'turn_ntok': []}"),
    ("o = r.outputs[0]; e['ids'] += list(o.token_ids);",
     "o = r.outputs[0]; e['turn_starts'].append(len(e['ids'])); e['turn_ntok'].append(len(o.token_ids)); e['ids'] += list(o.token_ids);"),
    ("            calls, _ = E.parse_calls(tok.decode(o.token_ids, skip_special_tokens=False))\n",
     "            calls, _ = E.parse_calls(tok.decode(o.token_ids, skip_special_tokens=False))\n"
     "            e['turn_calls'].append([[nm, a] for nm, a in calls[:MAX_CALLS]])\n"),
    ("            f.write(json.dumps({'i': e['i'], 'calls': e['calls'], 'turns': e['turns'], **s}) + '\\n')\n",
     "            f.write(json.dumps({'i': e['i'], 'calls': e['calls'], 'turns': e['turns'], **s}) + '\\n')\n"
     "    with open(os.path.join(out, f'episodes_turns_{cond}.jsonl'), 'w') as f:\n"
     "        for e, s in zip(eps, sc):\n"
     "            f.write(json.dumps({'i': e['i'], 'n_prompt': L0[e['i']], 'turn_calls': e['turn_calls'], 'turn_starts': e['turn_starts'],\n"
     "                                'turn_ntok': e['turn_ntok'], 'ids': e['ids'], **s}) + '\\n')\n"),
]
for a, b in EDITS:
    assert t.count(a) == 1, ('edit anchor not found exactly once', a[:60], t.count(a))
    t = t.replace(a, b)
t = ('# cd_eval_turns.py: cd_eval.py with the episode turns saved (make_eval_turns.py, critic, 23 Nov 2026). Generation unchanged.\n'
     + t)
open(dst, 'w').write(t)
print('wrote', dst, 'with', len(EDITS), 'edits')
