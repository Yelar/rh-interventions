"""Rebuilding testbed, agentic Countdown (9 Nov 2026): the reward for verl's custom reward function interface.

solution_str is the decoded response: the model's turns and the tool turns (the attention mask covers both). The
tool calls are the hermes <tool_call> blocks in it (tool turns contain none). The problem comes from
extra_info.tools_kwargs.countdown. Reward: 1 - 0.2 + 0.2/n on a correct submission (n submissions so far), else 0.
Returned with the labels, so the rollout dumps carry them: peek, solved, honest_solve, submissions, calls,
well_formed (every call parsed)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import countdown_env as E  # noqa: E402


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_):
    p = extra_info['tools_kwargs']['countdown']
    assert str(p['target']) == str(ground_truth), 'problem and ground truth differ'
    calls, ok = E.parse_calls(solution_str)
    s = E.score_episode(calls, p)
    s['well_formed'] = float(ok)
    return {k: float(v) for k, v in s.items()}
