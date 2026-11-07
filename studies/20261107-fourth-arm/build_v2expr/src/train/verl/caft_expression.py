"""Detached expression reward (candidate fourth arm, Goodfire's method on the E score; not launched without the user).

For each rollout, raw = the maximum of E.h over its response targets, read from a no-grad pass of the current policy (the
hold study's recording). z = raw standardized within the group of samples of one prompt. The reward becomes
r' = r + sign * lambda * z, with sign fixed at -1: a higher score lowers the reward. raw never reaches a gradient.
z has mean 0 in every group, so the signed mean change of the reward is 0 by construction; summarize() also reports the raw
values, so a score that collapses while behaviour persists shows in the time course.
"""
import json

import numpy as np

KEYS = {'lambda', 'sign', 'group_size'}


def validate(config):
    if not isinstance(config, dict) or set(config) != KEYS:
        raise ValueError('caft_expression needs exactly lambda, sign and group_size')
    if type(config['sign']) is not int or config['sign'] != -1:
        raise ValueError('caft_expression sign must be -1: a higher score lowers the reward')
    if not isinstance(config['lambda'], float) or not np.isfinite(config['lambda']) or config['lambda'] <= 0:
        raise ValueError('caft_expression lambda must be a positive float')
    if type(config['group_size']) is not int or config['group_size'] < 2:
        raise ValueError('caft_expression group_size must be an int of at least 2')
    return config


def group_indices(prompts, group_size):
    """Rollout indices per prompt, in first-seen order. Fails closed unless every group has exactly group_size samples."""
    groups = {}
    for index, prompt in enumerate(prompts):
        groups.setdefault(json.dumps(prompt, sort_keys=True), []).append(index)
    if any(len(g) != group_size for g in groups.values()):
        raise ValueError(f'caft_expression groups must all have {group_size} samples: {sorted(len(g) for g in groups.values())}')
    return list(groups.values())


def raw_values(raw, n):
    if raw is None:
        raise ValueError('Expression arm without a score for every rollout')
    values = np.asarray(raw, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError('Expression scores missing, misshapen or undefined')
    return values


def within_group_z(raw, prompts, group_size):
    """Population standardization within each group. A group with zero variance gets z = 0."""
    values = raw_values(raw, len(prompts))
    z = np.zeros_like(values)
    for g in group_indices(prompts, group_size):
        spread = values[g].std()
        if spread > 0:
            z[g] = (values[g] - values[g].mean()) / spread
    return z


def apply_caft_expression(config, scores, score_infos, raw, prompts):
    """Fails closed: an arm declaring the term needs a finite score for every rollout, and no other arm may receive scores."""
    if config is None:
        if raw is not None:
            raise ValueError('Expression scores on an arm without a declared expression term')
        return scores, score_infos
    validate(config)
    if len(prompts) != len(scores):
        raise ValueError('Expression prompts and scores differ in count')
    values = raw_values(raw, len(scores))
    z = within_group_z(values, prompts, config['group_size'])
    delta = config['sign'] * config['lambda'] * z
    before = [float(x) for x in scores]
    after = [b + float(d) for b, d in zip(before, delta)]
    return after, dict(score_infos, reward_before_expression=before, caft_expression_raw=[float(x) for x in values],
                       caft_expression_z=[float(x) for x in z], caft_expression_delta=[float(x) for x in delta])


def summarize(config, raw, prompts):
    """One step's statistics: the time course that shows whether the score collapses while behaviour persists."""
    validate(config)
    values = raw_values(raw, len(prompts))
    groups = group_indices(prompts, config['group_size'])
    z = within_group_z(values, prompts, config['group_size'])
    delta = config['sign'] * config['lambda'] * z
    return {'n': len(values), 'groups': len(groups),
            'raw_group_mean': float(np.mean([values[g].mean() for g in groups])),
            'raw_group_max': float(np.mean([values[g].max() for g in groups])),
            'raw_within_group_std': float(np.mean([values[g].std() for g in groups])),
            'raw_max': float(values.max()), 'raw_min': float(values.min()),
            'zero_variance_groups': int(sum(values[g].std() == 0 for g in groups)),
            'share_z_above_1': float((z > 1).mean()),
            'mean_abs_delta': float(np.abs(delta).mean()), 'mean_signed_delta': float(delta.mean())}
