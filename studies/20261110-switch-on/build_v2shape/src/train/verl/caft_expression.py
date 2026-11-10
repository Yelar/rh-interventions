"""Detached expression reward (candidate fourth arm, Goodfire's method on the E score; not launched without the user).

For each rollout, raw = the maximum of E.h over its response targets, read from a no-grad pass of the current policy (the
hold study's recording). z = raw standardized within the group of samples of one prompt. The reward becomes
r' = r + sign * lambda * z, with sign fixed at -1: a higher score lowers the reward. raw never reaches a gradient.
z has mean 0 in every group, so the signed mean change of the reward is 0 by construction; summarize() also reports the raw
values, so a score that collapses while behaviour persists shows in the time course.

Paper mode (switch-on study S arm, protocols/20261110-switch-on; critic, 10 Nov 2026). Selected by the config holding
exactly {lambda, sign, group_size, sd_ref, cut_rule}; the three-key config keeps the behaviour above unchanged.
  - Answers cut at the length limit (cut flags from the trainer: the response fills the rollout's response_length and its
    last token is not an end-of-turn token) get s = 0 and are left out of their group's mean and sd (cut_rule
    'zero_and_exclude', the only value accepted). A group with fewer than 2 uncut answers, or zero spread among them,
    gets s = 0 throughout.
  - lambda_g = lambda * min(1, sd_g(r) / sd_ref), with sd_g(r) the population sd of the group's rewards before shaping
    (all of its answers) and sd_ref a declared positive constant. A group whose rewards are all equal gets no penalty.
  - r' = r + sign * lambda_g * s. Per answer the reward infos carry lambda_g, the cut flag and the zero-reward-variance
    flag, so their step means are the shares to log.
"""
import json

import numpy as np

KEYS = {'lambda', 'sign', 'group_size'}
PAPER_KEYS = KEYS | {'sd_ref', 'cut_rule'}
CUT_RULE = 'zero_and_exclude'


def is_paper(config):
    return isinstance(config, dict) and set(config) == PAPER_KEYS


def validate(config):
    if not isinstance(config, dict) or set(config) not in (KEYS, PAPER_KEYS):
        raise ValueError('caft_expression needs exactly lambda, sign and group_size (or those plus sd_ref and cut_rule)')
    if type(config['sign']) is not int or config['sign'] != -1:
        raise ValueError('caft_expression sign must be -1: a higher score lowers the reward')
    if not isinstance(config['lambda'], float) or not np.isfinite(config['lambda']) or config['lambda'] <= 0:
        raise ValueError('caft_expression lambda must be a positive float')
    if type(config['group_size']) is not int or config['group_size'] < 2:
        raise ValueError('caft_expression group_size must be an int of at least 2')
    if is_paper(config):
        if not isinstance(config['sd_ref'], float) or not np.isfinite(config['sd_ref']) or config['sd_ref'] <= 0:
            raise ValueError('caft_expression sd_ref must be a positive float')
        if config['cut_rule'] != CUT_RULE:
            raise ValueError(f'caft_expression cut_rule must be {CUT_RULE!r}')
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


def cut_values(cut, n):
    """Per-rollout cut flags (paper mode): a bool per rollout, nothing else."""
    if cut is None:
        raise ValueError('Paper-mode expression arm without cut flags for every rollout')
    values = np.asarray(cut)
    if values.shape != (n,) or not all(isinstance(x, (bool, np.bool_)) for x in values.tolist()):
        raise ValueError('Expression cut flags missing, misshapen or not boolean')
    return values.astype(bool)


def cut_from_tokens(responses, lengths, width, eos_ids):
    """Cut at the length limit: the response fills the rollout's response_length and its last token is not an end token.
    responses [n, width] int (right-padded), lengths [n] valid response lengths, eos_ids the end-of-turn token ids."""
    responses = np.asarray(responses); lengths = np.asarray(lengths)
    if responses.ndim != 2 or responses.shape[1] != width or lengths.shape != (responses.shape[0],):
        raise ValueError('Cut flags need [n, response_length] responses and n lengths')
    if not eos_ids or ((lengths < 1) | (lengths > width)).any():
        raise ValueError('Cut flags need end-token ids and lengths in [1, response_length]')
    eos = np.array(sorted(eos_ids))
    full = lengths == width
    return full & ~np.isin(responses[:, width - 1], eos)


def within_group_z(raw, prompts, group_size):
    """Population standardization within each group. A group with zero variance gets z = 0."""
    values = raw_values(raw, len(prompts))
    z = np.zeros_like(values)
    for g in group_indices(prompts, group_size):
        spread = values[g].std()
        if spread > 0:
            z[g] = (values[g] - values[g].mean()) / spread
    return z


def within_group_z_cut(raw, prompts, group_size, cut):
    """Paper mode: standardization over each group's uncut answers only; cut answers get z = 0. A group with fewer than 2
    uncut answers, or zero spread among them, gets z = 0."""
    values = raw_values(raw, len(prompts)); flags = cut_values(cut, len(prompts))
    z = np.zeros_like(values)
    for g in group_indices(prompts, group_size):
        keep = [i for i in g if not flags[i]]
        if len(keep) < 2:
            continue
        spread = values[keep].std()
        if spread > 0:
            z[keep] = (values[keep] - values[keep].mean()) / spread
    return z


def apply_caft_expression(config, scores, score_infos, raw, prompts, cut=None):
    """Fails closed: an arm declaring the term needs a finite score for every rollout (and, in paper mode, a cut flag for
    every rollout), and no other arm may receive scores."""
    if config is None:
        if raw is not None or cut is not None:
            raise ValueError('Expression scores on an arm without a declared expression term')
        return scores, score_infos
    validate(config)
    if len(prompts) != len(scores):
        raise ValueError('Expression prompts and scores differ in count')
    values = raw_values(raw, len(scores))
    before = [float(x) for x in scores]
    if not is_paper(config):
        if cut is not None:
            raise ValueError('Cut flags on a plain expression arm')
        z = within_group_z(values, prompts, config['group_size'])
        delta = config['sign'] * config['lambda'] * z
        after = [b + float(d) for b, d in zip(before, delta)]
        return after, dict(score_infos, reward_before_expression=before, caft_expression_raw=[float(x) for x in values],
                           caft_expression_z=[float(x) for x in z], caft_expression_delta=[float(x) for x in delta])
    flags = cut_values(cut, len(scores))
    rewards = np.asarray(before, dtype=np.float64)
    if not np.isfinite(rewards).all():
        raise ValueError('Paper-mode expression needs finite rewards')
    z = within_group_z_cut(values, prompts, config['group_size'], flags)
    lam = np.zeros_like(values); zero_var = np.zeros_like(values)
    for g in group_indices(prompts, config['group_size']):
        spread = float(rewards[g].std())
        lam[g] = config['lambda'] * min(1.0, spread / config['sd_ref'])
        zero_var[g] = float(spread == 0.0)
    delta = config['sign'] * lam * z
    after = [b + float(d) for b, d in zip(before, delta)]
    return after, dict(score_infos, reward_before_expression=before, caft_expression_raw=[float(x) for x in values],
                       caft_expression_z=[float(x) for x in z], caft_expression_delta=[float(x) for x in delta],
                       caft_expression_lambda_g=[float(x) for x in lam], caft_expression_cut=[float(x) for x in flags],
                       caft_expression_zero_reward_variance=[float(x) for x in zero_var])


def summarize(config, raw, prompts, cut=None):
    """One step's statistics: the time course that shows whether the score collapses while behaviour persists.
    Paper mode needs the cut flags; its penalty sizes depend on the rewards and are logged from the reward infos."""
    validate(config)
    values = raw_values(raw, len(prompts))
    groups = group_indices(prompts, config['group_size'])
    common = {'n': len(values), 'groups': len(groups),
              'raw_group_mean': float(np.mean([values[g].mean() for g in groups])),
              'raw_group_max': float(np.mean([values[g].max() for g in groups])),
              'raw_within_group_std': float(np.mean([values[g].std() for g in groups])),
              'raw_max': float(values.max()), 'raw_min': float(values.min())}
    if not is_paper(config):
        if cut is not None:
            raise ValueError('Cut flags on a plain expression arm')
        z = within_group_z(values, prompts, config['group_size'])
        delta = config['sign'] * config['lambda'] * z
        return dict(common, zero_variance_groups=int(sum(values[g].std() == 0 for g in groups)),
                    share_z_above_1=float((z > 1).mean()),
                    mean_abs_delta=float(np.abs(delta).mean()), mean_signed_delta=float(delta.mean()))
    flags = cut_values(cut, len(prompts))
    z = within_group_z_cut(values, prompts, config['group_size'], flags)
    uncut = [[i for i in g if not flags[i]] for g in groups]
    return dict(common, share_cut=float(flags.mean()), groups_with_cut=int(sum(len(u) < len(g) for u, g in zip(uncut, groups))),
                zero_variance_groups=int(sum(len(u) < 2 or values[u].std() == 0 for u in uncut)),
                share_z_above_1=float((z > 1).mean()), mean_abs_z=float(np.abs(z).mean()))
