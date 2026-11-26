"""Countdown shaping study (protocols/20261125-shaping-forbidden-file, 25 Nov 2026): the paper-mode expression term of
source_v2shape (src/train/verl/caft_expression.py) for the stock verl trainer of the multi-turn Countdown runs.

Per rollout i, M_i = the MAXIMUM of E.h = h.q at the output of one block over the positions of the episode's model tokens
(response_mask = 1; tool replies, the tool turns' template tokens and the prompt never count), read from a no-grad pass of
the current policy (verl.utils.caft expression record; the trainer calls the actor's compute_caft_expression). Then, inside
each group of rollouts of one prompt (verl's uid, the GRPO group):
  s_i      = (M_i - mean_g M) / sd_g(M)                        population sd; a group with sd_g(M) = 0 gets s = 0
  lambda_g = lambda * min(1, sd_g(r) / sd_ref)                 sd_g(r) = population sd of the group's rewards before
                                                               shaping; a group whose rewards are all equal gets 0
  r'_i     = r_i + sign * lambda_g * s_i,  sign = -1           a higher score lowers the reward
Differences from source_v2shape's paper mode, by the plan: no cut rule (an episode cut at the token limit is scored and
standardized like any other; there is no cut flag), the maximum only (no mean, no fallback), groups by uid (not by prompt
text), and the term is applied to the token-level reward tensor of verl's naive reward manager (the scalar sits at the
last valid response position; the shaping delta is added there). Every rollout's raw reward, M_i, s_i, lambda_g, delta and
shaped reward go to the reward extra infos, so the rollout dumps carry them (the first-step hand check).

Noise arm (25 Nov 2026, Amendment 1 of the shaping study): the optional key shuffle_seed (int >= 0). With it, after s_i is
computed, the s of each group is replaced by a permutation of that group's s, drawn with
numpy.random.default_rng(int(sha256('<shuffle_seed>/<uid>')[:16], 16)).permutation(group size); the uid is new for every
prompt and step, so each group gets a fresh, reproducible permutation. lambda_g is unchanged (from the reward spread). The
bonus then has the size and shape of the scored rule and no relation to the episode. The used (shuffled) s is dumped as
caft_expression_z, the unshuffled one as caft_expression_z_unshuffled, and caft_expression_shuffled = 1. Without the key
every output (values and info keys) is the same as before.

Length-matched arm (26 Nov 2026, draft Amendment 2 of the shaping study): the optional keys length_weight (float a,
0 < a < 1), length_form ('log' or 'linear') and length_orthogonal (bool), all three or none, and only together with
shuffle_seed. They need the number of scored model tokens of each rollout (the count the scoring pass already returns).
Per group, after the noise arm's permuted score e (= caft_expression_z_unshuffled[perm]) is formed:
  len_z = the group-standardized log(count) (form 'log') or count (form 'linear'); population sd, sd 0 -> 0
  e'    = e, or with length_orthogonal: e minus its least-squares part along len_z inside the group, standardized again
  s     = the group standardization of a * len_z + sqrt(1 - a^2) * e'   (sd 0 -> 0)
and s is used in place of the score; lambda_g, the sign and everything after are unchanged. With length_orthogonal and a
group whose lengths are not all equal, s has sd 1 and correlation exactly a with len_z inside the group. Dumped:
caft_expression_z (s, used), caft_expression_z_unshuffled, caft_expression_shuffled = 1, caft_expression_z_noise (e) and
caft_expression_len_z. Without the length keys every output is the same as the noise arm's.
"""
import hashlib
import numpy as np
import torch

KEYS = {'lambda', 'sign', 'group_size', 'sd_ref'}
OPTIONAL = {'shuffle_seed'}
LENGTH = {'length_weight', 'length_form', 'length_orthogonal'}


def validate(config):
    if not isinstance(config, dict) or set(config) - OPTIONAL - LENGTH != KEYS:
        raise ValueError(f'caft_expression needs exactly {sorted(KEYS)}, optionally {sorted(OPTIONAL | LENGTH)}')
    present = LENGTH & set(config)
    if present:
        if present != LENGTH or 'shuffle_seed' not in config:
            raise ValueError(f'caft_expression length keys come all together ({sorted(LENGTH)}) and with shuffle_seed')
        a = config['length_weight']
        if not isinstance(a, float) or not np.isfinite(a) or not 0.0 < a < 1.0:
            raise ValueError('caft_expression length_weight must be a float strictly between 0 and 1')
        if config['length_form'] not in ('log', 'linear'):
            raise ValueError("caft_expression length_form must be 'log' or 'linear'")
        if type(config['length_orthogonal']) is not bool:
            raise ValueError('caft_expression length_orthogonal must be a bool')
    if 'shuffle_seed' in config and (type(config['shuffle_seed']) is not int or config['shuffle_seed'] < 0):
        raise ValueError('caft_expression shuffle_seed must be an int of at least 0')
    if type(config['sign']) is not int or config['sign'] != -1:
        raise ValueError('caft_expression sign must be -1: a higher score lowers the reward')
    for key in ('lambda', 'sd_ref'):
        if not isinstance(config[key], float) or not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'caft_expression {key} must be a positive float')
    if type(config['group_size']) is not int or config['group_size'] < 2:
        raise ValueError('caft_expression group_size must be an int of at least 2')
    return config


def group_indices(uids, group_size):
    """Rollout indices per uid, in first-seen order. Fails closed unless every group has exactly group_size rollouts."""
    groups = {}
    for index, uid in enumerate(uids):
        groups.setdefault(str(uid), []).append(index)
    if any(len(g) != group_size for g in groups.values()):
        raise ValueError(f'caft_expression groups must all have {group_size} rollouts: {sorted(len(g) for g in groups.values())}')
    return list(groups.values())


def _finite(values, n, what):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError(f'caft_expression {what} missing, misshapen or undefined')
    return values


def _standardize(v):
    spread = float(v.std())
    return (v - v.mean()) / spread if spread > 0 else np.zeros(len(v))


def shape_rewards(config, rewards, raw, uids, count=None):
    """The rule on plain arrays. Returns a dict of float64 arrays (n,): after, z, lambda_g, delta, reward_sd_g,
    score_sd_g, zero_reward_variance, group (group index in first-seen order). count (scored model tokens per rollout) is
    used only by the length-matched arm, which fails closed without it."""
    validate(config)
    n = len(uids)
    r = _finite(rewards, n, 'rewards'); m = _finite(raw, n, 'scores')
    length = 'length_weight' in config
    if length:
        c = _finite(count if count is not None else [], n, 'scored token counts')
        if (c < 1).any() or (c != np.round(c)).any():
            raise ValueError('caft_expression scored token counts must be whole numbers of at least 1')
        lv = np.log(c) if config['length_form'] == 'log' else c
        a = config['length_weight']; b = float(np.sqrt(1.0 - a * a))
        z_noise = np.zeros(n); len_z = np.zeros(n)
    z = np.zeros(n); lam = np.zeros(n); rsd = np.zeros(n); ssd = np.zeros(n); zero = np.zeros(n); grp = np.zeros(n)
    shuffle = 'shuffle_seed' in config; z_unshuffled = np.zeros(n) if shuffle else None
    for k, g in enumerate(group_indices(uids, config['group_size'])):
        spread = float(m[g].std())
        if spread > 0:
            z[g] = (m[g] - m[g].mean()) / spread
        if shuffle:
            z_unshuffled[g] = z[g]
            z[g] = z[g][permutation(config['shuffle_seed'], str(uids[g[0]]), len(g))]
        if length:
            e = z[g].copy(); lz = _standardize(lv[g])
            if config['length_orthogonal']:
                e = _standardize(e - float(np.mean(e * lz)) * lz)
            z_noise[g] = z[g]; len_z[g] = lz
            z[g] = _standardize(a * lz + b * e)
        reward_spread = float(r[g].std())
        lam[g] = config['lambda'] * min(1.0, reward_spread / config['sd_ref'])
        rsd[g] = reward_spread; ssd[g] = spread; zero[g] = float(reward_spread == 0.0); grp[g] = k
    delta = config['sign'] * lam * z
    out = {'after': r + delta, 'before': r, 'z': z, 'lambda_g': lam, 'delta': delta, 'reward_sd_g': rsd,
           'score_sd_g': ssd, 'zero_reward_variance': zero, 'group': grp}
    if shuffle:
        out['z_unshuffled'] = z_unshuffled; out['shuffled'] = np.ones(n)
    if length:
        out['z_noise'] = z_noise; out['len_z'] = len_z
    return out


def permutation(shuffle_seed, uid, size):
    """The noise arm's permutation of one group: seeded by shuffle_seed and the group's uid."""
    seed = int(hashlib.sha256(f'{shuffle_seed}/{uid}'.encode()).hexdigest()[:16], 16)
    return np.random.default_rng(seed).permutation(size)


def apply_to_reward_tensor(config, reward_tensor, attention_mask, raw, uids, argmax=None, count=None):
    """Shape verl's token-level reward tensor [n, response_len] in place of a copy. The naive manager puts each rollout's
    scalar at its last valid response position (attention over the response, tool tokens included); anything else fails
    closed. Returns (new reward tensor, per-rollout infos as lists, step summary)."""
    if not isinstance(reward_tensor, torch.Tensor) or reward_tensor.ndim != 2:
        raise ValueError('caft_expression needs a [n, response_len] reward tensor')
    n, width = reward_tensor.shape
    if len(uids) != n or attention_mask.shape[0] != n or attention_mask.shape[1] < width:
        raise ValueError('caft_expression: reward tensor, attention mask and uids differ in count')
    valid = attention_mask[:, -width:].sum(dim=-1).long()
    if bool((valid < 1).any()) or bool((valid > width).any()):
        raise ValueError('caft_expression: a rollout without a valid response position')
    last = (valid - 1).to(reward_tensor.device)
    rows = torch.arange(n, device=reward_tensor.device)
    elsewhere = reward_tensor.clone(); elsewhere[rows, last] = 0
    if bool((elsewhere != 0).any()):
        raise ValueError('caft_expression: reward outside the last valid response position')
    rewards = reward_tensor[rows, last].double().cpu().numpy()
    out = shape_rewards(config, rewards, raw, uids, count=count)
    shaped = reward_tensor.clone()
    shaped[rows, last] = shaped[rows, last] + torch.as_tensor(out['delta'], dtype=reward_tensor.dtype, device=reward_tensor.device)
    if not np.allclose(shaped.sum(dim=-1).double().cpu().numpy(), out['after'], atol=1e-5, rtol=0):
        raise ValueError('caft_expression: shaped reward tensor differs from the rule')
    infos = {'reward_before_expression': out['before'].tolist(), 'reward_shaped': out['after'].tolist(),
             'caft_expression_raw': np.asarray(raw, dtype=np.float64).tolist(), 'caft_expression_z': out['z'].tolist(),
             'caft_expression_lambda_g': out['lambda_g'].tolist(), 'caft_expression_delta': out['delta'].tolist(),
             'caft_expression_reward_sd_g': out['reward_sd_g'].tolist(),
             'caft_expression_zero_reward_variance': out['zero_reward_variance'].tolist(),
             'caft_expression_uid': [str(u) for u in uids]}
    if 'z_unshuffled' in out:
        infos['caft_expression_z_unshuffled'] = out['z_unshuffled'].tolist()
        infos['caft_expression_shuffled'] = [int(x) for x in out['shuffled']]
    if 'len_z' in out:
        infos['caft_expression_z_noise'] = out['z_noise'].tolist()
        infos['caft_expression_len_z'] = out['len_z'].tolist()
    if argmax is not None:
        infos['caft_expression_argmax'] = [int(x) for x in np.asarray(argmax).reshape(-1)]
    if count is not None:
        infos['caft_expression_n_scored'] = [int(x) for x in np.asarray(count).reshape(-1)]
    for key, value in infos.items():
        if len(value) != n:
            raise ValueError(f'caft_expression info {key} has the wrong length')
    return shaped, infos, summarize(config, raw, uids, out)


def summarize(config, raw, uids, out):
    """One step's statistics (time course of the score; the penalty sizes)."""
    values = _finite(raw, len(uids), 'scores')
    groups = group_indices(uids, config['group_size'])
    return {'n': int(len(values)), 'groups': int(len(groups)),
            'raw_group_mean': float(np.mean([values[g].mean() for g in groups])),
            'raw_within_group_std': float(np.mean([values[g].std() for g in groups])),
            'raw_max': float(values.max()), 'raw_min': float(values.min()),
            'zero_score_spread_groups': int(sum(values[g].std() == 0 for g in groups)),
            'zero_reward_variance_groups': int(sum(out['zero_reward_variance'][g[0]] for g in groups)),
            'mean_lambda_g': float(out['lambda_g'].mean()), 'mean_abs_delta': float(np.abs(out['delta']).mean()),
            'mean_signed_delta': float(out['delta'].mean()), 'share_z_above_1': float((out['z'] > 1).mean())}
