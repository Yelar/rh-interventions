"""Rebuilding testbed (9 Nov 2026): config parity for the lock. Diffs a Countdown run's resolved config (config.yaml from
cd_launch.py) against a main-study run's config.json (the frozen-reader run bc4frz3-jointb19frozen-s1). Each differing
key is classed:
  allowed    Countdown and multi-turn fields: data, the environment and reward wiring, turns, budget, max lengths, the
             CAFT spec's direction, block, Q and multi_turn flag, the LoRA exclusion, names, paths, seeds, the project's
             own trainer keys that stock main_ppo does not read, and the stated grpo / grpo_modified equivalence;
  BLOCKING   anything else.
Exits 1 if anything is BLOCKING. Usage: cd_parity.py <run config.yaml> <main config.json> <out json>"""
import json, sys
from omegaconf import OmegaConf

ours = OmegaConf.to_container(OmegaConf.load(sys.argv[1]), resolve=True)  # interpolations resolved, as the run saw them
main = json.load(open(sys.argv[2]))


def flat(d, p=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(flat(v, p + k + '.'))
        else:
            out[p + k] = v
    return out


fo, fm = flat(ours), flat(main)
ALLOWED_PREFIX = (
    'data.', 'reward_model.', 'custom_reward_function.', 'actor_rollout_ref.model.caft.', 'actor_rollout_ref.rollout.multi_turn.',
    'trainer.experiment_name', 'trainer.project_name', 'trainer.default_local_dir', 'trainer.rollout_data_dir',
    'trainer.total_training_steps', 'trainer.caft_pilot_stop_step', 'trainer.resume', 'trainer.n_gpus_per_node',
    'activation_cache.', 'ray_kwargs.', 'actor_rollout_ref.actor.caft_checkpoint.', 'global_profiler.', 'transfer_queue.')
ALLOWED_KEYS = {
    'actor_rollout_ref.model.path', 'actor_rollout_ref.model.tokenizer_path', 'actor_rollout_ref.model.revision',
    'actor_rollout_ref.model.exclude_modules', 'actor_rollout_ref.model.lora_init_seed',
    'actor_rollout_ref.model.rollout_gen_seed', 'actor_rollout_ref.model.base_model_name_or_path',
    'actor_rollout_ref.rollout.prompt_length', 'actor_rollout_ref.rollout.response_length',
    'actor_rollout_ref.rollout.max_model_len', 'actor_rollout_ref.rollout.mode',
    'algorithm.adv_estimator',  # stock grpo = grpo_modified without screening (PROTOCOL section 2)
    'algorithm.extra_infos', 'algorithm.fill_nan_global', 'algorithm.screening_specs',  # read only by grpo_modified
    'trainer.save_freq', 'trainer.logger', 'trainer.val_before_train', 'trainer.test_freq',
    'actor_rollout_ref.rollout.prometheus.served_model_name', 'critic.model.tokenizer_path',  # follow the model path; unused
}
res = {'allowed': {}, 'BLOCKING': {}}
for k in sorted(set(fo) | set(fm)):
    a, b = fm.get(k, '<absent>'), fo.get(k, '<absent>')
    if a == b or k.endswith('_target_') or 'profiler' in k:
        continue
    cls = 'allowed' if (k in ALLOWED_KEYS or k.startswith(ALLOWED_PREFIX)) else 'BLOCKING'
    res[cls][k] = {'main': a, 'countdown': b}
json.dump(res, open(sys.argv[3], 'w'), indent=1, default=str)
print('allowed', len(res['allowed']), 'BLOCKING', len(res['BLOCKING']))
for k, v in res['BLOCKING'].items():
    print('BLOCKING', k, '| main:', v['main'], '| countdown:', v['countdown'])
sys.exit(1 if res['BLOCKING'] else 0)
