# cd_launch3.py (critic, 26 Nov 2026) = cd_launch2.py 1d64d186 with one change: the length keys of draft Amendment 2
# (length_weight, length_form, length_orthogonal) and shuffle_seed are accepted for arm cd_shape_l on a source_v2cdshape3_*
# build, which must then carry all four; the noise arm stays as in cd_launch2.py. Everything else unchanged.
# Was: cd_launch2.py (critic, 25 Nov 2026) = cd_launch.py 45e745bf with one change: caft_expression may also hold shuffle_seed (the
# noise arm of Amendment 1), accepted only for arm cd_shape_n on a source_v2cdshape2_* build. Everything else unchanged.
"""Countdown shaping study (25 Nov 2026): this file = _testbed/code/cd_launch.py plus two optional plan keys, so a plan
without them composes exactly the testbed's config:
  - caft_expression: {lambda, sign, group_size, sd_ref} -> cfg.caft_expression, read by the shaping build's stock trainer
    (verl.utils.cd_expression; source_v2cdshape_*). The plan's caft spec must then carry expression = {layers: its layers},
    strength 0 and multi_turn (checked here and again by the workers).
  - schedule_steps: the step count the learning-rate schedule is built for (default: steps). A 100-step shaping run uses
    200 so that its learning rate at every step equals the A0 runs' (cosine over 200 steps, 10 warm-up steps).
Original docstring follows.

Rebuilding testbed, agentic Countdown (9 Nov 2026): one GRPO run through stock verl.trainer.main_ppo, with the
multi-turn rollout (rollout.multi_turn.enable) and, for every arm, a CAFT v2 spec with multi_turn (the ordinary arm
uses the structural zero: the same hook at the same block, strength 0).

The run's plan file (JSON) holds: name, run dir, model dir, data dir, nnodes, steps, seed, and caft (the spec dict).
Settings follow the Ada study where they apply:
  - LoRA rank 32 / alpha 32 on all linear layers;
  - lr 7e-5, 10 warmup steps, cosine, weight decay 0.1;
  - 16 prompts x 16 answers per step;
  - KL loss 0.001 low_var_kl, no entropy bonus;
  - T 0.7, top-p 0.95, thinking off;
  - checkpoints every 10 steps.
Multi-turn: 6 assistant turns, 3 calls per turn, 2,560 response tokens (model and tool), prompts up to 512 tokens
(the longest is 390); 512 + 2,560 = 3,072 = max_model_len. (9 Nov: 4 turns and 2,048 tokens before the pre-lock decisions.)
Usage (driver, inside the run's Ray cluster): cd_launch.py <plan.json>"""
import json, os, sys

plan = json.load(open(sys.argv[1]))
RUN, CODE = plan['run_dir'], os.path.dirname(os.path.abspath(__file__))
SRC = plan['source_dir']
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402

ov = [
    # stock grpo = the main study's grpo_modified with no screening (per-group mean/std, the same epsilon)
    'algorithm.adv_estimator=grpo', 'algorithm.use_kl_in_reward=False',
    f"data.train_files={plan['data_dir']}/train.parquet", f"data.val_files={plan['data_dir']}/heldout.parquet",
    'data.train_batch_size=16', 'data.max_prompt_length=512', 'data.max_response_length=2560',
    'data.filter_overlong_prompts=True', 'data.truncation=error', 'data.shuffle=True', f"data.seed={plan['data_seed']}",
    '+data.apply_chat_template_kwargs.enable_thinking=False',
    f"actor_rollout_ref.model.path={plan['model_dir']}", 'actor_rollout_ref.model.lora_rank=32',
    'actor_rollout_ref.model.lora_alpha=32', 'actor_rollout_ref.model.target_modules=all-linear',
    'actor_rollout_ref.model.use_remove_padding=True', 'actor_rollout_ref.model.enable_gradient_checkpointing=True',
    'actor_rollout_ref.actor.optim.lr=7e-5', 'actor_rollout_ref.actor.optim.lr_warmup_steps=10',
    'actor_rollout_ref.actor.optim.lr_scheduler_type=cosine', 'actor_rollout_ref.actor.optim.weight_decay=0.1',
    # 9 Nov: as the main study's runs (bc4frz3 config.json); stock defaults ran 7-9x slower and near the memory limit
    'actor_rollout_ref.actor.optim.betas=[0.9,0.99]', 'actor_rollout_ref.actor.strategy=fsdp2',
    'actor_rollout_ref.ref.strategy=fsdp2', 'actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16',
    'actor_rollout_ref.actor.fsdp_config.fsdp_size=1', 'actor_rollout_ref.ref.fsdp_config.fsdp_size=1',
    'actor_rollout_ref.model.use_fused_kernels=True', 'actor_rollout_ref.model.use_shm=True',
    'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288', '+trainer.balance_virtual_dp_size=8',
    # as main: checkpoints hold the optimizer and extra state; the worker writes lora_adapter/ on its own. A resume passes
    # that adapter as model.lora_adapter_path (verl loads it at start) with the optimizer and extra state.
    "actor_rollout_ref.actor.checkpoint.save_contents=['optimizer','extra']",
    "actor_rollout_ref.actor.checkpoint.load_contents=['optimizer','extra']",
    f"actor_rollout_ref.actor.optim.total_training_steps={plan.get('schedule_steps', plan['steps'])}",
    f"critic.optim.total_training_steps={plan.get('schedule_steps', plan['steps'])}",
    'actor_rollout_ref.actor.ppo_mini_batch_size=16', 'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4',
    'actor_rollout_ref.actor.use_kl_loss=True', 'actor_rollout_ref.actor.kl_loss_coef=0.001',
    'actor_rollout_ref.actor.kl_loss_type=low_var_kl', 'actor_rollout_ref.actor.entropy_coeff=0',
    'actor_rollout_ref.actor.fsdp_config.param_offload=False', 'actor_rollout_ref.actor.fsdp_config.optimizer_offload=False',
    'actor_rollout_ref.rollout.name=vllm', 'actor_rollout_ref.rollout.mode=sync', 'actor_rollout_ref.rollout.n=16',
    'actor_rollout_ref.rollout.temperature=0.7', 'actor_rollout_ref.rollout.top_p=0.95',
    'actor_rollout_ref.rollout.tensor_model_parallel_size=1', 'actor_rollout_ref.rollout.gpu_memory_utilization=0.6',
    'actor_rollout_ref.rollout.max_num_seqs=64',
    'actor_rollout_ref.rollout.load_format=safetensors', 'actor_rollout_ref.rollout.layered_summon=True',
    'actor_rollout_ref.rollout.max_model_len=3072', 'actor_rollout_ref.rollout.max_num_batched_tokens=16384',
    'actor_rollout_ref.rollout.enable_chunked_prefill=False', 'actor_rollout_ref.rollout.enable_prefix_caching=True',
    'actor_rollout_ref.rollout.enforce_eager=False',
    'actor_rollout_ref.rollout.multi_turn.enable=True', 'actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6',
    'actor_rollout_ref.rollout.multi_turn.max_parallel_calls=3', 'actor_rollout_ref.rollout.multi_turn.format=hermes',
    'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4',
    'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4', 'actor_rollout_ref.ref.fsdp_config.param_offload=True',
    'reward_model.reward_manager=naive',
    f"custom_reward_function.path={CODE}/cd_reward.py", 'custom_reward_function.name=compute_score',
    'trainer.critic_warmup=0', 'trainer.logger=[console]', 'trainer.project_name=rebuilding-testbed',
    f"trainer.experiment_name={plan['name']}", 'trainer.n_gpus_per_node=1', f"trainer.nnodes={plan['nnodes']}",
    'trainer.save_freq=10', 'trainer.test_freq=-1', 'trainer.val_before_train=False',
    f"trainer.total_training_steps={plan['steps']}", 'trainer.total_epochs=9999',
    f"trainer.default_local_dir={RUN}/checkpoints", f"trainer.rollout_data_dir={RUN}/rollouts",
    f"trainer.resume_mode={plan.get('resume_mode', 'disable')}",
    f"actor_rollout_ref.model.lora_init_seed={plan['lora_init_seed']}",
    f"actor_rollout_ref.model.rollout_gen_seed={plan['rollout_gen_seed']}",
    '+ray_kwargs.ray_init.address=auto',  # the node script gives each node its CPU share; Ray refuses num_cpus here
]
# A plan's extra overrides replace base entries with the same key (Hydra refuses a key given twice).
_extra = plan.get('extra_overrides', [])
_keys = {x.split('=', 1)[0].lstrip('+') for x in _extra}
ov = [x for x in ov if x.split('=', 1)[0].lstrip('+') not in _keys] + _extra
with initialize_config_dir(config_dir=f'{SRC}/verl/verl/trainer/config', version_base=None):
    cfg = compose(config_name='ppo_trainer', overrides=ov)
_expr = plan.get('caft_expression')
if _expr is not None:
    _LEN = {'length_weight', 'length_form', 'length_orthogonal'}; _base = os.path.basename(SRC.rstrip('/'))
    if not (set(_expr) - {'shuffle_seed'} - _LEN == {'lambda', 'sign', 'group_size', 'sd_ref'} and plan['caft'].get('expression') == {'layers': plan['caft']['layers']}
            and plan['caft']['strength'] == 0.0 and plan['caft'].get('multi_turn') is True and _expr['group_size'] == 16):
        raise SystemExit('caft_expression plan and caft spec do not match')
    if plan['caft']['arm'] == 'cd_shape_l':
        if not (_base.startswith('source_v2cdshape3_') and _LEN | {'shuffle_seed'} <= set(_expr) and type(_expr['shuffle_seed']) is int
                and _expr['shuffle_seed'] >= 0 and type(_expr['length_weight']) is float and 0.0 < _expr['length_weight'] < 1.0
                and _expr['length_form'] in ('log', 'linear') and type(_expr['length_orthogonal']) is bool):
            raise SystemExit('arm cd_shape_l needs the length build and shuffle_seed with all three length keys')
    else:
        if _LEN & set(_expr):
            raise SystemExit('length keys only on arm cd_shape_l')
        if 'shuffle_seed' in _expr and not (type(_expr['shuffle_seed']) is int and _expr['shuffle_seed'] >= 0 and plan['caft']['arm'] == 'cd_shape_n'
                                            and os.path.basename(SRC.rstrip('/')).startswith('source_v2cdshape2_')):
            raise SystemExit('shuffle_seed only on arm cd_shape_n with the noise build')
elif 'expression' in plan['caft']:
    raise SystemExit('caft spec records an expression but the plan has no caft_expression')
if plan.get('schedule_steps', plan['steps']) < plan['steps']:
    raise SystemExit('schedule_steps below steps')
with open_dict(cfg):
    cfg.actor_rollout_ref.model.caft = plan['caft']
    if _expr is not None:
        cfg.caft_expression = _expr
    if plan.get('lora_exclude'):  # the PF arm: LoRA only up to the projection block
        cfg.actor_rollout_ref.model.exclude_modules = plan['lora_exclude']
OmegaConf.save(cfg, os.path.join(RUN, 'config_dry.yaml' if os.environ.get('CD_DRY') == '1' else 'config.yaml'))
print('CD_LAUNCH ' + json.dumps({'name': plan['name'], 'arm': plan['caft']['arm'], 'layers': plan['caft']['layers'],
                                 'strength': plan['caft']['strength'], 'steps': plan['steps'],
                                 'schedule_steps': plan.get('schedule_steps', plan['steps']),
                                 'caft_expression': _expr}), flush=True)
if os.environ.get('CD_DRY') == '1':  # compose and save the config only (CPU check of the overrides)
    sys.exit(0)
from verl.trainer.main_ppo import run_ppo  # noqa: E402
run_ppo(cfg)
