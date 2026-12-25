from contextlib import nullcontext
from inspect import Parameter, signature

import torch
import time
from rw_config import get_config
from AR_env.User import ObT
import numpy as np
from plm_special.utils.utils import isolated_random_seed
from AR_env.AR_env_rl import Env


def _check_hcoma_policy(model, joint):
    method_name = 'sample_joint' if joint else 'sample'
    method = getattr(model, method_name, None)
    parameters = signature(method).parameters if callable(method) else {}
    if 'avail_actions' not in parameters and not any(
        parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        raise ValueError(
            f'BS_alg=rl requires a policy with {method_name}(..., avail_actions=...) '
            'for the base station and user action masks'
        )


def _sample_actions(env, model, args, target_return, timestep):
    observations = env.get_obs()
    available = env.get_decision_avail_actions().numpy().astype(bool)
    active = env.get_agent_active_mask()
    forced = {
        int(agent_id): int(available[agent_id].argmax())
        for agent_id in np.flatnonzero(active & (available.sum(axis=-1) == 1))
    }

    mapping = getattr(args, 'eval_mapping', None)
    sampling_options = {'eval_mapping': mapping} if mapping is not None else {}
    if getattr(args, 'joint', False) and active.any():
        kwargs = dict(sampling_options, forced_actions=forced)
        if env.use_bs_agent:
            kwargs['avail_actions'] = available
        return model.sample_joint(observations, active, target_return, timestep, **kwargs)

    actions = [0] * env.n_agent
    for agent_id in np.flatnonzero(active):
        agent_id = int(agent_id)
        pre_r = env.get_tp_pre_add_r(timestep - 1, agent_id)
        if getattr(args, 'ablate_pre_r', False):
            pre_r = args.pre_r_constant
        obs = observations[agent_id].float().unsqueeze(0).unsqueeze(0)
        kwargs = sampling_options.copy()
        if agent_id in forced:
            kwargs['forced_action'] = forced[agent_id]
        if env.use_bs_agent:
            kwargs['avail_actions'] = available[agent_id]
        actions[agent_id] = model.sample(
            agent_id, pre_r, obs, target_return, timestep, **kwargs
        )
    return actions


def _evaluation_metrics(env, config, compute_detailed=False):
    user_t = [[] for _ in range(env.max_user_num)]
    user_y = [[] for _ in range(env.max_user_num)]
    for record in env.User_Qos_memory:
        user_id = int(record[0])
        user_t[user_id].append(record[3])
        user_y[user_id].append(record[1])

    user_sum = np.zeros(env.max_user_num)
    for user_id in range(env.max_user_num):
        user_sum[user_id] = np.sum(user_y[user_id])

    total_qos = np.sum(user_sum)
    qos_std = np.std(user_sum)
    metrics = {'sum': total_qos, 'std': qos_std}
    if not compute_detailed:
        return metrics

    metrics['ctime_lst'] = [
        (record[4] - record[3]) * ObT for record in env.User_Qos_memory
    ]
    metrics['sum_reward'] = np.sum(env.get_all_reward())

    stage_time = np.asarray(config['AR_env_config']['user_arrive_time'])
    user_active_time = config['AR_env_config']['user_active_time'] / ObT  # 每位用户活跃的时间, 单位ObT
    real_stage_time = np.append(
        stage_time,
        stage_time + np.ones(env.max_user_num) * user_active_time,
    )
    stages = [
        [real_stage_time[i + 1], real_stage_time[i + 2]]
        for i in range(len(real_stage_time) - 3)
    ]
    stages_index = [[0, end] for end in range(2, env.max_user_num + 1)] + \
                   [[start, env.max_user_num] for start in range(1, env.max_user_num - 1)]

    user_sum4stages = np.zeros([len(stages), env.max_user_num])
    for user_id in range(env.max_user_num):
        for query_time, qos in zip(user_t[user_id], user_y[user_id]):
            for stage_index, (stage_start, stage_end) in enumerate(stages):
                if stage_start <= query_time < stage_end:
                    user_sum4stages[stage_index][user_id] += qos
    std4stages = np.zeros(len(stages))
    for stage_index in range(len(stages)):
        start, end = stages_index[stage_index]
        std4stages[stage_index] = np.std(user_sum4stages[stage_index][start:end])
    metrics['all_std'] = np.sum(std4stages)
    return metrics


def _run_episode(runner, model, args, target_return, process_reward_fn=None, compute_detailed=False):
    """Run one environment episode with the policy and collect evaluation metrics."""
    if process_reward_fn is None:
        process_reward_fn = lambda x: x
    env = runner.env
    config = runner.config
    t_ep = runner.t_ep
    mapping = getattr(args, 'eval_mapping', None)
    reward_multiplier = mapping.reward_multiplier if mapping is not None else 1.0

    action_streams = nullcontext()
    if env.use_bs_agent:
        _check_hcoma_policy(model, getattr(args, 'joint', False))
        if hasattr(model, 'evaluation_action_streams'):
            action_streams = model.evaluation_action_streams(args.seed)

    was_training = getattr(model, 'training', None)
    model.clear_dq()
    model.eval()
    try:
        with torch.no_grad(), action_streams:
            episodes_return, episodes_len = 0, 0
            next_reward_step = 0

            def consume_ready_rewards():
                nonlocal next_reward_step, target_return, episodes_return, episodes_len
                next_reward_step, ready_rewards = env.get_ready_rewards(
                    next_reward_step, t_ep
                )
                for raw_reward in ready_rewards:
                    reward = process_reward_fn(raw_reward)
                    target_return = (target_return - reward * reward_multiplier) / args.gamma
                    episodes_return += reward
                    episodes_len += 1

            while True:
                env.start()
                if env.is_decision_time(t_ep):
                    consume_ready_rewards()
                    actions = _sample_actions(env, model, args, target_return, t_ep)
                    env.apply_decision(t_ep, actions)
                    t_ep += 1
                    runner.t_ep = t_ep

                env.run()
                if env.is_drained():
                    env.check_finalized_rewards(t_ep)
                    consume_ready_rewards()
                    break
                env.sys_time += 1

            runner.t_ep = t_ep
            metrics = _evaluation_metrics(env, config, compute_detailed)
            metrics['episodes_return'] = episodes_return
            metrics['episodes_len'] = episodes_len
            return metrics
    finally:
        # Restore the mode the model was in before evaluation, even on errors.
        if was_training is False:
            restore_eval = getattr(model, 'eval', None)
            if callable(restore_eval):
                restore_eval()
        elif was_training is True:
            restore_train = getattr(model, 'train', None)
            if callable(restore_train):
                restore_train()


class Runner:
    def __init__(self, config=None):
        self.config = config if config is not None else get_config('config')
        self.t_env = 0
        self.t_ep = 0
        self.t_ep_max = self.config['RL_config']['max_seq_length']
        self.penalty = self.config['AR_env_config']['penalty']

    def reset(self):
        self.t_ep = 0
        self.env = Env(self.config)

    def evaluate_on_AR_Env(self, args, model, target_return, process_reward_fn=None):
        with isolated_random_seed(args.seed):
            return self._evaluate_on_AR_Env(
                args, model, target_return, process_reward_fn
            )

    def _evaluate_on_AR_Env(self, args, model, target_return, process_reward_fn=None):
        self.reset()
        eval_start = time.time()
        metrics = _run_episode(
            self, model, args, target_return, process_reward_fn,
            compute_detailed=False,
        )
        return {
            'time/evaluation': time.time() - eval_start,
            'episodes_return': metrics['episodes_return'],
            'episodes_len': metrics['episodes_len'],
            'sum': metrics['sum'],
            'std': metrics['std'],
            'indicators': metrics['sum'] - self.penalty * metrics['std'],
        }
