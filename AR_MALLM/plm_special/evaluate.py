import torch
import time
from rw_config import get_config
from AR_env.User import update_time, ObT
import numpy as np
from plm_special.utils.utils import isolated_random_seed
from AR_env.AR_env_rl import Env


def sample_joint_actions(
    env,
    model,
    observations,
    target_return,
    timestep,
    initial_actions,
    clear_new_users=False,
):
    active_mask = np.asarray([
        user.active_flag and not user.stop_flag
        for user in env.Users
    ], dtype=np.bool_)
    forced_actions = {
        user_id: initial_actions[user_id]
        for user_id in env.newest_arrive_user
        if active_mask[user_id]
    }
    actions = model.sample_joint(
        observations,
        active_mask,
        target_return,
        timestep,
        forced_actions=forced_actions,
    )
    if clear_new_users:
        for user_id in list(env.newest_arrive_user):
            if (env.sys_time - update_time) in env.stage_time:
                env.newest_arrive_user.remove(user_id)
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
    t_ep_max = runner.t_ep_max
    t_ep = runner.t_ep

    was_training = getattr(model, 'training', None)
    model.clear_dq()
    model.eval()
    try:
        with torch.no_grad():
            episodes_return, episodes_len = 0, 0
            next_reward_step = 0

            def consume_ready_rewards():
                nonlocal next_reward_step, target_return, episodes_return, episodes_len
                next_reward_step, ready_rewards = env.get_ready_rewards(
                    next_reward_step, t_ep
                )
                for raw_reward in ready_rewards:
                    reward = process_reward_fn(raw_reward)
                    target_return = (target_return - reward) / args.gamma
                    episodes_return += reward
                    episodes_len += 1

            actions = np.zeros((1, env.max_user_num))  # 形状为(1, n_agents)

            while True:
                env.start()
                if (
                    t_ep >= t_ep_max
                    and not env.can_drain_after_action_horizon()
                ):
                    raise RuntimeError(
                        'max_seq_length reached before all users had a scheduled stop time'
                    )

                if env.sys_time % update_time == 0:
                    consume_ready_rewards()

                for i in range(env.max_user_num):
                    if env.Users[i].active_flag and t_ep < t_ep_max:
                        env.user_active_flag[t_ep][i] = 1

                is_stage_time = (
                    env.sys_time - update_time in env.stage_time
                    or env.sys_time in env.stage_time
                )
                if (
                    t_ep < t_ep_max
                    and not env.stopflag
                    and is_stage_time
                ):
                    obs = env.get_obs()
                    if getattr(args, 'joint', False):
                        actions[0] = sample_joint_actions(
                            env,
                            model,
                            obs,
                            target_return,
                            t_ep,
                            config['AR_env_config']['init_actions'],
                            clear_new_users=True,
                        )
                    else:
                        for user_id in range(env.max_user_num):
                            user = env.Users[user_id]
                            if user_id in env.newest_arrive_user:
                                continue
                            if not user.active_flag or user.stop_flag:
                                continue
                            user_obs = obs[user_id].float().unsqueeze(0).unsqueeze(0)
                            pre_r = env.get_tp_pre_add_r(t_ep - 1, user_id) if t_ep > 0 else 0
                            if getattr(args, 'ablate_pre_r', False):
                                pre_r = args.pre_r_constant
                            user_action = model.sample(user_id, pre_r, user_obs, target_return, t_ep)
                            actions[0][user_id] = user_action
                        for user_id in list(env.newest_arrive_user):
                            initial_action = config['AR_env_config']['init_actions'][user_id]
                            pre_r = env.get_tp_pre_add_r(t_ep - 1, user_id) if t_ep > 0 else 0
                            if getattr(args, 'ablate_pre_r', False):
                                pre_r = args.pre_r_constant
                            user_obs = obs[user_id].float().unsqueeze(0).unsqueeze(0)
                            actions[0][user_id] = model.sample(
                                user_id,
                                pre_r,
                                user_obs,
                                target_return,
                                t_ep,
                                forced_action=initial_action,
                            )
                            if (env.sys_time - update_time) in env.stage_time:
                                env.newest_arrive_user.remove(user_id)

                    env.register_reward_step(t_ep)
                    for user in env.Users:  # 更新用户对象
                        if user.stop_flag is False and user.active_flag is True:
                            user.update_parameters(
                                env.sys_time, env.user_alg_name,
                                action=int(actions[0][user.id]), t_ep=t_ep,
                            )
                            env.register_step_queries(t_ep, user)
                            env.schedule_user_stop_if_due(user)
                            env.queries_num += len(user.cur_query_list)
                    t_ep += 1
                    runner.t_ep = t_ep

                elif (
                    t_ep < t_ep_max
                    and env.sys_time % update_time == 0
                    and not env.stopflag
                ):
                    obs = env.get_obs()
                    if getattr(args, 'joint', False):
                        actions[0] = sample_joint_actions(
                            env,
                            model,
                            obs,
                            target_return,
                            t_ep,
                            config['AR_env_config']['init_actions'],
                        )
                    else:
                        for user_id in range(env.max_user_num):
                            user = env.Users[user_id]
                            if user_id in env.newest_arrive_user:
                                continue
                            if not user.active_flag or user.stop_flag:
                                continue
                            user_obs = obs[user_id].float().unsqueeze(0).unsqueeze(0)
                            pre_r = env.get_tp_pre_add_r(t_ep - 1, user_id) if t_ep > 0 else 0
                            if getattr(args, 'ablate_pre_r', False):
                                pre_r = args.pre_r_constant
                            user_action = model.sample(user_id, pre_r, user_obs, target_return, t_ep)
                            actions[0][user_id] = user_action
                    env.register_reward_step(t_ep)
                    for user in env.Users:
                        if user.stop_flag is False and user.active_flag is True:
                            user.update_parameters(
                                env.sys_time, env.user_alg_name,
                                action=int(actions[0][user.id]), t_ep=t_ep,
                            )
                            env.register_step_queries(t_ep, user)
                            env.schedule_user_stop_if_due(user)
                            env.queries_num += len(user.cur_query_list)
                    t_ep += 1
                    runner.t_ep = t_ep

                env.run()
                if env.is_drained():
                    consume_ready_rewards()
                    if next_reward_step < t_ep:
                        raise RuntimeError(
                            f'environment drained before reward timestep {next_reward_step} was finalized'
                        )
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
