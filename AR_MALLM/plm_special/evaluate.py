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
        if process_reward_fn is None:
            process_reward_fn = lambda x: x
        self.reset()
        model.clear_dq()
        eval_log = {}
        eval_start = time.time()

        model.eval()

        with torch.no_grad():
            episodes_return, episodes_len = 0, 0
            next_reward_step = 0

            def consume_ready_rewards():
                nonlocal next_reward_step, target_return, episodes_return, episodes_len
                next_reward_step, ready_rewards = self.env.get_ready_rewards(
                    next_reward_step, self.t_ep
                )
                for raw_reward in ready_rewards:
                    reward = process_reward_fn(raw_reward)
                    target_return = (target_return - reward) / args.gamma
                    episodes_return += reward
                    episodes_len += 1

            actions = np.zeros((1, self.env.max_user_num))  # 形状为(1, n_agents)
      
            while True:
                self.env.start()
                if (
                    self.t_ep >= self.t_ep_max
                    and not self.env.can_drain_after_action_horizon()
                ):
                    raise RuntimeError(
                        'max_seq_length reached before all users had a scheduled stop time'
                    )

                if self.env.sys_time % update_time == 0:
                    consume_ready_rewards()

                for i in range(self.env.max_user_num):
                    if self.env.Users[i].active_flag and self.t_ep < self.t_ep_max:
                        self.env.user_active_flag[self.t_ep][i] = 1

                is_stage_time = (
                    self.env.sys_time - update_time in self.env.stage_time
                    or self.env.sys_time in self.env.stage_time
                )
                if (
                    self.t_ep < self.t_ep_max
                    and not self.env.stopflag
                    and is_stage_time
                ):
                    obs = self.env.get_obs()
                    if getattr(args, 'joint', False):
                        actions[0] = sample_joint_actions(
                            self.env,
                            model,
                            obs,
                            target_return,
                            self.t_ep,
                            self.config['AR_env_config']['init_actions'],
                            clear_new_users=True,
                        )
                    else:
                        for user_id in range(self.env.max_user_num):
                            user = self.env.Users[user_id]
                            if user_id in self.env.newest_arrive_user:
                                continue
                            if not user.active_flag or user.stop_flag:
                                continue
                            user_obs = obs[user_id].float().unsqueeze(0).unsqueeze(0)
                            pre_r = self.env.get_tp_pre_add_r(self.t_ep - 1, user_id) if self.t_ep > 0 else 0
                            if getattr(args, 'ablate_pre_r', False):
                                pre_r = args.pre_r_constant
                            user_action = model.sample(user_id, pre_r, user_obs, target_return, self.t_ep)
                            actions[0][user_id] = user_action
                        for user_id in list(self.env.newest_arrive_user):
                            initial_action = self.config['AR_env_config']['init_actions'][user_id]
                            pre_r = self.env.get_tp_pre_add_r(self.t_ep - 1, user_id) if self.t_ep > 0 else 0
                            if getattr(args, 'ablate_pre_r', False):
                                pre_r = args.pre_r_constant
                            user_obs = obs[user_id].float().unsqueeze(0).unsqueeze(0)
                            actions[0][user_id] = model.sample(
                                user_id,
                                pre_r,
                                user_obs,
                                target_return,
                                self.t_ep,
                                forced_action=initial_action,
                            )
                            if (self.env.sys_time - update_time) in self.env.stage_time:
                                self.env.newest_arrive_user.remove(user_id)

                    self.env.register_reward_step(self.t_ep)
                    for user in self.env.Users: ###更新用户对象
                        if user.stop_flag is False and user.active_flag is True:
                            user.update_parameters(self.env.sys_time, self.env.user_alg_name, action=int(actions[0][user.id]), t_ep=self.t_ep)
                            self.env.register_step_queries(self.t_ep, user)
                            self.env.schedule_user_stop_if_due(user)
                            self.env.queries_num += len(user.cur_query_list)
                    self.t_ep += 1


                elif (
                    self.t_ep < self.t_ep_max
                    and self.env.sys_time % update_time == 0
                    and not self.env.stopflag
                ):

                    obs = self.env.get_obs()
                    if getattr(args, 'joint', False):
                        actions[0] = sample_joint_actions(
                            self.env,
                            model,
                            obs,
                            target_return,
                            self.t_ep,
                            self.config['AR_env_config']['init_actions'],
                        )
                    else:
                        for user_id in range(self.env.max_user_num):
                            user = self.env.Users[user_id]
                            if user_id in self.env.newest_arrive_user:
                                continue
                            if not user.active_flag or user.stop_flag:
                                continue
                            user_obs = obs[user_id].float().unsqueeze(0).unsqueeze(0)
                            pre_r = self.env.get_tp_pre_add_r(self.t_ep - 1, user_id) if self.t_ep > 0 else 0
                            if getattr(args, 'ablate_pre_r', False):
                                pre_r = args.pre_r_constant
                            user_action = model.sample(user_id, pre_r, user_obs, target_return, self.t_ep)
                            actions[0][user_id] = user_action
                    self.env.register_reward_step(self.t_ep)
                    for user in self.env.Users:
                        if user.stop_flag is False and user.active_flag is True:
                            user.update_parameters(self.env.sys_time, self.env.user_alg_name, action=actions[0][user.id], t_ep=self.t_ep)
                            self.env.register_step_queries(self.t_ep, user)
                            self.env.schedule_user_stop_if_due(user)
                            self.env.queries_num += len(user.cur_query_list)
                    self.t_ep += 1

                self.env.run()
                if self.env.is_drained():
                    consume_ready_rewards()
                    if next_reward_step < self.t_ep:
                        raise RuntimeError(
                            f'environment drained before reward timestep {next_reward_step} was finalized'
                        )
                    break
                self.env.sys_time += 1
            
            ctime_lst = []
            for i in range(len(self.env.User_Qos_memory)):
                start_time = self.env.User_Qos_memory[i][3]
                end_time = self.env.User_Qos_memory[i][4]
                ctime_lst.append((end_time-start_time) * ObT)

            user_t = []
            user_y = []

            for i in range(0, self.env.max_user_num):
                user_t.append([])
                user_y.append([])

            for i in range(0, len(self.env.User_Qos_memory)):
                for j in range(0, self.env.max_user_num):
                    if self.env.User_Qos_memory[i][0] == j:
                        user_t[j].append(self.env.User_Qos_memory[i][3])
                        user_y[j].append(self.env.User_Qos_memory[i][1])

            user_sum = np.zeros(self.env.max_user_num)
            for i in range(self.env.max_user_num):
                user_sum[i] = np.sum(user_y[i])

            sum = np.sum(user_sum) #所有用户所有请求的qos之和
            std = np.std(user_sum)

            # the following part is for stage evaluation
            stage_time = self.config['AR_env_config']['user_arrive_time']
            user_active_time = self.config['AR_env_config']['user_active_time'] / ObT  # 每位用户活跃的时间, 单位ObT
            real_stage_time = np.append(np.array(stage_time), np.array(stage_time) + np.ones(self.env.max_user_num) * user_active_time)
            stages = []
            for i in range(len(real_stage_time) - 3):
                stages.append([real_stage_time[i + 1], real_stage_time[i + 2]])

            stages_index = [[0, end] for end in range(2, self.env.max_user_num + 1)] + \
                           [[start, self.env.max_user_num] for start in range(1, self.env.max_user_num - 1)]

            user_sum4stages = np.zeros([len(stages), self.env.max_user_num])
            for i in range(self.env.max_user_num):
                for j in range(len(user_t[i])):
                    for k in range(len(stages)):
                        if stages[k][0] <= user_t[i][j] < stages[k][1]:
                            user_sum4stages[k][i] += user_y[i][j]
            sum4stages = np.zeros(len(stages))
            std4stages = np.zeros(len(stages))
            for k in range(len(stages)):
                sum4stages[k] = np.sum(user_sum4stages[k])
                std4stages[k] = np.std(user_sum4stages[k][stages_index[k][0]:stages_index[k][1]])
            all_std = np.sum(std4stages)

            eval_log.update({
                'time/evaluation': time.time() - eval_start,
                'episodes_return': episodes_return,
                'episodes_len': episodes_len,
                'sum':sum,
                'std':std,
                'indicators':sum-self.penalty*std
            })
            
        # 注意恢复为训练模式 (如果你评估完还要继续训练，由调用方恢复更好，这里做提醒)
        # model.train()
        return eval_log
