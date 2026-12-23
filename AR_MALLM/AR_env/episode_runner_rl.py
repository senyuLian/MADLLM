import os
import json
import numpy as np

from .AR_env_rl import Env
from .User import ObT
from .episode_batch import Episode_Batch


class EpisodeRunner:
    def __init__(self, config):
        self.config = config
        self.t_env = 0
        self.t_ep = 0
        self.t_ep_max = self.config['RL_config']['max_seq_length']

        # 初始化数据收集相关变量
        self.training_data = []  # 存储训练过程中的所有数据
        self.current_episode_data = []  # 临时存储当前episode的数据
        self.current_episode = 0  # 当前episode编号

    def setup(self, mac):
        self.mac = mac

    def reset(self):
        self.t_ep = 0
        self.env = Env(self.config)
        batch_config = dict(
            self.config,
            env_config={
                **self.config['env_config'],
                'n_agent': self.env.n_agent,
                'n_state': self.env.n_obs * self.env.n_agent + 2 * self.env.max_user_num,
            },
            RL_config={**self.config['RL_config'], 'batch_size': 1},
        )
        self.batch = Episode_Batch(config=batch_config)

        # 清空当前episode数据
        self.current_episode_data = []

    def save_training_data(self, filename='training_data.json'):
        """保存训练数据到文件"""
        if not os.path.exists(self.config['Ex_config']['res_path']):
            os.makedirs(self.config['Ex_config']['res_path'])
        
        filepath = os.path.join(self.config['Ex_config']['res_path'], filename)
        with open(filepath, 'w') as f:
            json.dump(self.training_data, f, indent=2)
        
        print(f"Training data saved to {filepath}")



    def run(self, test_mode, *, save_records=True):
        self.reset()

        while True:
            self.env.start()
            if self.env.is_decision_time(self.t_ep):
                obs = self.env.get_obs()
                available = self.env.get_decision_avail_actions()
                self.batch.update_batch('state', self.env.get_state(obs), self.t_ep)
                self.batch.update_batch('obs', obs, self.t_ep)
                self.batch.update_batch('avail_actions', available, self.t_ep)
                t_env = self.t_env + self.t_ep if self.env.use_bs_agent else self.t_env
                actions = self.mac.select_actions(
                    self.batch, t_ep=self.t_ep, t_env=t_env, test_mode=test_mode
                )
                self.env.apply_decision(self.t_ep, actions[0])
                for agent_id in np.flatnonzero(self.env.get_agent_active_mask()):
                    agent_id = int(agent_id)
                    self.current_episode_data.append({
                        'episode': self.current_episode,
                        'step': self.t_ep,
                        'agent_id': agent_id,
                        'obs': obs[agent_id].tolist(),
                        'agent_action': int(actions[0][agent_id]),
                        'pre_r': self.env.get_tp_pre_add_r(self.t_ep - 1, agent_id),
                        'agent_active': True,
                        'agent_done': False,
                        'timestamp': self.env.sys_time,
                    })

                self.batch.update_batch('actions', actions, self.t_ep)
                self.t_ep += 1

            self.env.run()
            if self.env.is_drained():
                self.env.check_finalized_rewards(self.t_ep)
                last_obs = self.env.get_obs()
                self.batch.update_batch('state', self.env.get_state(last_obs), self.t_ep)
                self.batch.update_batch('obs', last_obs, self.t_ep)
                self.batch.update_batch('avail_actions', self.env.get_avail_actions(), self.t_ep)
                if self.t_ep > 0:
                    self.batch.update_batch('terminated', 1, self.t_ep - 1)
                    t_env = self.t_env + self.t_ep if self.env.use_bs_agent else self.t_env
                    last_actions = self.mac.select_actions(
                        self.batch, t_ep=self.t_ep, t_env=t_env, test_mode=test_mode
                    )
                    self.batch.update_batch('actions', last_actions, self.t_ep)
                break
            self.env.sys_time += 1

        rewards = self.env.get_training_rewards()
        sum_reward = np.sum(rewards)
        individual_rewards = [self.env.get_tp_reward(step) for step in range(self.t_ep)]
        for step in range(self.t_ep):
            self.batch.update_batch('reward', rewards[step], step)
        for data in self.current_episode_data:
            step, agent = data['step'], data['agent_id']
            data['agent_reward'] = (
                float(individual_rewards[step][agent]) if agent < self.env.max_user_num else 0.0
            )
            data['reward'] = float(rewards[step])
            data['agent_done'] = step == self.t_ep - 1

        if not test_mode:
            self.t_env += self.t_ep

        ############
        # 将当前episode数据添加到总数据中
        self.training_data.extend(self.current_episode_data)
        # 定期保存数据
        if save_records:
            self.save_training_data(f'training_data_ep{self.current_episode}.json')
        self.current_episode += 1
        #############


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

        sum = np.sum(user_sum)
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

        if std == all_std:
            print('yes')

        return self.batch, sum, std, all_std, sum_reward, ctime_lst



