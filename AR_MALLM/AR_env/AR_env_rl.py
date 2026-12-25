"""AR/MEC simulation aligned with COMA-AR-5-FINAL (2bbcb5f)."""

from .User import User, ObT, update_time
from .BaseStation import BS_ACTION_COUNT, BaseStation, Batch
import numpy as np
import torch as th
import math
from .assist_func import one_hot
import copy
from collections import defaultdict
from rw_config import get_bs_agent_ids


def normalize_user_window(obs):
    """Scale the two delay, upload and QoS windows for the 24-feature observation."""
    return (
        obs[0] / 2000,
        (obs[1] - 2.4) / (240 - 2.4) if obs[1] != 0 else 0,
        obs[2] / 2000,
        (obs[3] - 2.4) / (240 - 2.4) if obs[3] != 0 else 0,
        obs[4] / 60,
        obs[5] / 60,
    )


class Env(object):
    def __init__(self, config):
        self.realstopflag = False
        self.stopflag = False

        self.max_t_ep = config['RL_config']['max_seq_length']

        self.Users = []  # 用户列表
        self.User_num = 0  # 活跃用户数量
        self.next_user_id = 0  # 已离开的用户不影响后续用户的到达顺序
        self.init_actions = config['AR_env_config'].get('init_actions', ())
        self.max_user_num = config['AR_env_config']['max_user_num']  # 最大用户数量
        self.user_active_flag = np.zeros([self.max_t_ep, self.max_user_num])

        self.bs_alg_name = config['AR_env_config']['BS_alg']
        self.query_arrival_time_list = []  # 记录所有请求到达时间
        self.sys_time = 0  # 系统时间，单位ObT

        self.n_action = config['agent_config']['n_action']
        self.n_obs = config['agent_config']['n_obs']

        # 基站作为异构智能体加入: 用户下标 0..max_user_num-1,
        # 基站下标 max_user_num..max_user_num+bs_num-1.
        # 原 COMA 训练方式 (BS_alg='new_heur_inter') 下不启用基站智能体, agent 数量仍为 max_user_num
        self.bs_agent_ids = get_bs_agent_ids(config)
        self.bs_agent_id = self.bs_agent_ids[0] if self.bs_agent_ids else None  # 兼容单基站调用方
        self.use_bs_agent = bool(self.bs_agent_ids)
        self.bs_num = len(self.bs_agent_ids)
        self.n_agent = self.max_user_num + self.bs_num
        self.decision_actions = np.zeros((self.max_t_ep, self.n_agent), dtype=np.int64)
        # 方案 A: 多个基站智能体共享同一个请求队列, 每个智能体控制集群中的一个 GPU
        self.BaseStation = BaseStation(gpu_num=max(self.bs_num, 1))
        self.last_bs_action = [0] * self.bs_num  # 各基站上一步动作, 0 为 noop, 1..14 为 (size_log, model)
        self.bs_schedule_config = [None] * self.bs_num  # 各基站当前生效的调度配置 (size_log, model), None 表示 noop
        self.bs_action_history = []

        self.Qos_memory = []  # 保存请求的用户以及QoS
        self.User_Qos_memory = []  # 保存用户角度的请求
        self._expected_queries_by_step = defaultdict(int)
        self._resolved_queries_by_step = defaultdict(int)
        self._registered_reward_steps = set()
        self._registered_query_ids = set()
        self._cleaned_bin_count = 0
        self._current_reward_step = -1
        self._qos_by_dispatch_step = defaultdict(dict)
        self.queries_num = 0  # 系统在时间段内处理的请求数量
        self.Batches = []  # 记录系统的batch选择

        self.newest_arrive_user = []  # 记录最新到达用户的id
        self.user_arrive_time = config['AR_env_config']['user_arrive_time']  # 3位用户到达的时间
        self.stage_time = self.user_arrive_time  # 有用户到达的stage开始的时间
        self.user_active_time = config['AR_env_config']['user_active_time'] / ObT  # 每位用户活跃的时间, 单位ObT
        self.real_stage_time = np.append(np.array(self.stage_time), np.array(self.stage_time) + np.ones(self.max_user_num) * self.user_active_time)
        self.real_stage_t_ep = (self.real_stage_time * ObT).astype(np.int32)

        self.penalty = config['AR_env_config']['penalty']
        self.throughput = config['AR_env_config']['throughput']
        self.gpu_process_up = config['AR_env_config']['gpu_process_up']

        self.max_band = config['AR_env_config']['max_band']
        self.min_band = config['AR_env_config']['min_band']
        self.users_band_traces = []
        self.user_alg_name = config['AR_env_config']['user_alg']
        self.normalize_r_flag = config['RL_config']['normalize_r_flag']
        if 'fix' in config['AR_env_config']['user_band_trace']:
            for i in range(self.max_user_num):
                band = np.array([config['AR_env_config']['fixed_band'][i]])
                self.users_band_traces.append(band.repeat(config['AR_env_config']['user_active_time']))
        else:
            self.users_band_traces_id = np.loadtxt(config['AR_env_config']['user_band_trace_path']
                                                   + config['AR_env_config']['user_band_trace'] + '/ids')[config['AR_env_config']['user_band_trace_group_id']]
            for i in range(self.max_user_num):
                self.users_band_traces.append(np.loadtxt(config['AR_env_config']['user_band_trace_path']
                                                         + config['AR_env_config']['user_band_trace'] + '/band_trace_' + str(int(self.users_band_traces_id[i]))) * 1000)
        for i in range(self.max_user_num):
            self.Users.append(User(i, band_trace=self.users_band_traces[i]))

    def start(self):
        # 加入新用户
        while (self.next_user_id < self.max_user_num
               and self.sys_time == self.user_arrive_time[self.next_user_id]):
            self.Users[self.next_user_id].activate(self.sys_time)
            self.newest_arrive_user.append(self.next_user_id)
            self.next_user_id += 1
            self.User_num += 1

        # 将每个用户各自缓存中已经到达基站的请求放入基站
        for user in self.Users:
            while len(user.cur_query_list):
                if user.cur_query_list[0].arrivalTime == self.sys_time:
                    self.BaseStation.Histogram.add_in_gram(user.cur_query_list.pop(0))
                    self.query_arrival_time_list.append([self.sys_time, user.id])
                else:
                    break

        # 将已超时的请求从直方图中取出
        self._cleanup_expired_queries()

        # 更新用户的状态
        for i in range(len(self.Users)):
            if self.sys_time == self.Users[i].stop_time and self.Users[i].active_flag is True:
                self.Users[i].stop_flag = True
            if self.Users[i].stop_flag is True and self.Users[i].real_stop_flag is False:
                self.Users[i].real_stop_flag = True
                self.Users[i].deactivate()
                self.User_num -= 1

        # 更新环境截止状态
        self.stopflag = True
        if len(self.Users) > 0:
            for user in self.Users:
                if user.stop_flag is False:
                    self.stopflag = False

        self.realstopflag = False

    def _cleanup_expired_queries(self):
        """Mark requests in expired histogram bins as timed out.

        Only bins that have newly fallen below the cleanup threshold are
        visited, so the per-step cost is O(new bins) instead of scanning all
        historical bins every millisecond. Newly arriving requests always map
        to bins at or after the current time bin and therefore never land in an
        already-cleaned bin.
        """
        histogram = self.BaseStation.Histogram
        if len(histogram.query_bins) == 0:
            return
        bin_ID_now = int(self.sys_time / histogram.deltaT)
        cleanup_limit = max(0, min(bin_ID_now - 5, len(histogram.query_bins)))
        if cleanup_limit <= self._cleaned_bin_count:
            return
        for i in range(self._cleaned_bin_count, cleanup_limit):
            while len(histogram.query_bins[i]) > 0:
                query_temp = histogram.query_bins[i].pop(0)
                query_temp.end_flag = True
                query_temp.end_time = query_temp.geneTime + query_temp.hardddl
                query_temp.QoS = 0
                query_temp.User_QoS = 0
                self._record_query_qos(query_temp)
        self._cleaned_bin_count = cleanup_limit

    def _is_stage_time(self):
        return self.sys_time in self.stage_time or self.sys_time - update_time in self.stage_time

    def is_decision_time(self, step):
        if step >= self.max_t_ep:
            if not self.can_drain_after_action_horizon():
                raise RuntimeError(
                    'max_seq_length reached before all users had a scheduled stop time'
                )
            return False
        return not self.stopflag and (self._is_stage_time() or self.sys_time % update_time == 0)

    def get_agent_active_mask(self):
        active = [user.active_flag and not user.stop_flag for user in self.Users]
        if self.use_bs_agent:
            active.extend([True] * self.bs_num)
        return np.asarray(active, dtype=bool)

    def get_decision_avail_actions(self):
        available = self.get_avail_actions()
        if self._is_stage_time():
            for user_id in self.newest_arrive_user:
                if not self.Users[user_id].active_flag:
                    continue
                action = self.init_actions[user_id]
                if not 0 <= action < self.n_action or not available[user_id, action]:
                    raise ValueError(f'invalid initial action {action} for user {user_id}')
                available[user_id].zero_()
                available[user_id, action] = 1
        return available

    def apply_decision(self, step, actions):
        actions = np.asarray(actions)
        if (
            actions.shape != (self.n_agent,)
            or actions.dtype.kind not in 'iuf'
            or not np.isfinite(actions).all()
            or np.any(actions != np.floor(actions))
            or np.any((actions < 0) | (actions >= self.n_action))
        ):
            raise ValueError(f'expected {self.n_agent} integer actions in [0, {self.n_action})')
        actions = actions.astype(np.int64, copy=False)
        available = self.get_decision_avail_actions()
        if not np.asarray(available)[np.arange(self.n_agent), actions].all():
            raise ValueError(f'unavailable action at decision step {step}: {actions.tolist()}')
        self.decision_actions[step] = actions

        if self._is_stage_time():
            for user_id in list(self.newest_arrive_user):
                user = self.Users[user_id]
                if not user.active_flag or self.sys_time >= user.gene_time + update_time:
                    self.newest_arrive_user.remove(user_id)

        self.register_reward_step(step)
        for user in self.Users:
            if user.active_flag and not user.stop_flag:
                self.user_active_flag[step, user.id] = 1
                user.update_parameters(
                    self.sys_time, self.user_alg_name, action=int(actions[user.id]), t_ep=step
                )
                self.register_step_queries(step, user)
                self.schedule_user_stop_if_due(user)
                self.queries_num += len(user.cur_query_list)
        if self.use_bs_agent:
            for bs_idx, agent_id in enumerate(self.bs_agent_ids):
                bs_action = int(actions[agent_id])
                self.apply_bs_action(bs_action, bs_idx)
                self.bs_action_history.append({
                    'bs_idx': bs_idx, 'agent_id': agent_id,
                    'step': step, 'timestamp': self.sys_time, 'action': bs_action,
                })

    def check_finalized_rewards(self, decision_steps):
        for step in range(decision_steps):
            if not self.reward_step_is_ready(step):
                raise RuntimeError(f'environment drained before reward timestep {step} was finalized')

    def register_reward_step(self, t_ep):
        if not 0 <= t_ep < self.max_t_ep:
            raise ValueError(f'timestep must be in [0, {self.max_t_ep}), got {t_ep}')
        self._registered_reward_steps.add(t_ep)
        self._current_reward_step = max(self._current_reward_step, t_ep)

    def register_step_queries(self, t_ep, user):
        self.register_reward_step(t_ep)
        for query in user.cur_query_list:
            if query.t_ep != t_ep:
                continue
            query_key = (query.user_id, query.id)
            if query_key in self._registered_query_ids:
                continue
            self._registered_query_ids.add(query_key)
            self._expected_queries_by_step[t_ep] += 1

    def reward_step_is_ready(self, t_ep):
        return (
            t_ep in self._registered_reward_steps
            and self._resolved_queries_by_step[t_ep] >= self._expected_queries_by_step[t_ep]
        )

    def get_training_rewards(self):
        if self.use_bs_agent:
            return self.get_hcoma_training_reward()
        return self.get_all_reward()

    def get_ready_rewards(self, first_step, before_step):
        """Read feedback at a decision boundary or after the environment drains."""
        if self.use_bs_agent:
            # Each earlier dispatch interval is now closed. Final-tail dispatches
            # belong to the last action and are consumed only after draining.
            values = self.get_hcoma_training_reward()[first_step:before_step].tolist()
            return before_step, values

        rewards = []
        while first_step < before_step and self.reward_step_is_ready(first_step):
            rewards.append(self.get_current_reward(first_step))
            first_step += 1
        return first_step, rewards

    def is_drained(self):
        if not self.stopflag or self.BaseStation.Histogram.compute() > 0:
            return False
        if any(user.cur_query_list for user in self.Users):
            return False
        return not any(gpu.busy_flag for gpu in self.BaseStation.gpu_cluster)

    def can_drain_after_action_horizon(self):
        return all(
            user.real_stop_flag or (user.active_flag and user.stop_time >= 0)
            for user in self.Users
        )

    def schedule_user_stop_if_due(self, user):
        final_action_time = user.gene_time + self.user_active_time - update_time
        if self.sys_time != final_action_time:
            return

        last_arrival_time = (
            user.cur_query_list[-1].arrivalTime
            if user.cur_query_list
            else self.sys_time + 1
        )
        user.stop_time = max(self.sys_time + 1, last_arrival_time)
        if user.cur_query_list:
            user.last_query = user.cur_query_list[-1]

    def _record_query_qos(self, query):
        self.Qos_memory.append([
            query.user_id, query.QoS, query.id, query.geneTime, query.end_time,
        ])
        self.User_Qos_memory.append([
            query.user_id, query.User_QoS, query.id, query.geneTime,
            query.end_time, query.t_ep,
        ])
        if query.end_flag and 0 <= query.user_id < len(self.Users):
            self.Users[query.user_id].record_completed_query(query)
        if query.t_ep >= 0:
            self._resolved_queries_by_step[query.t_ep] += 1
            if self.use_bs_agent and self._current_reward_step >= 0 and query.User_QoS != 0:
                by_generation = self._qos_by_dispatch_step[self._current_reward_step]
                if query.t_ep not in by_generation:
                    by_generation[query.t_ep] = np.zeros(self.max_user_num)
                by_generation[query.t_ep][query.user_id] += query.User_QoS

    def run(self):
        step_flag = -1
        # 更新所有gpu的状态
        for gpu in self.BaseStation.gpu_cluster:
            gpu.update(self.sys_time)
        # RL 基站模式: 当前生效配置在 GPU 空闲时持续自动配置下一批,
        # 这样 1s 决策周期内可以连续处理多个 batch, 不会因等待下一次决策而空转
        if self.bs_alg_name == 'rl':
            for bs_idx, gpu in enumerate(self.BaseStation.gpu_cluster):
                cfg = self.bs_schedule_config[bs_idx]
                if cfg is not None and gpu.busy_flag is False and gpu.batch_flag is False:
                    self._schedule_bs_batch(gpu, size_log=cfg[0], model=cfg[1])
        # 如果有空闲的gpu，并且该gpu还未进行决策，则在系统进行一次step操作
        for gpu in self.BaseStation.gpu_cluster:
            if gpu.busy_flag is False and gpu.batch_flag is False:
                step_flag = gpu.id

        for gpu in self.BaseStation.gpu_cluster:
            if gpu.batch_flag is True:
                if self.BaseStation.Histogram.compute() >= gpu.batch.real_size:

                    user_queries_process = self.batch_divide(gpu)

                    gpu.busy_flag = True
                    gpu.now_endTime = self.sys_time + int(gpu.batch.real_size /
                                                          gpu.batch.throughput / ObT)
                    gpu.batch_flag = False
                    batch_index = 0

                    while True:
                        for bin in self.BaseStation.Histogram.query_bins:
                            if len(bin) > 0:
                                for query in copy.copy(bin):
                                    for i in range(0, self.max_user_num):
                                        if query.user_id == i and user_queries_process[i] > 0:
                                            gpu.batch.batch_query.append(query)
                                            bin.remove(query)
                                            user_queries_process[i] -= 1
                                            batch_index += 1
                                    if batch_index == gpu.batch.real_size:
                                        break
                                if batch_index == gpu.batch.real_size:
                                    break
                            else:
                                continue
                        if batch_index == gpu.batch.real_size:
                            break
                    for query in gpu.batch.batch_query:
                        query.end_time = gpu.now_endTime
                        query.model = gpu.batch.model_type
                        query.end_flag = True
                        query.qos_compute()
                        query.user_qos_compute()
                        self._record_query_qos(query)
                    # 满批启动后该 GPU 已进入忙状态, 本轮不再处理该 GPU 的剩余请求
                    continue

                elif 0 < self.BaseStation.Histogram.compute() < gpu.batch.real_size and self.stopflag is True:
                    gpu.busy_flag = True
                    gpu.batch.size_log = int(np.log2(self.BaseStation.Histogram.compute())) + 1
                    gpu.batch.real_size = pow(2, gpu.batch.size_log)
                    gpu.batch.throughput = gpu.batch.throughputList[gpu.batch.gpu_type][gpu.batch.model_type][
                        gpu.batch.size_log]
                    gpu.now_endTime = self.sys_time + int(gpu.batch.real_size /
                                                          gpu.batch.throughput / ObT)
                    gpu.batch_flag = False
                    batch_index = 0
                    remain_quries = self.BaseStation.Histogram.compute()

                    while True:
                        for bin in self.BaseStation.Histogram.query_bins:
                            if len(bin) > 0:
                                while len(bin) > 0:
                                    batch_index += 1
                                    gpu.batch.batch_query.append(bin.pop(0))
                                    if batch_index == remain_quries:
                                        break
                                if batch_index == remain_quries:
                                    break
                            else:
                                continue
                        if batch_index == remain_quries:
                            break
                    for query in gpu.batch.batch_query:
                        query.end_time = gpu.now_endTime
                        query.model = gpu.batch.model_type
                        query.end_flag = True
                        query.qos_compute()
                        query.user_qos_compute()
                        self._record_query_qos(query)
                    # 最后一批由该 GPU 一次处理完, 清掉其他空闲 GPU 上已排队但无法启动的 batch
                    for other in self.BaseStation.gpu_cluster:
                        if other.id != gpu.id and other.busy_flag is False and other.batch_flag is True:
                            other.batch_flag = False
                            other.batch = None
        if step_flag >= 0:
            if self.bs_alg_name == 'new_heur_inter':
                self.choose_action_NewHeuristic(step_flag, 0.4, 0.8)
        # RL 基站模式下 stopflag 后不再有决策步, 自动安排剩余请求的 drain batch
        if self.bs_alg_name == 'rl' and self.stopflag is True:
            for bs_idx, gpu in enumerate(self.BaseStation.gpu_cluster):
                if gpu.busy_flag is False and gpu.batch_flag is False:
                    remain = self.BaseStation.Histogram.compute()
                    if remain > 0:
                        self._schedule_bs_batch(gpu, size_log=self._drain_size_log(remain),
                                                model=self._last_bs_model(bs_idx))
        self.realstopflag = self.is_drained()

    def _bs_action_to_config(self, action):
        """将基站动作解码为 (size_log, model), 非法/空闲动作返回 None """
        if action is None or action <= 0 or action >= BS_ACTION_COUNT:
            return None
        k = int(action) - 1
        return k // 2, k % 2  # size_log 0..6, model 0/1

    def _last_bs_model(self, bs_idx=0):
        cfg = self._bs_action_to_config(self.last_bs_action[bs_idx])
        return cfg[1] if cfg is not None else 0

    @staticmethod
    def _drain_size_log(remain):
        return min(6, int(np.log2(max(int(remain), 1))) + 1)

    def _schedule_bs_batch(self, gpu, size_log, model):
        gpu.batch_flag = True
        gpu.batch = Batch(size_log=size_log, model=model, gpu_type=1,
                          throughputlist=self.throughput, gpu_process_up=self.gpu_process_up)

    def apply_bs_action(self, action, bs_idx=0):
        """指定基站在决策时刻执行的动作 (由 runner 在 env.run() 前调用)

        bs_idx 为基站智能体下标 (0..bs_num-1)。动作 0 表示 noop, 关闭该基站的自动调度
        并取消尚未启动的待执行 batch; 动作 1..14 表示设置该基站当前生效的
        (size_log, model) 调度配置, GPU 空闲时会按该配置自动连续启动新的 batch,
        直到该基站下次改变动作。
        """
        if not self.use_bs_agent:
            return
        if not 0 <= bs_idx < self.bs_num:
            raise IndexError(f'bs_idx must be in [0, {self.bs_num}), got {bs_idx}')
        action = int(action)
        self.last_bs_action[bs_idx] = action if 0 <= action < BS_ACTION_COUNT else 0
        if self.bs_alg_name != 'rl':
            return
        cfg = self._bs_action_to_config(action)
        self.bs_schedule_config[bs_idx] = cfg
        gpu = self.BaseStation.gpu_cluster[bs_idx]
        if cfg is None:
            # noop: 取消该基站尚未启动的配置, 正在处理的 batch 不受影响
            if gpu.busy_flag is False:
                gpu.batch_flag = False
                gpu.batch = None
            return
        if gpu.busy_flag is False:
            self._schedule_bs_batch(gpu, size_log=cfg[0], model=cfg[1])

    def choose_action_NewHeuristic(self, gpu_id, a=0.5, k=0.5):
        size_log, model = self.get_heuristic_bs_config(a, k)
        self._schedule_bs_batch(self.BaseStation.gpu_cluster[gpu_id], size_log, model)
        self.Batches.append([size_log, model, self.sys_time])

    def get_heuristic_bs_config(self, a=0.5, k=0.5):
        """Choose batch parameters without scheduling a batch."""
        nt = self.BaseStation.Histogram.compute()  # 计算当前直方图中的请求数量
        rt = self.estimate_arrival_rate(2000)

        B_tiny = 0
        B_full = 0
        G = 1
        throughput = np.array(self.throughput)
        throughput = throughput * self.gpu_process_up
        while True:
            if B_tiny <= 6:
                x = (a * (pow(2, B_tiny) / throughput[G][0][B_tiny]) * rt + (1 - a) * nt) * k * 1.0
                if pow(2, B_tiny) >= x:
                    break
                else:
                    B_tiny += 1
            else:
                B_tiny = 6
                break
        while True:
            if B_full <= 6:
                x = (a * (pow(2, B_full) / throughput[G][1][B_full]) * rt + (1 - a) * nt) * k * 1.0
                if pow(2, B_full) >= x:
                    break
                else:
                    B_full += 1
            else:
                B_full = 6
                break
        if nt > 0:
            for bin in self.BaseStation.Histogram.query_bins:
                if len(bin) > 0:
                    gene_time = bin[0].geneTime
                    break
            end_time_full = self.sys_time + int(pow(2, B_full) / throughput[G][1][B_full] / ObT)
            end_time_tiny = self.sys_time + int(pow(2, B_tiny) / throughput[G][0][B_tiny] / ObT)
            if end_time_full - gene_time < 1000:
                QoS_full = 1
            elif end_time_full - gene_time > 2000:
                QoS_full = 0
            else:
                QoS_full = 1 - (end_time_full - gene_time - 1000) / (2000 - 1000)

            if end_time_tiny - gene_time < 1000:
                QoS_tiny = 0.6
            elif end_time_tiny - gene_time > 2000:
                QoS_tiny = 0
            else:
                QoS_tiny = (1 - (end_time_tiny - gene_time - 1000) / (2000 - 1000)) * 0.6

            return (B_full, 1) if QoS_full > QoS_tiny else (B_tiny, 0)
        return B_full, 1

    def estimate_arrival_rate(self, delta_t):
        query_num = 0
        if len(self.query_arrival_time_list) == 0:
            return 0.0
        if 0 < self.sys_time < delta_t:
            query_num = len(self.query_arrival_time_list)
        elif self.sys_time >= delta_t:
            while True:
                if self.query_arrival_time_list[-1-query_num][0] > self.sys_time - delta_t:
                    query_num += 1
                else:
                    break
                if query_num == len(self.query_arrival_time_list):
                    break
        return query_num / delta_t * 1000

    def get_state(self, obs=None):
        user_qos = np.zeros(self.max_user_num)
        for qos in self.User_Qos_memory:
            if np.max([time for time in self.real_stage_time if time <= self.sys_time]) <= qos[3] <= self.sys_time:
                user_qos[qos[0]] += qos[1]
        for i in range(len(user_qos)):
            user_qos[i] /= self.user_active_time * 60 * ObT
        user_esti_band = []  # estimated user bandwidth
        for user in self.Users:
            user_esti_band.append((user.estimate_band() - self.min_band) / (self.max_band - self.min_band)) if user.estimate_band() > 0 else user_esti_band.append(0)  # normalize
        user_esti_band = np.array(user_esti_band)

        if obs is None:
            obs = self.get_obs()

        state = np.append(user_qos, user_esti_band)
        state = np.append(state, obs.numpy().ravel())
        state = th.from_numpy(state)
        return state

    def get_bs_obs(self, bs_idx=0):
        """指定基站智能体的 24 维观测 """
        obs = np.zeros(self.n_obs)
        # [0:16] 上一步基站动作 one-hot
        last_action = int(np.clip(self.last_bs_action[bs_idx], 0, self.n_action - 1))
        obs[last_action] = 1.0

        hist_count = self.BaseStation.Histogram.compute()
        obs[16] = np.clip(hist_count / 64.0, 0.0, 1.0)
        obs[17] = np.clip(self.estimate_arrival_rate(2000) / 300.0, 0.0, 1.0)

        # [18] 队列中最早请求的截止期余量 (越小越紧急)
        min_slack = None
        for query_bin in self.BaseStation.Histogram.query_bins:
            for query in query_bin:
                slack = query.geneTime + query.hardddl - self.sys_time
                if min_slack is None or slack < min_slack:
                    min_slack = slack
        obs[18] = 1.0 if min_slack is None else np.clip(min_slack / 2000.0, 0.0, 1.0)

        gpu = self.BaseStation.gpu_cluster[bs_idx]
        if gpu.busy_flag:
            obs[19] = 1.0
            obs[20] = np.clip((gpu.now_endTime - self.sys_time) / 2000.0, 0.0, 1.0)
        elif gpu.batch_flag:
            obs[19] = 0.5  # 已配置 batch, 等待请求数达到 real_size
            obs[20] = 0.0
        else:
            obs[19] = 0.0
            obs[20] = 0.0

        obs[21] = np.clip(self.User_num / float(self.max_user_num), 0.0, 1.0)

        # [22,23] 最近 1s 内用户 QoS 的均值和标准差 (与公平性奖励对应)
        recent_qos = np.zeros(self.max_user_num)
        for qos_info in self.User_Qos_memory:
            if qos_info[5] >= 0 and self.sys_time - 1000 < qos_info[4] <= self.sys_time:
                recent_qos[qos_info[0]] += qos_info[1]
        obs[22] = np.clip(np.mean(recent_qos) / 60.0, 0.0, 1.0)
        obs[23] = np.clip(np.std(recent_qos) / 60.0, 0.0, 1.0)
        return obs

    def get_obs(self):
        user_obs = np.zeros([self.n_agent, self.n_obs])
        for i in range(self.max_user_num):
            # 每个用户只调用一次 get_obs（原实现会重复调用 10 次以上，每次都重新遍历请求列表）
            obs = self.Users[i].get_obs(self.sys_time, delta_t=update_time)
            user_obs[i, :6] = normalize_user_window(obs)
            action = th.from_numpy(np.array(obs[6]))
            action_one_hot = one_hot(self.n_action, action).numpy()
            user_obs[i][6: 6 + self.n_action] = action_one_hot
            user_obs[i][6 + self.n_action] = (obs[7] - self.min_band) / (self.max_band - self.min_band) if obs[7] != 0 else 0
            user_obs[i][6 + self.n_action + 1] = (obs[8] - self.min_band) / (self.max_band - self.min_band) if obs[8] != 0 else 0

        if self.use_bs_agent:
            for bs_idx, agent_id in enumerate(self.bs_agent_ids):
                user_obs[agent_id] = self.get_bs_obs(bs_idx)
        return th.from_numpy(user_obs)

    def get_avail_actions(self):
        user_avail_actions = np.zeros([self.n_agent, self.n_action])
        for i in range(self.max_user_num):
            user_avail_actions[i] = np.append(np.ones(1), np.zeros(self.n_action-1))
        for i in range(self.max_user_num):
            if self.Users[i].stop_flag is False and self.Users[i].active_flag is True:
                user_avail_actions[i] = np.append(np.zeros(1), np.ones(self.n_action-1))
        # 基站: 0=noop 与 1..14 配置动作均可用 (配置可预设在 GPU 忙时, 待其空闲自动生效); 15 填充不可用
        if self.use_bs_agent:
            bs_avail = np.zeros(self.n_action)
            bs_avail[:BS_ACTION_COUNT] = 1.0
            for agent_id in self.bs_agent_ids:
                user_avail_actions[agent_id] = bs_avail
        user_avail_actions = th.from_numpy(user_avail_actions)
        return user_avail_actions

    def get_all_reward(self):
        users_t_qos = np.zeros([self.max_t_ep, self.max_user_num])
        for qos_info in self.User_Qos_memory:
            if qos_info[5] >= 0:
                users_t_qos[qos_info[5]][qos_info[0]] += qos_info[1]
        r = np.zeros(self.max_t_ep)
        for i in range(self.max_t_ep):
            active_mask = self.user_active_flag[i].astype(bool)
            r[i] = self._team_reward(users_t_qos[i][active_mask])
        return r

    def get_hcoma_training_reward(self):
        """按实际调度步发放各请求生成组的团队奖励增量。"""
        rewards = np.zeros(self.max_t_ep)
        cohort_qos = np.zeros((self.max_t_ep, self.max_user_num))
        active_users = self.user_active_flag.astype(bool)
        for dispatch_step in sorted(self._qos_by_dispatch_step):
            for generation_step, qos in self._qos_by_dispatch_step[dispatch_step].items():
                active = active_users[generation_step]
                before = cohort_qos[generation_step, active]
                after = before + qos[active]
                rewards[dispatch_step] += self._team_reward(after) - self._team_reward(before)
                cohort_qos[generation_step, active] = after
        return rewards

    def _team_reward(self, active_qos):
        if active_qos.size == 0:
            return 0.0
        total = np.mean(active_qos) if self.normalize_r_flag else np.sum(active_qos)
        return total - self.penalty * np.std(active_qos)
    
    def get_all_reward_at_step(self, t_ep):
        return self.get_current_reward(t_ep)

    # 获取指定 step 产生请求的每个用户reward
    # 独立训练的 RL 无法得到别的用户的请求信息, 只追求自身qos更大
    def get_tp_reward(self, t_ep):
        users_t_qos = np.zeros([self.max_t_ep, self.max_user_num])
        for qos_info in self.User_Qos_memory:
            if qos_info[5] >= 0:
                users_t_qos[qos_info[5]][qos_info[0]] += qos_info[1]
        r = np.zeros(self.max_user_num)
        for i in range(self.max_user_num):
            r[i] = users_t_qos[t_ep][i]
        return r

    def get_current_reward(self, t_ep):
        """
        实时计算当前时间步的reward
        """
        # 获取当前时间步各用户的QoS
        users_current_qos = np.zeros(self.max_user_num)
        
        # 只计算在当前时间步结束的请求
        for qos_info in self.User_Qos_memory:
            if qos_info[5] == t_ep:  # 只取当前时间步的QoS记录
                users_current_qos[qos_info[0]] += qos_info[1]
        
        # 计算公平性reward
        active_mask = self.user_active_flag[t_ep].astype(bool)
        active_qos = users_current_qos[active_mask]
        if active_qos.size == 0:
            return 0.0
        r1 = np.sum(active_qos) if not self.normalize_r_flag else np.mean(active_qos)
        r2 = np.std(active_qos) if active_qos.size > 1 else 0
        
        current_reward = r1 - self.penalty * r2
        return current_reward

    def get_tp_pre_add_r(self, t_ep, id):
        """Return the prefix score of queries already recorded for ``t_ep``.

        This is evaluated causally at decision time: only QoS records that
        have been recorded by that moment contribute, even when other queries
        from the same environment step have not finished yet. Waiting for the
        whole step to become ready would silently turn most online ``pre_r``
        inputs into 0 and no longer match the offline reconstruction used to
        build the training pool.
        """
        if t_ep < 0:
            return 0.0
        if not 0 <= id < self.n_agent:
            raise ValueError(
                f'agent id must be in [0, {self.n_agent - 1}], got {id}'
            )

        # 获取当前时间步已记录的各用户QoS
        users_current_qos = np.zeros(self.max_user_num)

        # 只计算该时间步已记录的请求
        for qos_info in self.User_Qos_memory:
            if qos_info[5] == t_ep:  # 只取当前时间步的QoS记录
                users_current_qos[qos_info[0]] += qos_info[1]

        # 基站智能体没有独立 QoS, 统一使用全部客户端前缀
        prefix = users_current_qos if id >= self.max_user_num else users_current_qos[:id + 1]
        std = np.std(prefix) if prefix.size > 1 else 0.0
        return float(prefix.mean() - self.penalty * std)


    def batch_divide(self, gpu):
        user_queries_num = self.BaseStation.Histogram.compute_for_users(self.max_user_num)

        # batch分配此处使用轮取
        sorted_user = np.argsort(user_queries_num)
        batch_remain_num = gpu.batch.real_size
        user_queries_process_new = np.zeros(self.max_user_num)
        for k in np.arange(self.max_user_num):
            if k != self.max_user_num - 1:
                user_queries_process_new[sorted_user[k]] = min(user_queries_num[sorted_user[k]], math.ceil(batch_remain_num / (self.max_user_num - k)))
                batch_remain_num -= user_queries_process_new[sorted_user[k]]
            else:
                user_queries_process_new[sorted_user[k]] = batch_remain_num
        user_queries_process = user_queries_process_new

        return user_queries_process

    def get_user_active_status(self):
        """返回当前时刻各用户的活跃状态列表"""
        active_status = []
        for user in self.Users:
            # 判断用户是否活跃：已激活且未真正停止
            is_active = user.active_flag and not user.real_stop_flag
            active_status.append(is_active)
        return active_status
