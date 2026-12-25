"""Evaluation scenarios and input scaling for a frozen AR policy."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from AR_env.User import ObT, update_time
from rw_config import apply_agent_layout, get_bs_num


@dataclass(frozen=True)
class EvaluationMapping:
    train_clients: int
    train_horizon: int
    max_trained_timestep: int
    clients: int
    horizon: int
    reward_multiplier: float
    # 训练时基站智能体数量; None 表示旧调用未提供, 仅用于兼容.
    train_bs: int | None = None
    # 当前评估场景的基站数量 (物理基站数).
    bs_num: int = 1

    def __post_init__(self):
        if self.train_bs is not None and (
            isinstance(self.train_bs, bool) or not isinstance(self.train_bs, int) or self.train_bs < 0
        ):
            raise ValueError('train_bs must be a nonnegative integer or None')
        if isinstance(self.bs_num, bool) or not isinstance(self.bs_num, int) or self.bs_num < 1:
            raise ValueError('bs_num must be a positive integer')

    def timestep_index(self, step):
        if self.horizon == 1:
            return 0
        return round(self.max_trained_timestep * step / (self.horizon - 1))

    def agent_feature(self, agent_id):
        # Interpolate inside each role's training range, using the real ID for masks and heads.
        if agent_id < self.clients:
            index, offset = agent_id, 0
            count, trained = self.clients, self.train_clients
        else:
            if self.train_bs == 0:
                raise ValueError(
                    'evaluation scenario contains base station agents, '
                    'but the policy was trained without a base station agent'
                )
            index, offset = agent_id - self.clients, self.train_clients
            count, trained = self.bs_num, self.train_bs or 1
        if count > trained:
            index = (trained - 1) * index / (count - 1)
        return offset + index


def make_scenario(training, clients, horizon, gamma, max_timestep=None, bs_num=None):
    """Keep the relative arrival span and the original decision interval."""
    if clients <= 0 or horizon <= 0:
        raise ValueError('evaluation clients and horizon must be positive')
    config = deepcopy(training)
    scene = config['AR_env_config']
    train_clients = scene['max_user_num']
    train_horizon = training['RL_config']['max_seq_length']
    use_bs_agent = scene.get('BS_alg') == 'rl'
    train_bs = get_bs_num(training)
    if bs_num is None:
        bs_num = int(scene.get('bs_num', 1)) if use_bs_agent else 1
    if isinstance(bs_num, bool) or not isinstance(bs_num, int) or bs_num < 1:
        raise ValueError('bs_num must be a positive integer')
    if not use_bs_agent and bs_num != 1:
        raise ValueError('non-RL base station mode does not support changing bs_num')
    arrivals = scene['user_arrive_time']
    if not arrivals or len(arrivals) != train_clients or arrivals[0] != 0 or any(t % update_time for t in arrivals):
        raise ValueError('training arrivals must start at zero and align to the decision interval')
    if arrivals != sorted(arrivals) or arrivals[-1] >= train_horizon * update_time:
        raise ValueError('training arrivals must be ordered and inside the training horizon')

    if (clients, horizon) != (train_clients, train_horizon):
        span = min(horizon - 1, round(arrivals[-1] / update_time * horizon / train_horizon))
        arrival_steps = np.rint(np.linspace(0, span, clients)).astype(int)
        scene['user_arrive_time'] = (arrival_steps * update_time).tolist()
        scene['user_active_time'] = horizon - int(arrival_steps[-1])
    scene.update(max_user_num=clients, sys_active_time=horizon, bs_num=bs_num)
    for key in ('init_actions', 'fixed_band'):
        values = scene[key]
        if not values:
            raise ValueError(f'{key} must contain at least one value')
        scene[key] = [values[i % len(values)] for i in range(clients)]

    apply_agent_layout(config)
    config['RL_config']['max_seq_length'] = horizon
    if gamma == 1:
        multiplier = train_horizon / horizon
    else:
        # Ratio of the two discounted sums of a constant per-step reward.
        multiplier = (1 - gamma ** train_horizon) / (1 - gamma ** horizon)
    # A checkpoint can contain more rows than its trajectories visited.
    last_step = train_horizon - 1
    if max_timestep is not None:
        last_step = min(last_step, max_timestep)
    return config, EvaluationMapping(
        train_clients, train_horizon, last_step, clients, horizon, multiplier,
        train_bs=train_bs, bs_num=bs_num,
    )


def normalized_metrics(env, steps, team_reward):
    active_steps = env.user_active_flag[:steps].sum(axis=0)
    if steps != env.max_t_ep or np.any(active_steps * update_time != env.user_active_time):
        raise RuntimeError('episode did not cover the configured decision steps and client lifetimes')
    active_seconds = active_steps * update_time * ObT
    client_qos = np.zeros(env.max_user_num)
    for record in env.User_Qos_memory:
        if record[5] >= 0:
            client_qos[record[0]] += record[1]
    return {
        'decision_steps': steps,
        'active_client_seconds': float(active_seconds.sum()),
        'qos_per_active_client_second': float(client_qos.sum() / active_seconds.sum()),
        'mean_team_reward': float(team_reward / steps),
        'user_qos_std_per_active_second': float(np.std(client_qos / active_seconds)),
    }


def _scenario_key(key):
    if len(key) == 2:
        return (*key, 1)
    if len(key) == 3:
        return tuple(key)
    raise ValueError(f'scenario key must contain clients, horizon and bs_num, got {key}')


def summarize(results, baseline):
    """Aggregate each scenario over the same seeds, using the training scene as reference."""
    keys = ('qos_per_active_client_second', 'mean_team_reward', 'user_qos_std_per_active_second')
    rows = {}
    for raw_key, metrics in results.items():
        clients, horizon, bs_num = _scenario_key(raw_key)
        row = {
            'clients': clients, 'horizon': horizon, 'bs_num': bs_num,
            'seed_count': len(metrics),
        }
        for key in keys:
            values = [metrics_for_seed[key] for metrics_for_seed in metrics]
            row[f'{key}_mean'] = float(np.mean(values))
            row[f'{key}_std'] = float(np.std(values))
        rows[clients, horizon, bs_num] = row

    baseline = _scenario_key(baseline)
    if baseline in rows:
        reference = rows[baseline]
        base_qos = reference['qos_per_active_client_second_mean']
        for row in rows.values():
            for key in keys:
                row[f'{key}_delta'] = row[f'{key}_mean'] - reference[f'{key}_mean']
            if base_qos != 0:
                row['qos_change_pct'] = 100 * row['qos_per_active_client_second_delta'] / base_qos
    return list(rows.values())
