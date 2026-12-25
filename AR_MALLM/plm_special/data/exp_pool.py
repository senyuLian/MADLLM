import numbers

import numpy as np

from AR_env.BaseStation import BS_ACTION_COUNT


def normalize_bs_agent_ids(bs_agent_id=None, bs_agent_ids=None):
    """Return sorted base station agent ids from either legacy or list input."""
    if bs_agent_ids is None:
        raw = [] if bs_agent_id is None else [bs_agent_id]
    else:
        if isinstance(bs_agent_ids, (str, bytes, numbers.Integral)):
            raise ValueError('bs_agent_ids must be an iterable of agent ids')
        raw = list(bs_agent_ids)
    validated = []
    for agent_id in raw:
        if (
            isinstance(agent_id, bool)
            or not isinstance(agent_id, numbers.Integral)
            or int(agent_id) < 0
        ):
            raise ValueError(f'invalid base station agent id: {agent_id!r}')
        validated.append(int(agent_id))
    if len(set(validated)) != len(validated):
        raise ValueError('base station agent ids must be unique')
    return sorted(validated)


def pool_bs_agent_ids(pool):
    """Read base station agent ids from a new or legacy ExperiencePool."""
    declared = getattr(pool, 'bs_agent_ids', None)
    if declared is not None:
        return normalize_bs_agent_ids(bs_agent_ids=declared)
    legacy = getattr(pool, 'bs_agent_id', None)
    if legacy is None:
        return []
    return normalize_bs_agent_ids(bs_agent_id=legacy)


class ExperiencePool:
    """
    Experience pool for collecting trajectories.
    """
    def __init__(self, *, bs_agent_id=None, bs_agent_ids=None):
        self.bs_agent_ids = normalize_bs_agent_ids(bs_agent_id, bs_agent_ids)
        self.bs_agent_id = self.bs_agent_ids[0] if self.bs_agent_ids else None
        self.agent_ids = []
        self.pre_rs = []
        self.states = []
        self.actions = []
        self.rewards = []
        self.agent_actives = []
        self.dones = []
        self.episode_ids = []
        self.timesteps = []

    def add(
        self,
        agent_id,
        pre_r,
        state,
        action,
        reward,
        agent_active,
        done=False,
        episode_id=None,
        timestep=None,
    ):
        self.agent_ids.append(agent_id)
        self.pre_rs.append(pre_r)
        self.states.append(state)  # sometime state is also called obs (observation)
        self.actions.append(action)
        self.rewards.append(reward)
        self.agent_actives.append(agent_active)
        self.dones.append(bool(done))
        self.episode_ids.append(episode_id)
        self.timesteps.append(timestep)

    def __len__(self):
        return len(self.agent_ids)


def validate_base_station_records(pool, bs_agent_id=None, *, bs_agent_ids=None):
    """Check the active, globally ordered records required by the serial policy."""
    if bs_agent_ids is None and bs_agent_id is None:
        bs_agent_ids = pool_bs_agent_ids(pool)
    bs_ids = normalize_bs_agent_ids(bs_agent_id, bs_agent_ids)
    if not bs_ids:
        raise ValueError('base station agent ids must be non-empty')
    expected_clients = bs_ids[0]
    if bs_ids != list(range(expected_clients, expected_clients + len(bs_ids))):
        raise ValueError(
            f'base station agent ids must be a contiguous suffix after the clients, got {bs_ids}'
        )
    num_agents = bs_ids[-1] + 1

    count = len(pool)
    if count == 0:
        raise ValueError('base station experience pool is empty')
    episode_ids = getattr(pool, 'episode_ids', ())
    timesteps = getattr(pool, 'timesteps', ())
    if (
        len(episode_ids) != count or len(timesteps) != count
        or None in episode_ids or None in timesteps
    ):
        raise ValueError('base station records require explicit episode and step metadata')
    if not all(pool.agent_actives):
        raise ValueError('base station experience pools must contain active decisions only')

    agents = np.asarray(pool.agent_ids, dtype=np.float64)
    actions = np.asarray(pool.actions, dtype=np.float64)
    steps = np.asarray(timesteps, dtype=np.float64)
    for name, values in (('agent ids', agents), ('actions', actions), ('steps', steps)):
        if values.shape != (count,) or not np.isfinite(values).all() or np.any(values != np.floor(values)):
            raise ValueError(f'base station {name} must be finite integers')
    if np.any((agents < 0) | (agents >= num_agents)):
        raise ValueError(f'base station experience agent ids must be in [0, {num_agents - 1}]')

    is_bs = np.isin(agents, bs_ids)
    if np.any((actions[is_bs] < 0) | (actions[is_bs] >= BS_ACTION_COUNT)):
        raise ValueError(f'base station actions must be in [0, {BS_ACTION_COUNT - 1}]')
    if np.any((actions[~is_bs] < 1) | (actions[~is_bs] > BS_ACTION_COUNT)):
        raise ValueError(f'active client actions must be in [1, {BS_ACTION_COUNT}]')

    episodes = np.asarray(episode_ids)
    same_episode = episodes[1:] == episodes[:-1]
    same_step = same_episode & (steps[1:] == steps[:-1])
    if np.any(steps < 0) or np.any(np.diff(steps)[same_episode] < 0):
        raise ValueError('base station steps must be nonnegative and ordered in each episode')
    if np.any(np.diff(agents)[same_step] <= 0):
        raise ValueError('agent decisions inside each step must be ordered and unique')

    starts = np.flatnonzero(np.r_[True, ~same_step])
    ends = np.r_[starts[1:], count]
    num_bs = len(bs_ids)
    for start, end in zip(starts, ends):
        group_agents = agents[start:end].astype(int)
        if end - start < num_bs:
            raise ValueError(
                'each step must contain ordered agent decisions ending with all base station decisions'
            )
        client_agents = group_agents[:-num_bs]
        bs_agents = group_agents[-num_bs:]
        if (
            not np.array_equal(bs_agents, bs_ids)
            or np.isin(client_agents, bs_ids).any()
        ):
            raise ValueError(
                'each step must contain ordered agent decisions ending with all base station decisions'
            )
