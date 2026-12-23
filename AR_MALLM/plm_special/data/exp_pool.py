import numpy as np

from AR_env.BaseStation import BS_ACTION_COUNT


class ExperiencePool:
    """
    Experience pool for collecting trajectories.
    """
    def __init__(self, *, bs_agent_id=None):
        self.bs_agent_id = bs_agent_id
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


def validate_base_station_records(pool, bs_agent_id):
    """Check the active, globally ordered records required by the serial policy."""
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
    if np.any((agents < 0) | (agents > bs_agent_id)):
        raise ValueError(f'base station experience agent ids must be in [0, {bs_agent_id}]')

    is_bs = agents == bs_agent_id
    if np.any((actions[is_bs] < 0) | (actions[is_bs] >= BS_ACTION_COUNT)):
        raise ValueError(f'base station actions must be in [0, {BS_ACTION_COUNT - 1}]')
    if np.any((actions[~is_bs] < 1) | (actions[~is_bs] > BS_ACTION_COUNT)):
        raise ValueError(f'active client actions must be in [1, {BS_ACTION_COUNT}]')

    episodes = np.asarray(episode_ids)
    same_episode = episodes[1:] == episodes[:-1]
    same_step = same_episode & (steps[1:] == steps[:-1])
    if np.any(steps < 0) or np.any(np.diff(steps)[same_episode] < 0):
        raise ValueError('base station steps must be nonnegative and ordered in each episode')
    if np.any(np.diff(agents)[same_step] <= 0) or not np.array_equal(is_bs, np.r_[~same_step, True]):
        raise ValueError('each step must contain ordered agent decisions ending with one base station decision')
