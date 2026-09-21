import numpy as np
from torch.utils.data import Dataset


def discount_returns(rewards, gamma, scale):
    """Compute reward-to-go for one episode."""
    if not rewards:
        return []
    if scale <= 0:
        raise ValueError('scale must be positive')

    returns = [0.0 for _ in rewards]
    returns[-1] = rewards[-1]
    for i in reversed(range(len(rewards) - 1)):
        returns[i] = rewards[i] + gamma * returns[i + 1]
    return [value / scale for value in returns]


class ExperienceDataset(Dataset):
    """Sliding-window views over an :class:`ExperiencePool`.

    Windows and reward-to-go values are kept inside episode boundaries. New
    pools carry explicit ``episode_ids``/``timesteps``; older pickles continue
    to work through terminal flags or the legacy ``agent_actives`` field.
    """

    def __init__(self, exp_pool, gamma=1.0, scale=10, max_length=30, sample_step=None):
        if len(exp_pool) == 0:
            raise ValueError('experience pool is empty')
        if not 0 <= gamma <= 1:
            raise ValueError('gamma must be between 0 and 1')
        if scale <= 0:
            raise ValueError('scale must be positive')
        if max_length <= 0:
            raise ValueError('max_length must be positive')
        if sample_step is None:
            sample_step = max_length
        if sample_step <= 0:
            raise ValueError('sample_step must be positive')

        self.exp_pool = exp_pool
        self.exp_pool_size = len(exp_pool)
        self.gamma = gamma
        self.scale = scale
        self.max_length = max_length
        self.sample_step = sample_step

        self.returns = [0.0] * self.exp_pool_size
        self.timesteps = [0] * self.exp_pool_size
        self.rewards = []
        self.exp_dataset_info = {}

        first_state = np.asarray(self.states[0])
        if first_state.ndim != 1:
            raise ValueError(f'each state must be one-dimensional, got {first_state.shape}')
        state_dim = first_state.shape[0]
        if any(np.asarray(state).shape != (state_dim,) for state in self.states):
            raise ValueError('all states in the experience pool must have the same shape')
        if not all(np.isfinite(np.asarray(state, dtype=np.float64)).all() for state in self.states):
            raise ValueError('states must contain only finite values')

        actions = np.asarray(self.actions, dtype=np.float64)
        agent_ids = np.asarray(self.agent_ids, dtype=np.float64)
        if not np.isfinite(actions).all() or not np.equal(actions, np.floor(actions)).all():
            raise ValueError('actions must be finite integer class ids')
        if not np.isfinite(agent_ids).all() or not np.equal(agent_ids, np.floor(agent_ids)).all():
            raise ValueError('agent ids must be finite integers')
        if not np.isfinite(np.asarray(self.pre_rs, dtype=np.float64)).all():
            raise ValueError('pre_r values must contain only finite values')

        self.episode_ranges = self._find_episode_ranges()
        self._normalize_rewards()
        self._compute_returns()
        self.exp_dataset_info.update({
            'max_agent_id': max(self.agent_ids),
            'min_agent_id': min(self.agent_ids),
            'max_action': max(self.actions),
            'min_action': min(self.actions),
            'num_episodes': len(self.episode_ranges),
            'state_dim': state_dim,
        })

        self.dataset_windows = self._build_windows()
        # Kept for compatibility with code that inspects the old attribute.
        self.dataset_indices = [start for start, _ in self.dataset_windows]

    @property
    def agent_ids(self):
        return self.exp_pool.agent_ids

    @property
    def pre_rs(self):
        return self.exp_pool.pre_rs

    @property
    def states(self):
        return self.exp_pool.states

    @property
    def actions(self):
        return self.exp_pool.actions

    @property
    def dones(self):
        explicit = getattr(self.exp_pool, 'dones', None)
        if explicit is not None and len(explicit) == self.exp_pool_size:
            return [bool(value) for value in explicit]
        return [not active for active in self.exp_pool.agent_actives]

    def __len__(self):
        return len(self.dataset_windows)

    def __getitem__(self, index):
        start, end = self.dataset_windows[index]
        return (
            np.asarray(self.agent_ids[start:end], dtype=np.float32),
            np.asarray(self.pre_rs[start:end], dtype=np.float32),
            np.asarray(self.states[start:end], dtype=np.float32),
            np.asarray(self.actions[start:end], dtype=np.float32),
            np.asarray(self.returns[start:end], dtype=np.float32),
            np.asarray(self.timesteps[start:end], dtype=np.int64),
        )

    def sample_batch(self, batch_size=1, batch_indices=None):
        if batch_indices is None:
            batch_indices = np.random.choice(len(self), size=batch_size)
        samples = [self[int(index)] for index in batch_indices]
        return tuple(np.stack(fields, axis=0) for fields in zip(*samples))

    def _find_episode_ranges(self):
        episode_ids = getattr(self.exp_pool, 'episode_ids', None)
        if (
            episode_ids is not None
            and len(episode_ids) == self.exp_pool_size
            and all(episode_id is not None for episode_id in episode_ids)
        ):
            ranges = []
            start = 0
            for index in range(1, self.exp_pool_size):
                if episode_ids[index] != episode_ids[index - 1]:
                    ranges.append((start, index))
                    start = index
            ranges.append((start, self.exp_pool_size))
            return ranges

        terminal_flags = self.dones
        ranges = []
        start = 0
        for index, is_done in enumerate(terminal_flags):
            if is_done:
                ranges.append((start, index + 1))
                start = index + 1
        if start < self.exp_pool_size:
            ranges.append((start, self.exp_pool_size))
        return ranges

    def _build_windows(self):
        windows = []
        for episode_start, episode_end in self.episode_ranges:
            episode_length = episode_end - episode_start
            if episode_length < self.max_length:
                continue

            last_start = episode_end - self.max_length
            starts = list(range(episode_start, last_start + 1, self.sample_step))
            if starts[-1] != last_start:
                starts.append(last_start)
            windows.extend((start, start + self.max_length) for start in starts)

        if not windows:
            longest = max(end - start for start, end in self.episode_ranges)
            raise ValueError(
                f'no episode is long enough for max_length={self.max_length}; '
                f'longest episode has {longest} transitions'
            )
        return windows

    def _normalize_rewards(self):
        raw_rewards = np.asarray(self.exp_pool.rewards, dtype=np.float64)
        if not np.isfinite(raw_rewards).all():
            raise ValueError('rewards must contain only finite values')
        min_reward = float(raw_rewards.min())
        max_reward = float(raw_rewards.max())
        reward_range = max_reward - min_reward
        if reward_range == 0:
            normalized = np.zeros_like(raw_rewards)
        else:
            normalized = (raw_rewards - min_reward) / reward_range
        self.rewards = normalized.tolist()
        self.exp_dataset_info.update({
            'max_reward': max_reward,
            'min_reward': min_reward,
        })

    def _compute_returns(self):
        explicit_timesteps = getattr(self.exp_pool, 'timesteps', None)
        has_explicit_timesteps = (
            explicit_timesteps is not None
            and len(explicit_timesteps) == self.exp_pool_size
            and all(timestep is not None for timestep in explicit_timesteps)
        )

        for episode_start, episode_end in self.episode_ranges:
            if has_explicit_timesteps:
                episode_timesteps = [
                    int(value) for value in explicit_timesteps[episode_start:episode_end]
                ]
                if any(
                    current < previous
                    for previous, current in zip(episode_timesteps, episode_timesteps[1:])
                ):
                    raise ValueError('timesteps must be non-decreasing inside each episode')
                step_ranges = []
                step_start = episode_start
                for index in range(episode_start + 1, episode_end):
                    if explicit_timesteps[index] != explicit_timesteps[index - 1]:
                        step_ranges.append((step_start, index))
                        step_start = index
                step_ranges.append((step_start, episode_end))

                # The collector writes one copy of the team reward for each
                # active agent. Compute reward-to-go once per environment step
                # and broadcast it back to those agent decisions.
                step_rewards = []
                for step_start, step_end in step_ranges:
                    values = self.rewards[step_start:step_end]
                    if not np.allclose(values, values[0]):
                        timestep = explicit_timesteps[step_start]
                        raise ValueError(
                            f'inconsistent team rewards in timestep {timestep}: {values}'
                        )
                    step_rewards.append(values[0])

                step_returns = discount_returns(step_rewards, self.gamma, self.scale)
                for (step_start, step_end), step_return in zip(step_ranges, step_returns):
                    self.returns[step_start:step_end] = [step_return] * (step_end - step_start)
                    timestep = int(explicit_timesteps[step_start])
                    self.timesteps[step_start:step_end] = [timestep] * (step_end - step_start)
            else:
                episode_returns = discount_returns(
                    self.rewards[episode_start:episode_end],
                    self.gamma,
                    self.scale,
                )
                self.returns[episode_start:episode_end] = episode_returns
                self.timesteps[episode_start:episode_end] = list(
                    range(episode_end - episode_start)
                )

        self.exp_dataset_info.update({
            'max_return': max(self.returns),
            'min_return': min(self.returns),
            'min_timestep': min(self.timesteps),
            'max_timestep': max(self.timesteps),
        })
