import numpy as np
from torch.utils.data import Dataset

from AR_env.BaseStation import BS_ACTION_COUNT
from plm_special.data.exp_pool import (
    normalize_bs_agent_ids, pool_bs_agent_ids, validate_base_station_records,
)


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

    def __init__(self, exp_pool, gamma=1.0, scale=10, max_length=30, sample_step=None, *,
                 bs_agent_id=None, bs_agent_ids=None):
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

        pool_bs_ids = pool_bs_agent_ids(exp_pool)
        if bs_agent_id is None and bs_agent_ids is None:
            requested_bs_ids = pool_bs_ids
        else:
            requested_bs_ids = normalize_bs_agent_ids(bs_agent_id, bs_agent_ids)
        if pool_bs_ids and pool_bs_ids != requested_bs_ids:
            raise ValueError('experience pool base station id does not match the environment')
        self.bs_agent_ids = requested_bs_ids
        self.bs_agent_id = requested_bs_ids[0] if requested_bs_ids else None
        if requested_bs_ids:
            validate_base_station_records(exp_pool, bs_agent_ids=requested_bs_ids)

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

        try:
            states = np.asarray(self.states, dtype=np.float64)
        except ValueError as exc:
            raise ValueError('all states in the experience pool must have the same shape') from exc
        if states.ndim != 2:
            first_state = np.asarray(self.states[0])
            if first_state.ndim != 1:
                raise ValueError(f'each state must be one-dimensional, got {first_state.shape}')
            raise ValueError('all states in the experience pool must have the same shape')
        state_dim = states.shape[1]
        if not np.isfinite(states).all():
            raise ValueError('states must contain only finite values')

        actions = np.asarray(self.actions, dtype=np.float64)
        agent_ids = np.asarray(self.agent_ids, dtype=np.float64)
        pre_rs = np.asarray(self.pre_rs, dtype=np.float64)
        if not np.isfinite(actions).all() or not np.equal(actions, np.floor(actions)).all():
            raise ValueError('actions must be finite integer class ids')
        if not np.isfinite(agent_ids).all() or not np.equal(agent_ids, np.floor(agent_ids)).all():
            raise ValueError('agent ids must be finite integers')
        if not np.isfinite(pre_rs).all():
            raise ValueError('pre_r values must contain only finite values')

        # Pre-convert once so __getitem__ only slices arrays instead of
        # converting Python lists on every window access.
        self._states_array = states.astype(np.float32, copy=False)
        self._actions_array = actions.astype(np.float32, copy=False)
        self._agent_ids_array = agent_ids.astype(np.float32, copy=False)
        self._pre_rs_array = pre_rs.astype(np.float32, copy=False)

        self.episode_ranges = self._find_episode_ranges()
        self._normalize_rewards()
        self._compute_returns()
        self._returns_array = np.asarray(self.returns, dtype=np.float32)
        self._timesteps_array = np.asarray(self.timesteps, dtype=np.int64)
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
        # Return copies so callers mutating a sample in place cannot alter
        # samples returned by later accesses, matching the previous behavior.
        return (
            self._agent_ids_array[start:end].copy(),
            self._pre_rs_array[start:end].copy(),
            self._states_array[start:end].copy(),
            self._actions_array[start:end].copy(),
            self._returns_array[start:end].copy(),
            self._timesteps_array[start:end].copy(),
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
                episode_timesteps = np.asarray(
                    explicit_timesteps[episode_start:episode_end], dtype=np.int64
                )
                timestep_changes = np.nonzero(np.diff(episode_timesteps))[0] + 1
                if episode_timesteps.size > 0 and np.any(np.diff(episode_timesteps) < 0):
                    raise ValueError('timesteps must be non-decreasing inside each episode')
                step_starts = np.concatenate(
                    (np.array([0], dtype=np.int64), timestep_changes)
                )
                step_ends = np.concatenate(
                    (step_starts[1:], np.array([episode_timesteps.size], dtype=np.int64))
                )

                # The collector writes one copy of the team reward for each
                # active agent. Compute reward-to-go once per environment step
                # and broadcast it back to those agent decisions.
                episode_rewards = np.asarray(
                    self.rewards[episode_start:episode_end], dtype=np.float64
                )
                step_rewards = episode_rewards[step_starts]
                counts = step_ends - step_starts
                if not np.allclose(episode_rewards, np.repeat(step_rewards, counts)):
                    for step_start, step_end in zip(step_starts, step_ends):
                        values = self.rewards[
                            episode_start + step_start:episode_start + step_end
                        ]
                        if not np.allclose(values, values[0]):
                            timestep = int(episode_timesteps[step_start])
                            raise ValueError(
                                f'inconsistent team rewards in timestep {timestep}: {values}'
                            )

                step_returns = discount_returns(
                    step_rewards.tolist(), self.gamma, self.scale
                )
                self.returns[episode_start:episode_end] = np.repeat(
                    step_returns, counts
                ).tolist()
                self.timesteps[episode_start:episode_end] = np.repeat(
                    episode_timesteps[step_starts], counts
                ).tolist()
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


class JointExperienceDataset(Dataset):
    """Fixed-length windows over per-episode joint agent trajectories."""

    def __init__(self, joint_data, gamma=1.0, scale=10, max_length=30, sample_step=None):
        if joint_data.get('format') != 'joint-abrl-v1':
            raise ValueError('unsupported joint experience data format')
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

        self.metadata = joint_data['metadata']
        self.episodes = joint_data['episodes']
        if not self.episodes:
            raise ValueError('joint experience data has no episodes')

        self.num_steps = int(self.metadata['num_steps'])
        self.num_agents = int(self.metadata['num_agents'])
        self.num_actions = int(self.metadata['num_actions'])
        self.state_dim = int(self.metadata['state_dim'])
        declared_bs_ids = self.metadata.get('bs_agent_ids')
        if declared_bs_ids is None:
            legacy_bs_id = self.metadata.get('bs_agent_id')
            declared_bs_ids = [] if legacy_bs_id is None else [legacy_bs_id]
        self.bs_agent_ids = normalize_bs_agent_ids(bs_agent_ids=declared_bs_ids)
        self.bs_agent_id = self.bs_agent_ids[0] if self.bs_agent_ids else None
        expected_bs_ids = list(range(
            self.num_agents - len(self.bs_agent_ids), self.num_agents
        )) if self.bs_agent_ids else []
        if self.bs_agent_ids and (
            self.bs_agent_ids != expected_bs_ids
            or self.num_actions != BS_ACTION_COUNT + 1
        ):
            raise ValueError(
                'joint data must place base station agents last with a 16-class action space'
            )
        if self.metadata.get('pre_r_included') is not False:
            raise ValueError('joint experience data must not include pre_r')
        if len(self.episodes) != self.metadata['num_episodes']:
            raise ValueError('joint episode count does not match metadata')

        self.gamma = gamma
        self.scale = scale
        self.max_length = max_length
        self.sample_step = sample_step
        self.exp_dataset_info = {
            'num_episodes': len(self.episodes),
            'num_agents': self.num_agents,
            'num_actions': self.num_actions,
            'state_dim': self.state_dim,
            'max_timestep': self.num_steps - 1,
            'min_timestep': 0,
        }

        self.normalized_rewards = []
        self.returns = []
        all_rewards = []
        active_actions = []
        episode_ids = set()
        for episode in self.episodes:
            episode_id = int(episode['episode_id'])
            if episode_id in episode_ids:
                raise ValueError(f'duplicate joint episode id: {episode_id}')
            episode_ids.add(episode_id)

            states = np.asarray(episode['states'])
            actions = np.asarray(episode['actions'])
            active_mask = np.asarray(episode['active_mask'], dtype=np.bool_)
            forced_mask = np.asarray(episode['forced_action_mask'], dtype=np.bool_)
            policy_mask = np.asarray(episode['policy_mask'], dtype=np.bool_)
            team_rewards = np.asarray(episode['team_rewards'], dtype=np.float64)
            client_rewards = np.asarray(episode['client_rewards'], dtype=np.float64)
            dones = np.asarray(episode['dones'], dtype=np.bool_)

            if states.shape != (self.num_steps, self.num_agents, self.state_dim):
                raise ValueError(f'episode {episode_id} has invalid state shape: {states.shape}')
            if actions.shape != (self.num_steps, self.num_agents):
                raise ValueError(f'episode {episode_id} has invalid action shape: {actions.shape}')
            if any(
                mask.shape != (self.num_steps, self.num_agents)
                for mask in (active_mask, forced_mask, policy_mask)
            ):
                raise ValueError(f'episode {episode_id} has invalid action mask shape')
            if team_rewards.shape != (self.num_steps,):
                raise ValueError(f'episode {episode_id} has invalid team reward shape')
            if client_rewards.shape != (self.num_steps, self.num_agents):
                raise ValueError(f'episode {episode_id} has invalid client reward shape')
            if dones.shape != (self.num_steps,) or not dones[-1] or dones[:-1].any():
                raise ValueError(f'episode {episode_id} must terminate at its final timestep')
            if not np.isfinite(states).all():
                raise ValueError(f'episode {episode_id} states must be finite')
            if not np.isfinite(team_rewards).all() or not np.isfinite(client_rewards).all():
                raise ValueError(f'episode {episode_id} rewards must be finite')
            if not np.isfinite(actions).all() or not np.equal(actions, np.floor(actions)).all():
                raise ValueError(f'episode {episode_id} actions must be integer class ids')
            if not np.array_equal(policy_mask, active_mask & ~forced_mask):
                raise ValueError(f'episode {episode_id} has inconsistent policy mask')
            if not np.all(actions[~active_mask] == 0):
                raise ValueError(f'episode {episode_id} inactive actions must use class 0')
            legal_actions = (actions >= 1) & (actions < self.num_actions)
            for bs_agent_id in self.bs_agent_ids:
                bs_actions = actions[:, bs_agent_id]
                if not active_mask[:, bs_agent_id].all() or forced_mask[:, bs_agent_id].any():
                    raise ValueError(
                        f'episode {episode_id} must include a base station decision at every step'
                    )
                legal_actions[:, bs_agent_id] = (
                    (bs_actions >= 0) & (bs_actions < BS_ACTION_COUNT)
                )
            if not legal_actions[active_mask].all():
                raise ValueError(f'episode {episode_id} active action is outside the valid range')
            if policy_mask.any():
                active_actions.extend(actions[policy_mask].astype(np.int64).tolist())
            all_rewards.extend(team_rewards.tolist())

        raw_rewards = np.asarray(all_rewards, dtype=np.float64)
        min_reward = float(raw_rewards.min())
        max_reward = float(raw_rewards.max())
        reward_range = max_reward - min_reward
        for episode in self.episodes:
            rewards = np.asarray(episode['team_rewards'], dtype=np.float64)
            if reward_range == 0:
                normalized = np.zeros_like(rewards)
            else:
                normalized = (rewards - min_reward) / reward_range
            self.normalized_rewards.append(normalized)
            self.returns.append(np.asarray(
                discount_returns(normalized.tolist(), self.gamma, self.scale),
                dtype=np.float32,
            ))

        if not active_actions:
            raise ValueError('joint experience data has no trainable actions')
        self.exp_dataset_info.update({
            'min_action': min(active_actions),
            'max_action': max(active_actions),
            'min_reward': min_reward,
            'max_reward': max_reward,
            'min_return': min(float(values.min()) for values in self.returns),
            'max_return': max(float(values.max()) for values in self.returns),
        })
        self.dataset_windows = self._build_windows()

    def __len__(self):
        return len(self.dataset_windows)

    def __getitem__(self, index):
        episode_index, start, end = self.dataset_windows[index]
        episode = self.episodes[episode_index]
        return (
            np.asarray(episode['states'][start:end], dtype=np.float32),
            np.asarray(episode['actions'][start:end], dtype=np.int64),
            self.returns[episode_index][start:end],
            np.arange(start, end, dtype=np.int64),
            np.asarray(episode['active_mask'][start:end], dtype=np.bool_),
            np.asarray(episode['policy_mask'][start:end], dtype=np.bool_),
        )

    def _build_windows(self):
        windows = []
        for episode_index in range(len(self.episodes)):
            if self.num_steps < self.max_length:
                continue
            last_start = self.num_steps - self.max_length
            starts = list(range(0, last_start + 1, self.sample_step))
            if starts[-1] != last_start:
                starts.append(last_start)
            windows.extend(
                (episode_index, start, start + self.max_length)
                for start in starts
            )

        if not windows:
            raise ValueError(
                f'no episode is long enough for max_length={self.max_length}; '
                f'longest episode has {self.num_steps} timesteps'
            )
        return windows
