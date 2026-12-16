import argparse
import glob
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import cfg
from plm_special.data.exp_pool import ExperiencePool
from rw_config import get_config


DECISION_INTERVAL_MS = 1000
JOINT_SOURCE_NAME = 'training_data_2000episodes_high_qos_p0.json'
JOINT_OUTPUT_NAME = 'training_data_2000episodes_high_qos_p0_joint.pkl'
NEW_USER_FORCED_ACTION_STEPS = 2


def _require_integer(value, field):
    if isinstance(value, bool):
        raise ValueError(f'{field} must be an integer')
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{field} must be an integer') from exc
    if not np.isfinite(numeric) or numeric != np.floor(numeric):
        raise ValueError(f'{field} must be an integer')
    return int(numeric)


def load_training_records(pattern='training_data*.json'):
    """Load and de-duplicate records from cumulative episode JSON files."""
    json_files = sorted(glob.glob(pattern))
    if not json_files:
        raise FileNotFoundError(f'no files match {pattern!r}')

    records_by_key = {}
    anonymous_records = []
    for file_path in json_files:
        with open(file_path, 'r', encoding='utf-8') as file:
            records = json.load(file)
        print(f'Loaded {file_path}: {len(records)} records')

        for offset, record in enumerate(records):
            if all(field in record for field in ('episode', 'step', 'agent_id')):
                key = (
                    int(record['episode']),
                    int(record['step']),
                    int(record['agent_id']),
                )
                records_by_key[key] = record
            else:
                anonymous_records.append((file_path, offset, record))

    if records_by_key and anonymous_records:
        raise ValueError(
            'cannot safely combine trajectory records with and without '
            'episode/step/agent_id metadata'
        )
    ordered = [records_by_key[key] for key in sorted(records_by_key)]
    ordered.extend(record for _, _, record in anonymous_records)
    return ordered


def populate_missing_pre_r(records, penalty):
    """Reconstruct the previous-step prefix scores used during inference."""
    grouped = defaultdict(list)
    for record in records:
        grouped[(record.get('episode', 0), record.get('step', 0))].append(record)

    previous_group_by_key = {}
    keys_by_episode = defaultdict(list)
    for episode, timestep in grouped:
        keys_by_episode[episode].append(timestep)
    for episode, timesteps in keys_by_episode.items():
        previous_key = None
        for timestep in sorted(timesteps):
            key = (episode, timestep)
            previous_group_by_key[key] = previous_key
            previous_key = key

    for key, group in grouped.items():
        if all('pre_r' in record for record in group):
            continue

        previous_key = previous_group_by_key[key]
        previous_rewards = {}
        if previous_key is not None:
            previous_rewards = {
                int(record['agent_id']): float(record.get('agent_reward', 0.0))
                for record in grouped[previous_key]
            }

        for record in group:
            if 'pre_r' in record:
                continue
            agent_id = int(record['agent_id'])
            prefix = np.asarray(
                [previous_rewards.get(index, 0.0) for index in range(agent_id + 1)],
                dtype=np.float64,
            )
            record['pre_r'] = float(prefix.mean() - penalty * prefix.std())


def build_experience_pool(records, penalty=cfg.penalty):
    if not records:
        raise ValueError('cannot build an experience pool from no records')

    records = [dict(record) for record in records]
    populate_missing_pre_r(records, penalty)
    pool = ExperiencePool()

    required = {'agent_id', 'obs', 'agent_action', 'reward'}
    for index, record in enumerate(records):
        missing = required.difference(record)
        if missing:
            raise KeyError(f'record {index} is missing required fields: {sorted(missing)}')

        episode_id = record.get('episode', 0)
        next_episode = records[index + 1].get('episode', 0) if index + 1 < len(records) else None
        episode_done = index + 1 == len(records) or next_episode != episode_id
        pool.add(
            agent_id=record['agent_id'],
            pre_r=record['pre_r'],
            state=record['obs'],
            action=record['agent_action'],
            reward=record['reward'],
            agent_active=record.get('agent_active', True),
            done=episode_done,
            episode_id=episode_id,
            timestep=record.get('step'),
        )
    return pool


def build_joint_experience_data(records, config):
    """Group per-client trajectory rows into one joint transition per env step."""
    if not records:
        raise ValueError('cannot build a joint dataset from no records')

    scene = config['AR_env_config']
    num_agents = _require_integer(scene['max_user_num'], 'max_user_num')
    if _require_integer(config['env_config']['n_agent'], 'n_agent') != num_agents:
        raise ValueError('env_config.n_agent must match AR_env_config.max_user_num')

    num_actions = _require_integer(config['agent_config']['n_action'], 'n_action')
    state_dim = _require_integer(config['agent_config']['n_obs'], 'n_obs')
    num_steps = _require_integer(config['RL_config']['max_seq_length'], 'max_seq_length')
    if min(num_agents, num_actions, state_dim, num_steps) <= 0:
        raise ValueError('agent, action, state, and timestep dimensions must be positive')

    arrivals = scene['user_arrive_time']
    if len(arrivals) != num_agents:
        raise ValueError('user_arrive_time must contain one arrival time per client')
    arrival_times = [_require_integer(arrival, 'user_arrive_time') for arrival in arrivals]
    if any(arrival % DECISION_INTERVAL_MS for arrival in arrival_times):
        raise ValueError(
            f'user arrival times must align to {DECISION_INTERVAL_MS} ms decision steps'
        )
    arrival_steps = [arrival // DECISION_INTERVAL_MS for arrival in arrival_times]

    active_duration_ms = float(scene['user_active_time']) * 1000
    if active_duration_ms % DECISION_INTERVAL_MS:
        raise ValueError(
            f'user_active_time must align to {DECISION_INTERVAL_MS} ms decision steps'
        )
    active_steps = int(active_duration_ms // DECISION_INTERVAL_MS)
    if active_steps <= 0:
        raise ValueError('user_active_time must be positive')

    init_actions = [
        _require_integer(action, 'init_action') for action in scene['init_actions']
    ]
    if len(init_actions) != num_agents:
        raise ValueError('init_actions must contain one action per client')
    if any(action < 1 or action >= num_actions for action in init_actions):
        raise ValueError(f'init_actions must be in [1, {num_actions - 1}]')

    records_by_episode = defaultdict(dict)
    required = {
        'episode', 'step', 'agent_id', 'obs', 'agent_action',
        'agent_active', 'agent_reward', 'reward', 'timestamp',
    }
    for index, record in enumerate(records):
        missing = required.difference(record)
        if missing:
            raise KeyError(f'record {index} is missing required fields: {sorted(missing)}')

        episode_id = _require_integer(record['episode'], f'record {index} episode')
        timestep = _require_integer(record['step'], f'record {index} step')
        agent_id = _require_integer(record['agent_id'], f'record {index} agent_id')
        if not 0 <= timestep < num_steps:
            raise ValueError(
                f'record {index} timestep must be in [0, {num_steps}), got {timestep}'
            )
        if not 0 <= agent_id < num_agents:
            raise ValueError(
                f'record {index} agent_id must be in [0, {num_agents}), got {agent_id}'
            )
        if not record['agent_active']:
            raise ValueError(f'record {index} is marked inactive but contains an action')
        if agent_id in records_by_episode[episode_id].setdefault(timestep, {}):
            raise ValueError(
                f'duplicate decision for episode={episode_id}, step={timestep}, agent={agent_id}'
            )
        records_by_episode[episode_id][timestep][agent_id] = record

    episodes = []
    for episode_id in sorted(records_by_episode):
        episode_records = records_by_episode[episode_id]
        if set(episode_records) != set(range(num_steps)):
            missing_steps = sorted(set(range(num_steps)).difference(episode_records))
            raise ValueError(
                f'episode {episode_id} must have {num_steps} timesteps; '
                f'missing {missing_steps[:10]}'
            )

        states = np.zeros((num_steps, num_agents, state_dim), dtype=np.float32)
        actions = np.zeros((num_steps, num_agents), dtype=np.int64)
        active_mask = np.zeros((num_steps, num_agents), dtype=np.bool_)
        forced_action_mask = np.zeros((num_steps, num_agents), dtype=np.bool_)
        team_rewards = np.zeros(num_steps, dtype=np.float32)
        client_rewards = np.zeros((num_steps, num_agents), dtype=np.float32)
        timestamps = np.arange(num_steps, dtype=np.int64) * DECISION_INTERVAL_MS

        for agent_id, arrival_step in enumerate(arrival_steps):
            for offset in range(NEW_USER_FORCED_ACTION_STEPS):
                timestep = arrival_step + offset
                if timestep < num_steps and timestep < arrival_step + active_steps:
                    forced_action_mask[timestep, agent_id] = True

        for timestep in range(num_steps):
            step_records = episode_records[timestep]
            expected_agents = {
                agent_id
                for agent_id, arrival_step in enumerate(arrival_steps)
                if arrival_step <= timestep < min(arrival_step + active_steps, num_steps)
            }
            if not expected_agents:
                raise ValueError(
                    f'configuration has no active clients at timestep {timestep}; '
                    'a joint transition requires at least one active client'
                )
            if set(step_records) != expected_agents:
                raise ValueError(
                    f'episode {episode_id} step {timestep} has clients '
                    f'{sorted(step_records)}, expected {sorted(expected_agents)}'
                )

            rewards = []
            for agent_id, record in step_records.items():
                timestamp = _require_integer(
                    record['timestamp'],
                    f'episode {episode_id} step {timestep} timestamp',
                )
                if timestamp != timestep * DECISION_INTERVAL_MS:
                    raise ValueError(
                        f'episode {episode_id} step {timestep} expected timestamp '
                        f'{timestep * DECISION_INTERVAL_MS}, got {timestamp}'
                    )

                state = np.asarray(record['obs'], dtype=np.float32)
                if state.shape != (state_dim,) or not np.isfinite(state).all():
                    raise ValueError(
                        f'episode {episode_id} step {timestep} agent {agent_id} '
                        f'obs must be finite with shape ({state_dim},)'
                    )

                action = _require_integer(
                    record['agent_action'],
                    f'episode {episode_id} step {timestep} agent {agent_id} action',
                )
                if not 1 <= action < num_actions:
                    raise ValueError(
                        f'active client actions must be in [1, {num_actions - 1}], '
                        f'got {action}'
                    )
                if forced_action_mask[timestep, agent_id] and action != init_actions[agent_id]:
                    raise ValueError(
                        f'episode {episode_id} step {timestep} agent {agent_id} '
                        f'has forced action {action}, expected {init_actions[agent_id]}'
                    )

                team_reward = float(record['reward'])
                client_reward = float(record['agent_reward'])
                if not np.isfinite(team_reward) or not np.isfinite(client_reward):
                    raise ValueError('team and client rewards must be finite')

                states[timestep, agent_id] = state
                actions[timestep, agent_id] = action
                active_mask[timestep, agent_id] = True
                client_rewards[timestep, agent_id] = client_reward
                rewards.append(team_reward)

            if not np.allclose(rewards, rewards[0], rtol=1e-6, atol=1e-8):
                raise ValueError(
                    f'inconsistent team rewards in episode {episode_id}, '
                    f'timestep {timestep}: {rewards}'
                )
            team_rewards[timestep] = rewards[0]

        episodes.append({
            'episode_id': episode_id,
            'timestamps': timestamps,
            'states': states,
            'actions': actions,
            'active_mask': active_mask,
            'forced_action_mask': forced_action_mask,
            'policy_mask': active_mask & ~forced_action_mask,
            'team_rewards': team_rewards,
            'client_rewards': client_rewards,
            'dones': np.arange(num_steps) == num_steps - 1,
        })

    return {
        'format': 'joint-abrl-v1',
        'metadata': {
            'num_episodes': len(episodes),
            'num_steps': num_steps,
            'num_agents': num_agents,
            'num_actions': num_actions,
            'state_dim': state_dim,
            'arrival_steps': arrival_steps,
            'active_steps_per_client': active_steps,
            'forced_action_steps_after_arrival': NEW_USER_FORCED_ACTION_STEPS,
            'reward_semantics': 'one team reward per environment timestep',
            'pre_r_included': False,
        },
        'episodes': episodes,
    }


def save_experience_pool(pool, output_path):
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as file:
        pickle.dump(pool, file)
    print(f'Saved {len(pool)} unique records to {output_path}')


def save_joint_experience_data(data, output_path, overwrite=False):
    output_path = os.path.abspath(output_path)
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(
            f'joint dataset already exists: {output_path}; pass --overwrite to replace it'
        )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"Saved {data['metadata']['num_episodes']} episodes "
        f"({data['metadata']['num_steps']} joint timesteps each) to {output_path}"
    )


def main():
    parser = argparse.ArgumentParser(description='Convert collected JSON trajectories to an ExperiencePool')
    parser.add_argument(
        '--input-pattern',
        help='JSON input path or glob (joint mode defaults to the high-quality p0 dataset)',
    )
    parser.add_argument(
        '--output',
        help='output pickle path (joint mode defaults to a separate *_joint.pkl file)',
    )
    parser.add_argument('--penalty', type=float, default=cfg.penalty)
    parser.add_argument(
        '--joint',
        action='store_true',
        help='group per-client rows into fixed-length joint environment timesteps',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='allow replacing an existing joint dataset',
    )
    args = parser.parse_args()

    if args.joint:
        input_path = args.input_pattern or str(Path(cfg.exp_pools_dir) / JOINT_SOURCE_NAME)
        output_path = args.output or str(Path(cfg.exp_pools_dir) / JOINT_OUTPUT_NAME)
        records = load_training_records(input_path)
        config = get_config(Path(cfg._module_dir) / 'config.json')
        data = build_joint_experience_data(records, config)
        save_joint_experience_data(data, output_path, overwrite=args.overwrite)
    else:
        input_pattern = args.input_pattern or 'training_data*.json'
        output_path = args.output or cfg.default_exp_pool_path
        records = load_training_records(input_pattern)
        pool = build_experience_pool(records, penalty=args.penalty)
        save_experience_pool(pool, output_path)


if __name__ == '__main__':
    main()
