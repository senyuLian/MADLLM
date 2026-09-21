import argparse
import glob
import json
import os
import pickle
from collections import defaultdict

import numpy as np

from config import cfg
from plm_special.data.exp_pool import ExperiencePool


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


def save_experience_pool(pool, output_path):
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as file:
        pickle.dump(pool, file)
    print(f'Saved {len(pool)} unique records to {output_path}')


def main():
    parser = argparse.ArgumentParser(description='Convert collected JSON trajectories to an ExperiencePool')
    parser.add_argument('--input-pattern', default='training_data*.json')
    parser.add_argument(
        '--output',
        default=cfg.default_exp_pool_path,
    )
    parser.add_argument('--penalty', type=float, default=cfg.penalty)
    args = parser.parse_args()

    records = load_training_records(args.input_pattern)
    pool = build_experience_pool(records, penalty=args.penalty)
    save_experience_pool(pool, args.output)


if __name__ == '__main__':
    main()
