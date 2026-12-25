"""Rebuild an ExperiencePool's ``pre_r`` values by replaying its actions.

The offline pool created by ``make_exp_pool.py`` reconstructs ``pre_r`` from
finalized per-step ``agent_reward`` values.  During online evaluation, however,
``pre_r`` is computed causally from the QoS records available at decision time
(see ``Env.get_tp_pre_add_r``).  This script replays every episode's stored
actions through the AR environment and recomputes ``pre_r`` with that same
online definition, so training and evaluation see the same feature semantics.

Example (run from AR_MALLM/)::

    python rebuild_pre_r.py \
        --input artifacts/exp_pools/training_data_2000episodes_high_qos_p0.pkl \
        --output artifacts/exp_pools/training_data_2000episodes_high_qos_p0_causal_pre_r.pkl \
        --penalty 0.0
"""

import argparse
import copy
import math
import pickle
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from AR_env.AR_env_rl import Env, normalize_user_window
from AR_env.User import observation_window, update_time
from plm_special.data.exp_pool import ExperiencePool, pool_bs_agent_ids
from rw_config import apply_agent_layout, get_bs_agent_ids, get_config


def _legacy_completed_queries(user, now):
    """Reproduce the generation-order cutoff used by older experience pools."""
    for group in reversed(user.effective_query_list):
        for query in reversed(group):
            if not query.end_flag or query.end_time > now:
                continue
            if query.end_time < now - 2 * update_time:
                return
            yield query


def _matches_observation(env, agent_id, observed, expected):
    if np.allclose(observed, expected, rtol=1e-5, atol=1e-5):
        return True
    # Only the first six client features changed. Replay still checks the full stored vector.
    if agent_id >= env.max_user_num:
        return False
    user = env.Users[agent_id]
    if env.sys_time - user.gene_time < 2 * update_time:
        return False
    legacy = observed.copy()
    queries = _legacy_completed_queries(user, env.sys_time)
    legacy[:6] = normalize_user_window(observation_window(queries, env.sys_time, update_time))
    return np.allclose(legacy, expected, rtol=1e-5, atol=1e-5)


def replay_episode(config, episode_id, entries, verify=True):
    """Replay one episode and return its online ``pre_r`` values.

    ``entries`` is a sequence of
    ``(pool_index, timestep, agent_id, action, state, team_reward)`` tuples for
    active decisions in one episode.  Returns ``[(pool_index, pre_r), ...]``.
    """
    decision_action = {}
    expected_state = {}
    expected_reward = {}
    for index, timestep, agent_id, action, state, reward in entries:
        key = (int(timestep), int(agent_id))
        if key in decision_action:
            raise ValueError(
                f'episode {episode_id} has duplicate decision step={key[0]} '
                f'agent={key[1]}'
            )
        decision_action[key] = int(action)
        expected_state[key] = np.asarray(state, dtype=np.float32)
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError(f'episode {episode_id} step {key[0]} has non-finite reward')
        step = key[0]
        if step in expected_reward and not np.allclose(
            expected_reward[step], reward, rtol=1e-6, atol=1e-8
        ):
            raise ValueError(
                f'episode {episode_id} step {step} has inconsistent team rewards: '
                f'{expected_reward[step]} vs {reward}'
            )
        expected_reward[step] = reward

    env = Env(copy.deepcopy(config))
    pre_r_values = {}
    seen = set()
    t_ep = 0

    while True:
        env.start()
        if env.is_decision_time(t_ep):
            obs = env.get_obs().numpy() if verify else None
            actions = np.zeros(env.n_agent, dtype=np.int64)
            for agent_id in np.flatnonzero(env.get_agent_active_mask()):
                key = (t_ep, int(agent_id))
                if key not in decision_action:
                    raise ValueError(
                        f'episode {episode_id} step {t_ep} agent {agent_id} is active '
                        'in the replay but missing from the pool'
                    )
                if verify:
                    state = expected_state[key]
                    if state.shape != (env.n_obs,):
                        raise ValueError(
                            f'episode {episode_id} step {t_ep} agent {agent_id} has state '
                            f'shape {state.shape}, expected ({env.n_obs},)'
                        )
                    if not _matches_observation(env, agent_id, obs[agent_id], state):
                        max_diff = float(np.max(np.abs(obs[agent_id] - state)))
                        raise ValueError(
                            f'episode {episode_id} step {t_ep} agent {agent_id} '
                            f'observation mismatch (max abs diff {max_diff:.6g}); '
                            'check --env-config and the environment used to collect the pool'
                        )

                pre_r_values[key] = env.get_tp_pre_add_r(t_ep - 1, agent_id)
                actions[agent_id] = decision_action[key]
                seen.add(key)

            try:
                env.apply_decision(t_ep, actions)
            except ValueError as error:
                raise ValueError(f'episode {episode_id} step {t_ep}: {error}') from error
            t_ep += 1

        env.run()
        if env.is_drained():
            env.check_finalized_rewards(t_ep)
            break
        env.sys_time += 1

    if verify:
        rewards = env.get_training_rewards()
        for step, expected in sorted(expected_reward.items()):
            actual = float(rewards[step])
            if not np.allclose(actual, expected, rtol=1e-5, atol=1e-5):
                raise ValueError(
                    f'episode {episode_id} step {step} reward mismatch: '
                    f'pool={expected:.6g}, replay={actual:.6g}. '
                    'Check that --penalty matches the setting used to build '
                    'the pool and that --env-config matches the collection scene.'
                )

    missing = sorted(set(decision_action).difference(seen))
    if missing:
        preview = missing[:5]
        raise ValueError(
            f'episode {episode_id} has {len(missing)} pool decisions that were '
            f'not visited during replay, e.g. {preview}'
        )

    return [
        (index, pre_r_values[(int(step), int(agent))])
        for index, step, agent, *_ in entries
    ]


def _replay_task(task):
    config, episode_id, entries, verify = task
    return replay_episode(config, episode_id, entries, verify)


def _load_pool(path):
    with path.open('rb') as file:
        pool = pickle.load(file)
    if isinstance(pool, dict):
        raise ValueError(
            f'{path} contains a joint dataset dict; rebuild_pre_r.py only supports '
            'serial ExperiencePool files'
        )
    required = (
        'agent_ids', 'pre_rs', 'states', 'actions', 'rewards',
        'agent_actives', 'dones', 'episode_ids', 'timesteps',
    )
    missing = [name for name in required if not hasattr(pool, name)]
    if missing:
        raise ValueError(f'{path} is missing ExperiencePool fields: {missing}')
    size = len(pool)
    for name in required:
        if len(getattr(pool, name)) != size:
            raise ValueError(
                f'{path} field {name} has length {len(getattr(pool, name))}, '
                f'expected {size}'
            )
    if size == 0:
        raise ValueError(f'{path} is empty')
    if any(value is None for value in pool.episode_ids):
        raise ValueError(
            f'{path} does not store explicit episode_ids; rebuild it with '
            'make_exp_pool.py before using rebuild_pre_r.py'
        )
    if any(value is None for value in pool.timesteps):
        raise ValueError(
            f'{path} does not store explicit timesteps; rebuild it with '
            'make_exp_pool.py before using rebuild_pre_r.py'
        )
    return pool


def _episode_entries(pool):
    by_episode = defaultdict(list)
    for index in range(len(pool)):
        if not bool(pool.agent_actives[index]):
            continue
        episode_id = int(pool.episode_ids[index])
        timestep = int(pool.timesteps[index])
        agent_id = int(pool.agent_ids[index])
        action = int(pool.actions[index])
        state = pool.states[index]
        reward = pool.rewards[index]
        by_episode[episode_id].append(
            (index, timestep, agent_id, action, state, reward)
        )
    if not by_episode:
        raise ValueError('the experience pool contains no active decisions')
    return by_episode


def rebuild(args):
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if input_path == output_path:
        raise ValueError(
            'refusing to overwrite the input pool in place; write to a new '
            'output path so the original pool stays available as a backup'
        )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f'output pool already exists: {output_path}; pass --overwrite to replace it'
        )

    config_path = args.env_config.expanduser().resolve()
    config = get_config(config_path)
    scene = config['AR_env_config']
    if getattr(args, 'bs_agent', False):
        scene['BS_alg'] = 'rl'
    if args.penalty is not None:
        if not math.isfinite(args.penalty) or args.penalty < 0:
            raise ValueError('--penalty must be finite and nonnegative')
        scene['penalty'] = float(args.penalty)
    else:
        scene['penalty'] = float(scene['penalty'])
    apply_agent_layout(config)
    bs_agent_ids = get_bs_agent_ids(config)
    num_agents = scene['max_user_num'] + len(bs_agent_ids)
    print(f'Replaying with env_config={config_path}')
    print(f'Using AR_env_config.penalty={scene["penalty"]:g}')

    pool = _load_pool(input_path)
    pool_bs_ids = pool_bs_agent_ids(pool)
    if pool_bs_ids and pool_bs_ids != bs_agent_ids:
        raise ValueError('experience pool base station id does not match the environment')
    by_episode = _episode_entries(pool)
    episode_ids = sorted(by_episode)
    if args.episode_limit is not None:
        episode_ids = episode_ids[:args.episode_limit]

    tasks = []
    for episode_id in episode_ids:
        entries = by_episode[episode_id]
        # Validate timesteps up front so a mismatched pool/config fails early.
        for _, timestep, agent_id, _, _, _ in entries:
            if not 0 <= timestep < config['RL_config']['max_seq_length']:
                raise ValueError(
                    f'episode {episode_id} has timestep {timestep} outside '
                    f'[0, {config["RL_config"]["max_seq_length"]})'
                )
            if not 0 <= agent_id < num_agents:
                raise ValueError(
                    f'episode {episode_id} has agent_id {agent_id} outside '
                    f'[0, {num_agents})'
                )
        tasks.append((config, episode_id, entries, args.verify))

    new_values = {}
    start = time.time()
    workers = max(1, args.workers)
    if workers == 1:
        for done, task in enumerate(tasks, start=1):
            _, episode_id, _, _ = task
            result = _replay_task(task)
            new_values.update(dict(result))
            if done % 10 == 0 or done == len(tasks):
                elapsed = time.time() - start
                print(
                    f'[{done}/{len(tasks)}] episode {episode_id} done '
                    f'({elapsed:.1f}s)',
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_replay_task, task): task[1] for task in tasks
            }
            for done, future in enumerate(as_completed(futures), start=1):
                episode_id = futures[future]
                result = future.result()
                new_values.update(dict(result))
                if done % 10 == 0 or done == len(tasks):
                    elapsed = time.time() - start
                    print(
                        f'[{done}/{len(tasks)}] episode {episode_id} done '
                        f'({elapsed:.1f}s)',
                        flush=True,
                    )

    active_indices = {
        index
        for entries in (by_episode[episode_id] for episode_id in episode_ids)
        for index, *_ in entries
    }
    missing = active_indices.difference(new_values)
    if missing:
        raise RuntimeError(
            f'{len(missing)} active pool records were not updated, e.g. '
            f'{sorted(missing)[:5]}'
        )

    old_pre_rs = list(pool.pre_rs)
    new_pre_rs = list(pool.pre_rs)
    for index, value in new_values.items():
        new_pre_rs[index] = float(value)
    pool.pre_rs = new_pre_rs

    selected_indices = sorted(active_indices)
    old_array = np.asarray(
        [old_pre_rs[index] for index in selected_indices], dtype=np.float64
    )
    new_array = np.asarray(
        [new_pre_rs[index] for index in selected_indices], dtype=np.float64
    )
    print(
        f'Updated {len(new_values)} active records '
        f'(rebuilt with online get_tp_pre_add_r)'
    )
    print(
        'old pre_r: zero_frac={:.4f} mean={:.4f} std={:.4f}'.format(
            float((old_array == 0).mean()), old_array.mean(), old_array.std()
        )
    )
    print(
        'new pre_r: zero_frac={:.4f} mean={:.4f} std={:.4f}'.format(
            float((new_array == 0).mean()), new_array.mean(), new_array.std()
        )
    )
    if not np.isfinite(new_array).all():
        raise RuntimeError('rebuilt pre_r contains non-finite values')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent, suffix='.tmp', delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with temporary_path.open('wb') as file:
            pickle.dump(pool, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f'Saved rebuilt pool to {output_path}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bs-agent', action='store_true', help='enable the base station agent during replay')
    parser.add_argument('--input', type=Path, required=True, help='source ExperiencePool pickle')
    parser.add_argument('--output', type=Path, required=True, help='output pickle (must differ from --input)')
    parser.add_argument(
        '--env-config', type=Path, default=Path(__file__).with_name('config.json'),
        help='AR environment config used to replay episodes',
    )
    parser.add_argument(
        '--penalty', type=float, default=None,
        help='fairness penalty used by get_tp_pre_add_r (defaults to env config)',
    )
    parser.add_argument('--overwrite', action='store_true', help='allow replacing an existing output file')
    parser.add_argument('--workers', type=int, default=1, help='number of episode replay workers')
    parser.add_argument('--episode-limit', type=int, help='only replay the first N episodes (debug)')
    parser.add_argument('--no-verify', dest='verify', action='store_false', help='skip observation/reward checks')
    parser.set_defaults(verify=True)
    args = parser.parse_args(argv)
    if args.workers <= 0:
        parser.error('--workers must be positive')
    if args.episode_limit is not None and args.episode_limit <= 0:
        parser.error('--episode-limit must be positive')
    return args


if __name__ == '__main__':
    rebuild(parse_args())
