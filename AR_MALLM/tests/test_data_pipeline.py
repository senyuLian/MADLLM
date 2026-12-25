import random
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from config import cfg
from make_exp_pool import build_experience_pool, build_joint_experience_data
from AR_env.AR_env_rl import Env
from AR_env.BaseStation import BS_ACTION_COUNT
from AR_env.User import User
from AR_env.episode_batch import Episode_Batch
from plm_special.evaluate import Runner
from plm_special.test import test_on_env
from plm_special.data.dataset import ExperienceDataset, JointExperienceDataset
from plm_special.data.exp_pool import ExperiencePool
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import BaseStationObsEncoder, UserObsEncoder
from plm_special.utils.utils import isolated_random_seed, process_batch
from make_exp_pool import collect_base_station_records
from rw_config import apply_agent_layout, get_config


def _state(value=0.0):
    return [value] * 24


def test_episode_batch_updates_tensor_storage_and_action_one_hot():
    config = {
        'RL_config': {'batch_size': 1, 'max_seq_length': 2},
        'env_config': {'n_state': 3, 'n_agent': 2},
        'agent_config': {'n_obs': 4, 'n_action': 3},
    }
    batch = Episode_Batch(config=config)

    batch.update_batch('state', [1.0, 2.0, 3.0], 0)
    batch.update_batch('actions', [[1, 2]], 0)

    assert batch['state'][0, 0].tolist() == [1.0, 2.0, 3.0]
    assert batch['actions'][0, 0, :, 0].tolist() == [1.0, 2.0]
    assert batch['actions_onehot'][0, 0].tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert batch['filled'][0, 0].item() == 1.0


def test_state_encoder_consumes_all_16_actions_and_both_bandwidths():
    encoder = UserObsEncoder(n_obs=24, n_action=16, embed_dim=1)
    for module in encoder.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    observation = torch.zeros(1, 1, 24)
    observation[..., 21] = 1.0  # final action one-hot slot
    observation[..., 23] = 2.0  # previous-bandwidth slot
    features = encoder(observation)

    assert features[6].item() == 1.0
    assert features[7].item() == 0.0
    assert features[8].item() == 2.0


def test_base_station_observation_encodes_action_first_and_qos_last():
    encoder = BaseStationObsEncoder(embed_dim=1)
    for module in encoder.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    observation = torch.zeros(1, 1, 24)
    observation[..., 0] = 1.0
    observation[..., 16:] = torch.arange(1.0, 9.0)
    assert [feature.item() for feature in encoder(observation)] == [1, 2, 3, 4, 5, 6, 1, 7, 8]


def test_process_batch_preserves_batch_and_sequence_dimensions():
    batch = (
        np.zeros((1, 3), dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        np.zeros((1, 3, 24), dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.float32),
        np.ones((1, 3), dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int64),
    )

    agent_ids, pre_rs, states, actions, returns, timesteps, labels = process_batch(batch)

    assert agent_ids.shape == (1, 3, 1)
    assert pre_rs.shape == (1, 3, 1)
    assert states.shape == (1, 3, 24)
    assert actions.shape == (1, 3, 1)
    assert returns.shape == (1, 3, 1)
    assert timesteps.shape == (1, 3)
    assert labels.shape == (1, 3)


def test_dataset_windows_and_returns_do_not_cross_episodes():
    pool = ExperiencePool()
    for episode in range(2):
        for timestep in range(4):
            pool.add(
                agent_id=0,
                pre_r=0.0,
                state=_state(float(timestep)),
                action=timestep % 2,
                reward=5.0,
                agent_active=True,
                done=timestep == 3,
                episode_id=episode,
                timestep=timestep,
            )

    dataset = ExperienceDataset(pool, gamma=1.0, scale=1.0, max_length=3, sample_step=2)

    assert dataset.episode_ranges == [(0, 4), (4, 8)]
    assert dataset.dataset_windows == [(0, 3), (1, 4), (4, 7), (5, 8)]
    assert dataset.timesteps == [0, 1, 2, 3, 0, 1, 2, 3]
    assert dataset.returns == [0.0] * 8


def test_team_reward_is_counted_once_per_environment_step():
    pool = ExperiencePool()
    for timestep, reward in enumerate((10.0, 20.0)):
        for agent_id in range(2):
            pool.add(
                agent_id=agent_id,
                pre_r=0.0,
                state=_state(),
                action=0,
                reward=reward,
                agent_active=True,
                done=timestep == 1 and agent_id == 1,
                episode_id=0,
                timestep=timestep,
            )

    dataset = ExperienceDataset(pool, gamma=1.0, scale=1.0, max_length=2)

    # Normalized step rewards are [0, 1], so both timesteps have RTG 1.
    # A record-wise sum would incorrectly produce [2, 2, 2, 1].
    assert dataset.returns == [1.0, 1.0, 1.0, 1.0]
    assert dataset.timesteps == [0, 0, 1, 1]


def test_experience_pool_builder_reconstructs_pre_r_and_episode_boundaries():
    records = [
        {
            'episode': episode,
            'step': timestep,
            'agent_id': agent_id,
            'obs': _state(),
            'agent_action': agent_id,
            'agent_reward': reward,
            'reward': 3.0,
            'agent_active': True,
        }
        for episode in range(2)
        for timestep in range(2)
        for agent_id, reward in enumerate((2.0 + timestep, 4.0 + timestep))
    ]

    pool = build_experience_pool(records, penalty=0.5)

    assert len(pool) == 8
    assert pool.pre_rs[:2] == [0.0, 0.0]
    assert pool.pre_rs[2] == 2.0
    assert pool.pre_rs[3] == 2.5  # previous mean([2, 4]) - 0.5 * std([2, 4])
    assert pool.dones == [False, False, False, True] * 2
    assert pool.episode_ids == [0, 0, 0, 0, 1, 1, 1, 1]


def test_experience_pool_builder_preserves_online_pre_r():
    records = [
        {
            'episode': 0,
            'step': 0,
            'agent_id': 0,
            'obs': _state(),
            'agent_action': 1,
            'agent_reward': 2.0,
            'reward': 3.0,
            'pre_r': 0.25,
        },
        {
            'episode': 0,
            'step': 1,
            'agent_id': 0,
            'obs': _state(),
            'agent_action': 2,
            'agent_reward': 4.0,
            'reward': 5.0,
            'pre_r': 0.0,
        },
    ]

    pool = build_experience_pool(records)

    assert pool.pre_rs == [0.25, 0.0]


def test_joint_experience_builder_groups_clients_and_masks_bootstrap_actions():
    config = {
        'env_config': {'n_agent': 2},
        'agent_config': {'n_action': 16, 'n_obs': 24},
        'RL_config': {'max_seq_length': 6},
        'AR_env_config': {
            'max_user_num': 2,
            'user_arrive_time': [0, 2000],
            'user_active_time': 4,
            'init_actions': [1, 1],
        },
    }
    records = []
    for timestep in range(6):
        for agent_id, arrival in enumerate((0, 2)):
            if not arrival <= timestep < arrival + 4:
                continue
            is_forced = timestep - arrival < 2
            records.append({
                'episode': 0,
                'step': timestep,
                'agent_id': agent_id,
                'obs': _state(float(timestep + agent_id)),
                'agent_action': 1 if is_forced else agent_id + 3,
                'agent_active': True,
                'agent_reward': float(agent_id + timestep),
                'reward': float(timestep + 1),
                'timestamp': timestep * 1000,
            })

    data = build_joint_experience_data(records, config)
    episode = data['episodes'][0]

    assert data['format'] == 'joint-abrl-v1'
    assert episode['states'].shape == (6, 2, 24)
    assert episode['actions'].shape == (6, 2)
    assert episode['actions'].tolist() == [
        [1, 0],
        [1, 0],
        [3, 1],
        [3, 1],
        [0, 4],
        [0, 4],
    ]
    assert episode['active_mask'].tolist() == [
        [True, False],
        [True, False],
        [True, True],
        [True, True],
        [False, True],
        [False, True],
    ]
    assert episode['forced_action_mask'].tolist() == [
        [True, False],
        [True, False],
        [False, True],
        [False, True],
        [False, False],
        [False, False],
    ]
    assert episode['policy_mask'].tolist() == [
        [False, False],
        [False, False],
        [True, False],
        [True, False],
        [False, True],
        [False, True],
    ]

    dataset = JointExperienceDataset(
        data, gamma=1.0, scale=1.0, max_length=3, sample_step=2
    )
    states, actions, returns, timesteps, active, policy = dataset[1]
    assert len(dataset) == 3
    assert states.shape == (3, 2, 24)
    assert actions.shape == active.shape == policy.shape == (3, 2)
    assert timesteps.tolist() == [2, 3, 4]
    assert returns[0] == pytest.approx(2.8)
    assert policy.tolist() == [[True, False], [True, False], [False, True]]
    assert episode['team_rewards'].tolist() == [1, 2, 3, 4, 5, 6]
    assert episode['dones'].tolist() == [False, False, False, False, False, True]
    assert data['metadata']['pre_r_included'] is False
    assert all('pre_r' not in transition for transition in data['episodes'])


def test_joint_experience_builder_supports_multiple_base_stations():
    import copy

    config = {
        'env_config': {'n_agent': 4},
        'agent_config': {'n_action': 16, 'n_obs': 24},
        'RL_config': {'max_seq_length': 3},
        'AR_env_config': {
            'max_user_num': 2,
            'BS_alg': 'rl',
            'bs_num': 2,
            'user_arrive_time': [0, 0],
            'user_active_time': 3,
            'init_actions': [1, 1],
        },
    }
    records = []
    for timestep in range(3):
        for agent_id in range(4):
            is_bs = agent_id >= 2
            records.append({
                'episode': 0,
                'step': timestep,
                'agent_id': agent_id,
                'obs': _state(float(timestep + agent_id)),
                'agent_action': 5 if is_bs else (1 if timestep < 2 else 2),
                'agent_active': True,
                'agent_reward': 0.0 if is_bs else float(agent_id + timestep),
                'reward': float(timestep + 1),
                'timestamp': timestep * 1000,
            })

    data = build_joint_experience_data(records, config)
    assert data['metadata']['bs_agent_ids'] == [2, 3]
    assert data['metadata']['bs_num'] == 2
    assert data['metadata']['bs_agent_id'] == 2
    assert data['metadata']['num_agents'] == 4
    episode = data['episodes'][0]
    assert episode['states'].shape == (3, 4, 24)
    assert episode['actions'][:, 2:].tolist() == [[5, 5]] * 3
    assert episode['active_mask'].all()
    assert episode['policy_mask'][:, 2:].all()
    assert not episode['forced_action_mask'][:, 2:].any()

    dataset = JointExperienceDataset(data, gamma=1.0, scale=1.0, max_length=2)
    assert dataset.bs_agent_ids == [2, 3]
    assert dataset.bs_agent_id == 2

    corrupt = copy.deepcopy(data)
    corrupt['episodes'][0]['actions'][0, 3] = 15
    with pytest.raises(ValueError, match='outside the valid range'):
        JointExperienceDataset(corrupt, max_length=2)

    missing_bs = copy.deepcopy(data)
    missing_bs['episodes'][0]['active_mask'][:, 3] = False
    missing_bs['episodes'][0]['policy_mask'][:, 3] = False
    missing_bs['episodes'][0]['actions'][:, 3] = 0
    with pytest.raises(ValueError, match='base station decision at every step'):
        JointExperienceDataset(missing_bs, max_length=2)


def test_serial_pool_supports_multiple_base_stations_and_shared_pre_r():
    records = []
    for timestep in range(2):
        for agent_id, reward in ((0, 2.0), (1, 4.0), (2, 0.0), (3, 0.0)):
            records.append({
                'episode': 0,
                'step': timestep,
                'agent_id': agent_id,
                'obs': _state(),
                'agent_action': 3 if agent_id < 2 else 5,
                'agent_reward': reward,
                'reward': 3.0,
                'agent_active': True,
            })

    pool = build_experience_pool(records, penalty=0.5, bs_agent_ids=[2, 3])
    assert pool.bs_agent_ids == [2, 3]
    assert pool.bs_agent_id == 2
    # step 0 has no previous decisions; step 1 uses the previous step's client rewards.
    assert pool.pre_rs[:4] == [0.0] * 4
    assert pool.pre_rs[4] == pytest.approx(2.0)
    assert pool.pre_rs[5] == pytest.approx(2.5)
    assert pool.pre_rs[6] == pool.pre_rs[7] == pytest.approx(2.5)

    dataset = ExperienceDataset(pool, gamma=1.0, scale=1.0, max_length=2)
    assert dataset.bs_agent_ids == [2, 3]
    with pytest.raises(ValueError, match='does not match'):
        ExperienceDataset(pool, max_length=2, bs_agent_ids=[5])

    missing_bs = [record for record in records if not (
        record['step'] == 0 and record['agent_id'] == 3
    )]
    with pytest.raises(ValueError, match='ending with all base station decisions'):
        build_experience_pool(missing_bs, penalty=0.5, bs_agent_ids=[2, 3])


def test_collect_base_station_records_supports_multiple_base_stations():
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config'].update(
        BS_alg='rl', bs_num=2, max_user_num=2,
        user_arrive_time=[0, 1000],
        fixed_band=[60000, 60000],
        init_actions=[1, 1],
        user_active_time=4,
    )
    scene['RL_config']['max_seq_length'] = 5
    apply_agent_layout(scene)

    records = collect_base_station_records(scene, num_episodes=1, seed=0)
    bs_records = [record for record in records if record['agent_id'] in (2, 3)]
    assert {record['agent_id'] for record in bs_records} == {2, 3}
    assert all(0 <= record['agent_action'] < BS_ACTION_COUNT for record in bs_records)
    data = build_joint_experience_data(records, scene)
    assert data['metadata']['num_agents'] == 4
    assert data['metadata']['bs_agent_ids'] == [2, 3]


def test_joint_experience_builder_rejects_missing_client_decisions():
    config = {
        'env_config': {'n_agent': 1},
        'agent_config': {'n_action': 16, 'n_obs': 24},
        'RL_config': {'max_seq_length': 2},
        'AR_env_config': {
            'max_user_num': 1,
            'user_arrive_time': [0],
            'user_active_time': 2,
            'init_actions': [1],
        },
    }
    record = {
        'episode': 0,
        'step': 0,
        'agent_id': 0,
        'obs': _state(),
        'agent_action': 1,
        'agent_active': True,
        'agent_reward': 0.0,
        'reward': 1.0,
        'timestamp': 0,
    }

    with pytest.raises(ValueError, match='missing \\[1\\]'):
        build_joint_experience_data([record], config)


def test_joint_experience_builder_rejects_zero_initial_action():
    config = {
        'env_config': {'n_agent': 1},
        'agent_config': {'n_action': 16, 'n_obs': 24},
        'RL_config': {'max_seq_length': 1},
        'AR_env_config': {
            'max_user_num': 1,
            'user_arrive_time': [0],
            'user_active_time': 1,
            'init_actions': [0],
        },
    }

    with pytest.raises(ValueError, match=r'init_actions must be in \[1, 15\]'):
        build_joint_experience_data([{}], config)


def test_environment_waits_for_step_queries_before_reward_is_ready():
    env = object.__new__(Env)
    env.use_bs_agent = False
    env._current_reward_step = -1
    env.max_t_ep = 2
    env._expected_queries_by_step = {0: 0, 1: 0}
    env._resolved_queries_by_step = {0: 0, 1: 0}
    env._registered_reward_steps = set()
    env._registered_query_ids = set()
    env.Qos_memory = []
    env.User_Qos_memory = []
    env.get_current_reward = lambda t_ep: float(t_ep)
    queries = [
        SimpleNamespace(id=index, user_id=0, t_ep=0)
        for index in range(2)
    ]
    user = User(0, band_trace=[60000])
    user.cur_query_list = queries
    env.Users = [user]

    env.register_step_queries(0, user)
    env.register_reward_step(1)
    assert not env.reward_step_is_ready(0)
    assert env.get_ready_rewards(0, 2) == (0, [])

    for query in queries:
        query.QoS = 0.5
        query.User_QoS = 0.5
        query.geneTime = 0
        query.end_time = 1
        query.end_flag = True
        env._record_query_qos(query)

    assert env.reward_step_is_ready(0)
    assert len(env.User_Qos_memory) == 2
    assert user.completed_queries == queries
    assert env.get_ready_rewards(0, 2) == (2, [0.0, 1.0])


def test_environment_is_drained_only_after_queues_and_gpu_are_idle():
    env = object.__new__(Env)
    env.stopflag = True
    env.Users = [SimpleNamespace(cur_query_list=[])]
    env.BaseStation = SimpleNamespace(
        Histogram=SimpleNamespace(compute=lambda: 0),
        gpu_cluster=[SimpleNamespace(busy_flag=True)],
    )

    assert not env.is_drained()
    env.BaseStation.gpu_cluster[0].busy_flag = False
    assert env.is_drained()


def test_expired_query_cleanup_only_scans_newly_expired_bins():
    from AR_env.BaseStation import Histogram

    env = object.__new__(Env)
    env.sys_time = 1600
    env._cleaned_bin_count = 0
    env.BaseStation = SimpleNamespace(Histogram=Histogram())
    env.Users = [User(0, band_trace=[60000])]
    env.Qos_memory = []
    env.User_Qos_memory = []
    env._resolved_queries_by_step = defaultdict(int)
    histogram = env.BaseStation.Histogram

    def make_query(query_id, bin_index):
        return SimpleNamespace(
            id=query_id,
            user_id=0,
            geneTime=bin_index * 200 - 1000,
            end_time=-1,
            end_flag=False,
            softddl=1000,
            hardddl=2000,
            QoS=-1,
            User_QoS=-1,
            t_ep=-1,
        )

    for bin_index in range(6):
        histogram.add_in_gram(make_query(bin_index, bin_index))

    # sys_time=1600 -> bin_ID_now=8 -> cleanup_limit=3, only bins 0..2 expire.
    env._cleanup_expired_queries()
    assert env._cleaned_bin_count == 3
    assert [len(histogram.query_bins[i]) for i in range(6)] == [0, 0, 0, 1, 1, 1]
    assert len(env.User_Qos_memory) == 3
    assert [entry[4] - entry[3] for entry in env.User_Qos_memory] == [2000, 2000, 2000]
    assert env.Users[0].completed_end_times == [1000, 1200, 1400]

    # Calling again at the same time does not revisit already-cleaned bins.
    env._cleanup_expired_queries()
    assert env._cleaned_bin_count == 3
    assert len(env.User_Qos_memory) == 3

    # Advancing time only cleans the newly expired bins 3..5.
    env.sys_time = 2300
    env._cleanup_expired_queries()
    assert env._cleaned_bin_count == 6
    assert all(len(bin_) == 0 for bin_ in histogram.query_bins)
    assert len(env.User_Qos_memory) == 6


def test_environment_get_obs_calls_user_get_obs_once_per_user():
    env = object.__new__(Env)
    env.use_bs_agent = False
    env.n_agent = 2
    env.max_user_num = 2
    env.n_obs = 24
    env.n_action = 16
    env.sys_time = 5000
    env.min_band = 5000
    env.max_band = 100000

    class CountingUser:
        def __init__(self):
            self.calls = 0

        def get_obs(self, cur_time, delta_t):
            assert cur_time == 5000
            assert delta_t == 1000
            self.calls += 1
            return (100.0, 12.0, 200.0, 0.0, 12.0, 6.0, 3, 60000.0, 40000.0)

    env.Users = [CountingUser(), CountingUser()]
    obs = env.get_obs()

    assert [user.calls for user in env.Users] == [1, 1]
    assert obs.shape == (2, 24)
    assert np.isclose(obs[0, 0].item(), 100.0 / 2000)
    assert np.isclose(obs[0, 1].item(), (12.0 - 2.4) / (240 - 2.4))
    assert obs[0, 3].item() == 0.0
    assert obs[0, 6 + 3].item() == 1.0
    assert np.isclose(obs[0, 6 + 16].item(), (60000.0 - 5000) / (100000 - 5000))
    assert np.isclose(obs[0, 6 + 16 + 1].item(), (40000.0 - 5000) / (100000 - 5000))


def test_final_action_schedules_user_stop_even_without_new_queries():
    env = object.__new__(Env)
    env.sys_time = 1000
    env.user_active_time = 2000
    user = SimpleNamespace(gene_time=0, cur_query_list=[], stop_time=-1)

    env.schedule_user_stop_if_due(user)

    assert user.stop_time == 1001


def test_evaluator_drains_environment_and_finalizes_all_reward_steps():
    config = get_config(cfg._module_dir / 'config.json')
    config['env_config']['n_agent'] = 1
    config['AR_env_config']['max_user_num'] = 1
    config['AR_env_config']['user_arrive_time'] = [0]
    config['AR_env_config']['fixed_band'] = [60000]
    config['AR_env_config']['user_active_time'] = 4
    config['AR_env_config']['user_band_trace'] = 'fix'
    config['RL_config']['max_seq_length'] = 4

    class FixedPolicy:
        def clear_dq(self):
            pass

        def eval(self):
            pass

        def sample(self, _agent_id, _pre_r, _state, _target_return, _timestep, forced_action=None):
            return 1 if forced_action is None else forced_action

    runner = Runner(config)
    result = runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=7, gamma=1.0, ablate_pre_r=False),
        FixedPolicy(),
        target_return=0.1,
    )

    assert runner.env.is_drained()
    assert runner.env.realstopflag
    assert result['episodes_len'] == 4
    assert np.isclose(result['sum'], sum(query[1] for query in runner.env.User_Qos_memory))


def test_dataset_getitem_returns_independent_copies():
    pool = ExperiencePool()
    for timestep in range(4):
        pool.add(
            agent_id=0,
            pre_r=0.0,
            state=_state(float(timestep)),
            action=1,
            reward=float(timestep),
            agent_active=True,
            done=timestep == 3,
            episode_id=0,
            timestep=timestep,
        )
    dataset = ExperienceDataset(pool, gamma=1.0, scale=1.0, max_length=2)

    sample = dataset[0]
    sample[2][0, 0] = 123.0
    assert dataset[0][2][0, 0] == 0.0


def test_reward_callback_observes_current_evaluation_timestep():
    config = get_config(cfg._module_dir / 'config.json')
    config['env_config']['n_agent'] = 1
    config['AR_env_config']['max_user_num'] = 1
    config['AR_env_config']['user_arrive_time'] = [0]
    config['AR_env_config']['fixed_band'] = [60000]
    config['AR_env_config']['user_active_time'] = 4
    config['AR_env_config']['user_band_trace'] = 'fix'
    config['RL_config']['max_seq_length'] = 4

    class FixedPolicy:
        def clear_dq(self):
            pass

        def eval(self):
            pass

        def sample(self, _agent_id, _pre_r, _state, _target_return, _timestep, forced_action=None):
            return 1 if forced_action is None else forced_action

    runner = Runner(config)
    observed_steps = []

    def process_reward(reward):
        observed_steps.append(runner.t_ep)
        return reward

    runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=7, gamma=1.0, ablate_pre_r=False),
        FixedPolicy(),
        target_return=0.1,
        process_reward_fn=process_reward,
    )

    assert observed_steps == [1, 3, 3, 4]
    assert runner.t_ep == 4


def test_evaluator_restores_training_mode_after_evaluation():
    config = get_config(cfg._module_dir / 'config.json')
    config['env_config']['n_agent'] = 1
    config['AR_env_config']['max_user_num'] = 1
    config['AR_env_config']['user_arrive_time'] = [0]
    config['AR_env_config']['fixed_band'] = [60000]
    config['AR_env_config']['user_active_time'] = 4
    config['AR_env_config']['user_band_trace'] = 'fix'
    config['RL_config']['max_seq_length'] = 4

    class ModePolicy:
        def __init__(self):
            self.training = True

        def clear_dq(self):
            pass

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def sample(self, _agent_id, _pre_r, _state, _target_return, _timestep, forced_action=None):
            return 1 if forced_action is None else forced_action

    args = SimpleNamespace(seed=7, gamma=1.0, ablate_pre_r=False)
    policy = ModePolicy()
    runner = Runner(config)
    runner.evaluate_on_AR_Env(args, policy, target_return=0.1)
    assert runner.env.is_drained()
    assert policy.training

    # A model that was already in eval mode must stay in eval mode.
    policy.eval()
    runner.evaluate_on_AR_Env(args, policy, target_return=0.1)
    assert runner.env.is_drained()
    assert not policy.training


def test_joint_evaluator_calls_policy_once_per_environment_timestep():
    config = get_config(cfg._module_dir / 'config.json')
    config['env_config']['n_agent'] = 1
    config['AR_env_config']['max_user_num'] = 1
    config['AR_env_config']['user_arrive_time'] = [0]
    config['AR_env_config']['fixed_band'] = [60000]
    config['AR_env_config']['user_active_time'] = 4
    config['AR_env_config']['user_band_trace'] = 'fix'
    config['RL_config']['max_seq_length'] = 4

    class JointFixedPolicy:
        def __init__(self):
            self.calls = []

        def clear_dq(self):
            pass

        def eval(self):
            pass

        def sample_joint(self, observations, active_mask, target_return, timestep, forced_actions):
            self.calls.append((observations.shape, active_mask.tolist(), timestep, forced_actions))
            return np.asarray([
                forced_actions.get(0, 1) if active_mask[0] else 0
            ])

    policy = JointFixedPolicy()
    runner = Runner(config)
    result = runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=7, gamma=1.0, joint=True),
        policy,
        target_return=0.1,
    )

    assert runner.env.is_drained()
    assert result['episodes_len'] == 4
    assert len(policy.calls) == 4
    assert [call[2] for call in policy.calls] == [0, 1, 2, 3]
    forced_action = config['AR_env_config']['init_actions'][0]
    assert [call[3] for call in policy.calls[:2]] == [
        {0: forced_action},
        {0: forced_action},
    ]

    standalone_policy = JointFixedPolicy()
    standalone_runner = test_on_env(config)
    standalone_runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=7, gamma=1.0, joint=True),
        standalone_policy,
        target_return=0.1,
    )
    assert len(standalone_policy.calls) == 4
    assert [call[3] for call in standalone_policy.calls[:2]] == [
        {0: forced_action},
        {0: forced_action},
    ]


def test_isolated_random_seed_restores_training_random_states():
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    expected = (random.random(), np.random.random(), torch.rand(1).item())

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    with isolated_random_seed(99):
        random.random()
        np.random.random()
        torch.rand(1)

    actual = (random.random(), np.random.random(), torch.rand(1).item())
    assert actual == expected


def test_online_sampling_uses_global_multi_agent_history():
    class DummyEncoder(torch.nn.Module):
        def forward(self, value):
            return tuple(value[..., index:index + 1] for index in range(9))

    class DummyPLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_lengths = []

        def forward(self, inputs_embeds, **_kwargs):
            self.seen_lengths.append(inputs_embeds.shape[1])
            return {'last_hidden_state': torch.zeros_like(inputs_embeds)}

    plm = DummyPLM()
    model = OfflineRLPolicy(
        state_feature_dim=1,
        bitrate_levels=2,
        state_encoder=DummyEncoder(),
        plm=plm,
        plm_embed_size=4,
        max_length=4,
        max_ep_len=2,
        device='cpu',
        num_agents=2,
    )
    state = torch.zeros(1, 1, 9)

    assert model.sample(
        0,
        0.0,
        state,
        target_return=0.0,
        timestep=0,
        forced_action=1,
    ) == 1
    model.sample(1, 0.0, state, target_return=0.0, timestep=0)
    assert plm.seen_lengths == [12, 25]

    model.clear_dq()
    model.sample(1, 0.0, state, target_return=0.0, timestep=1)
    assert plm.seen_lengths[-1] == 12


def test_serial_sampling_excludes_reserved_action_zero():
    class DummyEncoder(torch.nn.Module):
        def forward(self, value):
            return tuple(value[..., index:index + 1] for index in range(9))

    class ZeroPLM(torch.nn.Module):
        def forward(self, inputs_embeds, **_kwargs):
            return {'last_hidden_state': torch.zeros_like(inputs_embeds)}

    model = OfflineRLPolicy(
        state_feature_dim=1,
        bitrate_levels=4,
        state_encoder=DummyEncoder(),
        plm=ZeroPLM(),
        plm_embed_size=4,
        max_length=2,
        max_ep_len=3,
        device='cpu',
    )
    with torch.no_grad():
        model.action_head.weight.zero_()
        model.action_head.bias.copy_(torch.tensor([100.0, 0.0, 0.0, 0.0]))
    state = torch.zeros(1, 1, 9)

    for timestep in range(3):
        action = model.sample(0, 0.0, state, target_return=0.0, timestep=timestep)
        assert 1 <= action < 4

    # Action 0's logit must not be able to underflow the valid classes.
    action, logprob = model._sample(torch.tensor([120.0, 0.0, 0.0, 0.0]))
    assert 1 <= action < 4
    assert np.isfinite(logprob)

    with pytest.raises(ValueError, match='forced_action'):
        model.sample(
            0, 0.0, state, target_return=0.0, timestep=0, forced_action=0
        )
