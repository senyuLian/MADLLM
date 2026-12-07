import random
from types import SimpleNamespace
import numpy as np
import torch

from config import cfg
from make_exp_pool import build_experience_pool
from AR_env.AR_env_rl import Env
from AR_env.episode_batch import Episode_Batch
from plm_special.evaluate import Runner
from plm_special.data.dataset import ExperienceDataset
from plm_special.data.exp_pool import ExperiencePool
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder
from plm_special.utils.utils import isolated_random_seed, process_batch
from rw_config import get_config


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


def test_environment_waits_for_step_queries_before_reward_is_ready():
    env = object.__new__(Env)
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
    user = SimpleNamespace(id=0, cur_query_list=queries)

    env.register_step_queries(0, user)
    env.register_reward_step(1)
    assert not env.reward_step_is_ready(0)
    assert env.get_ready_rewards(0, 2) == (0, [])

    for query in queries:
        query.QoS = 0.5
        query.User_QoS = 0.5
        query.geneTime = 0
        query.end_time = 1
        env._record_query_qos(query)

    assert env.reward_step_is_ready(0)
    assert len(env.User_Qos_memory) == 2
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
