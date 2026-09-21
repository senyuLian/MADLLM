import numpy as np
import torch

from make_exp_pool import build_experience_pool
from AR_env.episode_batch import Episode_Batch
from plm_special.data.dataset import ExperienceDataset
from plm_special.data.exp_pool import ExperiencePool
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder
from plm_special.utils.utils import process_batch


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
