from types import SimpleNamespace

import numpy as np
import pytest
import torch

from AR_env.AR_env_rl import Env
from plm_special.data.exp_pool import ExperiencePool
from plm_special.evaluate import _run_episode
from plm_special.models.rl_policy import OfflineRLPolicy
from rebuild_pre_r import replay_episode


def test_pre_rs_can_be_disabled_without_changing_dataset():
    class DummyEncoder(torch.nn.Module):
        def forward(self, x):
            return [x[:, :, index:index + 1] for index in range(9)]

    class DummyPLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.bfloat16))

        def forward(self, inputs_embeds, **_kwargs):
            assert inputs_embeds.dtype == self.anchor.dtype
            return {'last_hidden_state': inputs_embeds}

    model = OfflineRLPolicy(
        state_feature_dim=1,
        bitrate_levels=2,
        state_encoder=DummyEncoder(),
        plm=DummyPLM(),
        plm_embed_size=4,
        max_length=4,
        max_ep_len=3,
        device='cpu',
        use_pre_r=False,
    )

    agent_ids = torch.zeros(1, 1, 1)
    pre_rs = torch.ones(1, 1, 1)
    states = torch.zeros(1, 1, 9)
    actions = torch.zeros(1, 1, 1)
    returns = torch.zeros(1, 1, 1)
    timesteps = torch.zeros(1, 1, dtype=torch.int64)

    out = model(agent_ids, pre_rs, states, actions, returns, timesteps)
    assert out.shape == (1, 1, 2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
def test_action_head_accepts_model_parallel_output():
    class DummyEncoder(torch.nn.Module):
        def forward(self, x):
            return [x[:, :, index:index + 1] for index in range(9)]

    class DummyPLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros((), device='cuda:1'))

        def forward(self, inputs_embeds, **_kwargs):
            assert inputs_embeds.dtype == self.anchor.dtype
            batch, seq_len, hidden_size = inputs_embeds.shape
            return {
                'last_hidden_state': torch.zeros(
                    batch, seq_len, hidden_size, device='cuda:1'
                )
            }

    model = OfflineRLPolicy(
        state_feature_dim=1,
        bitrate_levels=2,
        state_encoder=DummyEncoder().to('cuda:0'),
        plm=DummyPLM(),
        plm_embed_size=4,
        max_length=4,
        max_ep_len=3,
        device='cuda:0',
        device_out='cuda:0',
        use_pre_r=False,
    )

    out = model(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 9),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, dtype=torch.int64),
    )

    assert out.device == torch.device('cuda:0')
    assert out.shape == (1, 1, 2)

    action = model.sample(
        agent_id=0,
        pre_r=0.0,
        state=torch.zeros(1, 1, 9),
        target_return=0.0,
        timestep=0,
        forced_action=1,
    )
    assert action == 1


def test_pre_r_uses_recorded_queries_without_waiting_for_step_ready():
    env = object.__new__(Env)
    env.max_user_num = env.n_agent = 3
    env.penalty = 0.5
    # Step 4 has two recorded queries; readiness bookkeeping is intentionally
    # absent, matching the moment before the whole step has resolved.
    env.User_Qos_memory = [
        [0, 2.0, 0, 0, 100, 4],
        [1, 4.0, 1, 0, 100, 4],
        [2, 6.0, 2, 0, 100, 3],
    ]

    assert env.get_tp_pre_add_r(-1, 0) == 0.0
    assert env.get_tp_pre_add_r(4, 0) == pytest.approx(2.0)
    assert env.get_tp_pre_add_r(4, 1) == pytest.approx(2.5)
    assert env.get_tp_pre_add_r(3, 2) == pytest.approx(2.0 - 0.5 * np.sqrt(8.0))


def test_rebuild_pre_r_replay_matches_online_rollout():
    import copy

    from rw_config import get_config

    config = copy.deepcopy(get_config('config.json'))
    config['env_config']['n_agent'] = 2
    config['AR_env_config'].update({
        'max_user_num': 2,
        'user_arrive_time': [0, 1000],
        'fixed_band': [60000, 60000],
        'user_active_time': 4,
        'penalty': 0.0,
    })
    config['RL_config']['max_seq_length'] = 6

    class Runner:
        def __init__(self, runtime_config):
            self.config = runtime_config
            self.t_env = 0
            self.t_ep = 0
            self.t_ep_max = runtime_config['RL_config']['max_seq_length']
            self.env = Env(runtime_config)

    trace = []

    class RecordingPolicy:
        training = False

        def clear_dq(self):
            pass

        def eval(self):
            return self

        def sample(self, agent_id, pre_r, state, target_return, timestep, forced_action=None):
            action = forced_action if forced_action is not None else 1
            trace.append((
                int(timestep),
                int(agent_id),
                state.detach().numpy().reshape(-1).copy(),
                int(action),
                float(pre_r),
            ))
            return action

    runner = Runner(config)
    _run_episode(
        runner,
        RecordingPolicy(),
        SimpleNamespace(seed=1, gamma=1.0, joint=False, ablate_pre_r=False),
        target_return=0.0355,
    )

    steps = sorted({item[0] for item in trace})
    rewards = {step: float(runner.env.get_current_reward(step)) for step in steps}
    pool = ExperiencePool()
    ordered = sorted(trace)
    for timestep, agent_id, state, action, _ in ordered:
        pool.add(
            agent_id=agent_id,
            pre_r=999.0,
            state=state,
            action=action,
            reward=rewards[timestep],
            agent_active=True,
            done=timestep == steps[-1],
            episode_id=0,
            timestep=timestep,
        )

    entries = [
        (
            index,
            int(pool.timesteps[index]),
            int(pool.agent_ids[index]),
            int(pool.actions[index]),
            pool.states[index],
            pool.rewards[index],
        )
        for index in range(len(pool))
    ]
    rebuilt = dict(replay_episode(config, 0, entries, verify=True))
    for index, item in enumerate(ordered):
        assert rebuilt[index] == pytest.approx(item[4], abs=1e-12)
