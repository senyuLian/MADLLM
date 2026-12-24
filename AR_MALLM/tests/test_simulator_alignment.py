from types import SimpleNamespace

import numpy as np
import pytest

from config import cfg
from make_exp_pool import build_experience_pool, build_joint_experience_data
from plm_special.data.dataset import JointExperienceDataset
from plm_special.evaluate import Runner
from plm_special.generalization import make_scenario
from rebuild_pre_r import replay_episode
from rw_config import get_config


class FixedPolicy:
    def __init__(self, client_action=1, bs_action=None):
        self.client_action = client_action
        self.bs_action = bs_action

    def clear_dq(self):
        self.calls = []

    def eval(self):
        pass

    def sample_joint(
        self, observations, active_mask, target_return, timestep, forced_actions,
        avail_actions=None,
    ):
        count = observations.shape[0]
        actions = np.zeros(count, dtype=np.int64)
        for agent_id in np.flatnonzero(active_mask):
            actions[agent_id] = forced_actions.get(agent_id, self.client_action)
        if avail_actions is not None:
            assert avail_actions.shape == (6, 16)
            assert avail_actions[-1, 0] and not avail_actions[-1, 15]
            actions[-1] = timestep % 3 if self.bs_action is None else self.bs_action
        self.calls.append((timestep, observations.numpy(), active_mask.copy(), actions.copy()))
        return actions


def _short_scene(bs_alg):
    config = get_config(cfg._module_dir / "config.json")
    config["AR_env_config"].update(
        BS_alg=bs_alg, user_arrive_time=[0, 1000, 2000, 3000, 4000], user_active_time=5,
    )
    config["RL_config"]["max_seq_length"] = 9
    return config


@pytest.mark.parametrize("bs_alg", ["new_heur_inter", "rl"])
def test_fixed_policy_and_replay_share_rewards_at_decision_boundaries(bs_alg):
    config = _short_scene(bs_alg)
    runner = Runner(config)
    policy = FixedPolicy()
    result = runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=0, gamma=1.0, joint=True), policy, target_return=1.0,
    )

    env = runner.env
    assert env.is_drained()
    assert runner.t_ep == result["episodes_len"] == 9
    np.testing.assert_array_equal(
        env.user_active_flag[5], [0, 1, 1, 1, 1],
    )
    assert len(policy.calls[0][2]) == (6 if bs_alg == "rl" else 5)

    rewards = env.get_training_rewards()
    assert result["episodes_return"] == pytest.approx(rewards.sum())
    entries = [
        (step * env.n_agent + agent_id, step, agent_id, actions[agent_id], obs[agent_id], rewards[step])
        for step, obs, active, actions in policy.calls
        for agent_id in np.flatnonzero(active)
    ]
    assert len(replay_episode(config, 0, entries)) == len(entries)

    if bs_alg == 'rl':
        records = [
            {
                'episode': 0, 'step': step, 'agent_id': agent, 'obs': obs,
                'agent_action': action, 'agent_active': True, 'agent_reward': 0.0,
                'reward': reward, 'timestamp': step * 1000,
            }
            for _, step, agent, action, obs, reward in entries
        ]
        serial_pool = build_experience_pool(records, bs_agent_id=5)
        assert serial_pool.agent_ids[1] == 5 and serial_pool.actions[1] == 0
        joint_pool = build_joint_experience_data(records, config)
        dataset = JointExperienceDataset(joint_pool, max_length=2)
        assert dataset.episodes[0]['actions'][0, 5] == 0
        assert dataset.episodes[0]['policy_mask'][0, 5]

        records[1]['agent_action'] = 15
        with pytest.raises(ValueError, match='base station actions'):
            build_experience_pool(records, bs_agent_id=5)
        with pytest.raises(ValueError, match='base station actions'):
            build_joint_experience_data(records, config)


def test_base_station_keeps_query_rewards_unique_when_draining_a_partial_batch():
    runner = Runner(_short_scene('rl'))
    runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=0, gamma=1.0, joint=True),
        FixedPolicy(client_action=15, bs_action=14),
        target_return=1.0,
    )

    env = runner.env
    assert env.is_drained()
    recorded_queries = [(record[0], record[2]) for record in env.User_Qos_memory]
    assert len(recorded_queries) == len(set(recorded_queries))


def test_departures_do_not_skip_later_clients():
    config = _short_scene('new_heur_inter')
    config['AR_env_config'].update(user_active_time=2, sys_active_time=6)
    config['RL_config']['max_seq_length'] = 6
    runner = Runner(config)
    result = runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=0, gamma=1.0, joint=True), FixedPolicy(), target_return=1.0,
    )
    assert runner.env.is_drained()
    assert result['episodes_len'] == 6
    np.testing.assert_array_equal(runner.env.user_active_flag.sum(axis=0), [2] * 5)


def test_generalization_updates_return_once_per_settled_step():
    config, mapping = make_scenario(_short_scene('new_heur_inter'), 7, 18, gamma=1.0)
    runner = Runner(config)
    settled_at = []

    class RecordingPolicy(FixedPolicy):
        def sample(self, agent_id, pre_r, obs, target_return, timestep, eval_mapping, forced_action=None):
            assert eval_mapping is mapping
            assert pre_r == runner.env.get_tp_pre_add_r(timestep - 1, agent_id)
            self.calls.append((timestep, target_return))
            return forced_action or 5

    def process_reward(_reward):
        settled_at.append(runner.t_ep)
        return 0.1

    policy = RecordingPolicy()
    result = runner.evaluate_on_AR_Env(
        SimpleNamespace(seed=0, gamma=1.0, eval_mapping=mapping), policy, 1.0, process_reward,
    )
    assert result['episodes_return'] == pytest.approx(1.8)
    assert len(policy.calls) == 70 and len(settled_at) == 18
    for timestep, target in policy.calls:
        assert target == pytest.approx(1 - 0.05 * sum(step <= timestep for step in settled_at))
