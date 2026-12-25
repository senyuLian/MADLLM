from types import SimpleNamespace

import numpy as np
import pytest

from AR_env.AR_env_rl import Env
from AR_env.User import Query
from config import cfg
from make_exp_pool import build_experience_pool, build_joint_experience_data
from plm_special.data.dataset import JointExperienceDataset
from plm_special.evaluate import Runner
from plm_special.generalization import make_scenario
from rebuild_pre_r import _matches_observation, replay_episode
from rw_config import (
    apply_agent_layout, get_bs_agent_id, get_bs_agent_ids, get_bs_num, get_config,
)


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


def test_user_observation_uses_completion_time_and_excludes_future_requests():
    env = Env(_short_scene('rl'))
    user = env.Users[0]
    user.activate(0)
    for step in range(2):
        user.update_parameters(step * 1000, 'rl_directed', action=1, t_ep=step)

    earlier = Query(0, 30, 1, 2200, 2250, 150, 0)
    later = Query(0, 30, 1, 2400, 2450, 150, 1)
    pending = Query(0, 30, 1, 3900, 3950, 150, 2)
    user.effective_query_list = [[earlier, later, pending]]
    for query, end_time, qos in [(later, 2500, 1.0), (pending, 5001, 0.5), (earlier, 4100, 0.1)]:
        query.end_time = end_time
        query.end_flag = True
        query.QoS = query.User_QoS = qos
        env._record_query_qos(query)

    assert user.get_obs(5000, 1000)[:6] == pytest.approx([1900, 50, 0, 0, 0.1, 0])
    assert user.completed_end_times == [4100, 5001]

    # The old collector stopped at the later-generated request and stored an empty window.
    env.sys_time = 5000
    current = env.get_obs().numpy()[0]
    legacy = current.copy()
    legacy[:6] = 0
    assert _matches_observation(env, 0, current, legacy)
    legacy[-1] = 0
    assert not _matches_observation(env, 0, current, legacy)

    assert user.get_obs(6000, 1000)[:6] == pytest.approx([1101, 50, 1900, 50, 0.5, 0.1])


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


def test_bs_agent_layout_helpers_derive_agent_counts_and_gpus():
    heuristic = _short_scene('new_heur_inter')
    assert get_bs_num(heuristic) == 0
    assert get_bs_agent_ids(heuristic) == []
    assert get_bs_agent_id(heuristic) is None
    apply_agent_layout(heuristic)
    assert heuristic['env_config'] == {'n_agent': 5, 'n_state': 130}
    assert heuristic['AR_env_config']['gpu_num'] == 1

    rl = _short_scene('rl')
    rl['AR_env_config']['bs_num'] = 2
    apply_agent_layout(rl)
    assert get_bs_num(rl) == 2
    assert get_bs_agent_ids(rl) == [5, 6]
    assert get_bs_agent_id(rl) == 5
    assert rl['env_config'] == {'n_agent': 7, 'n_state': 7 * 24 + 2 * 5}
    assert rl['AR_env_config']['gpu_num'] == 2

    for invalid in (0, -1, True, 1.5):
        rl['AR_env_config']['bs_num'] = invalid
        with pytest.raises(ValueError, match='bs_num'):
            get_bs_num(rl)


def test_multi_bs_env_observation_and_action_are_independent():
    config = _short_scene('rl')
    config['AR_env_config']['bs_num'] = 2
    apply_agent_layout(config)
    env = Env(config)
    assert env.bs_num == 2
    assert env.n_agent == 7
    assert env.bs_agent_ids == [5, 6]
    assert len(env.BaseStation.gpu_cluster) == 2
    assert env.get_agent_active_mask().shape == (7,)

    env.apply_bs_action(2, 0)
    env.apply_bs_action(5, 1)
    assert env.last_bs_action == [2, 5]
    assert env.bs_schedule_config == [(0, 1), (2, 0)]

    obs = env.get_obs()
    assert obs.shape == (7, 24)
    assert not np.allclose(obs[5].numpy(), obs[6].numpy())
    avail = env.get_avail_actions()
    assert avail.shape == (7, 16)
    assert avail[5, :15].all() and avail[6, :15].all()
    assert not avail[5, 15] and not avail[6, 15]
    assert env.get_tp_pre_add_r(-1, 5) == env.get_tp_pre_add_r(-1, 6)


def test_multi_bs_final_batch_does_not_record_twice():
    config = _short_scene('rl')
    config['AR_env_config']['bs_num'] = 2
    apply_agent_layout(config)
    env = Env(config)
    env.stopflag = True
    env.register_reward_step(0)
    for query_id in range(3):
        query = Query(0, 30, 1, 0, 0, 150, query_id)
        query.t_ep = 0
        query.drop_rate = 1.0
        env.BaseStation.Histogram.add_in_gram(query)

    env.apply_bs_action(4, 0)  # 每批 2 个请求
    env.apply_bs_action(1, 1)  # 每批 1 个请求
    env.run()
    assert len(env.User_Qos_memory) == 3
    assert sorted(record[2] for record in env.User_Qos_memory) == [0, 1, 2]


def test_generalization_mapping_tracks_training_bs_count():
    _, heuristic_mapping = make_scenario(_short_scene('new_heur_inter'), 7, 18, gamma=1.0)
    assert heuristic_mapping.train_bs == 0
    assert heuristic_mapping.bs_num == 1
    with pytest.raises(ValueError, match='non-RL'):
        make_scenario(_short_scene('new_heur_inter'), 7, 18, gamma=1.0, bs_num=2)

    rl_config, rl_mapping = make_scenario(_short_scene('rl'), 7, 18, gamma=1.0)
    assert rl_mapping.train_bs == 1
    assert rl_config['env_config']['n_agent'] == 8
    assert rl_mapping.agent_feature(7) == 5
    with pytest.raises(ValueError, match='base station'):
        heuristic_mapping.agent_feature(7)

    multi_config, multi_mapping = make_scenario(
        _short_scene('rl'), 7, 18, gamma=1.0, bs_num=2,
    )
    assert multi_mapping.train_bs == 1
    assert multi_mapping.bs_num == 2
    assert multi_config['AR_env_config']['bs_num'] == 2
    assert multi_config['AR_env_config']['gpu_num'] == 2
    assert multi_config['env_config']['n_agent'] == 9
    assert multi_config['env_config']['n_state'] == 24 * 9 + 2 * 7
    assert multi_mapping.agent_feature(7) == multi_mapping.agent_feature(8) == 5
    with pytest.raises(ValueError, match='positive integer'):
        make_scenario(_short_scene('rl'), 7, 18, gamma=1.0, bs_num=0)
    with pytest.raises(ValueError, match='positive integer'):
        make_scenario(_short_scene('rl'), 7, 18, gamma=1.0, bs_num=True)


def test_multi_station_training_preserves_and_interpolates_station_identities():
    training = _short_scene('rl')
    training['AR_env_config']['bs_num'] = 2
    for count, expected in [(1, [5]), (2, [5, 6]), (3, [5, 5.5, 6])]:
        scene, mapping = make_scenario(training, 7, 18, gamma=1.0, bs_num=count)
        assert [mapping.agent_feature(i) for i in get_bs_agent_ids(scene)] == expected
        assert mapping.agent_feature(6) == 4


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
