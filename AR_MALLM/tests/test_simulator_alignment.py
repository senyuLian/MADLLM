from types import SimpleNamespace

import numpy as np
import pytest

from config import cfg
from plm_special.evaluate import Runner
from rebuild_pre_r import replay_episode
from rw_config import get_config


class FixedPolicy:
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
            actions[agent_id] = forced_actions.get(agent_id, 1)
        if avail_actions is not None:
            assert avail_actions.shape == (6, 16)
            assert avail_actions[-1, 0] and not avail_actions[-1, 15]
            actions[-1] = timestep % 3
        self.calls.append((timestep, observations.numpy(), active_mask.copy(), actions.copy()))
        return actions


@pytest.mark.parametrize("bs_alg", ["new_heur_inter", "rl"])
def test_fixed_policy_and_replay_share_rewards_at_decision_boundaries(bs_alg):
    config = get_config(cfg._module_dir / "config.json")
    config["AR_env_config"].update(
        BS_alg=bs_alg, user_arrive_time=[0, 1000, 2000, 3000, 4000], user_active_time=5,
    )
    config["RL_config"]["max_seq_length"] = 9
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
