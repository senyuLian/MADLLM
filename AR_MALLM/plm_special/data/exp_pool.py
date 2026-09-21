
class ExperiencePool:
    """
    Experience pool for collecting trajectories.
    """
    def __init__(self):
        self.agent_ids = []
        self.pre_rs = []
        self.states = []
        self.actions = []
        self.rewards = []
        self.agent_actives = []
        self.dones = []
        self.episode_ids = []
        self.timesteps = []

    def add(
        self,
        agent_id,
        pre_r,
        state,
        action,
        reward,
        agent_active,
        done=False,
        episode_id=None,
        timestep=None,
    ):
        self.agent_ids.append(agent_id)
        self.pre_rs.append(pre_r)
        self.states.append(state)  # sometime state is also called obs (observation)
        self.actions.append(action)
        self.rewards.append(reward)
        self.agent_actives.append(agent_active)
        self.dones.append(bool(done))
        self.episode_ids.append(episode_id)
        self.timesteps.append(timestep)

    def __len__(self):
        return len(self.agent_ids)

