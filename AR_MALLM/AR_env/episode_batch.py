from rw_config import get_config
import torch as th
from AR_env.assist_func import one_hot

class Episode_Batch(dict):
    def __init__(self, config=None):
        dict.__init__(self)
        self.index = 0
        config = config if config is not None else self.load_config()
        self.batch_size = config['RL_config']['batch_size']
        self.max_seq_length = config['RL_config']['max_seq_length'] + 1
        self.config = config
        self._set_up(self.config)

        
        

    @staticmethod
    def load_config():
        config = get_config('config')
        return config

    def insert(self, key, value):
        self[key] = value

    def _set_up(self, config):
        self.insert('state', th.zeros(self.batch_size, self.max_seq_length, config['env_config']['n_state']))
        self.insert('obs', th.zeros(self.batch_size, self.max_seq_length, config['env_config']['n_agent'], config['agent_config']['n_obs']))
        self.insert('actions', th.zeros(self.batch_size, self.max_seq_length, config['env_config']['n_agent'], 1))
        self.insert('avail_actions', th.zeros(self.batch_size, self.max_seq_length, config['env_config']['n_agent'], config['agent_config']['n_action']))
        self.insert('reward', th.zeros(self.batch_size, self.max_seq_length, 1))
        # self.insert('independent_reward', th.zeros(self.batch_size, self.max_seq_length, config['env_config']['n_agent']))
        self.insert('terminated', th.zeros(self.batch_size, self.max_seq_length, 1))
        self.insert('actions_onehot', th.zeros(self.batch_size, self.max_seq_length, config['env_config']['n_agent'], config['agent_config']['n_action']))
        self.insert('filled', th.zeros(self.batch_size, self.max_seq_length, 1))

    # def update_batch(self, key, value, t):
    #     if key == 'actions':
    #         value = value.view([self.config['env_config']['n_agent'], 1])
    #         self[key][0][t] = value
    #         for i in range(len(value)):
    #             self['actions_onehot'][0][t][i] = one_hot(self.config['agent_config']['n_action'], value[i])
    #         self['filled'][0][t] = 1
    #     else:
    #         self[key][0][t] = value
    def update_batch(self, key, value, t):
        if key not in self:
            raise KeyError(f'unknown episode field: {key}')
        if not 0 <= t < self.max_seq_length:
            raise IndexError(f'timestep {t} is outside [0, {self.max_seq_length})')

        target = self[key][0, t]
        value = th.as_tensor(value, dtype=target.dtype, device=target.device)
        if value.numel() != target.numel():
            raise ValueError(
                f'{key} at timestep {t} expects shape {tuple(target.shape)}, '
                f'got {tuple(value.shape)}'
            )
        target.copy_(value.reshape_as(target))

        if key == 'actions':
            actions = value.reshape(self.config['env_config']['n_agent'], 1)
            self['actions_onehot'][0, t].copy_(
                one_hot(self.config['agent_config']['n_action'], actions)
            )
            self['filled'][0, t] = 1

    # def train_preprocess(self):
