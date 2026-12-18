from rw_config import get_config
from plm_special.utils.utils import isolated_random_seed
from AR_env.AR_env_rl import Env
from plm_special.evaluate import _run_episode


class test_on_env:
    def __init__(self, config=None):
        self.config = config if config is not None else get_config('config')
        self.t_env = 0
        self.t_ep = 0
        self.t_ep_max = self.config['RL_config']['max_seq_length']
        self.penalty = self.config['AR_env_config']['penalty']

    def reset(self):
        self.t_ep = 0
        self.env = Env(self.config)

    def evaluate_on_AR_Env(self, args, model, target_return, process_reward_fn=None):
        with isolated_random_seed(args.seed):
            return self._evaluate_on_AR_Env(
                args, model, target_return, process_reward_fn
            )

    def _evaluate_on_AR_Env(self, args, model, target_return, process_reward_fn=None):
        self.reset()
        metrics = _run_episode(
            self, model, args, target_return, process_reward_fn,
            compute_detailed=True,
        )
        return (
            metrics['sum'],
            metrics['std'],
            metrics['all_std'],
            metrics['sum_reward'],
            metrics['ctime_lst'],
        )
