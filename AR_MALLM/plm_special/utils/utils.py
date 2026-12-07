import os
import random
from contextlib import contextmanager
import numpy as np
from baseline_special.utils.constants import BITRATE_LEVELS
try:  # baselines use a different conda environment without torch, so we need to skip ModuleNotFoundError when runing baselines
    import torch
except ModuleNotFoundError:
    pass


def process_batch(batch, device='cpu'):
    """Convert a dataset batch without collapsing batch/sequence dimensions."""
    agent_ids, pre_rs, states, actions, returns, timesteps = batch

    states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
    if states.ndim == 2:
        states = states.unsqueeze(0)
    if states.ndim != 3:
        raise ValueError(f'states must have shape (batch, sequence, features), got {states.shape}')

    batch_size, sequence_length = states.shape[:2]

    def sequence_tensor(value, dtype, name):
        tensor = torch.as_tensor(value, dtype=dtype, device=device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 2 or tensor.shape != (batch_size, sequence_length):
            raise ValueError(
                f'{name} must have shape {(batch_size, sequence_length)}, got {tuple(tensor.shape)}'
            )
        return tensor

    raw_actions = sequence_tensor(actions, torch.float32, 'actions')
    labels = raw_actions.long()
    actions = ((raw_actions + 1) / BITRATE_LEVELS).unsqueeze(-1)
    agent_ids = sequence_tensor(agent_ids, torch.float32, 'agent_ids').unsqueeze(-1)
    pre_rs = sequence_tensor(pre_rs, torch.float32, 'pre_rs').unsqueeze(-1)
    returns = sequence_tensor(returns, torch.float32, 'returns').unsqueeze(-1)
    timesteps = sequence_tensor(timesteps, torch.long, 'timesteps')

    return agent_ids, pre_rs, states, actions, returns, timesteps, labels


def set_random_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    random.seed(seed)

@contextmanager
def isolated_random_seed(seed):
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    cudnn_benchmark = torch.backends.cudnn.benchmark
    cudnn_deterministic = torch.backends.cudnn.deterministic
    try:
        set_random_seed(seed)
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic



def calc_mean_reward(result_files, test_dir, str, skip_first_reward=True):
    matching = [s for s in result_files if str in s]
    reward = []
    count = 0
    for log_file in matching:
        count += 1
        first_line = True
        with open(test_dir + '/' + log_file, 'r') as f:
            for line in f:
                parse = line.split()
                if len(parse) <= 1:
                    break
                if first_line:
                    first_line = False
                    if skip_first_reward:
                        continue
                reward.append(float(parse[7]))
    print(count)
    return np.mean(reward)


def clear_dir(directory):
    file_list = os.listdir(directory)
    for file in file_list:
        file_path = os.path.join(directory, file)
        if os.path.isfile(file_path):
            os.remove(file_path)
