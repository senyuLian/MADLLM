import json
from pathlib import Path


class Config:
    _module_dir = Path(__file__).resolve().parent
    _repo_dir = _module_dir.parent

    artifacts_dir = str(_module_dir / 'artifacts')
    results_dir = str(_module_dir / 'artifacts' / 'results')
    exp_pools_dir = str(_module_dir / 'artifacts' / 'exp_pools')
    # 默认的经验池路径
    default_exp_pool_path = str(
        Path(exp_pools_dir) / 'AR_exp_pool_coma_90_0std_dta_2000.pkl'
    )

    # --- 训练超参数 (Training Hyper-parameters) ---
    lr = 1e-4
    weight_decay = 1e-4
    warmup_steps = 2000
    num_epochs = 80
    batch_size = 1
    grad_accum_steps = 32
    grad_norm_clip = 0.25
    seed = 100003
    eval_per_epoch = 1
    
    # --- 强化学习配置 (RL Config) ---
    gamma = 1.0           # 折扣因子
    scale = 1000          # 奖励缩放
    context_window = 20   # 即原代码中的 'w'
    state_feature_dim = 256
    # Keep evaluation returns on the same scale as training RTG values.
    # Values > 1 intentionally request performance above the dataset maximum.
    target_return_scale = 1.0
    penalty = 0.5       # 环境惩罚项系数
    sample_step = None       # 经验采样步长###
    use_pre_r = 1            # 训练时是否引入 pre_rs 输入

    # plm special
    plm_types = ['gpt2', 'llama', 't5-lm', 'opt', 'mistral', 'qwen3']
    plm_sizes = ['xxs', 'xs', 'small', 'base', 'large', 'xl', 'xxl']  # Actual sizes depend on the model family.
    plm_dir = str(_repo_dir / 'downloaded_plms')
    plm_model_dirs = {
        'llama': {
            '3-8b-instruct': 'llama-3-8b-instruct',
            '3-8b-base': 'llama-3-8b-base',
        },
        'mistral': {
            '7b-v0.3': 'mistral-7b-v0.3',
            'ministral-3-8b-base-2512': 'ministral-3-8b-base-2512',
        },
        'qwen3': {
            '0.6b-base': 'qwen3-0.6b-base',
            '1.7b-base': 'qwen3-1.7b-base',
            '4b-base': 'qwen3-4b-base',
            '8b-base': 'qwen3-8b-base',
            '8b': 'qwen3-8b',
        },
    }
    plm_ft_dir = str(_module_dir / 'data' / 'ft_plms')
    plm_embed_sizes = {
        'gpt2': {
            'base': 1024,
            'small': 768,
            'large': 1280,
            'xl': 1600,
        },
        'llama': {
            '3-8b-instruct': 4096,
            '3-8b-base': 4096,
        },
        't5-lm': {
            'base': 768,
            'small': 512,
            'large': 4096,
            'xl': 2048,
        },
        'mistral': {
            '7b-v0.3': 4096,
            'ministral-3-8b-base-2512': 4096,
        },
        'qwen3': {
            '0.6b-base': 1024,
            '1.7b-base': 2048,
            '4b-base': 2560,
            '8b': 4096,
            '8b-base': 4096,
        },
        'opt': {
            'large': 5120,
            'base': 4096,
            'small': 2560,
            'xs': 2048,
            'xxs': 512,
        },
    }
    plm_layer_sizes = {
        'gpt2': {
            'base': 24,
            'small': 12,
            'large': 36,
            'xl': 48
        },
        'llama': {
            '3-8b-instruct': 32,
            '3-8b-base': 32,
        },
        't5-lm': { 
            'base': 12,
            'small': 6,
            'large': 24,
            'xl': 24
        },
        'mistral': {
            '7b-v0.3': 32,
            'ministral-3-8b-base-2512': 34,
        },
        'qwen3': {
            '0.6b-base': 28,
            '1.7b-base': 28,
            '4b-base': 36,
            '8b': 36,
            '8b-base': 36,
        },
        'opt': {
            'large': 40,
            'base': 32,
            'small': 32,
            'xs': 32,
            'xxs': 16,
        },
    }


cfg = Config()


def profile_arguments(path, defaults):
    """Convert a JSON experiment profile into argparse inputs."""
    with path.open(encoding='utf-8') as file:
        profile = json.load(file)
    if not isinstance(profile, dict):
        raise ValueError('the experiment profile must be a JSON object')

    cli_only = {'config', 'print_config', 'adapt', 'test'}
    path_options = {'env_config', 'exp_pool_path', 'model_dir', 'result_dir', 'train_snapshot'}
    arguments = []
    for name, value in profile.items():
        if name not in defaults or name in cli_only:
            raise ValueError(f'unknown experiment setting {name!r}')
        option = '--' + name.replace('_', '-')
        if value is None and defaults[name] is None:
            continue
        if name in {'eval_clients', 'eval_horizon', 'eval_bs', 'eval_seeds'}:
            values = value if isinstance(value, list) else [value]
            if not values or any(type(item) is not int for item in values):
                raise ValueError(f'{name} must be an integer or a nonempty list of integers')
            arguments.extend([option, *(str(item) for item in values)])
            continue
        if name in {'ablate_pre_r', 'bs_agent', 'joint', 'eval_greedy'}:
            if not isinstance(value, bool):
                raise ValueError(f'{name} must be a JSON boolean')
            arguments.append(option if value else '--no-' + option[2:])
            continue
        if name == 'use_pre_r' and isinstance(value, bool):
            value = int(value)
        if name in path_options:
            if not isinstance(value, str) or not value:
                raise ValueError(f'{name} must be a nonempty path')
            value = str((path.parent / Path(value).expanduser()).resolve())
        if type(value) not in (str, int, float):
            raise ValueError(f'{name} must be a string or number')
        arguments.append(f'{option}={value}')
    return arguments
