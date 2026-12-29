import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import numpy as np
import torch
import pickle
import transformers
from AR_env.assist_func import save_variable

# Compatibility for older pickled objects that used the pre-v4.26 module path.
sys.modules.setdefault('transformers.generation_utils', transformers)

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter, BooleanOptionalAction
from copy import deepcopy
from dataclasses import asdict
from itertools import product
from pathlib import Path
from pprint import pprint
from types import SimpleNamespace
from torch import nn
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from config import cfg, profile_arguments
from make_exp_pool import default_experience_pool_path
from rw_config import (
    apply_agent_layout, get_bs_agent_id, get_bs_agent_ids, get_bs_num, get_config,
    resolve_config_path,
)
from baseline_special.utils.constants import BITRATE_LEVELS
from plm_special.trainer import Trainer
from plm_special.evaluate import Runner
from plm_special.generalization import make_scenario, normalized_metrics, summarize
from plm_special.test import test_on_env
from plm_special.data.dataset import ExperienceDataset, JointExperienceDataset
from plm_special.models.joint_rl_policy import JointOfflineRLPolicy
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder
from plm_special.models.low_rank import load_peft_adapter, peft_model
from plm_special.utils.utils import set_random_seed
from plm_special.utils.plm_utils import load_plm
from plm_special.utils.console_logger import ConsoleLogger

_EVAL_OPTIONS = {'train_snapshot', 'eval_clients', 'eval_horizon', 'eval_bs', 'eval_seeds'}
_GENERALIZATION_PRESET = cfg._module_dir / 'experiments' / 'generalization.json'


def _generalization_requested(args):
    return any(getattr(args, name, None) is not None for name in _EVAL_OPTIONS)


def save_model(args, model, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    if args.rank > 0:
        # save lora weights
        model.plm.save_pretrained(save_dir)
        # save other modules except plm
        torch.save(model.modules_except_plm.state_dict(), os.path.join(save_dir, 'modules_except_plm.bin'))
    else:
        # lora is disabled, save whole model
        torch.save(model.state_dict(), os.path.join(save_dir, 'model.bin'))


def _resize_timestep_embedding(model, num_embeddings):
    if model.embed_timestep.num_embeddings == num_embeddings:
        return
    timestep_index = next(
        index
        for index, module in enumerate(model.modules_except_plm)
        if module is model.embed_timestep
    )
    model.embed_timestep = nn.Embedding(num_embeddings, model.plm_embed_size).to(model.device)
    model.max_ep_len = num_embeddings - 1
    model.modules_except_plm[timestep_index] = model.embed_timestep


def _fit_timestep_embedding(model, state_dict, key):
    checkpoint_weight = state_dict.get(key)
    if checkpoint_weight is None:
        return

    checkpoint_size = checkpoint_weight.shape[0]
    target_size = max(model.embed_timestep.num_embeddings, checkpoint_size)
    _resize_timestep_embedding(model, target_size)

    if checkpoint_size < target_size:
        expanded_weight = model.embed_timestep.weight.detach().cpu().clone()
        expanded_weight[:checkpoint_size].copy_(checkpoint_weight)
        state_dict[key] = expanded_weight


def _experiment_name(args, *, use_bs_agent=False):
    rank = f'lora{args.rank}' if args.rank > 0 else 'full'
    batch_size = getattr(args, 'batch_size', 1)
    # Keep the historical directory name for batch_size=1 so existing CLI
    # checkpoints stay discoverable; only batched runs get a distinct suffix.
    batch_suffix = f'_bs{batch_size}' if batch_size != 1 else ''
    base_station_suffix = '_base_station' if use_bs_agent else ''
    joint_suffix = '_joint' if getattr(args, 'joint', False) else ''
    return (
        f'{rank}_w{args.w}_g{args.gamma:g}_sfd{args.state_feature_dim}'
        f'_lr{args.lr:g}_wd{args.weight_decay:g}_wu{args.warmup_steps}'
        f'_ep{args.num_epochs}_seed{args.seed}_ret{args.target_return_scale:g}'
        f'_pen{args.penalty:g}_pre{int(args.use_pre_r)}{batch_suffix}{base_station_suffix}{joint_suffix}'
    )


def _epoch_due(epoch, interval, num_epochs):
    completed_epochs = epoch + 1
    return completed_epochs % interval == 0 or completed_epochs == num_epochs


def _normalize_reward(reward, min_reward, max_reward, scale):
    reward_range = max_reward - min_reward
    if reward_range == 0:
        return 0.0
    return (reward - min_reward) / reward_range / scale


def _environment_settings(environment):
    return {
        'AR_env_config': environment['AR_env_config'],
        'env_config': {'n_agent': environment['env_config']['n_agent']},
        'agent_config': {key: environment['agent_config'][key] for key in ('n_action', 'n_obs')},
        'RL_config': {
            key: environment['RL_config'][key] for key in ('max_seq_length', 'normalize_r_flag')
        },
    }


def _profile_run_id(args, environment):
    # Output locations, execution mode and device placement can change when
    # evaluating a saved run. They should not change its checkpoint lookup.
    excluded = {
        'config', 'env_config', 'print_config', 'adapt', 'test', 'run_id',
        'model_dir', 'result_dir', 'device', 'device_out', 'device_mid', 'bs_agent', 'eval_greedy',
    }
    settings = {key: value for key, value in vars(args).items() if key not in excluded | _EVAL_OPTIONS}
    identity = json.dumps([settings, _environment_settings(environment)], sort_keys=True, allow_nan=False)
    return 'cfg-' + hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12]


def _resolve_experiment(args):
    if getattr(args, 'joint', False):
        args.use_pre_r = 0

    source = getattr(args, 'training_snapshot', None)
    if args.plm_type not in cfg.plm_types:
        raise ValueError(f'unsupported PLM type: {args.plm_type}')
    sizes = cfg.plm_embed_sizes[args.plm_type]
    # Earlier Llama and Mistral runs used the literal directory name "base".
    legacy_base = source is not None and args.plm_size == 'base' and args.plm_type in ('llama', 'mistral')
    if args.plm_size not in sizes and not legacy_base:
        supported = ', '.join(sizes)
        raise ValueError(f'{args.plm_type} does not support size {args.plm_size!r}. Choose from: {supported}')

    if source is not None:
        environment = deepcopy(source['environment'])
        environment['Ex_config'] = {}
    else:
        explicit_environment = args.env_config is not None
        if explicit_environment:
            requested_environment = Path(args.env_config).expanduser().resolve()
        else:
            requested_environment = Path(__file__).with_name('config.json') if args.config else 'config'
        environment_path = resolve_config_path(requested_environment)
        args.env_config = str(environment_path)
        environment = get_config(environment_path)

    scene = environment['AR_env_config']
    if args.bs_agent is not None:
        scene['BS_alg'] = 'rl' if args.bs_agent else 'new_heur_inter'
    bs_agent_id = get_bs_agent_id(environment)
    if source is None:
        if args.exp_pool_path is None:
            args.exp_pool_path = str(default_experience_pool_path(
                args.joint, bs_agent_id, get_bs_num(environment),
            ))
        args.exp_pool_path = str(Path(args.exp_pool_path).expanduser().resolve())

    if args.penalty is None:
        args.penalty = scene['penalty']
    if type(args.penalty) not in (int, float) or not math.isfinite(args.penalty) or args.penalty < 0:
        raise ValueError('penalty must be finite and nonnegative')
    args.penalty = float(args.penalty)
    scene['penalty'] = args.penalty
    if source is None and (explicit_environment or args.config) and 'user_band_trace_path' in scene:
        trace_path = Path(scene['user_band_trace_path']).expanduser()
        scene['user_band_trace_path'] = str((environment_path.parent / trace_path).resolve()) + os.sep

    agent = environment['agent_config']
    if agent['n_action'] != BITRATE_LEVELS or agent['n_obs'] != BITRATE_LEVELS + 8:
        raise ValueError(
            f'the AR policy requires {BITRATE_LEVELS} actions and {BITRATE_LEVELS + 8} observation features'
        )
    if bs_agent_id is not None or args.bs_agent is False:
        apply_agent_layout(environment)
    elif environment['env_config']['n_agent'] < scene['max_user_num']:
        raise ValueError('env_config.n_agent must cover AR_env_config.max_user_num')
    elif args.joint and environment['env_config']['n_agent'] != scene['max_user_num']:
        raise ValueError(
            'joint policy requires env_config.n_agent to equal AR_env_config.max_user_num'
        )
    max_steps = environment['RL_config']['max_seq_length']
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError('RL_config.max_seq_length must be a positive integer')

    if source is None and args.config is not None and args.run_id is None:
        args.run_id = _profile_run_id(args, environment)

    model_name = f'{args.plm_type}_{args.plm_size}'
    if source is not None:
        models_dir = Path(args.train_snapshot).parent
        model_dirs = (models_dir,)
        results_dir = Path(cfg.results_dir) / 'generalization' / model_name / (args.run_id or models_dir.name)
    else:
        models_dir, model_dirs, results_dir = _experiment_dirs(args, model_name, bs_agent_id)
        if _generalization_requested(args):
            results_dir = results_dir / 'generalization' / model_name
    if args.result_dir is not None:
        results_dir = Path(args.result_dir).expanduser().resolve()
        args.result_dir = str(results_dir)
    elif args.eval_greedy:
        results_dir = results_dir / 'greedy'
    if args.model_dir is not None:
        args.model_dir = str(Path(args.model_dir).expanduser().resolve())

    model_dir = cfg.plm_model_dirs.get(args.plm_type, {}).get(args.plm_size, args.plm_size)
    pretrained = Path(cfg.plm_dir) / args.plm_type / model_dir
    if source is not None and not pretrained.is_dir():
        original = pretrained.with_name(args.plm_size)
        if original.is_dir():
            pretrained = original
    environment['Ex_config']['res_path'] = str(results_dir)
    args.runtime_config = environment
    return SimpleNamespace(
        pretrained=pretrained,
        models_dir=models_dir,
        results_dir=results_dir,
        checkpoints=tuple(path / f'early_stop_{args.which_layer}_checkpoint' for path in model_dirs),
        best_models=tuple(path / f'early_stop_{args.which_layer}_best_model' for path in model_dirs),
    )


def _experiment_dirs(args, model_name, bs_agent_id):
    dataset = Path(args.exp_pool_path).stem
    sample_step = args.sample_step if args.sample_step is not None else 'all'
    dataset_name = f'{dataset}_ss-{sample_step}'
    experiment_name = _experiment_name(args, use_bs_agent=bs_agent_id is not None)
    model_root = Path(cfg.plm_ft_dir) / model_name
    models_dir = model_root / dataset_name / experiment_name
    results_dir = Path(cfg.results_dir) / dataset_name / experiment_name
    if args.run_id is None:
        model_dirs = (models_dir,)
        if args.batch_size == 1 and bs_agent_id is None:
            legacy_models_dir = model_root / f'{dataset}_ss_{args.sample_step}' / (
                f'rank_{args.rank}_w_{args.w}_gamma_{args.gamma}_sfd_{args.state_feature_dim}'
                f'_lr_{args.lr}_wd_{args.weight_decay}_warm_{args.warmup_steps}_epochs_{args.num_epochs}_seed_{args.seed}'
                f'_return_scale_{args.target_return_scale}_penalty_{args.penalty}_use_pre_r_{int(args.use_pre_r)}'
            )
            model_dirs = (models_dir, legacy_models_dir)
    else:
        models_dir = models_dir / args.run_id
        results_dir = results_dir / model_name / args.run_id
        model_dirs = (models_dir,)
    return models_dir, model_dirs, results_dir


def _select_test_checkpoint(args, paths):
    if args.model_dir is not None:
        model_dir = Path(args.model_dir)
        if not model_dir.is_dir():
            raise FileNotFoundError(f'model weight directory not found: {model_dir}')
        return model_dir
    for candidate in paths.best_models:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate
    for candidate in paths.checkpoints:
        if not candidate.is_dir():
            continue
        checkpoints = [path for path in candidate.iterdir() if path.is_dir() and path.name.isdecimal()]
        if checkpoints:
            latest = max(checkpoints, key=lambda path: int(path.name))
            print(f'Best model directory is empty. Using latest checkpoint: {latest}')
            return latest
    raise FileNotFoundError(f'no checkpoint found under {paths.models_dir}; train first or pass --model-dir')


def _git_version():
    try:
        commands = (['rev-parse', 'HEAD'], ['status', '--porcelain'])
        revision, status = (
            subprocess.run(
                ['git', '--no-optional-locks', *command], cwd=cfg._repo_dir,
                capture_output=True, encoding='utf-8', errors='replace', check=True, timeout=2,
            ).stdout.strip()
            for command in commands
        )
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None}
    return {'commit': revision, 'dirty': bool(status)}


def _run_snapshot(args, paths):
    return {
        'parameters': {
            key: value for key, value in vars(args).items()
            if key not in {'runtime_config', 'print_config', 'training_snapshot'}
            and (key not in _EVAL_OPTIONS or value is not None)
        },
        'environment': _environment_settings(args.runtime_config),
        'paths': {
            'pretrained_model': str(paths.pretrained),
            'training_dir': str(paths.models_dir),
            'checkpoint_dir': str(paths.checkpoints[0]),
            'best_model_dir': str(paths.best_models[0]),
            'result_dir': str(paths.results_dir),
        },
        'derived': {
            'sample_step': args.w if args.sample_step is None else args.sample_step,
            'effective_batch_size': args.batch_size * args.grad_accum_steps,
        },
        'git': _git_version(),
    }


def _write_snapshot(path, snapshot):
    payload = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    _write_text(path, payload)


def _write_text(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as file:
        temporary_path = Path(file.name)
    try:
        temporary_path.write_text(payload, encoding='utf-8')
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_model(args, model, model_dir, *, strict_shapes=False):
    if args.rank > 0:
        # The default adapter already exists because run() constructs the PEFT
        # model first. Loading another adapter with that name raises in PEFT.
        loaded = load_peft_adapter(model.plm, model_dir)
        if strict_shapes and (loaded.unexpected_keys or any('lora_' in key for key in loaded.missing_keys)):
            raise ValueError(f'LoRA weights in {model_dir} do not match the policy')
        weights = model.modules_except_plm
        filename = 'modules_except_plm.bin'
    else:
        weights = model
        filename = 'model.bin'

    state_dict = torch.load(Path(model_dir) / filename, map_location='cpu', weights_only=True)
    if not strict_shapes:
        # Older checkpoints may have fewer rows than the original evaluation environment.
        timestep_index = next(
            index
            for index, module in enumerate(model.modules_except_plm)
            if module is model.embed_timestep
        )
        timestep_key = f'{timestep_index}.weight'
        if args.rank < 0:
            _fit_timestep_embedding(model, state_dict, 'embed_timestep.weight')
            timestep_key = f'modules_except_plm.{timestep_key}'
        _fit_timestep_embedding(model, state_dict, timestep_key)
    weights.load_state_dict(state_dict)
    return model


def adapt(args, model, exp_dataset, exp_dataset_info, checkpoint_dir, best_model_dir, eval_process_reward_fn):
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if args.warmup_steps > 0:
        lr_lambda = lambda steps: min((steps + 1) / args.warmup_steps, 1)
    else:
        lr_lambda = lambda _steps: 1.0
    lr_scheduler = LambdaLR(optimizer, lr_lambda)
    #学习率预热器，前warmup_step步逐渐增加学习率，后保持稳定
    loss_fn = CrossEntropyLoss()
    runner = Runner(config=args.runtime_config)
    trainer = Trainer(
        args, model=model, optimizer=optimizer, exp_dataset=exp_dataset,
        loss_fn=loss_fn, device=args.device, lr_scheduler=lr_scheduler,
        batch_size=args.batch_size, grad_accum_steps=args.grad_accum_steps,
        grad_norm_clip=args.grad_norm_clip,
    )

    target_return = exp_dataset_info.max_return * args.target_return_scale
    best_eval_indicator = float('-inf')

    total_train_losses = []

    for epoch in range(args.num_epochs):
        train_logs, train_losses = trainer.train_epoch()
        total_train_losses.extend(train_losses)
        print('='* 20, f'Training Iteration #{epoch}', '=' * 20) 
        print('>' * 10, 'Training Information:')
        pprint(train_logs)

        if _epoch_due(epoch, args.save_checkpoint_per_epoch, args.num_epochs):
            checkpoint_dir_epoch = os.path.join(checkpoint_dir, str(epoch))
            if not os.path.exists(checkpoint_dir_epoch):
                os.makedirs(checkpoint_dir_epoch)
            save_model(args, model, checkpoint_dir_epoch)
            print('Checkpoint saved at:', checkpoint_dir_epoch)

        if _epoch_due(epoch, args.eval_per_epoch, args.num_epochs):
            eval_logs = runner.evaluate_on_AR_Env(args, model, target_return, eval_process_reward_fn)
            eval_indicator = eval_logs['indicators']
            if best_eval_indicator < eval_indicator:
                best_eval_indicator = eval_indicator
                save_model(args, model, best_model_dir)
                print('Best model saved at:', best_model_dir)

            eval_logs['best_indicator'] = best_eval_indicator
            print('>' * 10, 'Evaluation Information')
            pprint(eval_logs)


    # save training losses
    train_losses_path = os.path.join(checkpoint_dir, 'train_losses.txt')
    np.savetxt(train_losses_path, total_train_losses, fmt='%.6f', delimiter='\n')


def test(args, model, exp_dataset_info, model_dir, eval_process_reward_fn):
    model = load_model(args, model, model_dir)
    print('Load model from:', model_dir)
    return _evaluate(args, model, exp_dataset_info, eval_process_reward_fn)


def _evaluate(args, model, exp_dataset_info, eval_process_reward_fn):
    runner = test_on_env(config=args.runtime_config)
    target_return = exp_dataset_info.max_return * args.target_return_scale

    qos, std, all_std, team_reward, ct_lst = runner.evaluate_on_AR_Env(
        args, model, target_return, eval_process_reward_fn
    )
    metrics = {
        'total_qos': float(qos),
        'user_qos_std': float(std),
        'stage_qos_std_sum': float(all_std),
    }
    generalization = getattr(args, 'eval_mapping', None) is not None
    if generalization:
        metrics.update(normalized_metrics(runner.env, runner.t_ep, team_reward))
    if generalization or runner.env.use_bs_agent:
        metrics['total_team_reward'] = float(team_reward)

    result_dir = Path(args.runtime_config['Ex_config']['res_path'])
    result_dir.mkdir(parents=True, exist_ok=True)

    save_variable(runner.env.User_Qos_memory, result_dir / 'user_qos')
    for i in range(runner.env.max_user_num):
        save_variable(runner.env.Users[i].frame_rate_memory, result_dir / f'frame_{i}')
        save_variable(runner.env.Users[i].dense_rate_memory, result_dir / f'dense_{i}')

    save_variable(ct_lst, result_dir / 'ct_lst_test')
    if runner.env.use_bs_agent:
        # HCOMA writes the full sequence for each station before the next station.
        history = sorted(runner.env.bs_action_history, key=lambda item: item['bs_idx'])
        _write_snapshot(result_dir / 'base_station_actions.json', history)
    if generalization:
        np.savetxt(result_dir / 'actions', runner.env.decision_actions[:runner.t_ep], fmt='%d')
        save_variable(runner.env.get_all_reward(), result_dir / 'team_rewards')
        print('QoS per active client second =', metrics['qos_per_active_client_second'])
    _write_snapshot(result_dir / 'evaluation_metrics.json', metrics)
    print('the test total qos = ' + str(qos))
    print('the std of users qos = ' + str(std))
    print('the all_std of users qos = ' + str(all_std))
    return metrics


def _load_dataset(args, snapshot):
    exp_pool_path = Path(args.exp_pool_path)
    if not exp_pool_path.is_file():
        raise FileNotFoundError(
            f'experience pool not found: {exp_pool_path}. Build one with make_exp_pool.py '
            'or pass --exp-pool-path.'
        )
    config = args.runtime_config
    bs_agent_ids = get_bs_agent_ids(config)
    num_agents = config['env_config']['n_agent']
    with exp_pool_path.open('rb') as file:
        pool_stat = os.fstat(file.fileno())
        exp_pool = pickle.load(file)

    if args.joint:
        if not isinstance(exp_pool, dict) or exp_pool.get('format') != 'joint-abrl-v1':
            raise ValueError(
                f'{exp_pool_path} is not a joint-abrl-v1 dataset; rebuild it with '
                '`python make_exp_pool.py --joint` or pass a joint dataset path'
            )
        exp_dataset = JointExperienceDataset(
            exp_pool,
            gamma=args.gamma,
            scale=args.scale,
            max_length=args.w,
            sample_step=args.sample_step,
        )
        metadata = exp_dataset.metadata
        if exp_dataset.bs_agent_ids != bs_agent_ids:
            raise ValueError('joint dataset base station id does not match the environment')
        expected_joint_shape = (
            config['RL_config']['max_seq_length'],
            num_agents,
            config['agent_config']['n_obs'],
        )
        actual_joint_shape = (
            metadata['num_steps'],
            metadata['num_agents'],
            metadata['state_dim'],
        )
        if actual_joint_shape != expected_joint_shape:
            raise ValueError(
                f'joint dataset dimensions {actual_joint_shape} do not match '
                f'the runtime configuration {expected_joint_shape}'
            )
        if metadata['num_actions'] != config['agent_config']['n_action']:
            raise ValueError(
                f"joint dataset has {metadata['num_actions']} actions; "
                f"runtime config expects {config['agent_config']['n_action']}"
            )
    else:
        if isinstance(exp_pool, dict) and exp_pool.get('format') == 'joint-abrl-v1':
            raise ValueError(
                f'{exp_pool_path} contains joint data; run with --joint to use it'
            )
        pool_bs_agent_id = getattr(exp_pool, 'bs_agent_id', None)
        if pool_bs_agent_id is not None and pool_bs_agent_id not in bs_agent_ids:
            raise ValueError('experience pool base station id does not match the environment')
        exp_dataset = ExperienceDataset(
            exp_pool,
            gamma=args.gamma,
            scale=args.scale,
            max_length=args.w,
            sample_step=args.sample_step,
            bs_agent_ids=bs_agent_ids or None,
        )
    batches_per_epoch = math.ceil(len(exp_dataset) / args.batch_size)
    optimizer_steps = args.num_epochs * math.ceil(batches_per_epoch / args.grad_accum_steps)
    snapshot['dataset'] = {
        'size_bytes': pool_stat.st_size,
        'modified_ns': pool_stat.st_mtime_ns,
        'windows': len(exp_dataset),
        **{
            name: value.item() if isinstance(value, np.generic) else value
            for name, value in exp_dataset.exp_dataset_info.items()
        },
    }
    if args.adapt:
        snapshot['derived']['optimizer_steps'] = optimizer_steps
        if args.warmup_steps > optimizer_steps:
            print(f'Warmup is set to {args.warmup_steps} steps. This run plans {optimizer_steps} optimizer updates.')
    return exp_dataset


def _validate_dataset_info(args, info):
    # Validate against the training layout before constructing any evaluation scene.
    config = args.runtime_config
    num_agents = config['env_config']['n_agent']
    if info.min_action < 0 or info.max_action >= BITRATE_LEVELS:
        raise ValueError(
            f'experience actions must be in [0, {BITRATE_LEVELS - 1}], got '
            f'[{info.min_action}, {info.max_action}]'
        )
    expected_state_dim = config['agent_config']['n_obs']
    if info.state_dim != expected_state_dim:
        raise ValueError(f'experience states have {info.state_dim} features; config expects {expected_state_dim}')
    if args.joint:
        if info.num_agents != num_agents or info.num_actions != BITRATE_LEVELS:
            raise ValueError('joint dataset dimensions do not match the training configuration')
    elif info.min_agent_id < 0 or info.max_agent_id >= num_agents:
        raise ValueError(
            f'experience agent ids must be in [0, {num_agents - 1}], got '
            f'[{info.min_agent_id}, {info.max_agent_id}]'
        )


def _build_policy(args, paths, max_ep_len):
    config = args.runtime_config
    bs_agent_ids = get_bs_agent_ids(config)
    bs_agent_id = bs_agent_ids[0] if bs_agent_ids else None
    num_agents = config['env_config']['n_agent']
    # args.device_out and args.device_mid are used for model parallelism (currently only support llama) 
    # For data/modules near the input side, we use args.device.
    # For data/modules near the output side, we use args.device_out.
    # For data/modules lying in the middle, we use args.device_mid (it can be None). 
    # If args.device == args.device_out == args.device_mid (if not None), everything will be the same as using only one device.
    plm_path = paths.pretrained
    if not plm_path.is_dir():
        raise FileNotFoundError(
            f'pretrained model directory not found: {plm_path}. '
            'Place the Hugging Face model at that location.'
        )
    plm, _, model_config, _ = load_plm(
        args.plm_type,
        str(plm_path),
        device_input_side=args.device,
        device_output_side=args.device_out,
        device_middle_side=args.device_mid,
    )

    if args.plm_type != 'llama':
        plm = plm.to(args.device)

    backbone_dtype = str(plm.get_input_embeddings().weight.dtype)
    if args.rank > 0:
        plm = peft_model(plm, args.plm_type, rank=args.rank)

    # 3.2 create state encoder
    assert args.state_feature_dim is not None, 'please specify state feature dim to create state encoder'
    state_encoder = UserObsEncoder(
        n_obs=config['agent_config']['n_obs'],
        n_action=config['agent_config']['n_action'],
        embed_dim=args.state_feature_dim,
    )
    state_encoder = state_encoder.to(args.device)

    # 3.3 create rl policy
    plm_embed_size = next(
        (
            value
            for name in ('hidden_size', 'd_model', 'n_embd')
            if isinstance((value := getattr(model_config, name, None)), int)
        ),
        None,
    )
    if plm_embed_size is None:
        raise ValueError('unable to determine the PLM hidden size from its config')
    source = getattr(args, 'training_snapshot', None)
    if source is not None and source['model'].get('hidden_size', plm_embed_size) != plm_embed_size:
        raise ValueError(f'backbone at {plm_path} has a different hidden size from the training snapshot')
    policy_type = JointOfflineRLPolicy if args.joint else OfflineRLPolicy
    rl_policy = policy_type(
        state_feature_dim=args.state_feature_dim,
        bitrate_levels=BITRATE_LEVELS,
        state_encoder=state_encoder,
        plm=plm,
        plm_embed_size=plm_embed_size,
        max_length=args.w,
        max_ep_len=max_ep_len,
        device=args.device,
        device_out=args.device_out,
        which_layer=args.which_layer,
        use_pre_r=bool(args.use_pre_r),
        num_agents=num_agents,
        bs_agent_ids=bs_agent_ids,
        eval_greedy=args.eval_greedy,
    )

    model_info = {
        'policy_mode': 'joint' if args.joint else 'serial',
        'num_agents': num_agents,
        'bs_agent_id': bs_agent_id,
        'bs_agent_ids': bs_agent_ids,
        'bs_num': len(bs_agent_ids),
        'backbone_dtype': backbone_dtype,
        'hidden_size': plm_embed_size,
        'timestep_embeddings': rl_policy.embed_timestep.num_embeddings,
    }
    return rl_policy, model_info


def _evaluation_plan(args, paths, dataset):
    training = args.runtime_config
    train_clients = training['AR_env_config']['max_user_num']
    train_horizon = training['RL_config']['max_seq_length']
    baseline_bs = max(1, get_bs_num(training))
    axes_only = not (args.config or args.eval_clients or args.eval_horizon or args.eval_bs)
    preset = {}
    if axes_only or args.eval_seeds is None:
        preset = json.loads(_GENERALIZATION_PRESET.read_text(encoding='utf-8'))
    seeds = args.eval_seeds or preset['eval_seeds']
    if axes_only:
        # Match the baseline's single-factor sweeps, counting the training scene once.
        scenarios = [(n, train_horizon, baseline_bs) for n in preset['eval_clients']]
        scenarios += [(train_clients, t, baseline_bs) for t in preset['eval_horizon'] if t != train_horizon]
        scenarios += [
            (train_clients, train_horizon, b)
            for b in preset.get('eval_bs', []) if b != baseline_bs
        ]
    else:
        scenarios = list(product(
            args.eval_clients or [train_clients],
            args.eval_horizon or [train_horizon],
            args.eval_bs or [baseline_bs],
        ))
    single_output = args.result_dir is not None and len(scenarios) * len(seeds) == 1
    plan = []
    for n, horizon, bs_num in scenarios:
        config, mapping = make_scenario(
            training, n, horizon, args.gamma, dataset.get('max_timestep'), bs_num=bs_num,
        )
        scenario_name = f'clients_{n}'
        if bs_num != baseline_bs:
            scenario_name += f'_bs_{bs_num}'
        scenario_name += f'_horizon_{horizon}'
        for seed in seeds:
            directory = paths.results_dir
            if not single_output:
                directory = directory / scenario_name / f'seed_{seed}'
            plan.append((config, mapping, seed, directory))
    return plan


def _evaluation_snapshot(snapshot, config, mapping, seed, directory):
    environment = _environment_settings(config)
    environment['env_config'] = config['env_config']
    num_agents = config['env_config']['n_agent']
    result = {
        **snapshot,
        'parameters': {**snapshot['parameters'], 'seed': seed, 'result_dir': str(directory)},
        'paths': {**snapshot['paths'], 'result_dir': str(directory)},
        'environment': environment,
        'generalization': {
            **asdict(mapping),
            'agent_id_features': [mapping.agent_feature(i) for i in range(num_agents)],
        },
    }
    if 'model' in snapshot:
        bs_agent_ids = get_bs_agent_ids(config)
        result['model'] = {
            **snapshot['model'],
            'num_agents': num_agents,
            'bs_agent_id': bs_agent_ids[0] if bs_agent_ids else None,
            'bs_agent_ids': bs_agent_ids,
            'bs_num': len(bs_agent_ids),
        }
    return result


def _evaluate_scenarios(args, paths, snapshot, plan, model, info, process_reward):
    checkpoint = _select_test_checkpoint(args, paths)
    load_model(args, model, checkpoint, strict_shapes=True)
    model.requires_grad_(False)
    model.eval()
    print('Load model from:', checkpoint)

    results = {}
    for config, mapping, seed, directory in plan:
        config['Ex_config']['res_path'] = str(directory)
        case_args = SimpleNamespace(**vars(args))
        case_args.runtime_config = config
        case_args.eval_mapping = mapping
        case_args.seed = seed
        # The action heads are shared. Only the runtime layout changes between episodes.
        model.num_agents = config['env_config']['n_agent']
        bs_agent_ids = get_bs_agent_ids(config)
        model.bs_agent_ids = tuple(bs_agent_ids)
        model.bs_agent_id = bs_agent_ids[0] if bs_agent_ids else None
        print(
            f'Evaluating {mapping.clients} clients, {mapping.bs_num} base stations, '
            f'{mapping.horizon} steps, seed {seed}'
        )
        metrics = _evaluate(case_args, model, info, process_reward)
        results.setdefault((mapping.clients, mapping.horizon, mapping.bs_num), []).append(metrics)
        case_snapshot = _evaluation_snapshot(snapshot, config, mapping, seed, directory)
        _write_snapshot(directory / 'resolved_eval_config.json', {
            **case_snapshot, 'phase': 'test', 'evaluated_checkpoint': str(checkpoint),
        })

    train_bs = get_bs_num(args.runtime_config)
    baseline = (
        args.runtime_config['AR_env_config']['max_user_num'],
        args.runtime_config['RL_config']['max_seq_length'],
        max(1, train_bs),
    )
    rows = summarize(results, baseline)
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    summary_path = (plan[0][3] if len(plan) == 1 else paths.results_dir) / 'generalization_summary.csv'
    _write_text(summary_path, table.getvalue())
    print('Generalization summary:', summary_path)


def run(args):
    paths = _resolve_experiment(args)
    snapshot = _run_snapshot(args, paths)
    source = getattr(args, 'training_snapshot', None)
    if source is not None:
        snapshot['dataset'] = source['dataset']
        snapshot['model'] = source['model']
    generalization = _generalization_requested(args)
    if args.print_config:
        plan = _evaluation_plan(args, paths, snapshot.get('dataset', {})) if generalization else None
        if plan and len(plan) == 1:
            snapshot = _evaluation_snapshot(snapshot, *plan[0])
        elif plan:
            snapshot['evaluations'] = [
                {**asdict(mapping), 'seed': seed, 'result_dir': str(directory),
                 **config['env_config'], 'gpu_num': config['AR_env_config']['gpu_num'],
                 'user_arrive_time': config['AR_env_config']['user_arrive_time'],
                 'user_active_time': config['AR_env_config']['user_active_time']}
                for config, mapping, seed, directory in plan
            ]
        print(json.dumps(snapshot, indent=2, allow_nan=False))
        return
    print('Arguments:')
    pprint(snapshot['parameters'])
    set_random_seed(args.seed)

    exp_dataset = _load_dataset(args, snapshot) if source is None else None
    exp_dataset_info = SimpleNamespace(**snapshot['dataset'])
    _validate_dataset_info(args, exp_dataset_info)
    plan = _evaluation_plan(args, paths, snapshot['dataset']) if generalization else None
    print('Experience dataset info:')
    pprint(exp_dataset_info)

    if source is None:
        max_ep_len = max(exp_dataset_info.max_timestep, args.runtime_config['RL_config']['max_seq_length'] - 1)
    else:
        max_ep_len = source['model']['timestep_embeddings'] - 1
    rl_policy, snapshot['model'] = _build_policy(args, paths, max_ep_len)

    def process_reward(reward):
        return _normalize_reward(reward, exp_dataset_info.min_reward, exp_dataset_info.max_reward, args.scale)

    if args.adapt:
        checkpoint_dir = paths.checkpoints[0]
        best_model_dir = paths.best_models[0]
        if args.run_id is not None:
            try:
                paths.models_dir.mkdir(parents=True)
            except FileExistsError as exc:
                raise FileExistsError(
                    f'run {args.run_id!r} already exists at {paths.models_dir}. '
                    'Pass a different --run-id to train a separate run.'
                ) from exc
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_model_dir.mkdir(parents=True, exist_ok=True)
        _write_snapshot(paths.models_dir / 'resolved_config.json', {**snapshot, 'phase': 'train'})
        log_path = paths.models_dir / f'early_stop_{args.which_layer}_console.log'
        original_stdout = sys.stdout
        with open(log_path, 'w', encoding='utf-8') as console_log:
            sys.stdout = ConsoleLogger(original_stdout, console_log)
            try:
                adapt(args, rl_policy, exp_dataset, exp_dataset_info, checkpoint_dir, best_model_dir, process_reward)
            finally:
                sys.stdout = original_stdout
    if args.test:
        if plan:
            return _evaluate_scenarios(args, paths, snapshot, plan, rl_policy, exp_dataset_info, process_reward)
        model_dir = _select_test_checkpoint(args, paths)
        test(args, rl_policy, exp_dataset_info, model_dir, process_reward)
        snapshot['model']['timestep_embeddings'] = rl_policy.embed_timestep.num_embeddings
        _write_snapshot(paths.results_dir / 'resolved_eval_config.json', {
            **snapshot, 'phase': 'test', 'evaluated_checkpoint': str(model_dir),
        })


def _snapshot_path(args):
    if args.train_snapshot is not None:
        return Path(args.train_snapshot).expanduser().resolve()
    if args.model_dir is not None:
        checkpoint = Path(args.model_dir).expanduser().resolve()
        for parent in (checkpoint.parent, checkpoint.parent.parent):
            candidate = parent / 'resolved_config.json'
            if candidate.is_file():
                return candidate
    return None


def _snapshot_arguments(parser, arguments, path):
    """Restore the policy and reward settings for the current evaluation."""
    with path.open(encoding='utf-8') as file:
        source = json.load(file)
    if not isinstance(source, dict) or 'generalization' in source:
        raise ValueError('expected the original training snapshot')
    params = source['parameters']
    environment = source['environment']
    model = source['model']
    dataset = source['dataset']
    settings = {
        key: params[key] for key in (
            'plm_type', 'plm_size', 'rank', 'state_feature_dim', 'w', 'gamma', 'scale',
            'use_pre_r', 'target_return_scale', 'which_layer',
        )
    }
    settings['joint'] = params.get('joint', model.get('policy_mode') == 'joint')
    settings['bs_agent'] = get_bs_agent_id(environment) is not None
    settings['penalty'] = environment['AR_env_config']['penalty']
    for key in ('max_reward', 'min_reward', 'max_return'):
        if not math.isfinite(dataset[key]):
            raise ValueError(f'dataset.{key} must be finite')
    if dataset['min_reward'] > dataset['max_reward']:
        raise ValueError('dataset.min_reward exceeds dataset.max_reward')
    rows = model['timestep_embeddings']
    last_step = dataset['max_timestep']
    if type(last_step) is not int or last_step < 0:
        raise ValueError('dataset.max_timestep must be a nonnegative integer')
    if type(rows) is not int or rows <= last_step:
        raise ValueError('model.timestep_embeddings does not cover the training timesteps')

    # Action selection follows the current evaluation command and its profile.
    parser.set_defaults(**settings, seed=params.get('seed', cfg.seed))
    args = parser.parse_args(arguments)
    for key, value in settings.items():
        if getattr(args, key) != value:
            raise ValueError(f'--{key.replace("_", "-")} must match the training snapshot ({value})')
    args.train_snapshot = str(path)
    args.training_snapshot = source
    return args


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = ArgumentParser(
        description='Train or evaluate a MADLLM policy',
        formatter_class=ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument('--config', help='JSON experiment profile')
    parser.add_argument('--env-config', help='AR environment JSON file')
    parser.add_argument(
        '--bs-agent', action=BooleanOptionalAction,
        help='include the base station in the policy (defaults to the environment setting)',
    )
    parser.add_argument('--print-config', action='store_true', help='print resolved settings and paths without running')
    parser.add_argument('--run-id', help='isolate training and evaluation outputs under this name')

    # 1. 训练数据集设置 - 使用 cfg.default_exp_pool_path
    parser.add_argument(
        '--exp-pool-path',
        help='experience pool path (defaults to the serial or joint dataset for the selected mode)',
    )
    parser.add_argument(
        '--joint',
        action=BooleanOptionalAction, default=False,
        help='train and evaluate one parallel action policy for all agents at each timestep',
    )
    parser.add_argument('--sample-step', type=int, help='采样步长', default=cfg.sample_step)

    # 2. PLM 设置
    parser.add_argument('--plm-type', type=str, default='gpt2')
    parser.add_argument('--plm-size', type=str, default='base')
    parser.add_argument('--rank', type=int, help='LoRA rank, -1 为全量微调', default=-1)

    # 3. 状态编码器设置 - 使用 cfg.state_feature_dim
    parser.add_argument('--state-feature-dim', type=int, default=cfg.state_feature_dim)

    # 4. RL 策略相关设置 - 使用 cfg 中的对应项
    parser.add_argument('--w', type=int, help='上下文窗口', default=cfg.context_window)
    parser.add_argument('--gamma', type=float, default=cfg.gamma)
    parser.add_argument('--target-return-scale', type=float, default=cfg.target_return_scale)
    parser.add_argument('--penalty', type=float, help='override the fairness penalty in the environment file')
    
    # 5. 训练超参数 - 使用 cfg 中的对应项
    parser.add_argument('--lr', type=float, default=cfg.lr)
    parser.add_argument('--weight-decay', type=float, default=cfg.weight_decay)
    parser.add_argument('--warmup-steps', type=int, default=cfg.warmup_steps)
    parser.add_argument('--num-epochs', type=int, default=cfg.num_epochs)
    parser.add_argument('--eval-per-epoch', type=int, default=cfg.eval_per_epoch)
    parser.add_argument(
        '--batch-size', type=int, default=cfg.batch_size,
        help='windows per batch; serial mode requires 1, joint mode supports batching',
    )
    parser.add_argument('--grad-accum-steps', type=int, default=cfg.grad_accum_steps)
    parser.add_argument('--grad-norm-clip', type=float, default=cfg.grad_norm_clip)
    parser.add_argument(
        '--seed', type=int, default=cfg.seed,
        help='training seed or an explicit single seed for evaluation',
    )
    parser.add_argument('--scale', type=float, default=cfg.scale)
    parser.add_argument('--use-pre-r', type=int, default=cfg.use_pre_r, choices=[0, 1], help='是否在训练中引入 pre_rs 输入（1=使用，0=关闭）')

    parser.add_argument('--save-checkpoint-per-epoch', type=int, help='save a checkpoint every N epochs')
    parser.add_argument('--which-layer', type=int, help='for early stopping (not used in our experiments): specify which layer to stop (layer index starts from 0)', default=-1)
    # other settings
    parser.add_argument('--adapt', action="store_true", help='adapt model')
    parser.add_argument('--test', action="store_true", help='test model')
    parser.add_argument(
        '--eval-greedy', action=BooleanOptionalAction, default=True,
        help='choose the highest-scoring valid action during evaluation. Use --no-eval-greedy to sample',
    )
    parser.add_argument('--model-dir', help='model weight dir for testing')
    parser.add_argument('--result-dir', help='directory for evaluation outputs')
    parser.add_argument(
        '--train-snapshot', help='training resolved_config.json for evaluation without the experience pool',
    )
    parser.add_argument(
        '--eval-clients', nargs='+', type=int, metavar='N',
        help='client counts for frozen evaluation',
    )
    parser.add_argument(
        '--eval-horizon', nargs='+', type=int, metavar='T',
        help='task lengths in seconds for frozen evaluation',
    )
    parser.add_argument(
        '--eval-bs', nargs='+', type=int, metavar='B',
        help='base station counts for frozen evaluation',
    )
    parser.add_argument(
        '--eval-seeds', nargs='+', type=int, metavar='SEED',
        help='seeds for every evaluation scenario, falling back to explicit --seed or generalization.json',
    )
    parser.add_argument(
        '--ablate-pre-r', dest='ablate_pre_r', action='store_true',
        help='replace pre_r with a constant during evaluation',
    )
    parser.add_argument(
        '--no-ablate-pre-r', dest='ablate_pre_r', action='store_false',
        help='keep pre_r unchanged during evaluation',
    )
    parser.set_defaults(ablate_pre_r=False)
    parser.add_argument('--pre-r-constant', type=float, default=0.0, help='constant value used when pre_r ablation is enabled')
    parser.add_argument(
        '--device',
        action='store',
        dest='device',
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='device (cuda or cpu) to run experiment',
    )
    parser.add_argument('--device-out', action='store', dest='device_out', help='device (cuda or cpu) to place the split of model near the output')
    parser.add_argument('--device-mid', action='store', dest='device_mid', help='device (cuda or cpu) to place the split of model between the input and output')
    
    if '-h' in argv or '--help' in argv:
        parser.parse_args(['--help'])
    bootstrap = ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument('--config')
    profile, _ = bootstrap.parse_known_args(argv)
    profile_overrides = []
    profile_path = None
    if profile.config is not None:
        profile_path = Path(profile.config).expanduser().resolve()
        try:
            profile_overrides = profile_arguments(profile_path, vars(parser.parse_args([])))
        except (OSError, ValueError) as exc:
            parser.error(f'{profile_path}: {exc}')
    arguments = [*profile_overrides, *argv]
    args = parser.parse_args(arguments)
    if _generalization_requested(args):
        if args.adapt:
            parser.error('generalization options are for --test and --print-config only')
        for name in ('eval_clients', 'eval_horizon', 'eval_bs', 'eval_seeds'):
            values = getattr(args, name)
            if values and len(set(values)) != len(values):
                parser.error(f'--{name.replace("_", "-")} contains duplicate values')
        if any(
            value <= 0
            for value in (args.eval_clients or []) + (args.eval_horizon or []) + (args.eval_bs or [])
        ):
            parser.error('--eval-clients, --eval-horizon and --eval-bs must be positive')
        path = _snapshot_path(args)
        if path is not None:
            try:
                args = _snapshot_arguments(parser, arguments, path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                parser.error(f'{path}: invalid training snapshot: {exc}')
        # A seed restored from training is not an explicit evaluation override.
        if args.eval_seeds is None and any(arg.partition('=')[0] == '--seed' for arg in arguments):
            args.eval_seeds = [args.seed]
        if any(not 0 <= seed < 2**32 for seed in [args.seed, *(args.eval_seeds or [])]):
            parser.error('evaluation seeds must be in [0, 2**32)')
    if profile_path is not None:
        args.config = str(profile_path)
    if args.joint:
        args.use_pre_r = 0

    if args.rank == 0 or args.rank < -1:
        parser.error('--rank must be -1 for full fine-tuning or a positive LoRA rank')
    if not (args.adapt or args.test or args.print_config):
        parser.error('select at least one operation: --adapt and/or --test')
    if args.run_id is not None and re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id) is None:
        parser.error('--run-id may contain only letters, digits, hyphens and underscores')
    for name in ('scale', 'gamma', 'lr', 'weight_decay', 'target_return_scale', 'penalty', 'grad_norm_clip', 'pre_r_constant'):
        value = getattr(args, name)
        if value is not None and not math.isfinite(value):
            parser.error(f'--{name.replace("_", "-")} must be finite')
    if args.w <= 0:
        parser.error('--w must be positive')
    if args.state_feature_dim <= 0:
        parser.error('--state-feature-dim must be positive')
    if args.sample_step is not None and args.sample_step <= 0:
        parser.error('--sample-step must be positive')
    if args.scale <= 0:
        parser.error('--scale must be positive')
    if not 0 < args.gamma <= 1:
        parser.error('--gamma must be in (0, 1]')
    if args.lr <= 0:
        parser.error('--lr must be positive')
    if args.weight_decay < 0:
        parser.error('--weight-decay cannot be negative')
    if args.target_return_scale <= 0:
        parser.error('--target-return-scale must be positive')
    if args.penalty is not None and args.penalty < 0:
        parser.error('--penalty cannot be negative')
    if args.warmup_steps < 0:
        parser.error('--warmup-steps cannot be negative')
    if args.num_epochs <= 0:
        parser.error('--num-epochs must be positive')
    if args.eval_per_epoch <= 0:
        parser.error('--eval-per-epoch must be positive')
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')
    if not args.joint and args.batch_size != 1:
        parser.error(
            'the serial AR policy requires --batch-size 1. Use --grad-accum-steps '
            'to adjust the effective batch size, or --joint for batched joint windows'
        )
    if args.grad_accum_steps <= 0:
        parser.error('--grad-accum-steps must be positive')
    if args.grad_norm_clip <= 0:
        parser.error('--grad-norm-clip must be positive')

    if args.device_out is None:  
        args.device_out = args.device
    
    if args.save_checkpoint_per_epoch is None:
        args.save_checkpoint_per_epoch = args.eval_per_epoch
    if args.save_checkpoint_per_epoch <= 0:
        parser.error('--save-checkpoint-per-epoch must be positive')
    return args


if __name__ == '__main__':
    run(parse_args())
