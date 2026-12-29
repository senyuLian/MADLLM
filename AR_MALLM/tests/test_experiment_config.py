import csv
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import GPT2Config

from config import cfg
from make_exp_pool import build_experience_pool, build_joint_experience_data, collect_base_station_records
from plm_special.models.gpt2 import GPT2Model
from run_plm import (
    _epoch_due,
    _normalize_reward,
    _resolve_experiment,
    _select_test_checkpoint,
    adapt,
    parse_args,
    run,
)
from rw_config import get_config
from smoke_demo import _synthetic_records


@pytest.fixture
def output_dirs(tmp_path, monkeypatch):
    # Windows sandboxes can already have a long temporary directory prefix.
    root = Path('\\\\?\\' + str(tmp_path)) if os.name == 'nt' else tmp_path
    models, results = root / 'models', root / 'results'
    monkeypatch.setattr(cfg, 'plm_ft_dir', str(models))
    monkeypatch.setattr(cfg, 'results_dir', str(results))
    return models, results


def write_json(path, document):
    path.write_text(json.dumps(document), encoding='utf-8')
    return path


def test_print_config_reports_final_settings_without_loading_assets(tmp_path, output_dirs, capsys):
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config']['penalty'] = 0.75
    scene_path = write_json(tmp_path / 'scene.json', scene)
    profile = write_json(tmp_path / 'run.json', {
        'env_config': 'scene.json', 'exp_pool_path': 'exp/pool.pkl', 'w': 6,
        'batch_size': 1, 'grad_accum_steps': 2, 'ablate_pre_r': True, 'use_pre_r': False,
        'eval_greedy': False,
    })

    command = ['--config', str(profile), '--print-config', '--grad-accum-steps', '3', '--no-ablate-pre-r']
    run(parse_args(command))
    snapshot = json.loads(capsys.readouterr().out)
    params = snapshot['parameters']
    assert params['grad_accum_steps'] == 3
    assert not params['ablate_pre_r']
    assert params['eval_greedy'] is False
    assert params['use_pre_r'] == 0
    assert params['exp_pool_path'] == str(tmp_path / 'exp' / 'pool.pkl')
    assert params['penalty'] == scene['AR_env_config']['penalty']
    assert snapshot['environment']['RL_config'] == {'max_seq_length': 90, 'normalize_r_flag': True}
    assert snapshot['derived'] == {'sample_step': 6, 'effective_batch_size': 3}

    scene['RL_config']['gamma'] = 0.2
    write_json(scene_path, scene)
    same_run = parse_args(command)
    _resolve_experiment(same_run)
    assert same_run.run_id == params['run_id']

    modified = parse_args([*command, '--penalty', '1'])
    _resolve_experiment(modified)
    assert modified.runtime_config['AR_env_config']['penalty'] == 1.0
    assert modified.run_id != params['run_id']
    assert all(not directory.exists() for directory in output_dirs)


@pytest.mark.parametrize('setting', [{'bacth_size': 2}, {'batch_size': 2}])
def test_invalid_profile_is_rejected(tmp_path, setting):
    profile = write_json(tmp_path / 'run.json', setting)
    with pytest.raises(SystemExit) as error:
        parse_args(['--config', str(profile), '--print-config'])
    assert error.value.code == 2


def test_cli_only_still_finds_legacy_checkpoints(output_dirs):
    args = parse_args(['--test'])
    paths = _resolve_experiment(args)
    assert args.run_id is None
    assert args.eval_greedy is True
    assert paths.results_dir.name == 'greedy'
    assert paths.models_dir.parent.name.endswith('_ss-all')
    legacy = paths.checkpoints[1]
    for name in ('9', '10', 'notes'):
        (legacy / name).mkdir(parents=True)

    assert _select_test_checkpoint(args, paths) == legacy / '10'


def test_joint_mode_allows_batched_training_windows():
    args = parse_args(['--joint', '--adapt', '--batch-size', '2'])
    assert args.batch_size == 2
    with pytest.raises(SystemExit) as error:
        parse_args(['--adapt', '--batch-size', '2'])
    assert error.value.code == 2


def test_joint_cli_paths_isolate_batch_sizes(output_dirs):
    args_single = parse_args(['--joint', '--adapt', '--batch-size', '1'])
    args_batched = parse_args(['--joint', '--adapt', '--batch-size', '2'])
    args_batched_test = parse_args(['--joint', '--test', '--batch-size', '2'])
    paths_single = _resolve_experiment(args_single)
    paths_batched = _resolve_experiment(args_batched)
    paths_batched_test = _resolve_experiment(args_batched_test)

    assert paths_single.models_dir != paths_batched.models_dir
    assert paths_single.results_dir != paths_batched.results_dir
    assert paths_single.models_dir.name.endswith('_joint')
    assert paths_batched.models_dir.name.endswith('_bs2_joint')
    assert paths_batched_test.models_dir == paths_batched.models_dir
    assert paths_batched_test.checkpoints == paths_batched.checkpoints
    assert len(paths_single.checkpoints) == 2  # legacy fallback for batch size 1
    assert len(paths_batched.checkpoints) == 1


def test_joint_mode_defaults_to_joint_data_and_isolates_outputs(output_dirs):
    args = parse_args(['--joint', '--print-config'])
    paths = _resolve_experiment(args)

    assert args.use_pre_r == 0
    assert Path(args.exp_pool_path).name == 'training_data_2000episodes_high_qos_p0_joint.pkl'
    assert paths.models_dir.name.endswith('_joint')


@pytest.mark.parametrize(
    ('plm_type', 'plm_size', 'model_dir'),
    [
        ('llama', '3-8b-instruct', 'llama-3-8b-instruct'),
        ('llama', '3-8b-base', 'llama-3-8b-base'),
        ('mistral', '7b-v0.3', 'mistral-7b-v0.3'),
        ('mistral', 'ministral-3-8b-base-2512', 'ministral-3-8b-base-2512'),
        ('qwen3', '0.6b-base', 'qwen3-0.6b-base'),
        ('qwen3', '1.7b-base', 'qwen3-1.7b-base'),
        ('qwen3', '4b-base', 'qwen3-4b-base'),
        ('qwen3', '8b-base', 'qwen3-8b-base'),
        ('qwen3', '8b', 'qwen3-8b'),
    ],
)
def test_pretrained_path_uses_canonical_model_directory(
    tmp_path, monkeypatch, plm_type, plm_size, model_dir,
):
    model_root = tmp_path / 'downloaded_plms'
    monkeypatch.setattr(cfg, 'plm_dir', str(model_root))

    args = parse_args(['--test', '--plm-type', plm_type, '--plm-size', plm_size])
    paths = _resolve_experiment(args)

    assert paths.pretrained == model_root / plm_type / model_dir


def test_legacy_results_use_the_shared_results_directory():
    config = get_config(cfg._module_dir / 'config.json')
    expected = (
        cfg._module_dir / 'artifacts' / 'results' / 'legacy'
        / config['Ex_config']['version_id']
    )

    assert Path(config['Ex_config']['res_path']) == expected
    assert config['Ex_config']['res_path'].endswith(os.sep)


def test_epoch_intervals_include_completed_intervals_and_final_epoch():
    assert [
        epoch + 1 for epoch in range(20) if _epoch_due(epoch, 5, 20)
    ] == [5, 10, 15, 20]
    assert [
        epoch + 1 for epoch in range(3) if _epoch_due(epoch, 10, 3)
    ] == [3]
    assert parse_args([
        '--adapt', '--num-epochs', '3', '--eval-per-epoch', '10',
    ]).save_checkpoint_per_epoch == 10


@pytest.mark.parametrize(
    ('reward', 'expected'),
    [(-12.0, -0.1), (-2.0, 0.0), (3.0, 0.05), (8.0, 0.1), (18.0, 0.2)],
)
def test_reward_normalization_extrapolates_beyond_dataset_range(reward, expected):
    assert _normalize_reward(reward, min_reward=-2.0, max_reward=8.0, scale=10.0) == pytest.approx(expected)


def test_adapt_selects_checkpoint_by_evaluation_indicator(tmp_path, monkeypatch):
    import run_plm

    class FakeTrainer:
        def __init__(self, _args, model, **_kwargs):
            self.model = model
            self.epoch = 0

        def train_epoch(self):
            self.epoch += 1
            with torch.no_grad():
                self.model.weight.fill_(self.epoch)
            return {}, [float(self.epoch)]

    class FakeRunner:
        def __init__(self, **_kwargs):
            self.results = iter((
                {'episodes_return': 100.0, 'indicators': 1.0},
                {'episodes_return': 0.0, 'indicators': 2.0},
            ))

        def evaluate_on_AR_Env(self, *_args):
            return next(self.results)

    monkeypatch.setattr(run_plm, 'Trainer', FakeTrainer)
    monkeypatch.setattr(run_plm, 'Runner', FakeRunner)
    saved_best_weights = []
    best_model_dir = tmp_path / 'best'

    def record_save(_args, model, save_dir):
        if Path(save_dir) == best_model_dir:
            saved_best_weights.append(float(model.weight.item()))

    monkeypatch.setattr(run_plm, 'save_model', record_save)
    model = torch.nn.Linear(1, 1, bias=False)
    args = SimpleNamespace(
        lr=1e-3, weight_decay=0.0, warmup_steps=0, runtime_config={},
        grad_accum_steps=1, batch_size=1, grad_norm_clip=1.0,
        num_epochs=2, eval_per_epoch=1, save_checkpoint_per_epoch=1, gamma=1.0,
        target_return_scale=1.0, device='cpu',
    )
    checkpoint_dir = tmp_path / 'checkpoints'
    checkpoint_dir.mkdir()
    adapt(
        args, model, exp_dataset=None,
        exp_dataset_info=SimpleNamespace(max_return=1.0),
        checkpoint_dir=checkpoint_dir, best_model_dir=best_model_dir,
        eval_process_reward_fn=None,
    )

    assert saved_best_weights == [1.0, 2.0]


def _install_tiny_backbone(tmp_path, monkeypatch, n_positions):
    monkeypatch.setattr(cfg, 'plm_dir', str(tmp_path / 'plm'))
    backbone = tmp_path / 'plm' / 'gpt2' / 'small'
    model = GPT2Model(GPT2Config(vocab_size=2, n_positions=n_positions, n_embd=8, n_layer=1, n_head=2))
    model.save_pretrained(backbone)
    write_json(backbone / 'vocab.json', {'<|endoftext|>': 0, '<pad>': 1})
    (backbone / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
    write_json(backbone / 'tokenizer_config.json', {'pad_token': '<pad>'})


def test_frozen_grid_keeps_baseline_and_reuses_one_checkpoint(tmp_path, monkeypatch):
    import run_plm

    _install_tiny_backbone(tmp_path, monkeypatch, n_positions=64)
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config'].update(
        user_arrive_time=[0, 1000, 2000, 3000, 4000], user_active_time=5, sys_active_time=9,
    )
    scene['RL_config']['max_seq_length'] = 9
    scene_path = write_json(tmp_path / 'scene.json', scene)
    records = [
        {'episode': 0, 'step': step, 'agent_id': agent, 'obs': [0.0] * 24,
         'agent_action': 1, 'reward': float(step), 'pre_r': 0.0}
        for step in range(9) for agent in range(5)
    ]
    pool_path = tmp_path / 'pool.pkl'
    with pool_path.open('wb') as file:
        pickle.dump(build_experience_pool(records), file)
    reference = tmp_path / 'reference'
    checkpoint = tmp_path / 'run' / 'early_stop_-1_best_model'
    args = parse_args([
        '--test', '--device', 'cpu', '--env-config', str(scene_path), '--exp-pool-path', str(pool_path),
        '--model-dir', str(checkpoint), '--result-dir', str(reference), '--seed', '7',
        '--plm-size', 'small', '--rank', '2', '--w', '4', '--state-feature-dim', '4', '--penalty', '0',
    ])
    policy, _ = run_plm._build_policy(args, _resolve_experiment(args), max_ep_len=8)
    run_plm.save_model(args, policy, checkpoint)
    run(args)
    source = json.loads((reference / 'resolved_eval_config.json').read_text(encoding='utf-8'))
    assert source['parameters']['eval_greedy'] is True
    source['parameters']['eval_greedy'] = False
    write_json(checkpoint.parent / 'resolved_config.json', {**source, 'phase': 'train'})

    profile = write_json(tmp_path / 'grid.json', {
        'train_snapshot': 'run/resolved_config.json', 'device': 'cpu', 'result_dir': 'grid',
        'eval_clients': [3, 5, 7], 'eval_horizon': [9, 18], 'eval_seeds': [7, 8],
    })
    loads = []
    load_model = run_plm.load_model

    def record_load(*args, **kwargs):
        loads.append(args[2])
        return load_model(*args, **kwargs)

    monkeypatch.setattr(run_plm, 'load_model', record_load)
    monkeypatch.setattr(run_plm, '_load_dataset', lambda *_: pytest.fail('snapshot should supply the statistics'))
    command = ['--test', '--config', str(profile)]
    assert parse_args([*command, '--no-eval-greedy']).eval_greedy is False
    run(parse_args(command))
    assert loads == [checkpoint]
    grid = tmp_path / 'grid'
    baseline = grid / 'clients_5_horizon_9' / 'seed_7'
    for file in ['user_qos', *[f'{name}_{i}' for i in range(5) for name in ('frame', 'dense')]]:
        assert (baseline / file).read_bytes() == (reference / file).read_bytes()
    long_run = grid / 'clients_7_horizon_18' / 'seed_8'
    snapshot = json.loads((long_run / 'resolved_eval_config.json').read_text(encoding='utf-8'))
    assert snapshot['parameters']['eval_greedy'] is True
    assert snapshot['model']['timestep_embeddings'] == 9
    assert snapshot['environment']['env_config'] == {'n_agent': 7, 'n_state': 182}
    assert snapshot['generalization']['reward_multiplier'] == 0.5
    metrics = json.loads((long_run / 'evaluation_metrics.json').read_text(encoding='utf-8'))
    assert metrics['decision_steps'] == 18
    assert metrics['active_client_seconds'] == 70
    assert metrics['qos_per_active_client_second'] == pytest.approx(metrics['total_qos'] / 70)
    assert metrics['mean_team_reward'] == pytest.approx(np.loadtxt(long_run / 'team_rewards').mean())
    with (grid / 'generalization_summary.csv').open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6 and all(row['seed_count'] == '2' for row in rows)
    reference_row = next(row for row in rows if (row['clients'], row['horizon']) == ('5', '9'))
    assert float(reference_row['qos_change_pct']) == 0


def test_generalization_defaults_match_baseline_sweeps(capsys):
    run(parse_args(['--print-config', '--bs-agent', '--eval-bs', '1', '2', '3']))
    cases = json.loads(capsys.readouterr().out)['evaluations']
    assert len(cases) == 18
    for count in (1, 2, 3):
        group = [case for case in cases if case['bs_num'] == count]
        assert [case['seed'] for case in group] == list(range(100003, 100009))
        assert all(case['gpu_num'] == count and case['n_agent'] == 5 + count for case in group)

    run(parse_args(['--print-config', '--bs-agent', '--eval-bs', '1', '2', '3', '--seed', '100003']))
    cases = json.loads(capsys.readouterr().out)['evaluations']
    assert [case['bs_num'] for case in cases] == [1, 2, 3]

    run(parse_args(['--print-config', '--eval-seeds', '7']))
    cases = json.loads(capsys.readouterr().out)['evaluations']
    assert len(cases) == 7
    assert sum(case['clients'] == 5 and case['horizon'] == 90 for case in cases) == 1
    assert all(case['clients'] == 5 or case['horizon'] == 90 for case in cases)


@pytest.mark.parametrize('joint,filename', [
    (False, 'training_data_base_station_bs2.pkl'),
    (True, 'training_data_base_station_bs2_joint.pkl'),
])
def test_multi_station_uses_collected_pool_by_default(tmp_path, joint, filename):
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config'].update(BS_alg='rl', bs_num=2)
    path = write_json(tmp_path / 'scene.json', scene)
    args = parse_args(['--print-config', '--env-config', str(path), '--joint' if joint else '--no-joint'])
    _resolve_experiment(args)
    assert Path(args.exp_pool_path).name == filename


@pytest.mark.parametrize('arguments', [
    ['--adapt', '--eval-clients', '3'],
    ['--test', '--eval-horizon', '0'],
    ['--test', '--eval-clients', '7', '7'],
    ['--test', '--eval-bs', '0'],
    ['--test', '--eval-bs', '2', '2'],
])
def test_invalid_generalization_requests_are_rejected(arguments):
    with pytest.raises(SystemExit):
        parse_args(arguments)


def test_profile_trains_and_evaluates_with_matching_snapshots(tmp_path, output_dirs, monkeypatch):
    _install_tiny_backbone(tmp_path, monkeypatch, n_positions=64)
    pool = build_experience_pool(_synthetic_records())
    pool.actions = [np.int64(action) for action in pool.actions]
    with (tmp_path / 'pool.pkl').open('wb') as file:
        pickle.dump(pool, file)
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config']['max_user_num'] = 1
    scene['AR_env_config']['user_arrive_time'] = [0]
    scene['AR_env_config']['user_active_time'] = 2
    scene['AR_env_config']['sys_active_time'] = 2
    scene['RL_config']['max_seq_length'] = 2
    write_json(tmp_path / 'scene.json', scene)
    profile = write_json(tmp_path / 'fit.json', {
        'env_config': 'scene.json', 'exp_pool_path': 'pool.pkl', 'plm_size': 'small',
        'rank': 2, 'num_epochs': 1, 'warmup_steps': 0, 'w': 4, 'state_feature_dim': 4,
        'batch_size': 1, 'grad_accum_steps': 3, 'grad_norm_clip': 0.1, 'device': 'cpu',
    })
    command = ['--config', str(profile)]

    run(parse_args([*command, '--adapt']))
    train_file, = output_dirs[0].rglob('resolved_config.json')
    train = json.loads(train_file.read_text(encoding='utf-8'))
    assert train['dataset']['windows'] == 4
    assert train['dataset']['max_action'] == int(max(pool.actions))
    assert train['derived']['optimizer_steps'] == 2
    assert train['model']['timestep_embeddings'] == 4

    result = tmp_path / 'eval'
    run(parse_args([*command, '--test', '--result-dir', str(result)]))
    evaluation = json.loads((result / 'resolved_eval_config.json').read_text(encoding='utf-8'))
    assert evaluation['parameters']['run_id'] == train['parameters']['run_id']
    assert evaluation['evaluated_checkpoint'] == train['paths']['best_model_dir']
    assert (Path(evaluation['evaluated_checkpoint']) / 'adapter_model.safetensors').is_file()
    metrics = json.loads((result / 'evaluation_metrics.json').read_text(encoding='utf-8'))
    assert set(metrics) == {'total_qos', 'user_qos_std', 'stage_qos_std_sum'}
    assert all(np.isfinite(value) for value in metrics.values())

    with pytest.raises(FileExistsError, match='already exists'):
        run(parse_args([*command, '--adapt']))


@pytest.mark.parametrize('joint,rank', [(False, 2), (True, -1)])
def test_base_station_trains_and_evaluates(tmp_path, output_dirs, monkeypatch, joint, rank):
    _install_tiny_backbone(tmp_path, monkeypatch, n_positions=256)
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config'].update(
        BS_alg='rl', user_arrive_time=[0, 1000, 2000, 3000, 4000], user_active_time=5,
    )
    scene['RL_config']['max_seq_length'] = 9
    records = collect_base_station_records(scene, num_episodes=1, seed=0)
    if joint:
        pool = build_joint_experience_data(records, scene)
    else:
        pool = build_experience_pool(records, bs_agent_id=5)
    pool_path = tmp_path / 'pool.pkl'
    with pool_path.open('wb') as file:
        pickle.dump(pool, file)

    scene['AR_env_config']['BS_alg'] = 'new_heur_inter'
    scene_path = write_json(tmp_path / 'scene.json', scene)
    profile = write_json(tmp_path / 'fit.json', {
        'env_config': scene_path.name, 'exp_pool_path': pool_path.name,
        'bs_agent': True, 'joint': joint, 'plm_size': 'small', 'rank': rank,
        'num_epochs': 1, 'warmup_steps': 0, 'w': 2, 'state_feature_dim': 2,
        'grad_accum_steps': 32, 'device': 'cpu',
    })
    command = ['--config', str(profile)]

    def fail_on_sample(*_args, **_kwargs):
        pytest.fail('default evaluation must choose greedy actions')

    monkeypatch.setattr(torch, 'multinomial', fail_on_sample)
    run(parse_args([*command, '--adapt']))
    train_file, = output_dirs[0].rglob('resolved_config.json')
    train = json.loads(train_file.read_text(encoding='utf-8'))
    assert train['parameters']['eval_greedy'] is True
    assert train['environment']['env_config']['n_agent'] == 6
    assert train['model']['bs_agent_id'] == 5

    result = tmp_path / 'eval'
    run(parse_args([*command, '--test', '--result-dir', str(result)]))
    evaluation = json.loads((result / 'resolved_eval_config.json').read_text(encoding='utf-8'))
    assert evaluation['parameters']['eval_greedy'] is True
    assert evaluation['evaluated_checkpoint'] == train['paths']['best_model_dir']
    metrics = json.loads((result / 'evaluation_metrics.json').read_text(encoding='utf-8'))
    assert np.isfinite(metrics['total_team_reward'])
    decisions = json.loads((result / 'base_station_actions.json').read_text(encoding='utf-8'))
    assert [decision['step'] for decision in decisions] == list(range(9))
    assert all(0 <= decision['action'] <= 14 for decision in decisions)


@pytest.mark.parametrize('joint', [False, True])
def test_frozen_bs_policy_zero_shot_evaluates_multiple_base_stations(tmp_path, monkeypatch, joint):
    import run_plm

    _install_tiny_backbone(tmp_path, monkeypatch, n_positions=256)
    scene = get_config(cfg._module_dir / 'config.json')
    scene['AR_env_config'].update(
        BS_alg='rl', user_arrive_time=[0, 1000, 2000, 3000, 4000], user_active_time=5,
        sys_active_time=9,
    )
    scene['RL_config']['max_seq_length'] = 9
    records = collect_base_station_records(scene, num_episodes=1, seed=0)
    data = build_joint_experience_data(records, scene) if joint else build_experience_pool(records, bs_agent_id=5)
    scene_path = write_json(tmp_path / 'scene.json', scene)
    pool_path = tmp_path / 'pool.pkl'
    with pool_path.open('wb') as file:
        pickle.dump(data, file)

    reference = tmp_path / 'reference'
    checkpoint = tmp_path / 'run' / 'early_stop_-1_best_model'
    args = parse_args([
        '--test', '--joint' if joint else '--no-joint', '--bs-agent', '--device', 'cpu',
        '--env-config', str(scene_path), '--exp-pool-path', str(pool_path),
        '--model-dir', str(checkpoint), '--result-dir', str(reference), '--seed', '7',
        '--plm-size', 'small', '--rank', '-1', '--w', '2', '--state-feature-dim', '4',
        '--penalty', '0',
    ])
    policy, model_info = run_plm._build_policy(
        args, _resolve_experiment(args), max_ep_len=8,
    )
    assert model_info['bs_agent_ids'] == [5]
    assert model_info['bs_num'] == 1
    # With fixed probabilities the only source of a changed client action is the sampling stream.
    with torch.no_grad():
        for head in (policy.action_head, policy.bs_action_head):
            head.weight.zero_()
            head.bias.zero_()
    run_plm.save_model(args, policy, checkpoint)
    run(args)
    source = json.loads((reference / 'resolved_eval_config.json').read_text(encoding='utf-8'))
    write_json(checkpoint.parent / 'resolved_config.json', {**source, 'phase': 'train'})

    profile = write_json(tmp_path / 'grid.json', {
        'train_snapshot': 'run/resolved_config.json', 'device': 'cpu',
        'result_dir': 'grid', 'eval_clients': [5], 'eval_horizon': [9],
        'eval_bs': [1, 2, 3], 'eval_seeds': [7],
    })
    loads = []
    load_model = run_plm.load_model

    def record_load(*load_args, **kwargs):
        loads.append(load_args[2])
        return load_model(*load_args, **kwargs)

    monkeypatch.setattr(run_plm, 'load_model', record_load)
    monkeypatch.setattr(run_plm, '_load_dataset', lambda *_: pytest.fail(
        'snapshot should supply the statistics'
    ))
    run(parse_args(['--test', '--config', str(profile)]))
    assert loads == [checkpoint]

    grid = tmp_path / 'grid'
    client_actions = []
    for bs_num in (1, 2, 3):
        name = 'clients_5_horizon_9' if bs_num == 1 else f'clients_5_bs_{bs_num}_horizon_9'
        directory = grid / name / 'seed_7'
        metrics = json.loads((directory / 'evaluation_metrics.json').read_text(encoding='utf-8'))
        assert metrics['decision_steps'] == 9
        assert np.isfinite(metrics['qos_per_active_client_second'])
        snapshot = json.loads((directory / 'resolved_eval_config.json').read_text(encoding='utf-8'))
        assert snapshot['generalization']['train_bs'] == 1
        assert snapshot['generalization']['bs_num'] == bs_num
        assert snapshot['generalization']['agent_id_features'] == [0, 1, 2, 3, 4] + [5] * bs_num
        assert snapshot['model']['bs_agent_ids'] == [5 + i for i in range(bs_num)]
        assert snapshot['model']['bs_num'] == bs_num
        assert snapshot['environment']['AR_env_config']['bs_num'] == bs_num
        assert snapshot['environment']['AR_env_config']['gpu_num'] == bs_num
        assert snapshot['environment']['env_config'] == {
            'n_agent': 5 + bs_num,
            'n_state': 24 * (5 + bs_num) + 2 * 5,
        }
        decisions = json.loads(
            (directory / 'base_station_actions.json').read_text(encoding='utf-8')
        )
        assert len(decisions) == bs_num * 9
        assert {item['bs_idx'] for item in decisions} == set(range(bs_num))
        assert {item['agent_id'] for item in decisions} == {
            5 + i for i in range(bs_num)
        }
        assert all(0 <= item['action'] <= 14 for item in decisions)
        actions = np.loadtxt(directory / 'actions', dtype=int)
        assert actions.shape == (9, 5 + bs_num)
        assert [(item['bs_idx'], item['step']) for item in decisions] == [
            (i, t) for i in range(bs_num) for t in range(9)
        ]
        assert all(item['action'] == actions[item['step'], item['agent_id']] for item in decisions)
        client_actions.append(actions[:, :5])
    np.testing.assert_array_equal(client_actions[0], client_actions[1])
    np.testing.assert_array_equal(client_actions[0], client_actions[2])

    with (grid / 'generalization_summary.csv').open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3
    assert {row['bs_num'] for row in rows} == {'1', '2', '3'}
    reference_row = next(row for row in rows if row['bs_num'] == '1')
    assert float(reference_row['qos_change_pct']) == 0
