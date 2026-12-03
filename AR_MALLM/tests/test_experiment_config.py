import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
from transformers import GPT2Config

from config import cfg
from make_exp_pool import build_experience_pool
from plm_special.models.gpt2 import GPT2Model
from run_plm import _resolve_experiment, _select_test_checkpoint, parse_args, run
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
    })

    command = ['--config', str(profile), '--print-config', '--grad-accum-steps', '3', '--no-ablate-pre-r']
    run(parse_args(command))
    snapshot = json.loads(capsys.readouterr().out)
    params = snapshot['parameters']
    assert params['grad_accum_steps'] == 3
    assert not params['ablate_pre_r']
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
    assert paths.models_dir.parent.name.endswith('_ss-all')
    legacy = paths.checkpoints[1]
    for name in ('9', '10', 'notes'):
        (legacy / name).mkdir(parents=True)

    assert _select_test_checkpoint(args, paths) == legacy / '10'


def test_profile_trains_and_evaluates_with_matching_snapshots(tmp_path, output_dirs, monkeypatch):
    monkeypatch.setattr(cfg, 'plm_dir', str(tmp_path / 'plm'))
    backbone = tmp_path / 'plm' / 'gpt2' / 'small'
    model = GPT2Model(GPT2Config(vocab_size=2, n_positions=64, n_embd=8, n_layer=1, n_head=2))
    model.save_pretrained(backbone)
    write_json(backbone / 'vocab.json', {'<|endoftext|>': 0, '<pad>': 1})
    (backbone / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
    write_json(backbone / 'tokenizer_config.json', {'pad_token': '<pad>'})

    pool = build_experience_pool(_synthetic_records())
    pool.actions = [np.int64(action) for action in pool.actions]
    with (tmp_path / 'pool.pkl').open('wb') as file:
        pickle.dump(pool, file)
    scene = get_config(cfg._module_dir / 'config.json')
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

    with pytest.raises(FileExistsError, match='already exists'):
        run(parse_args([*command, '--adapt']))
