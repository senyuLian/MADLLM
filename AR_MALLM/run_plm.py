import os
import sys
import numpy as np
import torch
import pickle
import transformers
from AR_env.assist_func import save_variable

# Compatibility for older pickled objects that used the pre-v4.26 module path.
sys.modules.setdefault('transformers.generation_utils', transformers)

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from pathlib import Path
from pprint import pprint
from types import SimpleNamespace
from torch import nn
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from config import cfg
from rw_config import get_config #
from baseline_special.utils.constants import BITRATE_LEVELS
from plm_special.trainer import Trainer
from plm_special.evaluate import Runner
from plm_special.test import test_on_env
from plm_special.data.dataset import ExperienceDataset
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder #
from plm_special.models.low_rank import load_peft_adapter, peft_model
from plm_special.utils.utils import set_random_seed
from plm_special.utils.plm_utils import load_plm
from plm_special.utils.console_logger import ConsoleLogger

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


def _experiment_name(args):
    rank = f'lora{args.rank}' if args.rank > 0 else 'full'
    return (
        f'{rank}_w{args.w}_g{args.gamma:g}_sfd{args.state_feature_dim}'
        f'_lr{args.lr:g}_wd{args.weight_decay:g}_wu{args.warmup_steps}'
        f'_ep{args.num_epochs}_seed{args.seed}_ret{args.target_return_scale:g}'
        f'_pen{args.penalty:g}_pre{int(args.use_pre_r)}'
    )


def load_model(args, model, model_dir):
    if args.rank > 0:
        # The default adapter already exists because run() constructs the PEFT
        # model first. Loading another adapter with that name raises in PEFT.
        load_peft_adapter(model.plm, model_dir)
        # load other modules except plm
        ckpt_path = os.path.join(model_dir, 'modules_except_plm.bin')
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)

        # Some older checkpoints were trained with a different max_ep_len, which changes
        # the size of the timestep embedding. Resize it to match the checkpoint before loading.
        timestep_index = next(
            index
            for index, module in enumerate(model.modules_except_plm)
            if module is model.embed_timestep
        )
        timestep_key = f'{timestep_index}.weight'
        _fit_timestep_embedding(model, state_dict, timestep_key)

        model.modules_except_plm.load_state_dict(state_dict)
    else:
        # lora is disabled, load whole model
        state_dict = torch.load(
            os.path.join(model_dir, 'model.bin'),
            map_location='cpu',
            weights_only=True,
        )
        _fit_timestep_embedding(model, state_dict, 'embed_timestep.weight')
        timestep_index = next(
            index
            for index, module in enumerate(model.modules_except_plm)
            if module is model.embed_timestep
        )
        _fit_timestep_embedding(
            model,
            state_dict,
            f'modules_except_plm.{timestep_index}.weight',
        )
        model.load_state_dict(state_dict)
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
    trainer = Trainer(args, model=model, optimizer=optimizer, exp_dataset=exp_dataset, loss_fn=loss_fn, device=args.device, lr_scheduler=lr_scheduler, 
                      grad_accum_steps=args.grad_accum_steps)

    target_return = exp_dataset_info.max_return * args.target_return_scale
    best_eval_return = float('-inf')

    total_train_losses = []

    for epoch in range(args.num_epochs):
        train_logs, train_losses = trainer.train_epoch()
        total_train_losses.extend(train_losses)
        print('='* 20, f'Training Iteration #{epoch}', '=' * 20) 
        print('>' * 10, 'Training Information:')
        pprint(train_logs)

        if epoch % args.save_checkpoint_per_epoch == 0:  # save checkpoint
            checkpoint_dir_epoch = os.path.join(checkpoint_dir, str(epoch))
            if not os.path.exists(checkpoint_dir_epoch):
                os.makedirs(checkpoint_dir_epoch)
            save_model(args, model, checkpoint_dir_epoch)
            print('Checkpoint saved at:', checkpoint_dir_epoch)

        # if epoch % args.eval_per_epoch == 0:
        #     eval_logs = runner.evaluate_on_AR_Env(args, model, target_return, eval_process_reward_fn) ##########
        #     episodes_return = eval_logs['episodes_return']
        #     if best_eval_return < episodes_return:
        #         best_eval_return = episodes_return
        #         save_model(args, model, best_model_dir)
        #         print('Best model saved at:', best_model_dir)

        #     eval_logs['best_return'] = best_eval_return
        #     print('>' * 10, 'Evaluation Information')
        #     pprint(eval_logs)

        if epoch % args.eval_per_epoch == 0:
            eval_logs = runner.evaluate_on_AR_Env(args, model, target_return, eval_process_reward_fn) ##########
            episodes_return = eval_logs['episodes_return']
            if best_eval_return < episodes_return:
                best_eval_return = episodes_return
                save_model(args, model, best_model_dir)
                print('Best model saved at:', best_model_dir)

            eval_logs['best_return'] = best_eval_return
            print('>' * 10, 'Evaluation Information')
            pprint(eval_logs)


    # save training losses
    train_losses_path = os.path.join(checkpoint_dir, 'train_losses.txt')
    np.savetxt(train_losses_path, total_train_losses, fmt='%.6f', delimiter='\n')


def test(args, model, exp_dataset_info, model_dir, eval_process_reward_fn):
    runner = test_on_env(config=args.runtime_config)
    model = load_model(args, model, model_dir)
    print('Load model from:', model_dir)
    target_return = exp_dataset_info.max_return * args.target_return_scale

    qos, std, all_std, _, ct_lst = runner.evaluate_on_AR_Env(
        args, model, target_return, eval_process_reward_fn
    )
    config = args.runtime_config

    result_dir = Path(config['Ex_config']['res_path'])
    result_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(0)
    torch.manual_seed(config['Ex_config']['random_seed'])

    save_variable(runner.env.User_Qos_memory, result_dir / 'user_qos')
    for i in range(runner.env.max_user_num):
        save_variable(runner.env.Users[i].frame_rate_memory, result_dir / f'frame_{i}')
        save_variable(runner.env.Users[i].dense_rate_memory, result_dir / f'dense_{i}')

    save_variable(ct_lst, result_dir / 'ct_lst_test')
    print('the test total qos = ' + str(qos))
    print('the std of users qos = ' + str(std))
    print('the all_std of users qos = ' + str(all_std))



def run(args):
    if args.plm_type not in cfg.plm_types:
        raise ValueError(f'unsupported PLM type: {args.plm_type}')
    if args.plm_size not in cfg.plm_embed_sizes.get(args.plm_type, {}):
        supported = ', '.join(cfg.plm_embed_sizes.get(args.plm_type, {}))
        raise ValueError(f'{args.plm_type} does not support size {args.plm_size!r}; choose from: {supported}')
    if args.exp_pool_path is None:
        raise ValueError('please specify an experience pool path for training')
    exp_pool_path = Path(args.exp_pool_path).expanduser().resolve()
    if not exp_pool_path.is_file():
        raise FileNotFoundError(
            f'experience pool not found: {exp_pool_path}. Build one with make_exp_pool.py '
            'or pass --exp-pool-path.'
        )
    args.exp_pool_path = str(exp_pool_path)
    config = get_config('config')
    # Keep run-specific settings in memory. Mutating the tracked config.json
    # made one experiment silently change every later experiment.
    config['AR_env_config']['penalty'] = args.penalty
    if args.result_dir is not None:
        config['Ex_config']['res_path'] = str(Path(args.result_dir).expanduser().resolve())
    args.runtime_config = config
    
    # 1. set seed
    set_random_seed(args.seed)

    # 2. create training dataset, fetch info
    with open(args.exp_pool_path, 'rb') as file:
        exp_pool = pickle.load(file)

    exp_dataset = ExperienceDataset(exp_pool, gamma=args.gamma, scale=args.scale, max_length=args.w, sample_step=args.sample_step)
    exp_dataset_info = SimpleNamespace(**exp_dataset.exp_dataset_info)
    if exp_dataset_info.min_action < 0 or exp_dataset_info.max_action >= BITRATE_LEVELS:
        raise ValueError(
            f'experience actions must be in [0, {BITRATE_LEVELS - 1}], got '
            f'[{exp_dataset_info.min_action}, {exp_dataset_info.max_action}]'
        )
    expected_state_dim = config['agent_config']['n_obs']
    if exp_dataset_info.state_dim != expected_state_dim:
        raise ValueError(
            f'experience states have {exp_dataset_info.state_dim} features; '
            f'config expects {expected_state_dim}'
        )
    num_agents = config['env_config']['n_agent']
    if exp_dataset_info.min_agent_id < 0 or exp_dataset_info.max_agent_id >= num_agents:
        raise ValueError(
            f'experience agent ids must be in [0, {num_agents - 1}], got '
            f'[{exp_dataset_info.min_agent_id}, {exp_dataset_info.max_agent_id}]'
        )
    print('Experience dataset info:')
    pprint(exp_dataset_info)
    
    # 3. create model
    # 3.1 load plm
    # args.device_out and args.device_mid are used for model parallelism (currently only support llama) 
    # For data/modules near the input side, we use args.device.
    # For data/modules near the output side, we use args.device_out.
    # For data/modules lying in the middle, we use args.device_mid (it can be None). 
    # If args.device == args.device_out == args.device_mid (if not None), everything will be the same as using only one device.
    plm_path = Path(cfg.plm_dir) / args.plm_type / args.plm_size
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
    max_ep_len = max(
        exp_dataset_info.max_timestep,
        config['RL_config']['max_seq_length'] - 1,
    )
    rl_policy = OfflineRLPolicy(state_feature_dim=args.state_feature_dim, bitrate_levels=BITRATE_LEVELS, state_encoder=state_encoder, plm=plm, plm_embed_size=plm_embed_size, 
                                           max_length=args.w, max_ep_len=max_ep_len, device=args.device, device_out=args.device_out, which_layer=args.which_layer,
                                           use_pre_r=bool(args.use_pre_r), num_agents=config['env_config']['n_agent'])

    # 4. handling directory and path

    # extract training experience pool information
    train_exp_pool_info = Path(args.exp_pool_path).stem
    sample_step = args.sample_step if args.sample_step is not None else 'all'
    experiment_name = _experiment_name(args)
    dataset_name = f'{train_exp_pool_info}_ss-{sample_step}'

    if args.result_dir is None:
        config['Ex_config']['res_path'] = str(
            Path(cfg.results_dir) / dataset_name / experiment_name
        )

    models_dir = os.path.join(
        cfg.plm_ft_dir,
        f'{args.plm_type}_{args.plm_size}',
        dataset_name,
        experiment_name,
    )
    checkpoint_dir = os.path.join(models_dir, f'early_stop_{args.which_layer}_checkpoint')
    best_model_dir = os.path.join(models_dir, f'early_stop_{args.which_layer}_best_model')
    legacy_models_dir = os.path.join(
        cfg.plm_ft_dir,
        f'{args.plm_type}_{args.plm_size}',
        train_exp_pool_info + f'_ss_{args.sample_step}',
        f'rank_{args.rank}_w_{args.w}_gamma_{args.gamma}_sfd_{args.state_feature_dim}'
        f'_lr_{args.lr}_wd_{args.weight_decay}_warm_{args.warmup_steps}_epochs_{args.num_epochs}_seed_{args.seed}'
        f'_return_scale_{args.target_return_scale}'
        f'_penalty_{args.penalty}'
        f'_use_pre_r_{int(args.use_pre_r)}'
    )
    legacy_checkpoint_dir = os.path.join(
        legacy_models_dir,
        f'early_stop_{args.which_layer}_checkpoint',
    )
    legacy_best_model_dir = os.path.join(
        legacy_models_dir,
        f'early_stop_{args.which_layer}_best_model',
    )

    def select_model_dir_for_testing(model_dir, checkpoint_dir, best_model_dir):
        if model_dir is not None:
            return model_dir
        for candidate in (best_model_dir, legacy_best_model_dir):
            if os.path.exists(candidate) and os.listdir(candidate):
                return candidate
        for candidate in (checkpoint_dir, legacy_checkpoint_dir):
            if os.path.exists(candidate):
                checkpoints = [
                    d for d in os.listdir(candidate)
                    if os.path.isdir(os.path.join(candidate, d))
                ]
                numeric_ckpts = [d for d in checkpoints if d.isdigit()]
                if numeric_ckpts:
                    numeric_ckpts = sorted(numeric_ckpts, key=int)
                    latest_ckpt = os.path.join(candidate, numeric_ckpts[-1])
                    print(
                        'Warning: best model directory is empty, using latest checkpoint: '
                        f'{latest_ckpt}'
                    )
                    return latest_ckpt
        raise AssertionError(
            f"No valid model directory found. Please run --adapt first or pass --model-dir to an existing checkpoint folder. ``best_model_dir`` is empty: {best_model_dir}"
        )

    # 5. start training/testing
    def process_reward(reward, 
                       max_reward=exp_dataset_info.max_reward, 
                       min_reward=exp_dataset_info.min_reward, 
                       scale=args.scale):
        reward = min(max_reward, max(min_reward, reward))  # bound reward
        reward_range = max_reward - min_reward
        if reward_range == 0:
            return 0.0
        return (reward - min_reward) / reward_range / scale
    
    if args.adapt:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(best_model_dir, exist_ok=True)
        log_path = os.path.join(models_dir, f'early_stop_{args.which_layer}_console.log')
        original_stdout = sys.stdout
        with open(log_path, 'w', encoding='utf-8') as console_log:
            sys.stdout = ConsoleLogger(original_stdout, console_log)
            try:
                adapt(args, rl_policy, exp_dataset, exp_dataset_info, checkpoint_dir, best_model_dir, process_reward)
            finally:
                sys.stdout = original_stdout
    if args.test:
        model_dir = select_model_dir_for_testing(args.model_dir, checkpoint_dir, best_model_dir)
        assert os.path.exists(model_dir), f'Model weight dir {model_dir} does not exist.'
        test(args, rl_policy, exp_dataset_info, model_dir, process_reward)

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)

    # 1. 训练数据集设置 - 使用 cfg.default_exp_pool_path
    parser.add_argument('--exp-pool-path', help='经验池路径', default=cfg.default_exp_pool_path)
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
    parser.add_argument('--penalty', type=float, default=cfg.penalty)
    
    # 5. 训练超参数 - 使用 cfg 中的对应项
    parser.add_argument('--lr', type=float, default=cfg.lr)
    parser.add_argument('--weight-decay', type=float, default=cfg.weight_decay)
    parser.add_argument('--warmup-steps', type=int, default=cfg.warmup_steps)
    parser.add_argument('--num-epochs', type=int, default=cfg.num_epochs)
    parser.add_argument('--eval-per-epoch', type=int, default=cfg.eval_per_epoch)
    parser.add_argument('--grad-accum-steps', type=int, default=cfg.grad_accum_steps)
    parser.add_argument('--seed', type=int, default=cfg.seed)
    parser.add_argument('--scale', type=float, default=cfg.scale)
    parser.add_argument('--use-pre-r', type=int, default=cfg.use_pre_r, choices=[0, 1], help='是否在训练中引入 pre_rs 输入（1=使用，0=关闭）')

    parser.add_argument('--save-checkpoint-per-epoch', type=int, help='saving checkpoint per iteration')
    #parser.add_argument('--target-return-scale', type=float, help='target return, which specifies the expected performance for the model to achieve', default=1) ####
    parser.add_argument('--which-layer', type=int, help='for early stopping (not used in our experiments): specify which layer to stop (layer index starts from 0)', default=-1)
    # other settings
    parser.add_argument('--adapt', action="store_true", help='adapt model')
    parser.add_argument('--test', action="store_true", help='test model')
    parser.add_argument('--model-dir', help='model weight dir for testing')
    parser.add_argument('--result-dir', help='directory for evaluation outputs')
    parser.add_argument('--ablate-pre-r', action='store_true', help='replace pre_r with a constant during evaluation')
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
    
    args = parser.parse_args()
    if args.rank == 0 or args.rank < -1:
        parser.error('--rank must be -1 for full fine-tuning or a positive LoRA rank')
    if not args.adapt and not args.test:
        parser.error('select at least one operation: --adapt and/or --test')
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
    if args.penalty < 0:
        parser.error('--penalty cannot be negative')
    if args.warmup_steps < 0:
        parser.error('--warmup-steps cannot be negative')
    if args.num_epochs <= 0:
        parser.error('--num-epochs must be positive')
    if args.eval_per_epoch <= 0:
        parser.error('--eval-per-epoch must be positive')
    if args.grad_accum_steps <= 0:
        parser.error('--grad-accum-steps must be positive')

    # >>> for debug <<<
    # args.exp_pool_path = 'artifacts/exp_pools/exp_pool.pkl'
    # args.plm_type = 'llama'
    # args.plm_size = 'base'
    # args.rank = 128
    # args.state_feature_dim = 256
    # args.num_epochs = 1
    # args.eval_per_epoch = 1
    # args.adapt = True
    # args.test = True
    # args.device = 'cuda:0'
    # args.device_out = 'cuda:0'
    # args.which_layer = -1
    # args.seed = 100003
    # >>> for debug <<<

    # command examples:
    # python run_plm.py --adapt --test --grad-accum-steps 32 --seed 666 --plm-type llama --plm-size base --rank 128 --device cuda:0 --state-feature-dim 256 --w 20 --gamma 1. --lr 0.0001 --warmup-steps 2000 --num-epochs 80 --eval-per-epoch 2 --target-return-scale 1
    # >>> if you want to use your own experience pool, add arguments '--exp-pool-path your_exp_pool_path' <<<
    # >>> if you want to use your own trace dataset, add arguments '--trace your_trace --trace-num number_of_traces --fixed-order (if you want to iterate over all traces in a fixed sequential order)' <<<
    # >>> if you want to use your own video dataset, add arguments '--video your_video'<<<
    # >>> to enable early exit, pass '--which-layer your_stopping_layer' (Python-style negative indices are supported) <<<


    if args.device_out is None:  
        args.device_out = args.device
    
    if args.save_checkpoint_per_epoch is None:
        args.save_checkpoint_per_epoch = args.eval_per_epoch
    if not 0 < args.save_checkpoint_per_epoch <= args.num_epochs:
        parser.error('--save-checkpoint-per-epoch must be in [1, num_epochs]')

    print('Arguments:')
    pprint(args)
    
    run(args)
    
