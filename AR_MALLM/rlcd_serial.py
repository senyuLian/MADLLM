"""Prepare, train, and evaluate eve-rlcd Choice policies for the AR simulator."""

import argparse
import json
import pickle
import random
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from string import ascii_uppercase
from types import SimpleNamespace

import numpy as np

from AR_env.User import User
from config import cfg
from plm_special.data.dataset import ExperienceDataset, JointExperienceDataset
from rw_config import get_config


_USER = User(0, band_trace=[1])
CHOICES = [
    f'{fps} FPS, compression ratio {ratio:g}'
    for fps in _USER.FR_table for ratio in _USER.D_table
]
QUESTION = 'Which frame rate and compression ratio should this AR client use now?'


def load_dataset(path, joint=False):
    with path.open('rb') as file:
        pool = pickle.load(file)
    options = {'gamma': cfg.gamma, 'scale': cfg.scale, 'max_length': cfg.context_window}
    if isinstance(pool, dict) and pool.get('format') == 'joint-abrl-v1':
        return JointExperienceDataset(pool, **options)
    if joint:
        raise ValueError('--joint requires a joint-abrl-v1 experience pool')
    return ExperienceDataset(pool, **options)


def episode_decisions(dataset):
    """Yield observations, executed actions, and eligibility in rollout order."""
    if isinstance(dataset, JointExperienceDataset):
        for episode, returns in zip(dataset.episodes, dataset.returns):
            yield (
                (step, client, episode['states'][step, client], returns[step], None,
                 int(episode['actions'][step, client]), episode['policy_mask'][step, client])
                for step, client in np.argwhere(episode['active_mask'])
            )
        return

    for start, end in dataset.episode_ranges:
        yield (
            (dataset.timesteps[i], int(dataset.agent_ids[i]), dataset.states[i],
             dataset.returns[i], dataset.pre_rs[i], int(dataset.actions[i]), True)
            for i in range(start, end) if dataset.exp_pool.agent_actives[i] and dataset.actions[i]
        )


def choice_context(step, client, obs, rtg, pre_r, history):
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape != (24,) or not np.isfinite(obs).all():
        raise ValueError('AR observations must contain 24 finite values')
    delays_and_qos = ','.join(f'{value:.5g}' for value in obs[:6])
    last_action = int(obs[6:22].argmax())
    past_actions = ' '.join(f'{t}/{i}/{a}' for t, i, a in history) or 'none'
    context = (
        f'Step {step}, client {client}, target return {rtg:.5g}.\n'
        'Normalized current delay, upload delay, previous delay, previous upload delay, '
        f'current QoS, previous QoS: {delays_and_qos}.\n'
        f'Previous action {last_action}, bandwidth {obs[22]:.5g}, '
        f'previous bandwidth {obs[23]:.5g}.\n'
        f'Recent decisions (step/client/action): {past_actions}.'
    )
    if pre_r is not None:
        context += f'\nPrevious prefix score: {pre_r:.5g}.'
    return context


def serial_examples(dataset):
    for decisions in episode_decisions(dataset):
        history = deque(maxlen=cfg.context_window - 1)
        for step, client, obs, rtg, pre_r, action, trainable in decisions:
            if not 1 <= action <= len(CHOICES):
                raise ValueError(f'invalid active AR action {action}')
            if trainable:
                yield choice_context(step, client, obs, rtg, pre_r, history), QUESTION, action
            history.append((step, client, action))


def joint_context(step, states, active_mask, rtg):
    states = np.asarray(states, dtype=np.float32)
    if states.shape != (len(active_mask), 24) or not np.isfinite(states).all():
        raise ValueError('joint AR observations must have 24 finite values per client')

    lines = [
        f'Step {step}, target team return {rtg:.5g}.',
        'Client features: delay, upload delay, previous delay, previous upload delay, '
        'QoS, previous QoS, previous action ID, bandwidth, previous bandwidth.',
    ]
    for client, (state, active) in enumerate(zip(states, active_mask, strict=True)):
        if not active:
            lines.append(f'Client {client}: inactive.')
            continue
        delays_and_qos = ','.join(f'{value:.3f}' for value in state[:6])
        previous_action = int(state[6:22].argmax())
        lines.append(
            f'Client {client}: {delays_and_qos},{previous_action},{state[22]:.3f},{state[23]:.3f}.'
        )
    return '\n'.join(lines)


def joint_question(client):
    return f'Which frame rate and compression ratio should AR client {client} use now?'


def joint_examples(dataset):
    for episode, returns in zip(dataset.episodes, dataset.returns, strict=True):
        for step in np.flatnonzero(np.any(episode['policy_mask'], axis=1)):
            context = joint_context(step, episode['states'][step], episode['active_mask'][step], returns[step])
            for client in np.flatnonzero(episode['policy_mask'][step]):
                yield context, joint_question(client), int(episode['actions'][step, client])


def write_examples(dataset, path, joint=False):
    examples = joint_examples(dataset) if joint else serial_examples(dataset)
    count = 0
    with path.open('w', encoding='utf-8') as file:
        for count, (context, question, action) in enumerate(examples, start=1):
            row = {
                'primitive': 'choice', 'ordered': False, 'source': 'madllm-ar',
                'id': f'ar-{count - 1}', 'question': question, 'choices': CHOICES,
                'context': context, 'answer': action - 1,
            }
            file.write(json.dumps(row, allow_nan=False) + '\n')
    if not count:
        raise ValueError('the experience pool contains no trainable AR choices')
    return count


def restore_training_checkpoint(source, output):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model, info = Qwen3ForCausalLM.from_pretrained(
        source, dtype=torch.float32, local_files_only=True, output_loading_info=True,
    )
    if (set(info['missing_keys']) - {'lm_head.weight'} or info['unexpected_keys']
            or info['mismatched_keys'] or info['error_msgs']):
        raise ValueError(f'could not load all Qwen RLCD backbone weights: {info}')

    letter_ids = [tokenizer.encode(f' {letter}', add_special_tokens=False) for letter in ascii_uppercase]
    if any(len(ids) != 1 for ids in letter_ids) or len({tuple(ids) for ids in letter_ids}) != len(letter_ids):
        raise ValueError('each RLCD option letter must map to its own tokenizer ID')
    released_head = load_file(source / 'decision_head.safetensors')
    expected_shape = (len(letter_ids), model.config.hidden_size)
    option_weights = [value for value in released_head.values() if value.shape == expected_shape]
    if len(option_weights) != 1:
        raise ValueError(f'expected one released decision head of shape {expected_shape}')
    restored_weights = model.get_output_embeddings().weight.detach()[[ids[0] for ids in letter_ids]]
    torch.testing.assert_close(restored_weights, option_weights[0], rtol=0, atol=0)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)


def sample_choice(result):
    return random.choices(
        range(1, len(CHOICES) + 1),
        weights=[result['probs'][choice] for choice in CHOICES],
    )[0]


class SerialChoicePolicy:
    def __init__(self, decider, choice_type, use_pre_r):
        self.decider = decider
        self.choice_type = choice_type
        self.use_pre_r = use_pre_r
        self.history = deque(maxlen=cfg.context_window - 1)

    def clear_dq(self):
        self.history.clear()

    def eval(self):
        return self

    def sample(self, agent_id, pre_r, state, target_return, timestep, forced_action=None):
        action = forced_action
        if action is None:
            context = choice_context(
                timestep, agent_id, state, target_return,
                pre_r if self.use_pre_r else None, self.history,
            )
            result, = self.decider.ask(context, [self.choice_type(QUESTION, CHOICES)])
            action = sample_choice(result)
        self.history.append((timestep, agent_id, action))
        return action


class JointChoicePolicy:
    def __init__(self, decider, choice_type):
        self.decider = decider
        self.choice_type = choice_type
        self.action_history = []

    def clear_dq(self):
        self.action_history.clear()

    def eval(self):
        return self

    def sample_joint(self, states, active_mask, target_return, timestep, forced_actions=None):
        actions = np.zeros(len(active_mask), dtype=np.int64)
        for client, action in (forced_actions or {}).items():
            actions[client] = action

        clients = np.flatnonzero(active_mask & (actions == 0))
        if clients.size:
            context = joint_context(timestep, states, active_mask, target_return)
            questions = [self.choice_type(joint_question(client), CHOICES) for client in clients]
            for client, result in zip(clients, self.decider.ask(context, questions), strict=True):
                actions[client] = sample_choice(result)
        self.action_history.append({'step': int(timestep), 'actions': actions.tolist()})
        return actions


def prepare(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'RLCD output directory already exists: {output}')
    dataset = load_dataset(args.exp_pool, args.joint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.rlcd-') as temporary:
        staging = Path(temporary) / 'prepared'
        staging.mkdir()
        count = write_examples(dataset, staging / 'train.jsonl', args.joint)
        restore_training_checkpoint(args.decision_export, staging / 'init')
        staging.rename(output)
    print(f'Prepared {count} choices and the Qwen RLCD initialization at {output}')
    return count


def train(args):
    checkout = args.eve_repo.resolve()
    output = args.output.resolve()
    if checkout.is_relative_to(output):
        raise ValueError('place the eve-rlcd checkout outside the training output directory')
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ['git', 'clone', 'https://github.com/anthony-maio/eve-rlcd.git', str(checkout)],
            check=True,
        )
    if not (checkout / 'pyproject.toml').is_file():
        raise FileNotFoundError(f'eve-rlcd checkout not found at {checkout}')

    count = prepare(args)
    subprocess.run([
        'uv', 'run', 'python', '-u', '-m', 'rlcd.train_sft',
        '--init', str(output / 'init'), '--data', str(output / 'train.jsonl'),
        '--start', '0', '--n', str(count), '--epochs', str(args.epochs),
        '--micro', str(args.micro), '--accum', str(args.accum), '--lr', str(args.lr),
        '--backend', 'hf-decoder', '--grad-checkpointing', '--out', str(output / 'sft'),
    ], cwd=checkout, check=True)
    subprocess.run([
        'uv', 'run', 'python', '-m', 'rlcd.export',
        '--src', str(output / 'sft'), '--out', str(output / 'decision'),
    ], cwd=checkout, check=True)


def evaluate(args):
    from rlcd.decide import ChoiceQ, Decider
    from plm_special.test import test_on_env

    dataset = load_dataset(args.exp_pool, args.joint)
    stats = dataset.exp_dataset_info
    reward_range = stats['max_reward'] - stats['min_reward']

    def normalize(reward):
        if reward_range == 0:
            return 0.0
        return (reward - stats['min_reward']) / reward_range / cfg.scale

    config = get_config(args.env_config)
    config['AR_env_config']['penalty'] = args.penalty
    decider = Decider.load(str(args.decision_export.resolve()))
    if args.joint:
        policy = JointChoicePolicy(decider, ChoiceQ)
    else:
        policy = SerialChoicePolicy(decider, ChoiceQ, use_pre_r=isinstance(dataset, ExperienceDataset))
    runner = test_on_env(config)
    for seed in args.seeds:
        qos, std, stage_std, reward, _ = runner.evaluate_on_AR_Env(
            SimpleNamespace(seed=seed, gamma=cfg.gamma, joint=args.joint),
            policy, stats['max_return'], normalize,
        )
        metrics = {
            'seed': seed, 'total_qos': float(qos), 'user_qos_std': float(std),
            'stage_qos_std_sum': float(stage_std), 'total_team_reward': float(reward),
        }
        output = args.output / f'seed_{seed}' / 'evaluation_metrics.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if args.joint:
            output.with_name('joint_actions.json').write_text(
                json.dumps(policy.action_history, indent=2) + '\n', encoding='utf-8',
            )
        print(json.dumps(metrics, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    prepare_parser = subcommands.add_parser('prepare', help='build training rows and checkpoint')
    train_parser = subcommands.add_parser('train', help='prepare, fine-tune, and export a Choice policy')
    eval_parser = subcommands.add_parser('evaluate', help='roll out a trained Choice policy')
    for command in (prepare_parser, train_parser, eval_parser):
        command.add_argument('--exp-pool', type=Path, required=True)
        command.add_argument('--decision-export', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--joint', action='store_true', help='score client Choices from a shared environment state')
    train_parser.add_argument('--eve-repo', type=Path, default=Path(cfg.artifacts_dir) / 'rlcd' / 'eve-rlcd')
    train_parser.add_argument('--epochs', type=int, default=1)
    train_parser.add_argument('--micro', type=int, default=4)
    train_parser.add_argument('--accum', type=int, default=8)
    train_parser.add_argument('--lr', type=float, default=2e-5)
    eval_parser.add_argument('--env-config', type=Path, default=Path(__file__).with_name('config.json'))
    eval_parser.add_argument('--penalty', type=float, default=0.0)
    eval_parser.add_argument('--seeds', type=int, nargs='+', default=list(range(100004, 100009)))
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'train':
        if min(args.epochs, args.micro, args.accum, args.lr) <= 0 or not np.isfinite(args.lr):
            parser.error('--epochs, --micro, --accum and --lr must be finite and positive')
        train(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
