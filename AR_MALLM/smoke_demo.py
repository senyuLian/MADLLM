"""Run MADLLM's core training path without external models or datasets.

The demo intentionally uses a tiny, randomly initialized GPT-2 configuration
on CPU. It verifies integration, not policy quality: synthetic trajectories are
converted into an episode-aware dataset, a LoRA policy is trained for one
epoch, and the online sampling path executes with global multi-agent history.
"""

from __future__ import annotations

import json
import math
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from transformers import GPT2Config

from make_exp_pool import build_experience_pool
from plm_special.data.dataset import ExperienceDataset
from plm_special.models.gpt2 import GPT2Model
from plm_special.models.low_rank import peft_model
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder
from plm_special.trainer import Trainer


SEED = 7
NUM_AGENTS = 2
NUM_ACTIONS = 16
OBSERVATION_DIM = 24


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _observation(
    episode: int,
    timestep: int,
    agent_id: int,
    previous_action: int,
) -> list[float]:
    observation = [0.0] * OBSERVATION_DIM
    observation[0:6] = [
        timestep / 10,
        agent_id / 10,
        max(timestep - 1, 0) / 10,
        agent_id / 20,
        (episode + timestep + 1) / 10,
        (episode + timestep) / 10,
    ]
    observation[6 + previous_action] = 1.0
    observation[-2] = (timestep + 1) / 10
    observation[-1] = timestep / 10
    return observation


def _synthetic_records() -> list[dict]:
    records = []
    for episode in range(2):
        for timestep in range(4):
            team_reward = float(episode + timestep + 1)
            for agent_id in range(NUM_AGENTS):
                action = (episode * 4 + timestep + agent_id) % NUM_ACTIONS
                previous_action = (
                    0
                    if timestep == 0
                    else (episode * 4 + timestep - 1 + agent_id) % NUM_ACTIONS
                )
                records.append({
                    'episode': episode,
                    'step': timestep,
                    'agent_id': agent_id,
                    'obs': _observation(
                        episode,
                        timestep,
                        agent_id,
                        previous_action,
                    ),
                    'agent_action': action,
                    'agent_reward': float((timestep + 1) * (agent_id + 1)),
                    'reward': team_reward,
                    'agent_active': True,
                })
    return records


def _tiny_policy(max_timestep: int) -> OfflineRLPolicy:
    hidden_size = 16
    model_config = GPT2Config(
        vocab_size=32,
        n_positions=64,
        n_embd=hidden_size,
        n_layer=2,
        n_head=2,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        use_cache=False,
    )
    backbone = peft_model(GPT2Model(model_config), 'gpt2', rank=2)
    return OfflineRLPolicy(
        state_feature_dim=4,
        bitrate_levels=NUM_ACTIONS,
        state_encoder=UserObsEncoder(
            n_obs=OBSERVATION_DIM,
            n_action=NUM_ACTIONS,
            embed_dim=4,
        ),
        plm=backbone,
        plm_embed_size=hidden_size,
        max_length=4,
        max_ep_len=max_timestep,
        device='cpu',
        num_agents=NUM_AGENTS,
    )


def run_smoke_demo() -> dict:
    """Execute one deterministic CPU training epoch and return its summary."""
    _set_seed(SEED)
    records = _synthetic_records()
    pool = build_experience_pool(records, penalty=0.5)
    dataset = ExperienceDataset(
        pool,
        gamma=1.0,
        scale=1.0,
        max_length=4,
        sample_step=4,
    )
    policy = _tiny_policy(dataset.exp_dataset_info['max_timestep'])
    optimizer = AdamW(
        (parameter for parameter in policy.parameters() if parameter.requires_grad),
        lr=1e-3,
    )
    trainer = Trainer(
        args=SimpleNamespace(),
        model=policy,
        optimizer=optimizer,
        exp_dataset=dataset,
        loss_fn=CrossEntropyLoss(),
        device='cpu',
        grad_accum_steps=2,
    )
    logs, losses = trainer.train_epoch(report_loss_per_steps=max(len(dataset), 1))

    if not losses or not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError('smoke training produced a non-finite loss')

    policy.eval()
    policy.clear_dq()
    first_state = torch.tensor(
        records[0]['obs'],
        dtype=torch.float32,
    ).reshape(1, 1, -1)
    second_state = torch.tensor(
        records[1]['obs'],
        dtype=torch.float32,
    ).reshape(1, 1, -1)
    with torch.no_grad():
        policy.sample(
            0,
            0.0,
            first_state,
            target_return=1.0,
            timestep=0,
            forced_action=1,
        )
        sampled_action = policy.sample(1, 0.0, second_state, target_return=1.0, timestep=0)

    if not 0 <= sampled_action < NUM_ACTIONS:
        raise RuntimeError(f'smoke inference returned invalid action {sampled_action}')

    trainable_parameters = sum(
        parameter.numel() for parameter in policy.parameters() if parameter.requires_grad
    )
    return {
        'status': 'passed',
        'device': 'cpu',
        'records': len(pool),
        'episodes': dataset.exp_dataset_info['num_episodes'],
        'windows': len(dataset),
        'mean_loss': round(float(logs['training/train_loss_mean']), 6),
        'sampled_action': int(sampled_action),
        'trainable_parameters': trainable_parameters,
    }


def main() -> None:
    summary = run_smoke_demo()
    print('MADLLM smoke demo passed')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
