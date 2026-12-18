import numpy as np
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import GPT2Config

from plm_special.data.dataset import JointExperienceDataset
from plm_special.models.gpt2 import GPT2Model
from plm_special.models.joint_rl_policy import JointOfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder
from plm_special.trainer import Trainer


def _policy():
    plm = GPT2Model(GPT2Config(
        vocab_size=32,
        n_positions=256,
        n_ctx=256,
        n_embd=16,
        n_layer=1,
        n_head=2,
    ))
    return JointOfflineRLPolicy(
        state_feature_dim=4,
        bitrate_levels=16,
        state_encoder=UserObsEncoder(n_obs=24, n_action=16, embed_dim=4),
        plm=plm,
        plm_embed_size=16,
        max_length=2,
        max_ep_len=5,
        device='cpu',
        num_agents=5,
    )


def test_joint_forward_is_parallel_and_does_not_read_current_action_labels():
    model = _policy().eval()
    states = torch.zeros(1, 1, 5, 24)
    actions = torch.ones(1, 1, 5, dtype=torch.long)
    returns = torch.zeros(1, 1)
    timesteps = torch.zeros(1, 1, dtype=torch.long)
    active_mask = torch.ones(1, 1, 5, dtype=torch.bool)

    with torch.no_grad():
        logits = model(states, actions, returns, timesteps, active_mask)
        changed_actions = actions.clone()
        changed_actions[0, 0, 0] = 15
        changed_logits = model(states, changed_actions, returns, timesteps, active_mask)

    assert logits.shape == (1, 1, 5, 16)
    assert torch.allclose(logits, changed_logits, atol=1e-4)

    model.zero_grad(set_to_none=True)
    train_logits = model(states, actions, returns, timesteps, active_mask)
    torch.nn.functional.cross_entropy(
        train_logits.reshape(-1, 16),
        actions.reshape(-1),
    ).backward()
    assert model.action_head.weight.grad is not None
    assert any(parameter.grad is not None for parameter in model.plm.parameters())


def test_joint_sampling_returns_all_active_actions_and_one_history_step():
    model = _policy().eval()
    active_mask = np.asarray([True, False, True, False, False])

    with torch.no_grad():
        actions = model.sample_joint(
            np.zeros((5, 24), dtype=np.float32),
            active_mask,
            target_return=0.1,
            timestep=0,
            forced_actions={0: 1},
        )
        next_actions = model.sample_joint(
            np.zeros((5, 24), dtype=np.float32),
            active_mask,
            target_return=0.1,
            timestep=1,
        )

    assert actions.shape == (5,)
    assert actions[0] == 1
    assert actions[1] == actions[3] == actions[4] == 0
    assert 1 <= actions[2] < 16
    assert 1 <= next_actions[0] < 16
    assert len(model.history_dq) == 2
    assert model.use_pre_r is False


def test_joint_forward_handles_multiple_environment_steps():
    model = _policy().eval()
    states = torch.zeros(1, 2, 5, 24)
    actions = torch.ones(1, 2, 5, dtype=torch.long)
    returns = torch.zeros(1, 2)
    timesteps = torch.tensor([[0, 1]])
    active_mask = torch.ones(1, 2, 5, dtype=torch.bool)

    logits = model(states, actions, returns, timesteps, active_mask)

    assert logits.shape == (1, 2, 5, 16)


def test_joint_trainer_loss_ignores_forced_and_inactive_labels():
    joint_data = {
        'format': 'joint-abrl-v1',
        'metadata': {
            'num_episodes': 1,
            'num_steps': 3,
            'num_agents': 2,
            'num_actions': 16,
            'state_dim': 24,
            'pre_r_included': False,
        },
        'episodes': [{
            'episode_id': 0,
            'states': np.zeros((3, 2, 24), dtype=np.float32),
            'actions': np.asarray([[1, 0], [1, 0], [2, 3]], dtype=np.int64),
            'active_mask': np.asarray([[True, False], [True, False], [True, True]]),
            'forced_action_mask': np.asarray([[True, False], [False, False], [False, False]]),
            'policy_mask': np.asarray([[False, False], [True, False], [True, True]]),
            'team_rewards': np.asarray([0.0, 1.0, 2.0], dtype=np.float32),
            'client_rewards': np.zeros((3, 2), dtype=np.float32),
            'dones': np.asarray([False, False, True]),
        }],
    }
    dataset = JointExperienceDataset(joint_data, max_length=3, scale=1.0)

    class FixedLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.arange(16, dtype=torch.float32))

        def forward(self, states, _actions, _returns, _timesteps, _active):
            return self.logits.view(1, 1, 1, 16).expand(
                states.shape[0], states.shape[1], states.shape[2], -1
            )

    model = FixedLogits()
    trainer = Trainer(
        args=None,
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        exp_dataset=dataset,
        loss_fn=CrossEntropyLoss(),
        device='cpu',
    )
    batch = next(iter(trainer.dataloader))
    expected_loss = trainer.train_step(batch)
    altered_batch = list(batch)
    altered_actions = batch[1].clone()
    altered_actions[~batch[5]] = 15 - altered_actions[~batch[5]]
    altered_batch[1] = altered_actions
    actual_loss = trainer.train_step(tuple(altered_batch))

    assert torch.equal(actual_loss, expected_loss)
    assert trainer.joint


def test_joint_trainer_runs_a_complete_optimizer_step():
    active_mask = np.ones((3, 5), dtype=np.bool_)
    active_mask[0, 0] = False
    actions = np.tile(np.asarray([1, 2, 3, 4, 5]), (3, 1))
    actions[0, 0] = 0
    joint_data = {
        'format': 'joint-abrl-v1',
        'metadata': {
            'num_episodes': 1,
            'num_steps': 3,
            'num_agents': 5,
            'num_actions': 16,
            'state_dim': 24,
            'pre_r_included': False,
        },
        'episodes': [{
            'episode_id': 0,
            'states': np.zeros((3, 5, 24), dtype=np.float32),
            'actions': actions,
            'active_mask': active_mask,
            'forced_action_mask': np.zeros((3, 5), dtype=np.bool_),
            'policy_mask': active_mask.copy(),
            'team_rewards': np.asarray([0.0, 1.0, 2.0], dtype=np.float32),
            'client_rewards': np.zeros((3, 5), dtype=np.float32),
            'dones': np.asarray([False, False, True]),
        }],
    }
    dataset = JointExperienceDataset(joint_data, max_length=3, scale=1.0)
    model = _policy()
    trainer = Trainer(
        args=None,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4),
        exp_dataset=dataset,
        loss_fn=CrossEntropyLoss(),
        device='cpu',
    )

    logs, losses = trainer.train_epoch()

    assert len(losses) == 1
    assert np.isfinite(losses[0])
    assert np.isfinite(logs['training/train_loss_mean'])


def test_joint_trainer_supports_batch_size_greater_than_one():
    active_mask = np.ones((4, 5), dtype=np.bool_)
    actions = np.tile(np.asarray([1, 2, 3, 4, 5]), (4, 1))
    joint_data = {
        'format': 'joint-abrl-v1',
        'metadata': {
            'num_episodes': 1,
            'num_steps': 4,
            'num_agents': 5,
            'num_actions': 16,
            'state_dim': 24,
            'pre_r_included': False,
        },
        'episodes': [{
            'episode_id': 0,
            'states': np.zeros((4, 5, 24), dtype=np.float32),
            'actions': actions,
            'active_mask': active_mask,
            'forced_action_mask': np.zeros((4, 5), dtype=np.bool_),
            'policy_mask': active_mask.copy(),
            'team_rewards': np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            'client_rewards': np.zeros((4, 5), dtype=np.float32),
            'dones': np.asarray([False, False, False, True]),
        }],
    }
    dataset = JointExperienceDataset(joint_data, max_length=3, sample_step=1, scale=1.0)
    assert len(dataset) == 2
    model = _policy()
    trainer = Trainer(
        args=None,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4),
        exp_dataset=dataset,
        loss_fn=CrossEntropyLoss(),
        device='cpu',
        batch_size=2,
    )

    logs, losses = trainer.train_epoch()

    assert len(losses) == 1
    assert np.isfinite(losses[0])
    assert np.isfinite(logs['training/train_loss_mean'])
