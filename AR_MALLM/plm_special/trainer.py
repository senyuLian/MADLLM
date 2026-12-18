import numpy as np
import torch
import time

from types import SimpleNamespace
from torch.utils.data import DataLoader

from config import cfg
from plm_special.data.dataset import JointExperienceDataset
from plm_special.utils.utils import process_batch


class Trainer:
    def __init__(
        self, args, model, optimizer, exp_dataset, loss_fn, device,
        batch_size=cfg.batch_size, grad_accum_steps=1, lr_scheduler=None,
        grad_norm_clip=cfg.grad_norm_clip,
    ):
        if grad_accum_steps <= 0:
            raise ValueError('grad_accum_steps must be positive')
        self.args = args
        self.model = model
        self.optimizer = optimizer
        self.exp_dataset = exp_dataset
        self.loss_fn = loss_fn
        self.device = device
        self.batch_size = batch_size
        self.grad_accum_steps = grad_accum_steps
        self.grad_norm_clip = grad_norm_clip
        self.lr_scheduler = lr_scheduler
        self.joint = isinstance(exp_dataset, JointExperienceDataset)
        
        self.exp_dataset_info = SimpleNamespace(**exp_dataset.exp_dataset_info)
        self.dataloader = DataLoader(
            exp_dataset,
            batch_size,
            shuffle=True,
            pin_memory=torch.cuda.is_available(),
        )

    def train_epoch(self, report_loss_per_steps=100):
        train_losses = []
        logs = dict()

        train_start = time.time()
        dataset_size = len(self.dataloader)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running_loss_sum = 0.0
        for step, batch in enumerate(self.dataloader):
            train_loss = self.train_step(batch)
            train_loss_value = train_loss.item()
            train_losses.append(train_loss_value)
            running_loss_sum += train_loss_value

            # perform gradient accumulation update
            group_start = (step // self.grad_accum_steps) * self.grad_accum_steps
            group_size = min(self.grad_accum_steps, dataset_size - group_start)
            (train_loss / group_size).backward()
            if ((step + 1) % self.grad_accum_steps == 0) or (step + 1 == dataset_size):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

            if step % report_loss_per_steps == 0:
                mean_train_loss = running_loss_sum / len(train_losses)
                print(f'Step {step} - mean train loss {mean_train_loss:>9f}')

        logs['time/training'] = time.time() - train_start
        logs['training/train_loss_mean'] = np.mean(train_losses)
        logs['training/train_loss_std'] = np.std(train_losses)

        return logs, train_losses

    def train_step(self, batch):
        if self.joint:
            states, actions, returns, timesteps, active_mask, policy_mask = batch
            states = states.to(self.device, dtype=torch.float32)
            actions = actions.to(self.device, dtype=torch.long)
            returns = returns.to(self.device, dtype=torch.float32)
            timesteps = timesteps.to(self.device, dtype=torch.long)
            active_mask = active_mask.to(self.device, dtype=torch.bool)
            policy_mask = policy_mask.to(self.device, dtype=torch.bool)
            if not policy_mask.any():
                raise ValueError('joint training window contains no policy-selected actions')

            actions_pred = self.model(
                states, actions, returns, timesteps, active_mask
            )
            return self.loss_fn(actions_pred[policy_mask], actions[policy_mask])
        
        agent_ids, pre_rs, states, actions, returns, timesteps, labels = process_batch(batch, device=self.device)

        actions_pred = self.model(agent_ids, pre_rs, states, actions, returns, timesteps)
        actions_pred = actions_pred.permute(0, 2, 1)
        loss = self.loss_fn(actions_pred, labels.to(actions_pred.device))
        return loss
