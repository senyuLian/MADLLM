import numpy as np
import torch
import torch.nn as nn

from plm_special.models.rl_policy import OfflineRLPolicy


class JointOfflineRLPolicy(OfflineRLPolicy):
    """Return-conditioned policy that predicts all active clients in parallel."""

    def __init__(self, *args, **kwargs):
        if kwargs.pop('use_pre_r', False):
            raise ValueError('joint policy does not support pre_r')
        super().__init__(*args, use_pre_r=False, **kwargs)
        self.embed_active = nn.Linear(1, self.plm_embed_size).to(self.device)
        self.embed_action_query = nn.Embedding(1, self.plm_embed_size).to(self.device)
        self.modules_except_plm.append(self.embed_active)
        self.modules_except_plm.append(self.embed_action_query)

    def _joint_input_embeddings(
        self,
        states,
        actions,
        returns,
        timesteps,
        active_mask,
        eval_mapping=None,
    ):
        if states.ndim != 4:
            raise ValueError(
                f'states must have shape (batch, time, clients, features), got {tuple(states.shape)}'
            )
        batch_size, sequence_length, num_agents, state_dim = states.shape
        if num_agents != self.num_agents:
            raise ValueError(f'expected {self.num_agents} clients, got {num_agents}')
        if state_dim != self.state_encoder.n_obs:
            raise ValueError(
                f'expected {self.state_encoder.n_obs} state features, got {state_dim}'
            )
        if active_mask.shape != (batch_size, sequence_length, num_agents):
            raise ValueError(
                'active_mask must have shape '
                f'{(batch_size, sequence_length, num_agents)}, got {tuple(active_mask.shape)}'
            )
        if returns.shape != (batch_size, sequence_length):
            raise ValueError(
                f'returns must have shape {(batch_size, sequence_length)}, got {tuple(returns.shape)}'
            )
        if timesteps.shape != (batch_size, sequence_length):
            raise ValueError(
                f'timesteps must have shape {(batch_size, sequence_length)}, '
                f'got {tuple(timesteps.shape)}'
            )
        if actions is not None and actions.shape != (batch_size, sequence_length, num_agents):
            raise ValueError(
                'actions must have shape '
                f'{(batch_size, sequence_length, num_agents)}, got {tuple(actions.shape)}'
            )

        states = states.to(self.device, dtype=torch.float32)
        active_mask = active_mask.to(self.device, dtype=torch.bool)
        returns = returns.to(self.device, dtype=torch.float32)
        timesteps = timesteps.to(self.device, dtype=torch.long)
        time_embeddings = self.embed_timestep(timesteps)

        client_ids = torch.arange(
            num_agents, dtype=torch.float32, device=self.device
        ).view(1, 1, num_agents, 1).expand(batch_size, sequence_length, -1, -1)
        agent_features = client_ids
        if eval_mapping is not None:
            agent_features = client_ids.new_tensor([
                eval_mapping.agent_feature(i) for i in range(num_agents)
            ]).view(1, 1, num_agents, 1)
        agent_embeddings = self.embed_agent_id(agent_features) + time_embeddings.unsqueeze(2)
        active_embeddings = self.embed_active(
            active_mask.to(dtype=torch.float32).unsqueeze(-1)
        ) + time_embeddings.unsqueeze(2)

        state_features = self._encode_states(
            states.reshape(batch_size, sequence_length * num_agents, state_dim),
            client_ids.reshape(batch_size, sequence_length * num_agents),
        )
        feature_projections = (
            self.embed_delay,
            self.embed_throughput,
            self.embed_loss,
            self.embed_jitter,
            self.embed_buffer,
            self.embed_playtime,
            self.embed_action_feat,
            self.embed_band1,
            self.embed_band2,
        )
        state_features = [
            projection(feature).reshape(
                batch_size, sequence_length, num_agents, self.plm_embed_size
            )
            + time_embeddings.unsqueeze(2)
            for feature, projection in zip(state_features, feature_projections)
        ]
        state_embeddings = torch.stack(
            [agent_embeddings, active_embeddings, *state_features],
            dim=3,
        ).reshape(
            batch_size,
            sequence_length,
            num_agents * (2 + len(state_features)),
            self.plm_embed_size,
        )

        query_embeddings = (
            agent_embeddings
            + self.embed_action_query.weight[0].view(1, 1, 1, self.plm_embed_size)
        )
        return_embeddings = self.embed_return(returns.unsqueeze(-1)) + time_embeddings

        token_blocks = [
            return_embeddings.unsqueeze(2),
            state_embeddings,
            query_embeddings,
        ]
        if actions is not None:
            actions = actions.to(self.device, dtype=torch.float32)
            action_values = ((actions + 1) / self.bitrate_levels).unsqueeze(-1)
            action_embeddings = self.embed_action(action_values) + time_embeddings.unsqueeze(2)
            token_blocks.append(action_embeddings)

        tokens_per_step = sum(block.shape[2] for block in token_blocks)
        stacked_inputs = torch.cat(token_blocks, dim=2).reshape(
            batch_size,
            sequence_length * tokens_per_step,
            self.plm_embed_size,
        )
        if (
            self.max_context_tokens is not None
            and stacked_inputs.shape[1] > self.max_context_tokens
        ):
            raise ValueError(
                f'Encoded sequence has {stacked_inputs.shape[1]} tokens, but the PLM '
                f'accepts at most {self.max_context_tokens}. Reduce the context window.'
            )

        return stacked_inputs, tokens_per_step, num_agents * (2 + len(state_features)) + 1

    def forward(self, states, actions, returns, timesteps, active_mask):
        stacked_inputs, tokens_per_step, query_offset = self._joint_input_embeddings(
            states, actions, returns, timesteps, active_mask
        )
        plm_dtype = self._plm_input_dtype(stacked_inputs.dtype)
        stacked_inputs_ln = self.embed_ln(stacked_inputs).to(dtype=plm_dtype)
        attention_mask = torch.ones(
            stacked_inputs_ln.shape[:2],
            dtype=torch.long,
            device=stacked_inputs_ln.device,
        )
        transformer_outputs = self.plm(
            inputs_embeds=stacked_inputs_ln,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            stop_layer_idx=self.which_layer,
        )
        hidden_states = transformer_outputs['last_hidden_state']
        if self.residual:
            hidden_states = hidden_states + stacked_inputs_ln.to(hidden_states.device)

        sequence_length = states.shape[1]
        query_positions = (
            torch.arange(sequence_length, device=hidden_states.device).unsqueeze(1)
            * tokens_per_step
            + query_offset
            + torch.arange(self.num_agents, device=hidden_states.device).unsqueeze(0)
        ).reshape(-1)
        query_states = hidden_states.index_select(1, query_positions)
        query_states = query_states.reshape(
            states.shape[0], sequence_length, self.num_agents, self.plm_embed_size
        ).to(
            device=self.action_head.weight.device,
            dtype=self.action_head.weight.dtype,
        )
        return self._action_logits(query_states, torch.arange(self.num_agents, device=query_states.device))

    def sample_joint(
        self,
        states,
        active_mask,
        target_return,
        timestep,
        forced_actions=None,
        avail_actions=None,
        eval_mapping=None,
    ):
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        if states.ndim == 2:
            states = states.unsqueeze(0)
        if states.shape != (1, self.num_agents, self.state_encoder.n_obs):
            raise ValueError(
                'states must have shape '
                f'({self.num_agents}, {self.state_encoder.n_obs}) or '
                f'(1, {self.num_agents}, {self.state_encoder.n_obs})'
            )

        active_mask = torch.as_tensor(active_mask, dtype=torch.bool, device=self.device)
        if active_mask.shape == (self.num_agents,):
            active_mask = active_mask.unsqueeze(0)
        if active_mask.shape != (1, self.num_agents):
            raise ValueError(
                f'active_mask must have shape ({self.num_agents},), got {tuple(active_mask.shape)}'
            )
        if not active_mask.any():
            raise ValueError('at least one client must be active for a joint decision')

        if avail_actions is not None:
            avail_actions = torch.as_tensor(
                avail_actions, dtype=torch.bool, device=self.action_head.weight.device,
            )
            if avail_actions.shape != (self.num_agents, self.bitrate_levels):
                raise ValueError(
                    f'avail_actions must have shape ({self.num_agents}, {self.bitrate_levels})'
                )

        target_return = torch.as_tensor(
            target_return, dtype=torch.float32, device=self.device
        ).reshape(1, 1)
        if eval_mapping is not None:
            timestep = eval_mapping.timestep_index(timestep)
        timestep = torch.as_tensor(timestep, dtype=torch.long, device=self.device).reshape(1, 1)
        action_inputs, _, query_offset = self._joint_input_embeddings(
            states.unsqueeze(1),
            None,
            target_return,
            timestep,
            active_mask.unsqueeze(1),
            eval_mapping=eval_mapping,
        )

        history = list(self.history_dq)
        if self.max_context_tokens is not None:
            if action_inputs.shape[1] > self.max_context_tokens:
                raise ValueError('the current joint transition exceeds the PLM context limit')
            token_budget = self.max_context_tokens - action_inputs.shape[1]
            kept_history = []
            for transition in reversed(history):
                if transition.shape[1] > token_budget:
                    break
                kept_history.append(transition)
                token_budget -= transition.shape[1]
            history = list(reversed(kept_history))

        stacked_inputs = torch.cat((*history, action_inputs), dim=1)
        plm_dtype = self._plm_input_dtype(stacked_inputs.dtype)
        stacked_inputs_ln = self.embed_ln(stacked_inputs).to(dtype=plm_dtype)
        attention_mask = torch.ones(
            stacked_inputs_ln.shape[:2],
            dtype=torch.long,
            device=stacked_inputs_ln.device,
        )
        transformer_outputs = self.plm(
            inputs_embeds=stacked_inputs_ln,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            stop_layer_idx=self.which_layer,
        )
        hidden_states = transformer_outputs['last_hidden_state']
        if self.residual:
            hidden_states = hidden_states + stacked_inputs_ln.to(hidden_states.device)

        query_positions = (
            torch.arange(self.num_agents, device=hidden_states.device)
            + hidden_states.shape[1]
            - action_inputs.shape[1]
            + query_offset
        )
        query_states = hidden_states.index_select(1, query_positions).to(
            device=self.action_head.weight.device,
            dtype=self.action_head.weight.dtype,
        )
        logits = self._action_logits(
            query_states, torch.arange(self.num_agents, device=query_states.device),
        ).reshape(self.num_agents, self.bitrate_levels)

        forced_actions = forced_actions or {}
        unknown_forced_ids = set(forced_actions).difference(range(self.num_agents))
        if unknown_forced_ids:
            raise ValueError(f'forced action ids are out of range: {sorted(unknown_forced_ids)}')

        actions = np.zeros(self.num_agents, dtype=np.int64)
        for agent_id in range(self.num_agents):
            if not active_mask[0, agent_id]:
                if agent_id in forced_actions:
                    raise ValueError(f'cannot force an action for inactive client {agent_id}')
                continue
            available = avail_actions[agent_id] if avail_actions is not None else None
            actions[agent_id], _ = self._sample(
                logits[agent_id], agent_id, available, forced_actions.get(agent_id),
            )

        action_tensor = torch.as_tensor(
            actions, dtype=torch.float32, device=self.device
        ).view(1, 1, self.num_agents, 1)
        action_values = ((action_tensor + 1) / self.bitrate_levels)
        action_embeddings = self.embed_action(action_values) + self.embed_timestep(timestep).unsqueeze(2)
        complete_transition = torch.cat(
            (action_inputs, action_embeddings.reshape(1, self.num_agents, self.plm_embed_size)),
            dim=1,
        )
        self.history_dq.append(complete_transition.detach())
        return actions
