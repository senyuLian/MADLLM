import numbers
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import deque
from contextlib import contextmanager

from AR_env.BaseStation import BS_ACTION_COUNT
from plm_special.models.state_encoder import BaseStationObsEncoder


def _model_context_limit(plm):
    """Return the PLM token limit when the model exposes one."""
    configs = [getattr(plm, 'config', None)]
    if hasattr(plm, 'get_base_model'):
        configs.append(getattr(plm.get_base_model(), 'config', None))

    for config in configs:
        for name in ('max_position_embeddings', 'n_positions', 'max_seq_len', 'seq_length'):
            value = getattr(config, name, None) if config is not None else None
            if isinstance(value, int) and value > 0:
                return value
    return None


class OfflineRLPolicy(nn.Module):
    def _plm_input_dtype(self, fallback):
        get_base_model = getattr(self.plm, 'get_base_model', None)
        base_model = get_base_model() if callable(get_base_model) else self.plm
        for module in base_model.modules():
            if isinstance(module, nn.Linear):
                return module.weight.dtype
        get_input_embeddings = getattr(base_model, 'get_input_embeddings', None)
        if callable(get_input_embeddings):
            embeddings = get_input_embeddings()
            weight = getattr(embeddings, 'weight', None)
            if weight is not None:
                return weight.dtype
        return next(
            (parameter.dtype for parameter in self.plm.parameters()),
            fallback,
        )

    def __init__(
            self,
            state_feature_dim,
            bitrate_levels,
            state_encoder,
            plm,
            plm_embed_size,
            max_length=None,
            max_ep_len=49, 
            device='cuda' if torch.cuda.is_available() else 'cpu',
            device_out=None,
            residual=False, 
            which_layer=-1,  # for early stopping: specify which layer to stop
            use_pre_r=True,
            num_agents=5,
            bs_agent_id=None,
            bs_agent_ids=None,
            eval_greedy=False,
            **kwargs
    ):
        super().__init__()

        if device_out is None:
            device_out = device
        if num_agents <= 0:
            raise ValueError('num_agents must be positive')
        if max_length is not None and max_length <= 0:
            raise ValueError('max_length must be positive when provided')
        if bs_agent_ids is None:
            bs_ids = () if bs_agent_id is None else (bs_agent_id,)
        else:
            if isinstance(bs_agent_ids, (str, bytes, numbers.Integral)):
                raise ValueError('bs_agent_ids must be an iterable of policy agent ids')
            bs_ids = tuple(bs_agent_ids)
        validated = []
        for agent_id in bs_ids:
            if (
                isinstance(agent_id, bool)
                or not isinstance(agent_id, numbers.Integral)
                or not 0 <= int(agent_id) < num_agents
            ):
                raise ValueError('bs_agent_id must be a valid policy agent id')
            validated.append(int(agent_id))
        if len(set(validated)) != len(validated):
            raise ValueError('bs_agent_ids must be unique')
        if validated and bitrate_levels != BS_ACTION_COUNT + 1:
            raise ValueError('the base station policy requires a 16-class action space')
        bs_ids = tuple(sorted(validated))

        self.num_agents = num_agents
        self.bs_agent_ids = bs_ids
        # 兼容单基站属性/调用方
        self.bs_agent_id = bs_ids[0] if bs_ids else None
        self._eval_generators = None
        self.eval_greedy = eval_greedy
        self.max_ep_len = max_ep_len
        self.bitrate_levels = bitrate_levels
        self.max_length = max_length

        self.plm = plm
        self.plm_embed_size = plm_embed_size
        self.max_context_tokens = _model_context_limit(plm)
        self.use_pre_r = use_pre_r

        # =========== multimodal encoder (start) ===========
        self.state_encoder = state_encoder  # Now this is UserObsEncoder
        self.state_feature_dim = state_feature_dim
        
        # Initialize embeddings for different observation features
        self.embed_timestep = nn.Embedding(max_ep_len + 1, plm_embed_size).to(device)
        self.embed_agent_id = nn.Linear(1, plm_embed_size).to(device)
        self.embed_pre_r = nn.Linear(1, plm_embed_size).to(device) if use_pre_r else None
        self.embed_return = nn.Linear(1, plm_embed_size).to(device)
        self.embed_action = nn.Linear(1, plm_embed_size).to(device)

        # 修改嵌入层定义，将输入维度从1改为state_feature_dim
        self.embed_delay = nn.Linear(state_feature_dim, plm_embed_size).to(device)       # obs1 
        self.embed_throughput = nn.Linear(state_feature_dim, plm_embed_size).to(device)  # obs2 
        self.embed_loss = nn.Linear(state_feature_dim, plm_embed_size).to(device)        # obs3 
        self.embed_jitter = nn.Linear(state_feature_dim, plm_embed_size).to(device)      # obs4 
        self.embed_buffer = nn.Linear(state_feature_dim, plm_embed_size).to(device)      # obs5 
        self.embed_playtime = nn.Linear(state_feature_dim, plm_embed_size).to(device)    # obs6 
        self.embed_action_feat = nn.Linear(state_feature_dim, plm_embed_size).to(device) # 动作特征
        self.embed_band1 = nn.Linear(state_feature_dim, plm_embed_size).to(device)      # 带宽1
        self.embed_band2 = nn.Linear(state_feature_dim, plm_embed_size).to(device)       # 带宽2

        self.embed_ln = nn.LayerNorm(plm_embed_size).to(device) #层归一化
        # =========== multimodal encoder (end) ===========
    
        self.action_head = nn.Linear(plm_embed_size, bitrate_levels).to(device_out)
        self.bs_state_encoder = None
        self.bs_action_head = None
        if bs_ids:
            self.bs_state_encoder = BaseStationObsEncoder(
                n_obs=state_encoder.n_obs, n_action=bitrate_levels, embed_dim=state_feature_dim,
            ).to(device)
            self.bs_action_head = nn.Linear(plm_embed_size, bitrate_levels).to(device_out)

        self.device = device
        self.device_out = device_out

        # Evaluation must use the same globally interleaved multi-agent
        # history as training. Each deque item is one complete transition.
        self.history_dq = deque(maxlen=max_length)

        self.residual = residual
        self.which_layer = which_layer

        module_list = [
            self.embed_agent_id,
            self.embed_pre_r,
            self.state_encoder,
            self.embed_timestep,
            self.embed_return,
            self.embed_action,
            self.embed_ln,
            self.embed_delay,
            self.embed_throughput,
            self.embed_loss,
            self.embed_jitter,
            self.embed_buffer,
            self.embed_playtime,
            self.embed_action_feat,
            self.embed_band1,
            self.embed_band2,
            self.action_head,
            self.bs_state_encoder,
            self.bs_action_head,
        ]
        self.modules_except_plm = nn.ModuleList([m for m in module_list if m is not None])

    def _bs_mask(self, agent_ids, device):
        agent_ids = torch.as_tensor(agent_ids, device=device)
        if not self.bs_agent_ids:
            return torch.zeros_like(agent_ids, dtype=torch.bool)
        bs_ids = torch.as_tensor(self.bs_agent_ids, dtype=torch.long, device=device)
        return torch.isin(agent_ids.to(dtype=torch.long), bs_ids)

    def _encode_states(self, states, agent_ids):
        user_features = self.state_encoder(states)
        if self.bs_state_encoder is None:
            return user_features

        is_bs = self._bs_mask(agent_ids, states.device).unsqueeze(-1)
        return tuple(
            torch.where(is_bs, bs_feature, user_feature)
            for bs_feature, user_feature in zip(self.bs_state_encoder(states), user_features)
        )

    def _legal_actions(self, agent_ids, device):
        actions = torch.arange(self.bitrate_levels, device=device)
        if not self.bs_agent_ids:
            return actions > 0
        is_bs = self._bs_mask(agent_ids, device).unsqueeze(-1)
        return torch.where(is_bs, actions < BS_ACTION_COUNT, actions > 0)

    def _action_logits(self, hidden_states, agent_ids):
        user_logits = self.action_head(hidden_states)
        if self.bs_action_head is None:
            return user_logits

        agent_ids = torch.as_tensor(agent_ids, device=user_logits.device)
        is_bs = self._bs_mask(agent_ids, user_logits.device).unsqueeze(-1)
        logits = torch.where(is_bs, self.bs_action_head(hidden_states), user_logits)
        return logits.masked_fill(~self._legal_actions(agent_ids, logits.device), -torch.inf)

    def forward(self, agent_ids, pre_rs, states, actions, returns, timesteps, attention_mask=None):


        assert actions.shape[0] == 1, 'batch size should be 1 to avoid CUDA memory exceed'

        # Step 1: process actions, returns and timesteps
        agent_ids = agent_ids.to(self.device)
        if self.use_pre_r:
            pre_rs = pre_rs.to(self.device)
        actions = actions.to(self.device)
        returns = returns.to(self.device)
        timesteps = timesteps.to(self.device)

        # Keep the (batch, sequence, embedding) dimensions even for a one-step
        # sequence. A bare squeeze() collapses valid dimensions when length == 1.
        time_embeddings = self.embed_timestep(timesteps.long())
        agent_id_embeddings = self.embed_agent_id(agent_ids) + time_embeddings
        action_embeddings = self.embed_action(actions) + time_embeddings
        returns_embeddings = self.embed_return(returns) + time_embeddings
        if self.use_pre_r:
            pre_r_embeddings = self.embed_pre_r(pre_rs) + time_embeddings

        # Step 2: process states using UserObsEncoder
        states = states.to(self.device)
        # state_encoder returns 9 features (features1-6, action_feat, band1, band2)
        state_features = self._encode_states(states, agent_ids.squeeze(-1))
        
        # Embed each feature separately and add time embeddings
        delay_emb = self.embed_delay(state_features[0]) + time_embeddings
        throughput_emb = self.embed_throughput(state_features[1]) + time_embeddings
        loss_emb = self.embed_loss(state_features[2]) + time_embeddings
        jitter_emb = self.embed_jitter(state_features[3]) + time_embeddings
        buffer_emb = self.embed_buffer(state_features[4]) + time_embeddings
        playtime_emb = self.embed_playtime(state_features[5]) + time_embeddings
        action_feat_emb = self.embed_action_feat(state_features[6]) + time_embeddings
        band1_emb = self.embed_band1(state_features[7]) + time_embeddings
        band2_emb = self.embed_band2(state_features[8]) + time_embeddings
        
        

        # Step 3: stack each transition's typed feature tokens. plm_embed_size is
        # the hidden width, not the context length, so it must never be used to
        # truncate the token sequence.
        feature_blocks = [returns_embeddings, agent_id_embeddings]
        if self.use_pre_r:
            feature_blocks.append(pre_r_embeddings)
        feature_blocks.extend([
            delay_emb,
            throughput_emb,
            loss_emb,
            jitter_emb,
            buffer_emb,
            playtime_emb,
            action_feat_emb,
            band1_emb,
            band2_emb,
            action_embeddings,
        ])
        num_feature_blocks = len(feature_blocks)
        batch_size, sequence_length = returns_embeddings.shape[:2]
        stacked_inputs = torch.stack(feature_blocks, dim=2).reshape(
            batch_size,
            sequence_length * num_feature_blocks,
            self.plm_embed_size,
        )
        if self.max_context_tokens is not None and stacked_inputs.shape[1] > self.max_context_tokens:
            raise ValueError(
                f'Encoded sequence has {stacked_inputs.shape[1]} tokens, but the PLM '
                f'accepts at most {self.max_context_tokens}. Reduce the context window.'
            )
        plm_dtype = self._plm_input_dtype(stacked_inputs.dtype)
        stacked_inputs_ln = self.embed_ln(stacked_inputs).to(dtype=plm_dtype)

        # Step 4: feed to PLM
        if attention_mask is None:
            attention_mask = torch.ones(
                (stacked_inputs_ln.shape[0], stacked_inputs_ln.shape[1]),
                dtype=torch.long,
                device=stacked_inputs_ln.device,
            )
        else:
            attention_mask = attention_mask.to(stacked_inputs_ln.device)
            if attention_mask.shape[1] == sequence_length:
                attention_mask = attention_mask.repeat_interleave(num_feature_blocks, dim=1)
            elif attention_mask.shape[1] != stacked_inputs_ln.shape[1]:
                raise ValueError('attention_mask must cover transitions or encoded feature tokens')

        transformer_outputs = self.plm(
            inputs_embeds=stacked_inputs_ln,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            stop_layer_idx=self.which_layer,
        )
        logits = transformer_outputs['last_hidden_state']
        if self.residual:
            logits = logits + stacked_inputs_ln.to(logits.device)

        # Step 5: predict actions
        action_embed_positions = torch.arange(
            num_feature_blocks - 2,
            stacked_inputs_ln.shape[1],
            num_feature_blocks,
            device=logits.device,
        )
        logits_used = logits.index_select(1, action_embed_positions)
        logits_used = logits_used.to(
            device=self.action_head.weight.device,
            dtype=self.action_head.weight.dtype,
        )
        action_pred = self._action_logits(logits_used, agent_ids.squeeze(-1))

        return action_pred

    def sample(
        self,
        agent_id,
        pre_r,
        state,
        target_return,
        timestep,
        forced_action=None,
        avail_actions=None,
        eval_mapping=None,
        **kwargs,
    ):

        # 确保agent_id在有效范围内
        if agent_id < 0 or agent_id >= self.num_agents:
            raise ValueError(f"agent_id must be between 0 and {self.num_agents-1}, got {agent_id}")

        # Only the embedding inputs are mapped. Masks and heads use the real agent ID.
        agent_feature = agent_id
        if eval_mapping is not None:
            agent_feature = eval_mapping.agent_feature(agent_id)
            timestep = eval_mapping.timestep_index(timestep)

        # Step 1: process target return and timestep
        target_return = torch.as_tensor(target_return, dtype=torch.float32, device=self.device).reshape(1, 1, 1)
        timestep = torch.as_tensor(timestep, dtype=torch.long, device=self.device).reshape(1, 1)

        return_embeddings = self.embed_return(target_return)
        time_embeddings = self.embed_timestep(timestep)
        return_embeddings = return_embeddings + time_embeddings

        # Step 2: process state using UserObsEncoder
        state = state.to(self.device)
        state_features = self._encode_states(state, agent_id)

        # Embed each feature separately and add time embeddings
        agent_id_tensor = torch.as_tensor([agent_feature], dtype=torch.float32, device=self.device).reshape(1, 1, 1)
        agent_id_embeddings = self.embed_agent_id(agent_id_tensor) + time_embeddings
        if self.use_pre_r:
            pre_r_tensor = torch.as_tensor([pre_r], dtype=torch.float32, device=self.device).reshape(1, 1, 1)
            pre_r_embeddings = self.embed_pre_r(pre_r_tensor) + time_embeddings

        delay_emb = self.embed_delay(state_features[0]) + time_embeddings
        throughput_emb = self.embed_throughput(state_features[1]) + time_embeddings
        loss_emb = self.embed_loss(state_features[2]) + time_embeddings
        jitter_emb = self.embed_jitter(state_features[3]) + time_embeddings
        buffer_emb = self.embed_buffer(state_features[4]) + time_embeddings
        playtime_emb = self.embed_playtime(state_features[5]) + time_embeddings
        action_feat_emb = self.embed_action_feat(state_features[6]) + time_embeddings
        band1_emb = self.embed_band1(state_features[7]) + time_embeddings
        band2_emb = self.embed_band2(state_features[8]) + time_embeddings
        # Concatenate all state embeddings
        state_embeddings = torch.cat([
            delay_emb, throughput_emb, loss_emb, jitter_emb, 
            buffer_emb, playtime_emb, action_feat_emb, 
            band1_emb, band2_emb
        ], dim=1)

        # Step 3: append the current, action-free transition to complete
        # historical transitions. Earlier agents chosen at the same global
        # timestep are intentionally visible to later agents.
        current_feature_blocks = [return_embeddings, agent_id_embeddings]
        if self.use_pre_r:
            current_feature_blocks.append(pre_r_embeddings)
        current_feature_blocks.append(state_embeddings)
        current_inputs = torch.cat(tuple(current_feature_blocks), dim=1)

        history = list(self.history_dq)
        if self.max_context_tokens is not None:
            if current_inputs.shape[1] > self.max_context_tokens:
                raise ValueError('The current transition alone exceeds the PLM context limit')
            token_budget = self.max_context_tokens - current_inputs.shape[1]
            kept_history = []
            for transition in reversed(history):
                if transition.shape[1] > token_budget:
                    break
                kept_history.append(transition)
                token_budget -= transition.shape[1]
            history = list(reversed(kept_history))

        stacked_inputs = torch.cat((*history, current_inputs), dim=1)
        plm_dtype = self._plm_input_dtype(stacked_inputs.dtype)
        stacked_inputs_ln = self.embed_ln(stacked_inputs).to(dtype=plm_dtype)

        attention_mask = torch.ones((stacked_inputs_ln.shape[0], stacked_inputs_ln.shape[1]), 
                                dtype=torch.long, device=stacked_inputs_ln.device)

        transformer_outputs = self.plm(
            inputs_embeds=stacked_inputs_ln,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            stop_layer_idx=self.which_layer,
        )
        logits = transformer_outputs['last_hidden_state']
        if self.residual:
            logits = logits + stacked_inputs_ln.to(logits.device)

        # Step 4: predict the bitrate for next chunk
        logits_used = logits[:, -1:]
        logits_used = logits_used.to(
            device=self.action_head.weight.device,
            dtype=self.action_head.weight.dtype,
        )
        action_pred = self._action_logits(logits_used, agent_id)
        bitrate, _ = self._sample(action_pred, agent_id, avail_actions, forced_action)

        # compute action embeddings 
        action_tensor = torch.zeros(1, 1, 1, dtype=torch.float32, device=self.device)
        action_tensor[..., 0] = (bitrate + 1) / self.bitrate_levels
        action_embeddings = self.embed_action(action_tensor) + time_embeddings
        
        transition_blocks = [return_embeddings, agent_id_embeddings]
        if self.use_pre_r:
            transition_blocks.append(pre_r_embeddings)
        transition_blocks.extend([state_embeddings, action_embeddings])
        self.history_dq.append(torch.cat(transition_blocks, dim=1).detach())

        return bitrate
    
    def clear_dq(self):
        self.history_dq.clear()

    @contextmanager
    def evaluation_action_streams(self, seed):
        """Use the HCOMA evaluation seeds for the two roles, scoped to one episode."""
        mask = (1 << 63) - 1
        previous = self._eval_generators
        self._eval_generators = (
            torch.Generator(device='cpu').manual_seed(int(seed) & mask),
            torch.Generator(device='cpu').manual_seed((int(seed) ^ 0x5DEECE66D) & mask),
        )
        try:
            yield
        finally:
            self._eval_generators = previous

    def _sample(self, logits, agent_id=-1, avail_actions=None, forced_action=None):
        flat_logits = logits.detach().reshape(-1).float()
        mask = self._legal_actions(agent_id, flat_logits.device)
        if avail_actions is not None:
            available = torch.as_tensor(avail_actions, device=flat_logits.device, dtype=torch.bool)
            if available.shape != mask.shape:
                raise ValueError(f'avail_actions for agent {agent_id} must have shape {tuple(mask.shape)}')
            mask = mask & available
        if forced_action is not None:
            action = int(forced_action)
            if action != forced_action or not 0 <= action < self.bitrate_levels or not mask[action]:
                raise ValueError(f'forced_action {forced_action} is unavailable for agent {agent_id}')
            return action, 0.0

        valid_actions = mask.nonzero(as_tuple=True)[0]
        if valid_actions.numel() == 0:
            raise ValueError(f'no action is available for active agent {agent_id}')
        if self.eval_greedy and not self.training:
            best = flat_logits[valid_actions].argmax()
            return int(valid_actions[best]), 0.0

        if self._eval_generators is not None:
            client_generator, bs_generator = self._eval_generators
            generator = bs_generator if agent_id in self.bs_agent_ids else client_generator
            probabilities = F.softmax(flat_logits.masked_fill(~mask, -torch.inf), dim=-1).cpu()
            action = torch.multinomial(probabilities, 1, replacement=True, generator=generator).item()
            return action, probabilities[action].log().item()

        probabilities = F.softmax(flat_logits[valid_actions], dim=-1).cpu().numpy()
        index = random.choices(range(probabilities.size), weights=probabilities)[0]
        return int(valid_actions[index]), np.log(probabilities[index])
