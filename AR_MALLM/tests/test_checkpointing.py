from types import SimpleNamespace

import pytest
import torch
from peft import get_peft_model_state_dict
from transformers import GPT2Config

from plm_special.models.gpt2 import GPT2Model
from plm_special.models.joint_rl_policy import JointOfflineRLPolicy
from plm_special.models.low_rank import peft_model
from plm_special.models.rl_policy import OfflineRLPolicy
from plm_special.models.state_encoder import UserObsEncoder
from plm_special.generalization import EvaluationMapping
from run_plm import _experiment_name, load_model, save_model


def _policy(max_ep_len, rank=2, **kwargs):
    config = GPT2Config(
        vocab_size=32,
        n_positions=32,
        n_embd=8,
        n_layer=1,
        n_head=2,
    )
    plm = GPT2Model(config)
    if rank > 0:
        plm = peft_model(plm, 'gpt2', rank=rank)
    return OfflineRLPolicy(
        state_feature_dim=2,
        bitrate_levels=16,
        state_encoder=UserObsEncoder(n_obs=24, n_action=16, embed_dim=2),
        plm=plm,
        plm_embed_size=8,
        max_length=1,
        max_ep_len=max_ep_len,
        device='cpu',
        **kwargs,
    )


def _joint_policy(max_ep_len, rank=0):
    config = GPT2Config(
        vocab_size=32,
        n_positions=128,
        n_ctx=128,
        n_embd=8,
        n_layer=1,
        n_head=2,
    )
    plm = GPT2Model(config)
    if rank > 0:
        plm = peft_model(plm, 'gpt2', rank=rank)
    return JointOfflineRLPolicy(
        state_feature_dim=2,
        bitrate_levels=16,
        state_encoder=UserObsEncoder(n_obs=24, n_action=16, embed_dim=2),
        plm=plm,
        plm_embed_size=8,
        max_length=2,
        max_ep_len=max_ep_len,
        device='cpu',
        num_agents=5,
    )


def test_experiment_name_summarizes_training_settings():
    args = SimpleNamespace(
        rank=8,
        w=20,
        gamma=1.0,
        state_feature_dim=256,
        lr=1e-4,
        weight_decay=1e-4,
        warmup_steps=2000,
        num_epochs=10,
        seed=100003,
        target_return_scale=1.0,
        penalty=0.5,
        use_pre_r=1,
    )

    assert _experiment_name(args) == (
        'lora8_w20_g1_sfd256_lr0.0001_wd0.0001_wu2000_ep10_seed100003'
        '_ret1_pen0.5_pre1'
    )

    args.batch_size = 2
    args.joint = True
    assert _experiment_name(args) == (
        'lora8_w20_g1_sfd256_lr0.0001_wd0.0001_wu2000_ep10_seed100003'
        '_ret1_pen0.5_pre1_bs2_joint'
    )


def test_policy_tracks_backbone_dtype_after_cast_and_weight_assignment():
    model = _policy(max_ep_len=3, rank=-1)
    state = torch.zeros(1, 1, 24)
    fp32_weights = {name: weight.clone() for name, weight in model.plm.state_dict().items()}

    action = model.sample(0, 0.0, state, target_return=0.0, timestep=0)
    assert 1 <= action < 16
    assert model._plm_input_dtype(torch.float32) == torch.float32

    model.plm.to(dtype=torch.bfloat16)
    model.clear_dq()

    action = model.sample(0, 0.0, state, target_return=0.0, timestep=0)
    assert 1 <= action < 16
    assert model._plm_input_dtype(torch.float32) == torch.bfloat16

    model.plm.load_state_dict(fp32_weights, assign=True)
    model.clear_dq()

    action = model.sample(0, 0.0, state, target_return=0.0, timestep=0)
    assert 1 <= action < 16
    assert model._plm_input_dtype(torch.float32) == torch.float32


def test_full_checkpoint_saved_after_forward_loads_in_fresh_instance(tmp_path):
    args = SimpleNamespace(rank=-1)
    source = _policy(max_ep_len=3, rank=-1)
    state = torch.zeros(1, 1, 24)
    with torch.no_grad():
        action = source.sample(0, 0.0, state, target_return=0.0, timestep=0)
    assert 1 <= action < 16
    assert '_plm_input_dtype_source' not in source.state_dict()

    with torch.no_grad():
        source.action_head.weight.fill_(0.75)
    save_model(args, source, tmp_path)

    restored = _policy(max_ep_len=3, rank=-1)
    load_model(args, restored, tmp_path)

    assert torch.equal(restored.action_head.weight, source.action_head.weight)
    assert '_plm_input_dtype_source' not in restored.state_dict()


def test_lora_checkpoint_loads_existing_adapter_and_resizes_timestep(tmp_path):
    args = SimpleNamespace(rank=2)
    torch.manual_seed(7)
    source = _policy(max_ep_len=2)
    with torch.no_grad():
        source.action_head.weight.fill_(0.25)
        source.action_head.bias.fill_(-0.5)
        for name, parameter in source.plm.named_parameters():
            if 'lora_' in name:
                parameter.fill_(0.125)

    expected_adapter = {
        key: value.detach().clone()
        for key, value in get_peft_model_state_dict(source.plm).items()
    }
    save_model(args, source, tmp_path)

    torch.manual_seed(7)
    restored = _policy(max_ep_len=5)
    load_model(args, restored, tmp_path)

    assert restored.embed_timestep.num_embeddings == 6
    assert torch.equal(
        restored.embed_timestep.weight[:source.embed_timestep.num_embeddings],
        source.embed_timestep.weight,
    )
    assert torch.equal(restored.action_head.weight, source.action_head.weight)
    assert torch.equal(restored.action_head.bias, source.action_head.bias)
    actual_adapter = get_peft_model_state_dict(restored.plm)
    for key, expected in expected_adapter.items():
        assert torch.equal(actual_adapter[key], expected)


def test_tiny_lora_policy_supports_forward_and_backward():
    model = _policy(max_ep_len=2)
    predictions = model(
        agent_ids=torch.zeros(1, 1, 1),
        pre_rs=torch.zeros(1, 1, 1),
        states=torch.zeros(1, 1, 24),
        actions=torch.zeros(1, 1, 1),
        returns=torch.zeros(1, 1, 1),
        timesteps=torch.zeros(1, 1, dtype=torch.long),
    )

    assert predictions.shape == (1, 1, 16)
    predictions.sum().backward()
    assert any(
        parameter.grad is not None
        for name, parameter in model.plm.named_parameters()
        if 'lora_' in name
    )


def test_full_checkpoint_preserves_larger_runtime_timestep_embedding(tmp_path):
    args = SimpleNamespace(rank=-1)
    source = _policy(max_ep_len=2, rank=-1)
    with torch.no_grad():
        source.action_head.weight.fill_(0.75)
    save_model(args, source, tmp_path)

    restored = _policy(max_ep_len=5, rank=-1)
    load_model(args, restored, tmp_path)

    assert restored.embed_timestep.num_embeddings == 6
    assert torch.equal(
        restored.embed_timestep.weight[:source.embed_timestep.num_embeddings],
        source.embed_timestep.weight,
    )
    assert torch.equal(restored.action_head.weight, source.action_head.weight)


@pytest.mark.parametrize('rank', [2, -1])
def test_frozen_evaluation_rejects_missing_time_embeddings(tmp_path, rank):
    args = SimpleNamespace(rank=rank)
    save_model(args, _policy(max_ep_len=2, rank=rank), tmp_path)
    with pytest.raises(RuntimeError, match='size mismatch'):
        load_model(args, _policy(max_ep_len=5, rank=rank), tmp_path, strict_shapes=True)


def test_serial_generalization_maps_only_embedding_inputs():
    policy = _policy(max_ep_len=89, rank=-1).eval()
    policy.num_agents = 9
    mapping = EvaluationMapping(5, 90, 89, 9, 180, 0.5)
    ids, steps = [], []
    policy.embed_agent_id.register_forward_pre_hook(lambda _module, value: ids.append(value[0].item()))
    policy.embed_timestep.register_forward_pre_hook(lambda _module, value: steps.append(value[0].item()))
    with torch.no_grad():
        for agent_id, timestep in [(0, 0), (5, 100), (8, 179)]:
            assert policy.sample(
                agent_id, 0.0, torch.zeros(1, 1, 24), target_return=0.1,
                timestep=timestep, forced_action=1, eval_mapping=mapping,
            ) == 1
    assert ids == [0, 2.5, 4]
    assert steps == [0, 50, 89]
    assert policy.embed_timestep.num_embeddings == 90


def test_serial_generalization_maps_all_bs_agents_to_training_bs_embedding():
    policy = _policy(max_ep_len=89, rank=-1, num_agents=6, bs_agent_ids=(5,)).eval()
    policy.num_agents = 9  # 7 个评估客户端 + 2 个基站智能体
    # 评估运行时按场景的真实基站编号更新角色, 与 run_plm 中的动态布局一致。
    policy.bs_agent_ids = (7, 8)
    policy.bs_agent_id = 7
    mapping = EvaluationMapping(5, 90, 89, 7, 90, 1.0, train_bs=1, bs_num=2)
    assert [mapping.agent_feature(i) for i in range(7)] == pytest.approx(
        [4 * i / 6 for i in range(7)]
    )
    assert mapping.agent_feature(7) == mapping.agent_feature(8) == 5

    ids = []
    policy.embed_agent_id.register_forward_pre_hook(
        lambda _module, value: ids.append(value[0].item())
    )
    with torch.no_grad():
        for agent_id in (7, 8):
            assert policy.sample(
                agent_id, 0.0, torch.zeros(1, 1, 24), target_return=0.1,
                timestep=0, forced_action=0, eval_mapping=mapping,
            ) == 0
    assert ids == [5, 5]


def test_evaluation_mapping_rejects_bs_agents_without_trained_bs():
    mapping = EvaluationMapping(5, 90, 89, 7, 90, 1.0, train_bs=0)
    with pytest.raises(ValueError, match='base station'):
        mapping.agent_feature(7)
    with pytest.raises(ValueError, match='train_bs'):
        EvaluationMapping(5, 90, 89, 7, 90, 1.0, train_bs=-1)


def test_joint_full_checkpoint_preserves_parallel_action_modules(tmp_path):
    args = SimpleNamespace(rank=-1)
    source = _joint_policy(max_ep_len=2)
    with torch.no_grad():
        source.embed_active.weight.fill_(0.25)
        source.embed_action_query.weight.fill_(-0.5)
        source.action_head.weight.fill_(0.75)
    save_model(args, source, tmp_path)

    restored = _joint_policy(max_ep_len=5)
    load_model(args, restored, tmp_path)

    assert restored.embed_timestep.num_embeddings == 6
    assert torch.equal(restored.embed_active.weight, source.embed_active.weight)
    assert torch.equal(restored.embed_action_query.weight, source.embed_action_query.weight)
    assert torch.equal(restored.action_head.weight, source.action_head.weight)


def test_joint_lora_checkpoint_preserves_parallel_action_modules(tmp_path):
    args = SimpleNamespace(rank=2)
    source = _joint_policy(max_ep_len=2, rank=2)
    with torch.no_grad():
        source.embed_active.weight.fill_(0.25)
        source.embed_action_query.weight.fill_(-0.5)
        source.action_head.weight.fill_(0.75)
        for name, parameter in source.plm.named_parameters():
            if 'lora_' in name:
                parameter.fill_(0.125)
    expected_adapter = {
        key: value.detach().clone()
        for key, value in get_peft_model_state_dict(source.plm).items()
    }
    save_model(args, source, tmp_path)

    restored = _joint_policy(max_ep_len=5, rank=2)
    load_model(args, restored, tmp_path)

    assert restored.embed_timestep.num_embeddings == 6
    assert torch.equal(restored.embed_active.weight, source.embed_active.weight)
    assert torch.equal(restored.embed_action_query.weight, source.embed_action_query.weight)
    assert torch.equal(restored.action_head.weight, source.action_head.weight)
    actual_adapter = get_peft_model_state_dict(restored.plm)
    for key, expected in expected_adapter.items():
        assert torch.equal(actual_adapter[key], expected)
