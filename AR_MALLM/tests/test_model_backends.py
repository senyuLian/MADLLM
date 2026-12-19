import pytest
import torch
from transformers import (
    GPT2Config, LlamaConfig, MinistralConfig, MistralConfig, OPTConfig, Qwen3Config, T5Config,
)

from plm_special.models.gpt2 import GPT2Model
from plm_special.models.llama import LlamaModel
from plm_special.models.mistral import MistralModel
from plm_special.models.ministral import MinistralModel
from plm_special.models.qwen3 import Qwen3Model
from plm_special.models.low_rank import peft_model
from plm_special.models.opt import OPTModel
from plm_special.models.t5 import T5Model
from plm_special.utils.plm_utils import (
    _resolve_model_class, create_device_map_for_llama, load_plm,
)


BACKENDS = [
    (
        'gpt2',
        GPT2Model,
        GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=2, n_head=2),
    ),
    (
        'llama',
        LlamaModel,
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        ),
    ),
    (
        'mistral',
        MistralModel,
        MistralConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        ),
    ),
    (
        'ministral',
        MinistralModel,
        MinistralConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=32,
        ),
    ),
    (
        'qwen3',
        Qwen3Model,
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=32,
        ),
    ),
    (
        'opt',
        OPTModel,
        OPTConfig(
            vocab_size=32,
            hidden_size=16,
            ffn_dim=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=32,
            word_embed_proj_dim=16,
        ),
    ),
    (
        't5-lm',
        T5Model,
        T5Config(vocab_size=32, d_model=16, d_ff=32, num_layers=1, num_heads=2, d_kv=8),
    ),
]


@pytest.mark.parametrize('_name,model_class,config', BACKENDS, ids=[item[0] for item in BACKENDS])
def test_supported_backend_forward(_name, model_class, config):
    model = model_class(config)
    output = model(
        inputs_embeds=torch.zeros(1, 4, 16),
        attention_mask=torch.ones(1, 4),
        use_cache=False,
        output_hidden_states=True,
        stop_layer_idx=-1,
    )

    assert output.last_hidden_state.shape == (1, 4, 16)


@pytest.mark.parametrize(
    'model_class,config',
    [(item[1], item[2]) for item in BACKENDS[1:5]],
    ids=[item[0] for item in BACKENDS[1:5]],
)
def test_decoder_backends_support_early_exit(model_class, config):
    model = model_class(config)
    output = model(
        inputs_embeds=torch.zeros(1, 4, 16),
        attention_mask=torch.ones(1, 4),
        use_cache=False,
        stop_layer_idx=0,
    )

    assert output.last_hidden_state.shape == (1, 4, 16)


@pytest.mark.parametrize('name,model_class,config', BACKENDS, ids=[item[0] for item in BACKENDS])
def test_supported_backend_lora_backward(name, model_class, config):
    model = peft_model(model_class(config), name, rank=2)
    embeddings = torch.zeros(1, 4, 16, requires_grad=True)
    output = model(
        inputs_embeds=embeddings,
        attention_mask=torch.ones(1, 4),
        use_cache=False,
        stop_layer_idx=-1,
    )
    output.last_hidden_state.sum().backward()

    assert any(
        parameter.grad is not None
        for parameter_name, parameter in model.named_parameters()
        if 'lora_' in parameter_name
    )


@pytest.mark.parametrize(
    'name,model_class,config',
    [item for item in BACKENDS if item[0] in ('llama', 'qwen3')],
    ids=['llama', 'qwen3'],
)
def test_decoder_lora_preserves_bfloat16_base_dtype(name, model_class, config):
    model = model_class(config).to(dtype=torch.bfloat16)
    model = peft_model(model, name, rank=2)
    embeddings = torch.zeros(1, 4, 16, dtype=torch.bfloat16, requires_grad=True)

    output = model(
        inputs_embeds=embeddings,
        attention_mask=torch.ones(1, 4),
        use_cache=False,
        stop_layer_idx=-1,
    )
    output.last_hidden_state.float().sum().backward()

    assert output.last_hidden_state.dtype == torch.bfloat16
    assert any(
        parameter.grad is not None
        for parameter_name, parameter in model.named_parameters()
        if 'lora_' in parameter_name
    )


def test_gpt2_checkpoint_load_preserves_dtype_with_device_options(tmp_path):
    config = GPT2Config(vocab_size=2, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    GPT2Model(config).to(dtype=torch.bfloat16).save_pretrained(tmp_path)
    (tmp_path / 'vocab.json').write_text('{"<|endoftext|>": 0, "<pad>": 1}', encoding='utf-8')
    (tmp_path / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
    (tmp_path / 'tokenizer_config.json').write_text('{"pad_token": "<pad>"}', encoding='utf-8')

    model, _, _, _ = load_plm(
        'gpt2',
        tmp_path,
        device_input_side='cpu',
        device_output_side='cpu',
        device_middle_side=None,
    )

    assert model.get_input_embeddings().weight.dtype == torch.bfloat16


def test_mistral_type_dispatches_ministral_checkpoints(tmp_path):
    MinistralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    ).save_pretrained(tmp_path)

    resolved = _resolve_model_class('mistral', str(tmp_path))

    assert resolved.model is MinistralModel


def test_llama_device_map_uses_configured_layer_count():
    device_map = create_device_map_for_llama('cuda:0', 'cuda:1', num_hidden_layers=28)
    layer_keys = [key for key in device_map if key.startswith('layers.')]

    assert len(layer_keys) == 28
    assert 'layers.27' in device_map
    assert 'layers.28' not in device_map
    assert device_map['embed_tokens'] == 'cuda:0'
    assert device_map['layers.0'] == 'cuda:0'
    assert device_map['layers.27'] == 'cuda:1'
    assert device_map['norm'] == 'cuda:1'

    three_device_map = create_device_map_for_llama(
        'cuda:0', 'cuda:2', device_middle_side='cuda:1', num_hidden_layers=30,
    )
    assert len([key for key in three_device_map if key.startswith('layers.')]) == 30
    assert three_device_map['layers.29'] == 'cuda:2'
    assert {three_device_map[f'layers.{i}'] for i in range(30)} == {
        'cuda:0', 'cuda:1', 'cuda:2',
    }
