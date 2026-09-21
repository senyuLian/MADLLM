import pytest
import torch
from transformers import GPT2Config, LlamaConfig, MistralConfig, OPTConfig, T5Config

from plm_special.models.gpt2 import GPT2Model
from plm_special.models.llama import LlamaModel
from plm_special.models.mistral import MistralModel
from plm_special.models.low_rank import peft_model
from plm_special.models.opt import OPTModel
from plm_special.models.t5 import T5Model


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
    [(item[1], item[2]) for item in BACKENDS[:4]],
    ids=[item[0] for item in BACKENDS[:4]],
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
