"""Unified Hugging Face model/tokenizer loading for MADLLM backends.

The registry originated from OpenPrompt, but policy training does not require
OpenPrompt tokenizer wrappers.
"""

import gc
import math
import logging
import types
from pathlib import Path
from typing import Any, List, Optional
from collections import namedtuple
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers import BertConfig, BertTokenizer, BertLMHeadModel,\
                         RobertaConfig, RobertaTokenizer, RobertaForCausalLM, \
                         AlbertTokenizer, AlbertConfig, AlbertForMaskedLM, \
                         T5Config, T5Tokenizer, T5ForConditionalGeneration, \
                         OpenAIGPTTokenizer, OpenAIGPTLMHeadModel, OpenAIGPTConfig, \
                         GPT2Config, GPT2Tokenizer, \
                         OPTConfig, \
                         ElectraConfig, ElectraForMaskedLM, ElectraTokenizer, \
                         GPTJConfig, GPTJForCausalLM, \
                         LlamaConfig, LlamaTokenizer, LlamaTokenizerFast, \
                         MistralConfig, MinistralConfig, Qwen3Config, Qwen2Tokenizer, \
                         AutoConfig, AutoModel, AutoTokenizer

from plm_special.models.gpt2 import GPT2Model
from plm_special.models.llama import LlamaModel, _layers_to_run
from plm_special.models.mistral import MistralModel
from plm_special.models.ministral import MinistralModel
from plm_special.models.qwen3 import Qwen3Model
from plm_special.models.opt import OPTModel
from plm_special.models.t5 import T5Model

logger = logging.getLogger(__name__)
                        
ModelClass = namedtuple("ModelClass", ('config', 'tokenizer', 'model','wrapper'))

_MODEL_CLASSES = {
    'bert': ModelClass(**{
        'config': BertConfig,
        'tokenizer': BertTokenizer,
        'model':BertLMHeadModel,
        'wrapper': None,
    }),
    'roberta': ModelClass(**{
        'config': RobertaConfig,
        'tokenizer': RobertaTokenizer,
        'model': RobertaForCausalLM,
        'wrapper': None
    }),
    'albert': ModelClass(**{
        'config': AlbertConfig,
        'tokenizer': AlbertTokenizer,
        'model': AlbertForMaskedLM,
        'wrapper': None
    }),
    'gpt': ModelClass(**{
        'config': OpenAIGPTConfig,
        'tokenizer': OpenAIGPTTokenizer,
        'model': OpenAIGPTLMHeadModel,
        'wrapper': None
    }),
    'gpt2': ModelClass(**{
        'config': GPT2Config,
        'tokenizer': GPT2Tokenizer,
        'model': GPT2Model,
        'wrapper': None
    }),
    't5':ModelClass(**{
        'config': T5Config,
        'tokenizer': T5Tokenizer,
        'model': T5ForConditionalGeneration,
        'wrapper': None
    }),
    't5-lm':ModelClass(**{
        'config': T5Config,
        'tokenizer': T5Tokenizer,
        'model': T5Model,
        'wrapper': None,
    }),
    'opt': ModelClass(**{
        'config': OPTConfig,
        'tokenizer': GPT2Tokenizer,
        'model': OPTModel,
        'wrapper': None,
    }),
    'electra': ModelClass(**{
        'config': ElectraConfig,
        'tokenizer': ElectraTokenizer,
        'model': ElectraForMaskedLM,
        'wrapper': None,
    }),
    "gptj": ModelClass(**{
        "config": GPTJConfig, 
        "tokenizer": GPT2Tokenizer, 
        "model": GPTJForCausalLM,
        "wrapper": None
    }),
    "llama": ModelClass(**{
        "config": LlamaConfig,
        "tokenizer": LlamaTokenizer,
        "model": LlamaModel,
        "wrapper": None
    }),
    "mistral": ModelClass(**{
        "config": MistralConfig,
        "tokenizer": AutoTokenizer,
        "model": MistralModel,
        "wrapper": None
    }),
    "ministral": ModelClass(**{
        "config": MinistralConfig,
        "tokenizer": AutoTokenizer,
        "model": MinistralModel,
        "wrapper": None
    }),
    "qwen3": ModelClass(**{
        "config": Qwen3Config,
        "tokenizer": Qwen2Tokenizer,
        "model": Qwen3Model,
        "wrapper": None
    }),
}


def get_model_class(plm_type: str):
    return _MODEL_CLASSES[plm_type]


def _mistral_class_from_config(model_name: str, auto_config):
    model_type = auto_config.model_type
    if model_type == 'mistral':
        return get_model_class(plm_type=model_name)
    if model_type in _MODEL_CLASSES:
        return _MODEL_CLASSES[model_type]
    raise ValueError(
        f'unsupported Mistral architecture {model_type!r}; '
        'expected a text-only mistral/ministral checkpoint'
    )


def _resolve_model_class(model_name: str, model_path: str):
    """Select the backend matching the checkpoint's actual ``model_type``.

    Mistral checkpoints may use either the ``mistral`` or ``ministral``
    architecture while sharing the ``--plm-type mistral`` command-line family.
    """
    model_class = get_model_class(plm_type=model_name)
    if model_name != 'mistral':
        return model_class
    auto_config = AutoConfig.from_pretrained(model_path)
    return _mistral_class_from_config(model_name, auto_config)


def _load_tokenizer(tokenizer_class, model_path: str):
    try:
        return tokenizer_class.from_pretrained(model_path)
    except Exception as first_error:
        # Newer Mistral checkpoints may rely on a tokenizer class that is only
        # resolvable through AutoTokenizer, and some releases require optional
        # mistral-common dependencies. PreTrainedTokenizerFast can read the
        # bundled tokenizer.json directly as a last resort.
        try:
            return AutoTokenizer.from_pretrained(model_path)
        except Exception:
            tokenizer_file = Path(model_path) / 'tokenizer.json'
            if tokenizer_file.is_file():
                from transformers import PreTrainedTokenizerFast
                try:
                    return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file))
                except Exception:
                    pass
            raise first_error


def _extract_text_backbone(model):
    get_decoder = getattr(model, 'get_decoder', None)
    if callable(get_decoder):
        try:
            decoder = get_decoder()
        except Exception:
            decoder = None
        if decoder is not None and hasattr(decoder, 'layers'):
            return decoder
    inner = getattr(model, 'model', None)
    candidates = (
        getattr(model, 'language_model', None),
        getattr(inner, 'language_model', None),
        getattr(getattr(inner, 'language_model', None), 'model', None),
    )
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, 'layers'):
            return candidate
    raise ValueError(
        f'cannot locate the text backbone in {type(model).__name__}; '
        'expected a language_model decoder with transformer layers'
    )


def _enable_early_exit(backbone):
    original_forward = backbone.forward

    def forward(*args, stop_layer_idx=-1, **kwargs):
        layer_count = len(backbone.layers)
        layers_to_run = _layers_to_run(layer_count, stop_layer_idx)
        kwargs['use_cache'] = False
        if layers_to_run == layer_count:
            return original_forward(*args, **kwargs)
        original_layer_count = backbone.config.num_hidden_layers
        backbone.config.num_hidden_layers = layers_to_run
        try:
            return original_forward(*args, **kwargs)
        finally:
            backbone.config.num_hidden_layers = original_layer_count

    backbone.forward = types.MethodType(forward, backbone)
    return backbone


def _load_mistral3_text_backbone(model_path: str, outer_config, **kwargs):
    """Load the text backbone of a multimodal Mistral3 checkpoint.

    Mistral3 checkpoints wrap the text model under ``language_model`` together
    with a Pixtral vision tower. Training only needs the text decoder, so the
    wrapper is discarded after extracting the backbone.
    """
    if 'torch_dtype' not in kwargs and 'dtype' not in kwargs:
        dtype_kwargs = (
            _checkpoint_dtype_kwargs(outer_config)
            or _checkpoint_dtype_kwargs(outer_config.text_config)
        )
        kwargs.update(dtype_kwargs)
    full_model = AutoModel.from_pretrained(model_path, config=outer_config, **kwargs)
    backbone = _extract_text_backbone(full_model)
    if backbone is not full_model:
        del full_model
        gc.collect()
    _enable_early_exit(backbone)
    return backbone, backbone.config


def _checkpoint_dtype_kwargs(model_config):
    checkpoint_dtype = getattr(model_config, 'dtype', None)
    if checkpoint_dtype is None:
        return {}
    return {'dtype': checkpoint_dtype}


def create_device_map_for_llama(
    device_input_side: str,
    device_output_side: str,
    device_middle_side: str = None,
    num_hidden_layers: int = 32,
):
    """
    Create device map for a Llama model, splitting its layers evenly across
    two or three devices.
    :param device_input_side: Device for embedding/input-side layers (e.g. 'cuda:0').
    :param device_output_side: Device for norm/output-side layers (e.g. 'cuda:1').
    :param device_middle_side: Optional device for middle layers (e.g. 'cuda:2').
    :param num_hidden_layers: Number of transformer blocks from the model config.
    """
    if not isinstance(num_hidden_layers, int) or num_hidden_layers <= 0:
        raise ValueError(f'num_hidden_layers must be a positive integer, got {num_hidden_layers}')
    device_map = {
        'embed_tokens': device_input_side
    }
    if device_middle_side is None:
        device_list = [device_input_side, device_output_side]
    else:
        device_list = [device_input_side, device_middle_side, device_output_side]
    layers_per_device = math.ceil(num_hidden_layers / len(device_list))
    for i in range(num_hidden_layers):
        device_map[f'layers.{i}'] = device_list[i // layers_per_device]
    device_map['norm'] = device_output_side
    return device_map


def load_plm(model_name, model_path, specials_to_add = None, **kwargs):
    r"""A plm loader using a global config.
    It will load the model, tokenizer, and config simulatenously.

    Args:
        model_name: Registry key such as ``gpt2`` or ``llama``.
        model_path: Local Hugging Face model directory.

    Returns:
        :obj:`PreTrainedModel`: The pretrained model.
        :obj:`tokenizer`: The pretrained tokenizer.
        :obj:`model_config`: The config of the pretrained model.
        :obj:`wrapper`: The wrapper class of this plm.
    """
    device_input_side = kwargs.pop('device_input_side', None)
    device_output_side = kwargs.pop('device_output_side', None)
    device_middle_side = kwargs.pop('device_middle_side', None)

    if model_name == 'mistral':
        auto_config = AutoConfig.from_pretrained(model_path)
        if auto_config.model_type == 'mistral3':
            model, model_config = _load_mistral3_text_backbone(
                model_path, auto_config, **kwargs
            )
            tokenizer = _load_tokenizer(AutoTokenizer, model_path)
            print("If tokenizer is loaded: ", tokenizer.encode("hello world"), "\n")
            model, tokenizer = add_special_tokens(
                model, tokenizer, specials_to_add=specials_to_add
            )
            return model, tokenizer, model_config, None
        model_class = _mistral_class_from_config(model_name, auto_config)
    else:
        model_class = _resolve_model_class(model_name, model_path)

    model_config = model_class.config.from_pretrained(model_path)
    if 'torch_dtype' not in kwargs and 'dtype' not in kwargs:
        kwargs.update(_checkpoint_dtype_kwargs(model_config))
    # you can change huggingface model_config here
    if 'gpt' in model_name: # add pad token for gpt
        specials_to_add = ['<pad>']
    if 'llama' in model_name:
        specials_to_add = ['<pad>']
    if 'bert' in model_name and 'roberta' not in model_name: # add is_decoder=True for BERT
        model_config.is_decoder = True
    if 'roberta' in model_name:  # add is_decoder=True for RoBERTa
        model_config.is_decoder = True

    # model = model_class.model.from_pretrained(model_path)
    if 'llama' in model_name and device_input_side is not None and device_output_side is not None:
        device_map = create_device_map_for_llama(
            device_input_side,
            device_output_side,
            device_middle_side,
            num_hidden_layers=model_config.num_hidden_layers,
        )
        model = model_class.model.from_pretrained(
            model_path,
            config=model_config,
            device_map=device_map,
            **kwargs,
        )
    else:
        model = model_class.model.from_pretrained(model_path, config=model_config, **kwargs)
    
    tokenizer = _load_tokenizer(model_class.tokenizer, model_path)
    print("If tokenizer is loaded: ",tokenizer.encode("hello world"),"\n")

    wrapper = model_class.wrapper
    model, tokenizer = add_special_tokens(model, tokenizer, specials_to_add=specials_to_add)
    
    if 'opt' in model_name:
        tokenizer.add_bos_token=False
    return model, tokenizer, model_config, wrapper


def load_plm_from_config(config: Any):
    r"""A plm loader using a global config.
    It will load the model, tokenizer, and config simulatenously.

    Args:
        config (:obj:`CfgNode`): The global config from the CfgNode.

    Returns:
        :obj:`PreTrainedModel`: The pretrained model.
        :obj:`tokenizer`: The pretrained tokenizer.
        :obj:`model_config`: The config of the pretrained model.
        :obj:`model_config`: The wrapper class of this plm.
    """
    plm_config = config.plm
    if plm_config.model_name == 'mistral':
        auto_config = AutoConfig.from_pretrained(plm_config.model_path)
        if auto_config.model_type == 'mistral3':
            model, model_config = _load_mistral3_text_backbone(
                plm_config.model_path, auto_config
            )
            tokenizer = _load_tokenizer(AutoTokenizer, plm_config.model_path)
            model, tokenizer = add_special_tokens(
                model, tokenizer, specials_to_add=config.plm.specials_to_add
            )
            return model, tokenizer, model_config, None
    model_class = _resolve_model_class(plm_config.model_name, plm_config.model_path)
    model_config = model_class.config.from_pretrained(plm_config.model_path)
    # you can change huggingface model_config here
    if 'gpt' in plm_config.model_name: # add pad token for gpt
        if "<pad>" not in config.plm.specials_to_add:
            config.plm.specials_to_add.append("<pad>")
    model = model_class.model.from_pretrained(
        plm_config.model_path,
        config=model_config,
        **_checkpoint_dtype_kwargs(model_config),
    )
    tokenizer = _load_tokenizer(model_class.tokenizer, plm_config.model_path)
    wrapper = model_class.wrapper
    model, tokenizer = add_special_tokens(model, tokenizer, specials_to_add=config.plm.specials_to_add)
    return model, tokenizer, model_config, wrapper


def add_special_tokens(model: PreTrainedModel,
                       tokenizer: PreTrainedTokenizer,
                       specials_to_add: Optional[List[str]] = None):
    r"""add the special_tokens to tokenizer if the special token
    is not in the tokenizer.

    Args:
        model (:obj:`PreTrainedModel`): The pretrained model to resize embedding
                after adding special tokens.
        tokenizer (:obj:`PreTrainedTokenizer`): The pretrained tokenizer to add special tokens.
        specials_to_add: (:obj:`List[str]`, optional): The special tokens to be added. Defaults to pad token.

    Returns:
        The resized model, The tokenizer with the added special tokens.

    """
    if specials_to_add is None:
        return model, tokenizer
    for token in specials_to_add:
        if "pad" in token.lower():
            if tokenizer.pad_token is None:
                tokenizer.add_special_tokens({'pad_token': token})
                model.resize_token_embeddings(len(tokenizer))
                logger.info("pad token is None, set to id {}".format(tokenizer.pad_token_id))
    return model, tokenizer
