from transformers.models.qwen3.modeling_qwen3 import Qwen3Model as TransformersQwen3Model

from plm_special.models.llama import _layers_to_run


class Qwen3Model(TransformersQwen3Model):
    """Hugging Face Qwen3 with optional intermediate-layer exit."""

    def forward(self, *args, stop_layer_idx=-1, **kwargs):
        layer_count = len(self.layers)
        layers_to_run = _layers_to_run(layer_count, stop_layer_idx)
        kwargs['use_cache'] = False

        if layers_to_run == layer_count:
            return super().forward(*args, **kwargs)

        original_layer_count = self.config.num_hidden_layers
        self.config.num_hidden_layers = layers_to_run
        try:
            return super().forward(*args, **kwargs)
        finally:
            self.config.num_hidden_layers = original_layer_count
